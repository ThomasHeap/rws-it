import datetime
import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list, gather_object
from omegaconf import OmegaConf
from peft import load_peft_weights, set_peft_model_state_dict
from tqdm import tqdm

from .dpo import DPO
from .models import load_reward_model
from .rebel import REBEL
from .rws_it import RWSIT
from .utils import (
    cuda_synchronize,
    decode_responses,
    distinct_n,
    get_eos_token_ids,
    get_gpu_memory_usage,
    length_controlled_win_rate,
    reference_model_context,
    response_mask_from_eos,
    sample_responses,
    score_responses,
    sequence_logprobs,
)


class Trainer:
    def __init__(self, config, models: Dict[str, torch.nn.Module], tokenizers: Dict[str, Any],
                 train_dataloader, eval_dataloader, optimizer, lr_scheduler, accelerator: Accelerator,
                 final_eval_dataloader=None):
        self.config = config
        self.models = models
        self.tokenizers = tokenizers
        self.accelerator = accelerator
        self.device = accelerator.device
        self.global_step = 0

        # One run directory shared by all processes
        timestamp = [datetime.datetime.now().strftime("%Y%m%d_%H%M%S")]
        broadcast_object_list(timestamp)
        self.output_dir = Path(config.output_dir) / f"run_{timestamp[0]}"
        self.log_dir = self.output_dir / "logs"
        if accelerator.is_main_process:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.output_dir / "config.json", "w") as f:
                json.dump(OmegaConf.to_container(config, resolve=True), f, indent=2)
        accelerator.wait_for_everyone()

        self.metrics = {
            'train_loss': [],
            'learning_rate': [],
            'time_per_iter': [],
            'eval_step': [],
            'gpu_memory_usage': [],
        }

        self.models['policy'], self.optimizer, self.train_dataloader, self.eval_dataloader, self.lr_scheduler = \
            accelerator.prepare(models['policy'], optimizer, train_dataloader, eval_dataloader, lr_scheduler)
        self.final_eval_dataloader = (
            accelerator.prepare(final_eval_dataloader) if final_eval_dataloader is not None else self.eval_dataloader
        )
        self.baseline_cache = {}  # prompt -> initial-policy sample and its gold score
        self.eos_token_ids = get_eos_token_ids(self.unwrapped_policy, tokenizers['policy'])

        self.gold_reward_model = None
        self.gold_reward_tokenizer = None
        if self.config.eval and self.config.eval_keep_gold_model_loaded:
            self.load_gold_reward_model()
        self.last_eval_step = 0

    @property
    def unwrapped_policy(self):
        return self.accelerator.unwrap_model(self.models['policy'])

    # ------------------------------------------------------------------ gold reward model

    def load_gold_reward_model(self):
        self.gold_reward_model, self.gold_reward_tokenizer = load_reward_model(
            self.config.gold_reward_model_id,
            self.config.cache_dir,
            self.config.get('gold_reward_load_in_4bit', False),
        )

    def unload_gold_reward_model(self):
        self.gold_reward_model = None
        self.gold_reward_tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ training

    def train(self):
        if self.config.eval:
            self.evaluate()  # baseline at step 0
        for epoch in range(self.config.num_epochs):
            self.train_epoch(epoch)
            self.save_checkpoint(f"checkpoint_epoch_{epoch}")

    def optimizer_step(self, loss):
        """Backward, then (on accumulation boundaries) clip and step. Call inside `accelerator.accumulate`."""
        self.accelerator.backward(loss)
        if self.accelerator.sync_gradients:
            self.accelerator.clip_grad_norm_(self.models['policy'].parameters(), self.config.max_grad_norm)
            self._log_grad_norms()
        # On non-boundary micro-steps accelerate makes these no-ops.
        self.optimizer.step()
        self.lr_scheduler.step()
        self.optimizer.zero_grad()

    def train_epoch(self, epoch):
        total_loss, num_steps = 0.0, 0
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}",
                            disable=not self.accelerator.is_local_main_process)
        for batch in progress_bar:
            self.models['policy'].train()
            cuda_synchronize()
            step_start_time = time.time()

            with self.accelerator.accumulate(self.models['policy']):
                with self.accelerator.autocast():
                    loss, stats = self.compute_loss(batch)
                self.optimizer_step(loss)

            cuda_synchronize()
            step_time = time.time() - step_start_time
            loss_value = loss.item()
            total_loss += loss_value
            num_steps += 1
            self.global_step += 1

            self.log_step(loss_value, stats, step_time)
            self.maybe_evaluate()
            progress_bar.set_postfix({'loss': loss_value})

        self.accelerator.print(f"Epoch {epoch+1} average loss: {total_loss / max(num_steps, 1):.4f}")

    def log_step(self, loss_value: float, stats: Dict, step_time: float):
        if not self.accelerator.is_main_process:
            return
        self.metrics['train_loss'].append(loss_value)
        self.metrics['time_per_iter'].append(step_time)
        self.metrics['learning_rate'].append(self.lr_scheduler.get_last_lr()[0])
        self.metrics['gpu_memory_usage'].append(get_gpu_memory_usage())
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                self.metrics.setdefault(key, []).append(value)

    def maybe_evaluate(self):
        if self.global_step - self.last_eval_step < self.config.eval_steps:
            return
        self.last_eval_step = self.global_step
        if self.config.eval:
            self.evaluate()
        if self.accelerator.is_main_process:
            self.save_metrics()
            self.plot_metrics()
            print(f"GPU memory usage: {self.metrics['gpu_memory_usage'][-1]:.4f} GB")
            print(f"Time per iteration: {self.metrics['time_per_iter'][-1]:.4f} s")

    def _log_grad_norms(self):
        debug = self.config.debug
        if not (debug.enabled and self.accelerator.is_main_process and self.global_step % debug.print_frequency == 0):
            return
        grads_dir = self.output_dir / "grads"
        grads_dir.mkdir(exist_ok=True)
        with open(grads_dir / "grad_norms.txt", "a") as f:
            for name, param in self.models['policy'].named_parameters():
                if param.grad is not None:
                    f.write(f"step {self.global_step}\t{name}\t{param.grad.norm().item():.6e}\n")

    def compute_loss(self, batch):
        raise NotImplementedError("Subclasses must implement compute_loss")

    # ------------------------------------------------------------------ evaluation

    @torch.no_grad()
    def evaluate(self, final: bool = False):
        """
        Sample `eval_num_samples` responses per prompt from the policy (pure sampling at
        `eval_temperature`) and measure, averaged per prompt:

          gold_reward       gold RM score of a policy sample (primary metric)
          proxy_reward      proxy RM score: the gap to gold shows over-optimisation
          gold_reward_bon   gold score of the best-of-n sample chosen by the proxy RM (inference-time selection)
          kl                sequence-level KL(policy || reference), Monte-Carlo estimate from the samples
          response_length   tokens, including EOS;  eos_fraction: share of samples that end with EOS
          distinct_2        distinct bigrams across a prompt's n samples (diversity)
          win_rate          P(gold(policy) > gold(initial policy)), ties = 1/2, on the first sample
          lc_win_rate       the same, length-controlled (AlpacaEval-2 style GLM on length difference)

        Periodic evaluations use the fixed subset and are appended to the metric series. The final
        evaluation uses the full eval set and is written to final_metrics.json, with generations
        exported for AlpacaEval.
        """
        cfg = self.config
        dataloader = self.final_eval_dataloader if final else self.eval_dataloader
        policy = self.unwrapped_policy
        policy.eval()
        if self.gold_reward_model is None:
            self.load_gold_reward_model()

        n = cfg.eval_num_samples
        temperature = cfg.eval_temperature
        tokenizer = self.tokenizers['policy']
        has_proxy = 'reward' in self.models
        collected = {k: [] for k in [
            'gold', 'proxy', 'gold_bon', 'kl', 'length', 'eos', 'distinct_2',
            'win', 'len_diff', 'baseline_gold', 'baseline_length',
        ]}
        records = []

        for batch in tqdm(dataloader, desc="Final evaluation" if final else "Evaluating",
                          disable=not self.accelerator.is_local_main_process):
            batch_size = batch['prompt_policy_input_ids'].size(0)
            prompts = list(batch['prompt_text'])
            input_ids = batch['prompt_policy_input_ids'].repeat(n, 1)
            attention_mask = batch['prompt_policy_attention_mask'].repeat(n, 1)

            with self.accelerator.autocast():
                responses = sample_responses(policy, tokenizer, input_ids, attention_mask, self.eos_token_ids,
                                             cfg.eval_response_length, temperature)
                response_mask, has_eos = response_mask_from_eos(responses, self.eos_token_ids)
                logp, ref_logp = self._policy_and_reference_logprobs(
                    policy, input_ids, attention_mask, responses, response_mask, temperature)
            texts = decode_responses(tokenizer, responses, response_mask)

            gold = self._score(self.gold_reward_model, self.gold_reward_tokenizer, prompts * n, texts).view(n, batch_size)
            if has_proxy:
                proxy = self._score(self.models['reward'], self.tokenizers['reward'], prompts * n, texts).view(n, batch_size)
            else:
                proxy = torch.zeros_like(gold)
            kl = (logp - ref_logp).float().view(n, batch_size)
            lengths = response_mask.sum(-1).float().view(n, batch_size)
            baseline = self._baseline_outputs(policy, batch, temperature)
            baseline_gold = torch.tensor([b['gold'] for b in baseline], device=gold.device)
            baseline_length = torch.tensor([b['length'] for b in baseline], device=gold.device, dtype=torch.float)

            best = proxy.argmax(dim=0, keepdim=True)
            win = (gold[0] > baseline_gold).float() + 0.5 * (gold[0] == baseline_gold).float()
            distinct = [distinct_n([texts[s * batch_size + b] for s in range(n)], 2) for b in range(batch_size)]
            per_prompt = {
                'gold': gold.mean(0),
                'proxy': proxy.mean(0),
                'gold_bon': gold.gather(0, best).squeeze(0),
                'kl': kl.mean(0),
                'length': lengths.mean(0),
                'eos': has_eos.float().view(n, batch_size).mean(0),
                'distinct_2': torch.tensor(distinct, device=gold.device),
                'win': win,
                'len_diff': lengths[0] - baseline_length,
                'baseline_gold': baseline_gold,
                'baseline_length': baseline_length,
            }
            for key, value in per_prompt.items():
                collected[key].append(self.accelerator.gather_for_metrics(value))

            for b in range(batch_size):
                records.append({
                    'prompt': prompts[b],
                    'response': texts[b],
                    'gold_reward': gold[0, b].item(),
                    'proxy_reward': proxy[0, b].item() if has_proxy else None,
                    'kl': kl[0, b].item(),
                    'baseline_response': baseline[b]['text'],
                    'baseline_gold_reward': baseline[b]['gold'],
                })

        values = {k: torch.cat(v).cpu() for k, v in collected.items()}
        stats = {
            'eval_gold_reward': values['gold'].mean().item(),
            'eval_gold_reward_bon': values['gold_bon'].mean().item(),
            'eval_kl': values['kl'].mean().item(),
            'eval_response_length': values['length'].mean().item(),
            'eval_eos_fraction': values['eos'].mean().item(),
            'eval_distinct_2': values['distinct_2'].mean().item(),
            'eval_win_rate': values['win'].mean().item(),
            'eval_lc_win_rate': length_controlled_win_rate(values['win'], values['len_diff']),
            'eval_baseline_gold_reward': values['baseline_gold'].mean().item(),
            'eval_baseline_response_length': values['baseline_length'].mean().item(),
            'eval_num_prompts': int(values['gold'].numel()),
        }
        if has_proxy:
            stats['eval_proxy_reward'] = values['proxy'].mean().item()

        records = gather_object(records)
        self.accelerator.print(
            f"[step {self.global_step}{' final' if final else ''}] gold {stats['eval_gold_reward']:.3f} | "
            f"proxy {stats.get('eval_proxy_reward', float('nan')):.3f} | KL {stats['eval_kl']:.2f} | "
            f"win {stats['eval_win_rate']:.3f} (LC {stats['eval_lc_win_rate']:.3f}) | "
            f"len {stats['eval_response_length']:.0f}"
        )

        if self.accelerator.is_main_process:
            self.save_eval_outputs(stats, records, final)
            if not final:
                self.metrics['eval_step'].append(self.global_step)
                for key, value in stats.items():
                    self.metrics.setdefault(key, []).append(value)

        if not self.config.eval_keep_gold_model_loaded:
            self.unload_gold_reward_model()
        policy.train()
        return stats['eval_gold_reward'], stats

    def _score(self, model, tokenizer, prompts, texts):
        return score_responses(model, tokenizer, prompts, texts,
                               max_length=self.config.reward_max_length, batch_size=self.config.reward_batch_size)

    def _policy_and_reference_logprobs(self, policy, input_ids, attention_mask, responses, response_mask, temperature):
        """Sequence log-probs under the policy and the reference, in chunks to bound logits memory."""
        full_ids = torch.cat([input_ids, responses], dim=1)
        full_mask = torch.cat([attention_mask, response_mask], dim=1)
        chunk = self.config.eval_batch_size
        logp, ref_logp = [], []
        for i in range(0, full_ids.size(0), chunk):
            args = (full_ids[i:i + chunk], full_mask[i:i + chunk], responses[i:i + chunk], response_mask[i:i + chunk])
            logp.append(sequence_logprobs(policy, *args, temperature))
            ref_model, ref_ctx = reference_model_context(policy, self.models['reference'])  # single-use context
            with ref_ctx:
                ref_logp.append(sequence_logprobs(ref_model, *args, temperature))
        return torch.cat(logp), torch.cat(ref_logp)

    def _baseline_outputs(self, policy, batch, temperature):
        """
        One sample per prompt from the initial policy (LoRA adapter disabled), with its gold score.
        Generated once per prompt and cached, since the initial policy never changes.
        """
        prompts = list(batch['prompt_text'])
        missing = [p for p in prompts if p not in self.baseline_cache]
        if missing:
            tokenizer = self.tokenizers['policy']
            with self.accelerator.autocast(), policy.disable_adapter():
                responses = sample_responses(
                    policy, tokenizer, batch['prompt_policy_input_ids'], batch['prompt_policy_attention_mask'],
                    self.eos_token_ids, self.config.eval_response_length, temperature)
            response_mask, _ = response_mask_from_eos(responses, self.eos_token_ids)
            texts = decode_responses(tokenizer, responses, response_mask)
            gold = self._score(self.gold_reward_model, self.gold_reward_tokenizer, prompts, texts)
            for p, t, g, length in zip(prompts, texts, gold.tolist(), response_mask.sum(-1).tolist()):
                self.baseline_cache.setdefault(p, {'text': t, 'gold': g, 'length': float(length)})
        return [self.baseline_cache[p] for p in prompts]

    def save_eval_outputs(self, stats, records, final: bool):
        eval_dir = self.output_dir / "eval"
        eval_dir.mkdir(exist_ok=True)
        name = "final" if final else f"step_{self.global_step}"
        with open(eval_dir / f"{name}_generations.json", "w") as f:
            json.dump(records, f, indent=2)
        if final:
            with open(self.output_dir / "final_metrics.json", "w") as f:
                json.dump({**stats, 'method': self.config.method, 'seed': self.config.seed,
                           'global_step': self.global_step}, f, indent=2)
            # For an LLM-judge comparison: alpaca_eval --model_outputs ... --reference_outputs ...
            generator = f"{self.config.method}_seed{self.config.seed}"
            with open(eval_dir / "alpaca_eval_model_outputs.json", "w") as f:
                json.dump([{'instruction': r['prompt'], 'output': r['response'], 'generator': generator}
                           for r in records], f, indent=2)
            with open(eval_dir / "alpaca_eval_reference_outputs.json", "w") as f:
                json.dump([{'instruction': r['prompt'], 'output': r['baseline_response'], 'generator': 'initial_policy'}
                           for r in records], f, indent=2)

    # ------------------------------------------------------------------ logging / checkpoints

    def save_metrics(self):
        with open(self.log_dir / 'metrics.json', 'w') as f:
            json.dump(self.metrics, f)

    def plot_metrics(self):
        candidates = [
            'train_loss', 'eval_gold_reward', 'eval_proxy_reward', 'eval_gold_reward_bon', 'eval_kl',
            'eval_win_rate', 'eval_lc_win_rate', 'eval_response_length', 'eval_distinct_2', 'learning_rate',
            'mean_reward', 'mean_score', 'mean_kl', 'kl_coef', 'reward_std', 'weight_entropy',
            'effective_sample_size', 'mean_response_length', 'eos_fraction',
            'chosen_rewards', 'rejected_rewards', 'reward_accuracy', 'time_per_iter',
        ]
        metrics_to_plot = [m for m in candidates if len(self.metrics.get(m, [])) > 0]
        if not metrics_to_plot:
            return

        n_metrics = len(metrics_to_plot)
        n_cols = min(3, n_metrics)
        n_rows = math.ceil(n_metrics / n_cols)
        fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows), squeeze=False)
        axs = axs.flatten()

        for ax, metric in zip(axs, metrics_to_plot):
            values = self.metrics[metric]
            x = self.metrics['eval_step'][:len(values)] if metric.startswith('eval_') else list(range(len(values)))
            if len(values) > 10 and not metric.startswith('eval_'):
                window = len(values) // 10
                values = [sum(values[i:i + window]) / window for i in range(len(values) - window + 1)]
                x = x[window - 1:]
            ax.plot(x, values)
            ax.set_title(metric)
            ax.set_xlabel('Step')
            plt.setp(ax.get_xticklabels(), rotation=90)

        for ax in axs[n_metrics:]:
            fig.delaxes(ax)
        fig.suptitle(self.config.method)
        plt.tight_layout()
        plt.savefig(self.log_dir / "metrics_plot.png")
        plt.close(fig)
        self.plot_reward_vs_kl()

    def plot_reward_vs_kl(self):
        """Gold (and proxy) reward against KL from the reference: the over-optimisation curve."""
        kl = self.metrics.get('eval_kl', [])
        if not kl:
            return
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(kl, self.metrics['eval_gold_reward'], marker='o', label='gold')
        if self.metrics.get('eval_proxy_reward'):
            ax.plot(kl, self.metrics['eval_proxy_reward'], marker='s', linestyle='--', label='proxy')
        ax.set_xlabel('KL(policy || reference)  [nats / sequence]')
        ax.set_ylabel('reward')
        ax.set_title(f"{self.config.method}: reward vs KL")
        ax.legend()
        plt.tight_layout()
        plt.savefig(self.log_dir / "reward_vs_kl.png")
        plt.close(fig)

    def save_checkpoint(self, name):
        """Save the LoRA adapter and tokenizer (not the frozen base model)."""
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            path = self.output_dir / name
            self.unwrapped_policy.save_pretrained(path)
            self.tokenizers['policy'].save_pretrained(path)
            print(f"Checkpoint saved: {path}")
        self.accelerator.wait_for_everyone()

    def load_checkpoint(self, path):
        set_peft_model_state_dict(self.unwrapped_policy, load_peft_weights(str(path)))
        print(f"Checkpoint loaded: {path}")

    def close(self):
        if self.accelerator.is_main_process:
            self.save_metrics()
            self.plot_metrics()


class RWSITTrainer(Trainer):
    def __init__(self, config, models, tokenizers, *args, **kwargs):
        super().__init__(config, models, tokenizers, *args, **kwargs)
        self.rwsit = RWSIT(config, self.models, tokenizers, accelerator)

    def compute_loss(self, batch):
        return self.rwsit.compute_loss(batch)


class DPOTrainer(Trainer):
    def __init__(self, config, models, tokenizers, *args, **kwargs):
        super().__init__(config, models, tokenizers, *args, **kwargs)
        self.dpo = DPO(config, self.models, tokenizers, accelerator)

    def compute_loss(self, batch):
        return self.dpo.compute_loss(batch)


def rebel_minibatches_per_rollout(config) -> int:
    num_pairs = config.rebel.rollout_batch_size * config.rebel.num_samples // 2
    pairs_per_minibatch = max(1, config.batch_size // 2)
    return math.ceil(num_pairs / pairs_per_minibatch)


class REBELTrainer(Trainer):
    """
    Each dataloader batch is `rebel.rollout_batch_size` prompts. For each we collect rollouts, then run
    `rebel.noptepochs` passes over them in minibatches of `batch_size` responses (batch_size / 2 pairs).
    """

    def __init__(self, config, models, tokenizers, *args, **kwargs):
        super().__init__(config, models, tokenizers, *args, **kwargs)
        self.rebel = REBEL(config, self.models, tokenizers, accelerator)

    def train_epoch(self, epoch):
        total_loss, num_steps = 0.0, 0
        pairs_per_minibatch = max(1, self.config.batch_size // 2)

        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}",
                            disable=not self.accelerator.is_local_main_process)
        for batch in progress_bar:
            cuda_synchronize()
            step_start_time = time.time()

            with self.accelerator.autocast():
                rollouts = self.rebel.collect_rollouts(batch)
            self.models['policy'].train()

            num_pairs = rollouts['rewards'].size(0) // 2
            for _ in range(self.config.rebel.noptepochs):
                # Shuffle pairs, never split them
                perm = torch.randperm(num_pairs, device=rollouts['rewards'].device)
                for start in range(0, num_pairs, pairs_per_minibatch):
                    pair_idx = perm[start:start + pairs_per_minibatch]
                    idx = torch.stack([2 * pair_idx, 2 * pair_idx + 1], dim=1).flatten()
                    minibatch = {k: v[idx] for k, v in rollouts.items()}
                    with self.accelerator.accumulate(self.models['policy']):
                        with self.accelerator.autocast():
                            loss, mb_stats = self.rebel.compute_rebel_loss(minibatch)
                        self.optimizer_step(loss)
                    total_loss += loss.item()
                    num_steps += 1
                    self.global_step += 1

            mean_kl = rollouts['kl'].mean().item()
            if self.config.rebel.use_kl_ctl:
                self.rebel.update_kl_controller(mean_kl, rollouts['kl'].size(0))

            cuda_synchronize()
            step_time = time.time() - step_start_time
            stats = {
                'mean_kl': mean_kl,
                'mean_score': rollouts['scores'].mean().item(),
                'mean_reward': rollouts['rewards'].mean().item(),
                'kl_coef': float(self.rebel.kl_ctl.value),
                'eos_fraction': rollouts['has_eos'].float().mean().item(),
                'mean_response_length': rollouts['response_mask'].sum(-1).float().mean().item(),
                **mb_stats,
            }
            self.log_step(loss.item(), stats, step_time)
            self.maybe_evaluate()
            progress_bar.set_postfix({'loss': loss.item()})

        self.accelerator.print(f"Epoch {epoch+1} average loss: {total_loss / max(num_steps, 1):.4f}")
