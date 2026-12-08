from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .utils import (
    decode_responses,
    get_eos_token_ids,
    reference_model_context,
    response_mask_from_eos,
    score_responses,
    sequence_logprobs,
)


class RWSIT:
    """
    Reweighted wake-sleep instruction tuning.

    For each prompt, draw K responses from the policy q and weight them by
        w_k ∝ p_ref(y_k) * exp(beta * r(y_k)) / q(y_k)
    (self-normalised over the K samples), then maximise sum_k w_k * log q(y_k).
    """

    def __init__(self, config, models: Dict, tokenizers: Dict, accelerator):
        self.config = config
        self.accelerator = accelerator
        self.policy = models['policy']  # accelerator-prepared; used for the gradient pass
        self.policy_tokenizer = tokenizers['policy']
        self.reward_model = models['reward']
        self.reward_tokenizer = tokenizers['reward']
        self.reference_model = models['reference']
        self.eos_token_ids = get_eos_token_ids(accelerator.unwrap_model(self.policy), self.policy_tokenizer)

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict]:
        cfg = self.config
        num_samples = cfg.rws_it.num_samples
        unwrapped = self.accelerator.unwrap_model(self.policy)

        # Block layout: row s * B + b is sample s for prompt b
        query = batch['prompt_policy_input_ids'].repeat(num_samples, 1)
        query_mask = batch['prompt_policy_attention_mask'].repeat(num_samples, 1)
        prompts = list(batch['prompt_text']) * num_samples

        with torch.no_grad():
            unwrapped.eval()  # lets generate() use the KV cache when gradient checkpointing is on
            query_responses = self._generate(unwrapped, query, query_mask)
            unwrapped.train()

            responses = query_responses[:, query.size(1):]
            response_mask, has_eos = response_mask_from_eos(responses, self.eos_token_ids)
            attention_mask = torch.cat([query_mask, response_mask], dim=1)

            ref_model, ref_ctx = reference_model_context(unwrapped, self.reference_model)
            with ref_ctx:
                ref_logprobs = sequence_logprobs(
                    ref_model, query_responses, attention_mask, responses, response_mask, cfg.temperature
                )

            texts = decode_responses(self.policy_tokenizer, responses, response_mask)
            reward_scores = score_responses(
                self.reward_model, self.reward_tokenizer, prompts, texts,
                max_length=cfg.reward_max_length, batch_size=cfg.reward_batch_size,
            )
            # Responses that never emit EOS get a fixed penalty reward
            penalty = cfg.rws_it.get('penalty_reward_value')
            if penalty is not None:
                reward_scores = torch.where(has_eos, reward_scores, torch.full_like(reward_scores, penalty))

        policy_logprobs = sequence_logprobs(
            self.policy, query_responses, attention_mask, responses, response_mask, cfg.temperature
        )

        log_w = (ref_logprobs - policy_logprobs.detach() + cfg.rws_it.beta * reward_scores).view(num_samples, -1)
        w = F.softmax(log_w, dim=0)
        loss = -(w * policy_logprobs.view(num_samples, -1)).sum(0).mean()

        with torch.no_grad():
            stats = {
                'mean_reward': reward_scores.mean().item(),
                'reward_std': reward_scores.std().item(),
                'weight_entropy': -(w * torch.log(w + 1e-8)).sum(0).mean().item(),
                'effective_sample_size': (1.0 / (w ** 2).sum(0)).mean().item(),
                'mean_kl': (policy_logprobs.detach() - ref_logprobs).mean().item(),
                'mean_response_length': response_mask.sum(-1).float().mean().item(),
                'eos_fraction': has_eos.float().mean().item(),
            }
        return loss, stats

    def _generate(self, model, query, query_mask):
        cfg = self.config
        # No min_new_tokens: it blocks EOS. Responses stop at EOS and are padded after it.
        # No repetition penalty: the importance weights assume samples come from softmax(logits / T).
        return model.generate(
            input_ids=query,
            attention_mask=query_mask,
            max_new_tokens=cfg.response_length,
            do_sample=True,
            num_beams=1,
            temperature=cfg.temperature,
            top_k=cfg.top_k,
            top_p=cfg.top_p,
            pad_token_id=self.policy_tokenizer.pad_token_id,
            eos_token_id=self.eos_token_ids,
            use_cache=True,
        )
