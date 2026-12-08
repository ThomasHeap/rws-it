from typing import Dict, Tuple

import numpy as np
import torch

from .utils import (
    decode_responses,
    get_eos_token_ids,
    reference_model_context,
    response_mask_from_eos,
    score_responses,
    sequence_logprobs,
)


class REBEL:
    """
    REBEL (Gao et al., 2024). Responses come in pairs (y, y') for the same prompt, and the loss regresses
    the difference of policy log-ratios onto the difference of rewards:
        ((log π(y)/π_old(y) - log π(y')/π_old(y')) - eta * (r(y) - r(y')))^2
    """

    def __init__(self, config, models: Dict, tokenizers: Dict, accelerator):
        if config.rebel.num_samples % 2 != 0:
            raise ValueError("rebel.num_samples must be even: REBEL trains on pairs of responses per prompt.")
        self.config = config
        self.accelerator = accelerator
        self.policy = models['policy']
        self.policy_tokenizer = tokenizers['policy']
        self.reward_model = models['reward']
        self.reward_tokenizer = tokenizers['reward']
        self.reference_model = models['reference']
        self.eos_token_ids = get_eos_token_ids(accelerator.unwrap_model(self.policy), self.policy_tokenizer)
        self.kl_ctl = AdaptiveKLController(config.rebel.kl_coef)

    @torch.no_grad()
    def collect_rollouts(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Sample num_samples responses per prompt, interleaved: rows (2i, 2i+1) are a pair for the same prompt.
        """
        cfg = self.config
        k = cfg.rebel.num_samples
        unwrapped = self.accelerator.unwrap_model(self.policy)

        query = batch['prompt_policy_input_ids'].repeat_interleave(k, dim=0)
        query_mask = batch['prompt_policy_attention_mask'].repeat_interleave(k, dim=0)
        prompts = [p for p in batch['prompt_text'] for _ in range(k)]

        unwrapped.eval()
        query_responses = unwrapped.generate(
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
        unwrapped.train()

        responses = query_responses[:, query.size(1):]
        response_mask, has_eos = response_mask_from_eos(responses, self.eos_token_ids)
        attention_mask = torch.cat([query_mask, response_mask], dim=1)

        logprobs = sequence_logprobs(
            unwrapped, query_responses, attention_mask, responses, response_mask, cfg.temperature
        )
        ref_model, ref_ctx = reference_model_context(unwrapped, self.reference_model)
        with ref_ctx:
            ref_logprobs = sequence_logprobs(
                ref_model, query_responses, attention_mask, responses, response_mask, cfg.temperature
            )

        texts = decode_responses(self.policy_tokenizer, responses, response_mask)
        scores = score_responses(
            self.reward_model, self.reward_tokenizer, prompts, texts,
            max_length=cfg.reward_max_length, batch_size=cfg.reward_batch_size,
        )
        scores = scores / cfg.rebel.reward_scale
        # Responses that never emit EOS get a fixed penalty
        scores = torch.where(has_eos, scores, torch.full_like(scores, cfg.rebel.penalty_reward_value))

        kl = logprobs - ref_logprobs
        rewards = scores - self.kl_ctl.value * kl
        if cfg.rebel.whiten_rewards:
            rewards = self.whiten(rewards, cfg.rebel.shift_mean)

        return {
            'query_responses': query_responses,
            'attention_mask': attention_mask,
            'responses': responses,
            'response_mask': response_mask,
            'logprobs': logprobs,
            'rewards': rewards,
            'scores': scores,
            'kl': kl,
            'has_eos': has_eos,
        }

    def compute_rebel_loss(self, minibatch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict]:
        """`minibatch` rows must be interleaved pairs: (0, 1), (2, 3), ..."""
        new_logprobs = sequence_logprobs(
            self.policy,
            minibatch['query_responses'],
            minibatch['attention_mask'],
            minibatch['responses'],
            minibatch['response_mask'],
            self.config.temperature,
        )
        ratio = new_logprobs - minibatch['logprobs']
        ratio_diff = ratio[0::2] - ratio[1::2]
        reward_diff = minibatch['rewards'][0::2] - minibatch['rewards'][1::2]
        loss = ((ratio_diff - self.config.rebel.eta * reward_diff) ** 2).mean()

        stats = {
            'approx_kl_old': (0.5 * (new_logprobs.detach() - minibatch['logprobs']) ** 2).mean().item(),
        }
        return loss, stats

    def update_kl_controller(self, kl: float, n_steps: int):
        self.kl_ctl.update(kl, n_steps)

    @staticmethod
    def whiten(values, shift_mean=True):
        mean, var = torch.mean(values), torch.var(values, unbiased=False)
        whitened = (values - mean) * torch.rsqrt(var + 1e-8)
        if not shift_mean:
            whitened += mean
        return whitened


class AdaptiveKLController:
    def __init__(self, init_kl_coef: float, target: float = 6.0, horizon: int = 10000):
        self.value = init_kl_coef
        self.target = target
        self.horizon = horizon

    def update(self, current: float, n_steps: int):
        proportional_error = np.clip(current / self.target - 1, -0.2, 0.2)
        self.value *= 1 + proportional_error * n_steps / self.horizon
