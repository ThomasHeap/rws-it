import torch
import torch.nn.functional as F
from typing import Dict, Tuple, List
from transformers import PreTrainedModel, PreTrainedTokenizer
from .utils import truncate_response, first_true_indices
import numpy as np

class REBEL:
    def __init__(self, config: Dict, models: Dict[str, PreTrainedModel], tokenizers: Dict[str, PreTrainedTokenizer]):
        self.config = config
        self.policy = models['policy']
        self.policy_tokenizer = tokenizers['policy']
        self.reward_model = models['reward']
        self.reward_tokenizer = tokenizers['reward']
        self.reference_model = models['reference']
        self.device = next(self.policy.parameters()).device
        self.kl_ctl = AdaptiveKLController(config.rebel.kl_coef)
        self.context_length = None

    @torch.amp.autocast('cuda')
    def collect_rollouts(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        query = batch['prompt_policy_input_ids'].to(self.device)
        rm_query = batch['prompt_reward_input_ids'].to(self.device)
        self.context_length = query.shape[1]

        # copy and interleave prompt config.rebel.num_samples times
        query = query.unsqueeze(1).expand(-1, self.config.rebel.num_samples, -1).reshape(-1, query.shape[1])
        rm_query = rm_query.unsqueeze(1).expand(-1, self.config.rebel.num_samples, -1).reshape(-1, rm_query.shape[1])
        # Generate responses
        query_responses = self._generate_response(query)
        responses = query_responses[:, self.context_length:]



        with torch.no_grad():
            logprobs = self._compute_logprob(self.policy, query_responses, self.context_length, responses)
            ref_logprobs = self._compute_logprob(self.reference_model, query_responses, self.context_length, responses)
            scores = self._compute_reward_score(rm_query, responses)

        # Truncate responses
        truncated_responses = truncate_response(self.config, self.policy_tokenizer, responses)
        
        #Sequence lengths
        seq_lengths = first_true_indices(truncated_responses == self.policy_tokenizer.pad_token_id) - 1
        
        scores = scores / self.config.rebel.reward_scale
        
        contains_pad_token = torch.any(responses == self.policy_tokenizer.pad_token_id, dim=-1)
        scores = torch.where(contains_pad_token, scores, torch.full_like(scores, self.config.rebel.penalty_reward_value))
        
        seq_mask = torch.arange(responses.size(1), device=self.policy.device).unsqueeze(0).expand_as(responses) <= seq_lengths.unsqueeze(1)

        logprobs = (logprobs * seq_mask).sum(-1)
        ref_logprobs = (ref_logprobs * seq_mask).sum(-1)
            
        kl = logprobs - ref_logprobs
        non_score_reward = -self.kl_ctl.value * kl
        rewards = non_score_reward + scores

        if self.config.rebel.whiten_rewards:
            rewards = self.whiten(rewards, self.config.rebel.shift_mean)
            
        return query_responses, responses, logprobs, scores, rewards, seq_mask, kl

    @torch.amp.autocast('cuda')
    def compute_rebel_loss(self, rollouts):
        query_responses, responses, logprobs, scores, rewards, seq_mask, kl = rollouts

        attention_mask = query_responses != self.policy_tokenizer.pad_token_id
        query_responses = torch.masked_fill(query_responses, ~attention_mask, self.policy_tokenizer.eos_token_id)

        new_logprobs = self._compute_logprob(self.policy, query_responses, self.context_length, responses)
        
        new_logprobs = (new_logprobs * seq_mask).sum(-1)
        
        ratio_logprob = new_logprobs - logprobs

        reg_diff = ratio_logprob - (self.config.rebel.eta * rewards)
        loss = (reg_diff ** 2).mean() / 1000

        stats = {
            'loss': loss.item(),
            'kl_coef': self.kl_ctl.value,
            'mean_reward': rewards.mean().item(),
            'mean_kl': kl.mean().item(),
            'mean_score': scores.mean().item(),
        }

        return loss, stats

    @torch.amp.autocast('cuda')
    def _generate_response(self, query: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.policy.generate(
                query,
                min_new_tokens=self.config.response_length,
                max_new_tokens=self.config.response_length,
                pad_token_id=self.policy_tokenizer.pad_token_id,
                num_beams=1,
                do_sample=True,
                temperature=self.config.temperature,
                top_k=self.config.top_k,
                top_p=self.config.top_p,
                eos_token_id=self.policy_tokenizer.eos_token_id,
                early_stopping=True,
                use_cache=True
            )

    @torch.amp.autocast('cuda')
    def _compute_logprob(self, model: PreTrainedModel, query_response: torch.Tensor, context_length: int, response: torch.Tensor) -> torch.Tensor:
        output = model(
            input_ids=query_response,
            attention_mask=query_response != self.policy_tokenizer.pad_token_id,
            return_dict=True
        )

        logits = output.logits[:, context_length - 1 : -1]
        logits /= self.config.temperature
        all_logprob = F.log_softmax(logits, dim=-1)
        logprob = torch.gather(all_logprob, 2, response.unsqueeze(-1)).squeeze(-1)

        return logprob

    @torch.amp.autocast('cuda')
    def _compute_reward_score(self, rm_query: torch.Tensor, truncated_response: torch.Tensor) -> torch.Tensor:
        prompt = self.reward_tokenizer.batch_decode(rm_query, skip_special_tokens=False)
        responses = self.policy_tokenizer.batch_decode(truncated_response, skip_special_tokens=False)
        text = [f"{p} {r.replace(self.policy_tokenizer.eos_token, ' ' + self.reward_tokenizer.eos_token)}" for p, r in zip(prompt, responses)]
        
        rm_response_tokens = self.reward_tokenizer(
            text,
            padding='max_length',
            max_length=2048,
            truncation=True,
            add_special_tokens=False,
            return_tensors='pt'
        ).to(self.device)
        
        with torch.no_grad():
            scores = self.reward_model(**rm_response_tokens).logits.squeeze(-1)
        
        return scores

    def update_kl_controller(self, kl: float, n_steps: int):
        self.kl_ctl.update(kl, n_steps)

    def whiten(self, values, shift_mean=True):
        mean, var = torch.mean(values), torch.var(values, unbiased=False)
        whitened = (values - mean) * torch.rsqrt(var + 1e-8)
        if not shift_mean:
            whitened += mean
        return whitened

class AdaptiveKLController:
    def __init__(self, init_kl_coef: float):
        self.value = init_kl_coef

    def update(self, current: float, n_steps: int):
        target = 6.0
        proportional_error = np.clip(current / target - 1, -0.2, 0.2)
        mult = 1 + proportional_error * n_steps / 10000
        self.value *= mult