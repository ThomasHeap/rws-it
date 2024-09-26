import torch
import torch.nn.functional as F
from typing import Dict, Tuple, List
from transformers import PreTrainedModel, PreTrainedTokenizer
from .utils import truncate_response, first_true_indices
import numpy as np

class AdaptiveKLController:
    def __init__(self, init_kl_coef: float):
        self.value = init_kl_coef

    def update(self, current: float, n_steps: int):
        target = 6.0
        proportional_error = np.clip(current / target - 1, -0.2, 0.2)
        mult = 1 + proportional_error * n_steps / 10000
        self.value *= mult

class REBEL:
    def __init__(self, config: Dict, models: Dict[str, PreTrainedModel], tokenizers: Dict[str, PreTrainedTokenizer]):
        self.config = config
        self.policy = models['policy']
        self.policy_tokenizer = tokenizers['policy']
        self.reward_model = models['reward']
        self.reward_tokenizer = tokenizers['reward']
        self.reference_model = models['reference']
        self.device = next(self.policy.parameters()).device
        self.kl_ctl = AdaptiveKLController(config.reward.kl_coef)

    @torch.amp.autocast('cuda')  # Enable automatic mixed precision
    def collect_rollouts(self, batch: Dict[str, torch.Tensor]) -> Tuple[List[torch.Tensor], ...]:
        query = batch['prompt_policy_input_ids'].to(self.device)
        rm_query = batch['prompt_reward_input_ids'].to(self.device)
        context_length = query.shape[1]

        # Generate responses for both rollouts in a single pass
        query_responses = self._generate_response(query.repeat(2, 1), context_length).sequences
        responses = query_responses[:, context_length:]
        

        with torch.no_grad():
            logprobs = self._compute_logprob(self.policy, query_responses, context_length, responses)
            ref_logprobs = self._compute_logprob(self.reference_model, query_responses, context_length, responses)

            postprocessed_responses = truncate_response(self.config, self.policy_tokenizer, responses)
            sequence_lengths = first_true_indices(postprocessed_responses == self.policy_tokenizer.eos_token_id) - 1

            scores = self._compute_reward_score(rm_query.repeat(2, 1), postprocessed_responses)

        return (query_responses, responses, postprocessed_responses, logprobs, ref_logprobs, scores, sequence_lengths)

    @torch.amp.autocast('cuda')
    def compute_rebel_loss(self, rollouts: Tuple[List[torch.Tensor], ...]) -> torch.Tensor:
        query_responses, responses, _, logprobs, ref_logprobs, scores, sequence_lengths = rollouts

        kl = logprobs - ref_logprobs
        non_score_reward = -self.kl_ctl.value * kl
        rewards = non_score_reward + scores

        # Compute loss for all samples at once
        new_logprobs = self._compute_logprob(self.policy, query_responses, responses.shape[1], responses)

        ratio_logprob = new_logprobs - logprobs
        reg_diff = ratio_logprob - self.config.rebel.eta * rewards
        loss = (reg_diff ** 2).mean()

        stats = {
            'loss': loss.item(),
            'kl_coef': self.kl_ctl.value,
        }
        
        return loss, stats

    @torch.amp.autocast('cuda')
    def _generate_response(self, query: torch.Tensor, context_length: int) -> torch.Tensor:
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
            use_cache=False,
            return_dict_in_generate=True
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
        return (logprob * (response != self.policy_tokenizer.pad_token_id)).sum(-1)

    @torch.amp.autocast('cuda')
    def _compute_reward_score(self, rm_query: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
        prompt = self.reward_tokenizer.batch_decode(rm_query, skip_special_tokens=False)
        responses = self.policy_tokenizer.batch_decode(response, skip_special_tokens=False)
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

    # @torch.amp.autocast('cuda')
    # def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    #     rollouts = self.collect_rollouts(batch)
    #     loss = self.compute_rebel_loss(rollouts)

    #     stats = {
    #         'loss': loss.item(),
    #         'kl_coef': self.kl_ctl.value,
    #     }

    #     return loss, stats

    def update_kl_controller(self, kl: float, n_steps: int):
        self.kl_ctl.update(kl, n_steps)