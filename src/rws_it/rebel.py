import torch
import torch.nn.functional as F
from typing import Dict, Tuple, List
from transformers import PreTrainedModel, PreTrainedTokenizer
from .utils import truncate_response, first_true_indices

class AdaptiveKLController:
    def __init__(self, init_kl_coef: float):
        self.value = init_kl_coef

    def update(self, current: float, n_steps: int):
        target = 6.0
        proportional_error = torch.clip(current / target - 1, -0.2, 0.2)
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

    def collect_rollouts(self, batch: Dict[str, torch.Tensor]) -> Tuple[List[torch.Tensor], ...]:
        query_responses = []
        responses = []
        postprocessed_responses = []
        logprobs = []
        ref_logprobs = []
        scores = []
        sequence_lengths = []

        for _ in range(2):  # Collect two rollouts per input
            query = batch['prompt_policy_input_ids'].to(self.device)
            rm_query = batch['prompt_reward_input_ids'].to(self.device)
            context_length = query.shape[1]

            with torch.no_grad():
                query_response = self._generate_response(query, context_length)
                response = query_response.sequences[:, context_length:]
                
                logprob = self._compute_logprob(self.policy, query_response, context_length, response)
                ref_logprob = self._compute_logprob(self.reference_model, query_response, context_length, response)
                
                postprocessed_response = truncate_response(self.config, self.policy_tokenizer, response)
                sequence_length = first_true_indices(postprocessed_response == self.policy_tokenizer.eos_token_id) - 1
                
                score = self._compute_reward_score(rm_query, postprocessed_response)

            query_responses.append(query_response.sequences)
            responses.append(response)
            postprocessed_responses.append(postprocessed_response)
            logprobs.append(logprob)
            ref_logprobs.append(ref_logprob)
            scores.append(score)
            sequence_lengths.append(sequence_length)

        return (query_responses, responses, postprocessed_responses, logprobs, ref_logprobs, scores, sequence_lengths)

    def compute_rebel_loss(self, rollouts: Tuple[List[torch.Tensor], ...]) -> torch.Tensor:
        query_responses, responses, _, logprobs, ref_logprobs, scores, sequence_lengths = rollouts
        
        kl = logprobs[0] - ref_logprobs[0]
        non_score_reward = -self.kl_ctl.value * kl
        rewards = non_score_reward + scores[0]

        losses = []
        for i in range(0, len(responses[0]), self.config.batch_size):
            mb_responses = responses[0][i:i+self.config.batch_size]
            mb_query_responses = query_responses[0][i:i+self.config.batch_size]
            mb_logprobs = logprobs[0][i:i+self.config.batch_size]
            mb_rewards = rewards[i:i+self.config.batch_size]
            mb_sequence_lengths = sequence_lengths[0][i:i+self.config.batch_size]

            output = self.policy(
                input_ids=mb_query_responses,
                attention_mask=mb_query_responses != self.policy_tokenizer.pad_token_id,
                return_dict=True,
            )
            new_logprobs = self._compute_logprob(self.policy, mb_query_responses, mb_responses.shape[1], mb_responses)

            ratio_logprob = new_logprobs - mb_logprobs
            reg_diff = ratio_logprob - self.config.rebel.eta * mb_rewards
            loss = (reg_diff ** 2).mean()
            losses.append(loss)

        return torch.stack(losses).mean()

    def _generate_response(self, query: torch.Tensor, context_length: int) -> torch.Tensor:
        return self.policy.generate(
            query,
            min_new_tokens=self.config.task.response_length,
            max_new_tokens=self.config.task.response_length,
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

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        rollouts = self.collect_rollouts(batch)
        loss = self.compute_rebel_loss(rollouts)
        
        stats = {
            'loss': loss.item(),
            'kl_coef': self.kl_ctl.value,
        }
        
        return loss, stats

    def update_kl_controller(self, kl: float, n_steps: int):
        self.kl_ctl.update(kl, n_steps)