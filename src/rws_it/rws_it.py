import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple
from transformers import PreTrainedModel, PreTrainedTokenizer
from .utils import truncate_response, first_true_indices

class RWSIT:
    def __init__(self, config: Dict, models: Dict[str, PreTrainedModel], tokenizers: Dict[str, PreTrainedTokenizer]):
        self.config = config
        self.policy = models['policy']
        self.policy_tokenizer = tokenizers['policy']
        self.reward_model = models['reward']
        self.reward_tokenizer = tokenizers['reward']
        self.reference_model = models['reference']
        self.device = next(self.policy.parameters()).device

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        log_wks = []
        log_policy_y_ks = []

        for _ in range(self.config.num_samples):
            query = batch['prompt_policy_input_ids']
            context_length = query.shape[1]
            rm_query = batch['prompt_reward_input_ids']

            query_response = self._generate_response(query, context_length)
            response = query_response.sequences[:, context_length:]

            ref_logprob = self._compute_reference_logprob(query_response, context_length, response)
            policy_logprob = self._compute_policy_logprob(query_response, context_length, response)
            reward_scores = self._compute_reward_scores(rm_query, response)

            log_w_k = ref_logprob - policy_logprob + self.config.beta * reward_scores
            log_w_k = log_w_k.detach()
            
            log_wks.append(log_w_k)
            log_policy_y_ks.append(policy_logprob)

        log_wks = torch.stack(log_wks)
        log_policy_y_ks = torch.stack(log_policy_y_ks)

        loss = ((log_wks.exp() / log_wks.exp().sum(0) - 1/log_wks.shape[0]) * log_policy_y_ks).sum()
        return loss, [log_wks, log_policy_y_ks]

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

    def _compute_reference_logprob(self, query_response: torch.Tensor, context_length: int, response: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            output = self.reference_model(
                input_ids=query_response.sequences,
                attention_mask=query_response.sequences != self.policy_tokenizer.pad_token_id,
                return_dict=True
            )
            ref_logits = output.logits[:, context_length - 1 : -1]
            ref_logits /= self.config.temperature
            all_ref_logprob = F.log_softmax(ref_logits, dim=-1)
            ref_logprob = torch.gather(all_ref_logprob, 2, response.unsqueeze(-1)).squeeze(-1)
        return ref_logprob

    def _compute_policy_logprob(self, query_response: torch.Tensor, context_length: int, response: torch.Tensor) -> torch.Tensor:
        output = self.policy(
            input_ids=query_response.sequences,
            attention_mask=query_response.sequences != self.policy_tokenizer.pad_token_id,
            return_dict=True
        )
        policy_logits = output.logits[:, context_length - 1 : -1]
        policy_logits /= self.config.temperature
        all_policy_logprob = F.log_softmax(policy_logits, dim=-1)
        policy_logprob = torch.gather(all_policy_logprob, 2, response.unsqueeze(-1)).squeeze(-1)
        return policy_logprob

    def _compute_reward_scores(self, rm_query: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
        postprocessed_responses = truncate_response(self.config, self.policy_tokenizer, response)
        sequence_lengths = first_true_indices(postprocessed_responses == self.policy_tokenizer.eos_token_id) - 1
        
        prompt = self.reward_tokenizer.batch_decode(rm_query, skip_special_tokens=False)
        responses = self.policy_tokenizer.batch_decode(postprocessed_responses, skip_special_tokens=False)
        text = [f"{p} {r.replace(self.policy_tokenizer.eos_token, ' ' + self.reward_tokenizer.eos_token)}" for p, r in zip(prompt, responses)]
        
        rm_response_tokens = self.reward_tokenizer(
            text,
            padding='max_length',
            max_length=256,
            truncation=True,
            add_special_tokens=False,
            return_tensors='pt'
        ).to(self.device)
        
        reward_scores = self.reward_model(**rm_response_tokens).logits
        return reward_scores