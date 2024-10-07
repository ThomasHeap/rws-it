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

    @torch.amp.autocast('cuda')
    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict]:
        query = batch['prompt_policy_input_ids'].to(self.device)
        rm_query = batch['prompt_reward_input_ids'].to(self.device)
        context_length = query.shape[1]


        with torch.no_grad():
            # Generate responses for all samples at once
            query_responses = self._generate_response(query.repeat(self.config.rws_it.num_samples, 1), context_length).sequences
            responses = query_responses[:, context_length:]

        
            ref_logprobs = self._compute_logprob(self.reference_model, query_responses, context_length, responses)
            reward_scores = self._compute_reward_scores(rm_query.repeat(self.config.rws_it.num_samples, 1), responses)

        policy_logprobs = self._compute_logprob(self.policy, query_responses, context_length, responses)

        log_w_k = ref_logprobs - policy_logprobs + self.config.rws_it.beta * reward_scores
        log_w_k = log_w_k.detach()

        # Reshape tensors for loss computation
        log_w_k = log_w_k.view(self.config.rws_it.num_samples, -1)
        w_k = F.softmax(log_w_k, dim=0).detach()
        policy_logprobs = policy_logprobs.view(self.config.rws_it.num_samples, -1)

        
        loss = -(w_k * policy_logprobs).sum(0).mean()

        stats = {
            'weight_entropy': -(w_k * torch.log(w_k + 1e-8)).sum(0).mean().item(),
            'mean_reward': reward_scores.mean().item(),
        }

        return loss, stats

    @torch.amp.autocast('cuda')
    def _generate_response(self, query: torch.Tensor, context_length: int) -> torch.Tensor:
        with torch.no_grad():
            return self.policy.generate(
                query,
                min_new_tokens=self.config.response_length,
                max_new_tokens=self.config.response_length,
                pad_token_id=self.policy_tokenizer.pad_token_id,
                num_beams=self.config.get('num_beams', 1),
                do_sample=self.config.get('do_sample', True),
                temperature=self.config.get('temperature', 0.7),
                top_k=self.config.get('top_k', 50),
                top_p=self.config.get('top_p', 1.0),
                eos_token_id=self.policy_tokenizer.eos_token_id,
                early_stopping=False,  # Set to False to remove the warning
                use_cache=True,  # Enable caching for faster generation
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

    @torch.amp.autocast('cuda')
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

    @torch.amp.autocast('cuda')
    def _compute_reward_scores(self, rm_query: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
        postprocessed_responses = truncate_response(self.config, self.policy_tokenizer, response)
        
        #sequence_lengths = first_true_indices(postprocessed_responses == self.policy_tokenizer.eos_token_id) - 1
        
        prompt = self.reward_tokenizer.batch_decode(rm_query, skip_special_tokens=False)
        responses = self.policy_tokenizer.batch_decode(postprocessed_responses, skip_special_tokens=False)
        text = [f"{p} {r.replace(self.policy_tokenizer.eos_token, ' ' + self.reward_tokenizer.eos_token)}" for p, r in zip(prompt, responses)]
        
        ## Truncate from the left for the reward calculation
        old_side = self.reward_tokenizer.truncation_side
        self.reward_tokenizer.truncation_side = "left"
    
        rm_response_tokens = self.reward_tokenizer(
            text,
            padding='max_length',
            max_length=256,
            truncation=True,
            add_special_tokens=False,
            return_tensors='pt'
        ).to(self.device)
        self.reward_tokenizer.truncation_side = old_side
        
        reward_scores = self.reward_model(**rm_response_tokens).logits
        return reward_scores.squeeze(-1)