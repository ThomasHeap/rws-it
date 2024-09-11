import torch
import torch.nn.functional as F
from typing import Dict, Tuple
from transformers import PreTrainedModel, PreTrainedTokenizer

class DPO:
    def __init__(self, config: Dict, models: Dict[str, PreTrainedModel], tokenizers: Dict[str, PreTrainedTokenizer]):
        self.config = config
        self.policy = models['policy']
        self.policy_tokenizer = tokenizers['policy']
        self.reference_model = models['reference']
        self.device = next(self.policy.parameters()).device

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        chosen = batch['chosen_input_ids']
        rejected = batch['rejected_input_ids']

        # Pad chosen and rejected to the same length
        max_length = max(chosen.size(1), rejected.size(1))
        chosen = self._pad_to_length(chosen, max_length)
        rejected = self._pad_to_length(rejected, max_length)

        policy_chosen_logps = self._compute_logps(self.policy, chosen)
        policy_rejected_logps = self._compute_logps(self.policy, rejected)
        ref_chosen_logps = self._compute_logps(self.reference_model, chosen)
        ref_rejected_logps = self._compute_logps(self.reference_model, rejected)

        loss, chosen_rewards, rejected_rewards = self._dpo_loss(
            policy_chosen_logps, policy_rejected_logps,
            ref_chosen_logps, ref_rejected_logps,
            self.config.dpo.beta
        )

        return loss, {'chosen_rewards': chosen_rewards.mean(), 'rejected_rewards': rejected_rewards.mean()}

    def _pad_to_length(self, tensor: torch.Tensor, length: int) -> torch.Tensor:
        return torch.nn.functional.pad(
            tensor,
            (0, length - tensor.size(1)),
            mode='constant',
            value=self.policy_tokenizer.pad_token_id
        )

    def _compute_logps(self, model: PreTrainedModel, input_ids: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(model.training):
            outputs = model(
                input_ids=input_ids,
                attention_mask=input_ids != self.policy_tokenizer.pad_token_id,
                return_dict=True
            )
        return outputs.logits

    def _dpo_loss(self,
                  policy_chosen_logps: torch.Tensor,
                  policy_rejected_logps: torch.Tensor,
                  ref_chosen_logps: torch.Tensor,
                  ref_rejected_logps: torch.Tensor,
                  beta: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        policy_ratio = policy_chosen_logps - policy_rejected_logps
        ref_ratio = ref_chosen_logps - ref_rejected_logps
        
        logits = policy_ratio - ref_ratio
        
        losses = -F.logsigmoid(beta * logits)
        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps).detach()
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps).detach()

        return losses.mean(), chosen_rewards, rejected_rewards