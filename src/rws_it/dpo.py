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
        self.beta = config.dpo.beta
        self.loss_type = config.dpo.loss_type
        self.reference_free = config.dpo.reference_free
        self.label_smoothing = config.get('label_smoothing', 0.0)
        self.running = RunningMoments()

    @torch.amp.autocast('cuda')
    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        chosen = batch['chosen_input_ids']
        rejected = batch['rejected_input_ids']

        # Pad chosen and rejected to the same length
        max_length = max(chosen.size(1), rejected.size(1))
        chosen = self._pad_to_length(chosen, max_length)
        rejected = self._pad_to_length(rejected, max_length)

        policy_chosen_logps, policy_chosen_size = self._compute_logps(self.policy, chosen)
        policy_rejected_logps, policy_rejected_size = self._compute_logps(self.policy, rejected)
        
        if not self.reference_free:
            ref_chosen_logps, ref_chosen_size = self._compute_logps(self.reference_model, chosen)
            ref_rejected_logps, ref_rejected_size = self._compute_logps(self.reference_model, rejected)
        else:
            ref_chosen_logps = torch.zeros_like(policy_chosen_logps)
            ref_rejected_logps = torch.zeros_like(policy_rejected_logps)
            ref_chosen_size = policy_chosen_size
            ref_rejected_size = policy_rejected_size

        loss, chosen_rewards, rejected_rewards = self._dpo_loss(
            policy_chosen_logps, policy_rejected_logps,
            ref_chosen_logps, ref_rejected_logps,
            policy_chosen_size, policy_rejected_size,
            ref_chosen_size, ref_rejected_size
        )

        stats = {
            'chosen_rewards': chosen_rewards.mean().to('cpu').item(),
            'rejected_rewards': rejected_rewards.mean().to('cpu').item(),
        }

        return loss, stats

    @torch.amp.autocast('cuda')
    def _pad_to_length(self, tensor: torch.Tensor, length: int) -> torch.Tensor:
        return torch.nn.functional.pad(
            tensor,
            (0, length - tensor.size(1)),
            mode='constant',
            value=self.policy_tokenizer.pad_token_id
        )

    @torch.amp.autocast('cuda')
    def _compute_logps(self, model: PreTrainedModel, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.set_grad_enabled(model.training):
            outputs = model(
                input_ids=input_ids,
                attention_mask=input_ids != self.policy_tokenizer.pad_token_id,
                return_dict=True
            )
        
        logits = outputs.logits[:, :-1, :]  # Remove last token
        labels = input_ids[:, 1:]  # Shift right
        
        per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)
        
        # Mask out padding tokens
        mask = (labels != self.policy_tokenizer.pad_token_id).float()
        
        # Compute log probabilities and sequence lengths
        logps = (per_token_logps * mask).sum(-1)
        size = mask.sum(-1)
        
        return logps, size

    @torch.amp.autocast('cuda')
    def _dpo_loss(self,
                  policy_chosen_logps: torch.Tensor,
                  policy_rejected_logps: torch.Tensor,
                  ref_chosen_logps: torch.Tensor,
                  ref_rejected_logps: torch.Tensor,
                  policy_chosen_size: torch.Tensor,
                  policy_rejected_size: torch.Tensor,
                  ref_chosen_size: torch.Tensor,
                  ref_rejected_size: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        
        # Normalize log probabilities by sequence length
        policy_chosen_logps = policy_chosen_logps / policy_chosen_size
        policy_rejected_logps = policy_rejected_logps / policy_rejected_size
        ref_chosen_logps = ref_chosen_logps / ref_chosen_size
        ref_rejected_logps = ref_rejected_logps / ref_rejected_size

        pi_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = ref_chosen_logps - ref_rejected_logps

        logits = pi_logratios - ref_logratios

        if self.loss_type == "sigmoid":
            losses = (
                -F.logsigmoid(self.beta * logits) * (1 - self.label_smoothing)
                - F.logsigmoid(-self.beta * logits) * self.label_smoothing
            )
        elif self.loss_type == "hinge":
            losses = torch.relu(1 - self.beta * logits)
        elif self.loss_type == "ipo":
            losses = (logits - 1 / (2 * self.beta)) ** 2
        elif self.loss_type == "kto_pair":
            chosen_KL = (policy_chosen_logps - ref_chosen_logps).mean().clamp(min=0)
            rejected_KL = (policy_rejected_logps - ref_rejected_logps).mean().clamp(min=0)

            chosen_logratios = policy_chosen_logps - ref_chosen_logps
            rejected_logratios = policy_rejected_logps - ref_rejected_logps
            losses = torch.cat(
                (
                    1 - F.sigmoid(self.beta * (chosen_logratios - rejected_KL)),
                    1 - F.sigmoid(self.beta * (chosen_KL - rejected_logratios)),
                ),
                0,
            )
        elif self.loss_type == "bco_pair":
            chosen_logratios = policy_chosen_logps - ref_chosen_logps
            rejected_logratios = policy_rejected_logps - ref_rejected_logps

            chosen_rewards = self.beta * chosen_logratios
            rejected_rewards = self.beta * rejected_logratios
            rewards = torch.cat((chosen_rewards, rejected_rewards), 0).mean().detach()
            self.running.update(rewards)
            delta = self.running.mean

            losses = -F.logsigmoid((self.beta * chosen_logratios) - delta) - F.logsigmoid(
                -(self.beta * rejected_logratios - delta)
            )
        elif self.loss_type == "sppo_hard":
            a = policy_chosen_logps - ref_chosen_logps
            b = policy_rejected_logps - ref_rejected_logps

            losses = (a - 0.5 / self.beta) ** 2 + (b + 0.5 / self.beta) ** 2
        elif self.loss_type == "nca_pair":
            chosen_rewards = (policy_chosen_logps - ref_chosen_logps) * self.beta
            rejected_rewards = (policy_rejected_logps - ref_rejected_logps) * self.beta
            losses = (
                -F.logsigmoid(chosen_rewards)
                - 0.5 * F.logsigmoid(-chosen_rewards)
                - 0.5 * F.logsigmoid(-rejected_rewards)
            )
        elif self.loss_type == "robust":
            losses = (
                -F.logsigmoid(self.beta * logits) * (1 - self.label_smoothing)
                + F.logsigmoid(-self.beta * logits) * self.label_smoothing
            ) / (1 - 2 * self.label_smoothing)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        chosen_rewards = self.beta * (policy_chosen_logps - ref_chosen_logps).detach()
        rejected_rewards = self.beta * (policy_rejected_logps - ref_rejected_logps).detach()

        return losses.mean(), chosen_rewards, rejected_rewards

class RunningMoments:
    def __init__(self):
        self.mean = 0
        self.var = 1
        self.count = 0

    def update(self, x):
        count = x.numel()
        mean = x.mean().item()
        var = x.var(unbiased=False).item()

        delta = mean - self.mean
        new_mean = self.mean + delta * count / (self.count + count)
        m_a = self.var * self.count
        m_b = var * count
        M2 = m_a + m_b + delta**2 * self.count * count / (self.count + count)
        new_var = M2 / (self.count + count)

        self.mean = new_mean
        self.var = new_var
        self.count += count