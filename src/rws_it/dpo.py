from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .utils import reference_model_context, sequence_logprobs


def _left_pad_to(tensor: torch.Tensor, length: int, value: int) -> torch.Tensor:
    return F.pad(tensor, (length - tensor.size(1), 0), value=value)


class DPO:
    def __init__(self, config, models: Dict, tokenizers: Dict, accelerator):
        self.config = config
        self.accelerator = accelerator
        self.policy = models['policy']
        self.policy_tokenizer = tokenizers['policy']
        self.reference_model = models['reference']
        self.beta = config.dpo.beta
        self.loss_type = config.dpo.loss_type
        self.reference_free = config.dpo.reference_free
        self.length_normalize = config.dpo.get('length_normalize', False)
        self.label_smoothing = config.dpo.get('label_smoothing', 0.0)
        self.running = RunningMoments()  # for bco_pair

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict]:
        # Chosen and rejected were padded separately; left-pad both to a common length for one forward pass.
        length = max(batch['chosen_input_ids'].size(1), batch['rejected_input_ids'].size(1))
        pad_id = self.policy_tokenizer.pad_token_id
        input_ids = torch.cat([
            _left_pad_to(batch['chosen_input_ids'], length, pad_id),
            _left_pad_to(batch['rejected_input_ids'], length, pad_id),
        ])
        attention_mask = torch.cat([
            _left_pad_to(batch['chosen_attention_mask'], length, 0),
            _left_pad_to(batch['rejected_attention_mask'], length, 0),
        ])
        response_mask = torch.cat([
            _left_pad_to(batch['chosen_response_mask'], length, 0),
            _left_pad_to(batch['rejected_response_mask'], length, 0),
        ])
        # With left padding every response ends in the last column, so the last T columns hold all of them.
        response_len = int(response_mask.sum(-1).max().item())
        response_ids = input_ids[:, -response_len:]
        response_mask = response_mask[:, -response_len:]

        policy_logps = self._logprobs(self.policy, input_ids, attention_mask, response_ids, response_mask)

        if self.reference_free:
            ref_logps = torch.zeros_like(policy_logps)
        else:
            with torch.no_grad():
                unwrapped = self.accelerator.unwrap_model(self.policy)
                ref_model, ref_ctx = reference_model_context(unwrapped, self.reference_model)
                with ref_ctx:
                    ref_logps = self._logprobs(ref_model, input_ids, attention_mask, response_ids, response_mask)

        batch_size = batch['chosen_input_ids'].size(0)
        policy_chosen, policy_rejected = policy_logps.split(batch_size)
        ref_chosen, ref_rejected = ref_logps.split(batch_size)

        loss, chosen_rewards, rejected_rewards = self._dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected)
        stats = {
            'chosen_rewards': chosen_rewards.mean().item(),
            'rejected_rewards': rejected_rewards.mean().item(),
            'mean_diff': (chosen_rewards - rejected_rewards).mean().item(),
            'reward_accuracy': (chosen_rewards > rejected_rewards).float().mean().item(),
        }
        return loss, stats

    def _logprobs(self, model, input_ids, attention_mask, response_ids, response_mask):
        logps = sequence_logprobs(model, input_ids, attention_mask, response_ids, response_mask)
        if self.length_normalize:
            logps = logps / response_mask.sum(-1).clamp(min=1)
        return logps

    def _dpo_loss(self,
                  policy_chosen_logps: torch.Tensor,
                  policy_rejected_logps: torch.Tensor,
                  ref_chosen_logps: torch.Tensor,
                  ref_rejected_logps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        self.mean = 0.0
        self.var = 1.0
        self.count = 0

    def update(self, x: torch.Tensor):
        count = x.numel()
        mean = x.mean().item()
        var = x.var(unbiased=False).item() if count > 1 else 0.0

        delta = mean - self.mean
        total = self.count + count
        new_mean = self.mean + delta * count / total
        m2 = self.var * self.count + var * count + delta ** 2 * self.count * count / total

        self.mean = new_mean
        self.var = m2 / total
        self.count = total
