from contextlib import nullcontext
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F

ALPACA_PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
ALPACA_PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def format_instruction(instruction: str, inp: Optional[str]) -> str:
    """Plain-text user message: the instruction, followed by its input (if any) on a new paragraph."""
    instruction = instruction.strip()
    inp = (inp or "").strip()
    return f"{instruction}\n\n{inp}" if inp else instruction


def build_policy_prompt(tokenizer, instruction: str, inp: Optional[str]) -> str:
    """Prompt string for the policy: the chat template if the tokenizer has one, else the Alpaca template."""
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": format_instruction(instruction, inp)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # Qwen3: no <think> blocks; ignored by other templates
        )
    inp = (inp or "").strip()
    if inp:
        return ALPACA_PROMPT_WITH_INPUT.format(instruction=instruction.strip(), input=inp)
    return ALPACA_PROMPT_NO_INPUT.format(instruction=instruction.strip())


def first_true_indices(bools: torch.Tensor, dtype=torch.long) -> torch.Tensor:
    """
    Position of the first True in each row of `bools`; the row length if a row has no True.
    """
    row_len = bools.size(-1)
    zero_or_index = row_len * (~bools).type(dtype) + torch.arange(row_len, dtype=dtype, device=bools.device)
    return torch.min(zero_or_index, dim=-1).values


def get_eos_token_ids(model, tokenizer) -> List[int]:
    """All token ids that end a response: the model's generation_config EOS ids plus the tokenizer's."""
    ids = set()
    gen_config = getattr(model, "generation_config", None)
    eos = getattr(gen_config, "eos_token_id", None)
    if eos is not None:
        ids.update(eos if isinstance(eos, (list, tuple)) else [eos])
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return sorted(ids)


def response_mask_from_eos(responses: torch.Tensor, eos_token_ids: Sequence[int]):
    """
    Mask of the real response tokens: everything up to and including the first EOS.

    Built from EOS positions rather than `!= pad_token_id`, so it stays correct when pad == eos.
    Returns (mask [B, T] long, has_eos [B] bool).
    """
    eos = torch.tensor(list(eos_token_ids), device=responses.device)
    first_eos = first_true_indices(torch.isin(responses, eos))
    positions = torch.arange(responses.size(1), device=responses.device).unsqueeze(0)
    mask = (positions <= first_eos.unsqueeze(1)).long()
    has_eos = first_eos < responses.size(1)
    return mask, has_eos


def selective_log_softmax(logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """log_softmax(logits).gather(index), one row at a time in fp32 to limit peak memory."""
    out = []
    for row_logits, row_index in zip(logits, index):
        row_logprobs = F.log_softmax(row_logits.float(), dim=-1)
        out.append(row_logprobs.gather(-1, row_index.unsqueeze(-1)).squeeze(-1))
    return torch.stack(out)


def sequence_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_ids: torch.Tensor,
    response_mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Summed log-probability of the response tokens, which must be the last `response_ids.size(1)`
    columns of `input_ids` (prompts left-padded).

    Position ids come from the attention mask, so left padding gives the same positions as
    `generate()` does. Only the logits for the response positions are computed.
    """
    response_len = response_ids.size(1)
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        logits_to_keep=response_len + 1,
        use_cache=False,
    )
    logits = output.logits[:, :-1]  # position t predicts token t + 1
    if temperature != 1.0:
        logits = logits / temperature
    token_logprobs = selective_log_softmax(logits, response_ids)
    return (token_logprobs * response_mask).sum(-1)


def reference_model_context(policy, reference_model):
    """
    (model, context) to compute reference log-probs with.

    With no separate reference model, the reference is the LoRA policy with its adapter disabled:
    the frozen base weights, at no extra memory cost. `policy` must be the unwrapped PeftModel.
    """
    if reference_model is not None:
        return reference_model, nullcontext()
    return policy, policy.disable_adapter()


def decode_responses(tokenizer, responses: torch.Tensor, response_mask: torch.Tensor) -> List[str]:
    return [
        tokenizer.decode(r[m.bool()], skip_special_tokens=True).strip()
        for r, m in zip(responses, response_mask)
    ]


@torch.no_grad()
def score_responses(
    reward_model,
    reward_tokenizer,
    prompts: List[str],
    responses: List[str],
    max_length: int = 1024,
    batch_size: int = 16,
) -> torch.Tensor:
    """
    Scalar reward for each (prompt, response) pair.

    Reward models with a chat template (e.g. Skywork-Reward-V2) get a user/assistant conversation.
    Others (e.g. the OpenAssistant DeBERTa models) get the (question, answer) text pair they were trained on.
    """
    device = next(reward_model.parameters()).device
    scores = []
    for start in range(0, len(prompts), batch_size):
        p_batch = prompts[start:start + batch_size]
        r_batch = responses[start:start + batch_size]
        if reward_tokenizer.chat_template:
            texts = [
                reward_tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}, {"role": "assistant", "content": r}],
                    tokenize=False,
                )
                for p, r in zip(p_batch, r_batch)
            ]
            # The template already includes any BOS token.
            inputs = reward_tokenizer(
                texts, add_special_tokens=False, padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            )
        else:
            inputs = reward_tokenizer(
                p_batch, r_batch, padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            )
        logits = reward_model(**inputs.to(device)).logits
        scores.append(logits[:, 0].float())
    return torch.cat(scores)


@torch.no_grad()
def sample_responses(model, tokenizer, input_ids, attention_mask, eos_token_ids, max_new_tokens, temperature):
    """
    Pure ancestral sampling from softmax(logits / temperature): no top-k/top-p/repetition penalty, so
    log-probs computed with the same temperature are exactly those of the sampling distribution
    (needed for an unbiased KL estimate). Returns the response tokens only.
    """
    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        num_beams=1,
        temperature=temperature,
        top_k=0,
        top_p=1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos_token_ids,
        use_cache=True,
    )
    return outputs[:, input_ids.size(1):]


def length_controlled_win_rate(wins, len_diff, iters: int = 50) -> float:
    """
    Win rate with the effect of length removed, in the spirit of AlpacaEval 2's length-controlled
    win rate: fit P(win) = sigmoid(a + b * tanh(len_diff / std(len_diff))) by logistic regression
    and report sigmoid(a), the predicted win rate at equal length.

    wins: 1 / 0.5 / 0 per comparison (policy vs baseline); len_diff: policy length - baseline length.
    """
    y = torch.as_tensor(wins, dtype=torch.float64)
    d = torch.as_tensor(len_diff, dtype=torch.float64)
    if y.numel() < 2:
        return float('nan')
    scale = d.std().clamp(min=1e-6)
    X = torch.stack([torch.ones_like(d), torch.tanh(d / scale)], dim=1)
    w = torch.zeros(2, dtype=torch.float64)
    ridge = 1e-3 * torch.eye(2, dtype=torch.float64)  # keeps Newton steps stable under separation
    for _ in range(iters):
        p = torch.sigmoid(X @ w)
        grad = X.T @ (y - p) - ridge @ w
        hess = (X * (p * (1 - p)).unsqueeze(1)).T @ X + ridge
        step = torch.linalg.solve(hess, grad)
        w = w + step
        if step.abs().max() < 1e-8:
            break
    return torch.sigmoid(w[0]).item()


def distinct_n(texts: List[str], n: int = 2) -> float:
    """Unique n-grams / total n-grams over a group of texts (whitespace tokens). 1.0 = no repeated n-grams."""
    ngrams = []
    for t in texts:
        tokens = t.split()
        ngrams.extend(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return len(set(ngrams)) / len(ngrams) if ngrams else 0.0


def get_gpu_memory_usage() -> float:
    """Current GPU memory allocated, in GB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e9
    return 0.0


def cuda_synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
