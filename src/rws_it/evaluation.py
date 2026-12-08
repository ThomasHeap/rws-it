"""
Offline evaluation: generate responses for a dataloader, score them with the gold reward model,
and save (prompt, response, score) records to JSON. Training-time evaluation lives in Trainer.evaluate.
"""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

from .models import load_reward_model
from .utils import (
    decode_responses,
    get_eos_token_ids,
    response_mask_from_eos,
    sample_responses,
    score_responses,
)


class Evaluator:
    def __init__(self, config, policy_model, policy_tokenizer):
        self.config = config
        self.policy_model = policy_model
        self.policy_tokenizer = policy_tokenizer
        self.eos_token_ids = get_eos_token_ids(policy_model, policy_tokenizer)
        self.reward_model, self.reward_tokenizer = load_reward_model(
            config.gold_reward_model_id, config.cache_dir, config.get('gold_reward_load_in_4bit', False)
        )

    @torch.no_grad()
    def evaluate(self, eval_dataloader) -> Dict[str, float]:
        cfg = self.config
        self.policy_model.eval()
        device = next(self.policy_model.parameters()).device
        records = []

        for batch in tqdm(eval_dataloader, desc="Evaluating"):
            input_ids = batch['prompt_policy_input_ids'].to(device)
            attention_mask = batch['prompt_policy_attention_mask'].to(device)
            responses = sample_responses(
                self.policy_model, self.policy_tokenizer, input_ids, attention_mask,
                self.eos_token_ids, cfg.eval_response_length, cfg.eval_temperature,
            )
            response_mask, _ = response_mask_from_eos(responses, self.eos_token_ids)
            texts = decode_responses(self.policy_tokenizer, responses, response_mask)
            prompts = list(batch['prompt_text'])
            scores = score_responses(
                self.reward_model, self.reward_tokenizer, prompts, texts,
                max_length=cfg.reward_max_length, batch_size=cfg.reward_batch_size,
            )
            records.extend(
                {"prompt": p, "response": r, "reward_score": s}
                for p, r, s in zip(prompts, texts, scores.cpu().tolist())
            )

        self.save_generations(records)
        return {"average_reward_score": float(np.mean([r["reward_score"] for r in records]))}

    def save_generations(self, records: List[Dict]):
        output_dir = Path(self.config.eval_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"generated_texts_eval_{len(records)}.json"
        with output_file.open('w') as f:
            json.dump(records, f, indent=2)
        print(f"Saved generated texts and scores to {output_file}")


def score(reward_model_name: str, eval_dir: str, batch_size: int, cache_dir: str = None, max_length: int = 1024):
    """
    Re-score saved generations (files written by Evaluator) with another reward model.
    Writes <name>_scored.json next to each input file.
    """
    reward_model, tokenizer = load_reward_model(reward_model_name, cache_dir)
    eval_files = [f for f in Path(eval_dir).iterdir()
                  if f.is_file() and f.suffix == '.json' and not f.stem.endswith('_scored')
                  and f.name != 'evaluation_stats.json']

    for file in eval_files:
        with file.open('r') as f:
            data = json.load(f)
        scores = score_responses(
            reward_model, tokenizer,
            [item["prompt"] for item in data], [item["response"] for item in data],
            max_length=max_length, batch_size=batch_size,
        ).cpu().tolist()
        for item, s in zip(data, scores):
            item["reward_score"] = s

        output_file = file.with_name(f"{file.stem}_scored.json")
        with output_file.open('w') as f:
            json.dump(data, f, indent=2)
        print(f"Saved scored data to {output_file}")


def aggregate_scores(eval_dir: str):
    """Aggregate scores from all *_scored.json files and save summary statistics."""
    all_scores = []
    for file in Path(eval_dir).iterdir():
        if file.is_file() and file.name.endswith('_scored.json'):
            with file.open('r') as f:
                all_scores.extend(item["reward_score"] for item in json.load(f))
    if not all_scores:
        raise ValueError(f"No *_scored.json files with scores in {eval_dir}")

    stats = {
        "mean_score": float(np.mean(all_scores)),
        "median_score": float(np.median(all_scores)),
        "std_score": float(np.std(all_scores)),
        "min_score": float(np.min(all_scores)),
        "max_score": float(np.max(all_scores)),
    }
    print("Evaluation Statistics:")
    for key, value in stats.items():
        print(f"{key}: {value:.4f}")

    stats_file = Path(eval_dir) / "evaluation_stats.json"
    with stats_file.open('w') as f:
        json.dump(stats, f, indent=2)
    print(f"Saved evaluation statistics to {stats_file}")
