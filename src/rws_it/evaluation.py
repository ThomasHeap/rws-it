import torch
from typing import Dict, List, Any
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizer, AutoModel, AutoTokenizer, AutoModelForSequenceClassification
from datasets import Dataset
import numpy as np
from torch.utils.data import DataLoader
import json
from pathlib import Path
#from .reward_model import RewardModel

class Evaluator:
    def __init__(self, config: Dict[str, Any], policy_model: PreTrainedModel, policy_tokenizer: PreTrainedTokenizer):
        self.config = config
        self.policy_model = policy_model
        self.policy_tokenizer = policy_tokenizer
        self.device = next(policy_model.parameters()).device
        
        # Load the gold standard reward model
        self.reward_model = AutoModelForSequenceClassification.from_pretrained(config['gold_reward_model_id']).to(self.device)
        self.reward_tokenizer = AutoTokenizer.from_pretrained(config['gold_reward_model_id'])

    def evaluate(self, eval_dataloader: DataLoader) -> Dict[str, float]:
        self.policy_model.eval()
        self.reward_model.eval()
        
        all_scores = []
        all_generated_texts = []

        dataloader = eval_dataloader

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                print(batch.keys())
                input_ids = batch['prompt_policy_input_ids'].to(self.device)
                attention_mask = batch['prompt_policy_attention_mask'].to(self.device)

                generated_ids = self.policy_model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=self.config['eval_max_length'],
                    num_beams=self.config['eval_num_beams'],
                    top_k=self.config['eval_top_k'],
                    top_p=self.config['eval_top_p'],
                    repetition_penalty=self.config['repetition_penalty'],
                    length_penalty=self.config['length_penalty'],
                    early_stopping=True
                )

                generated_texts = self.policy_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
                all_generated_texts.extend(generated_texts)

                # Prepare inputs for the reward model
                reward_inputs = self.reward_tokenizer(
                    generated_texts,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                ).to(self.device)

                reward_scores = self.reward_model(**reward_inputs).logits.squeeze(-1)
                all_scores.extend(reward_scores.cpu().tolist())

        average_score = np.mean(all_scores)
        results = {
            "average_reward_score": average_score,
        }

        # Save generated texts and their scores
        self.save_generations(all_generated_texts, all_scores)

        return results

    def collate_fn(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids = [torch.tensor(ex['input_ids']) for ex in examples]
        attention_mask = [torch.tensor(ex['attention_mask']) for ex in examples]

        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.policy_tokenizer.pad_token_id)
        attention_mask = torch.nn.utils.rnn.pad_sequence(attention_mask, batch_first=True, padding_value=0)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
        }

    def save_generations(self, generated_texts: List[str], scores: List[float]):
        output_dir = Path(self.config['eval_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_data = [
            {"generated_text": text, "reward_score": score}
            for text, score in zip(generated_texts, scores)
        ]
        
        output_file = output_dir / f"generated_texts_eval_{len(generated_texts)}.json"
        with output_file.open('w') as f:
            json.dump(output_data, f, indent=2)

        print(f"Saved generated texts and scores to {output_file}")

def score(reward_model_name: str, eval_dir: str, batch_size: int):
    """
    Score generated texts using the gold standard reward model.
    """
    reward_model = AutoModelForSequenceClassification.from_pretrained(reward_model_name)
    tokenizer = AutoTokenizer.from_pretrained(reward_model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reward_model.to(device)
    
    eval_files = [f for f in Path(eval_dir).iterdir() if f.is_file() and f.suffix == '.json']
    
    for file in eval_files:
        with file.open('r') as f:
            data = json.load(f)
        
        all_scores = []
        for i in tqdm(range(0, len(data), batch_size), desc=f"Scoring {file.name}"):
            batch = data[i:i+batch_size]
            texts = [item["generated_text"] for item in batch]
            
            inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = reward_model(**inputs)
                scores = outputs.logits.squeeze(-1).cpu().tolist()
            
            all_scores.extend(scores)
        
        # Update the data with new scores
        for item, score in zip(data, all_scores):
            item["reward_score"] = score
        
        # Save the updated data
        output_file = file.with_name(f"{file.stem}_scored.json")
        with output_file.open('w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Saved scored data to {output_file}")

def aggregate_scores(eval_dir: str):
    """
    Aggregate scores from all evaluation files and compute statistics.
    """
    scored_files = [f for f in Path(eval_dir).iterdir() if f.is_file() and f.name.endswith('_scored.json')]
    
    all_scores = []
    for file in scored_files:
        with file.open('r') as f:
            data = json.load(f)
        scores = [item["reward_score"] for item in data]
        all_scores.extend(scores)
    
    stats = {
        "mean_score": np.mean(all_scores),
        "median_score": np.median(all_scores),
        "std_score": np.std(all_scores),
        "min_score": np.min(all_scores),
        "max_score": np.max(all_scores),
    }
    
    print("Evaluation Statistics:")
    for key, value in stats.items():
        print(f"{key}: {value:.4f}")
    
    # Save statistics
    stats_file = Path(eval_dir) / "evaluation_stats.json"
    with stats_file.open('w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"Saved evaluation statistics to {stats_file}")