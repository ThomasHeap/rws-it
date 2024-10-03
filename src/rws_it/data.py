from typing import Dict, Any, List
from datasets import Dataset
from transformers import PreTrainedTokenizer
import torch
from torch.utils.data import DataLoader

def get_tokenized_datasets(datasets: Dataset, tokenizers: Dict[str, PreTrainedTokenizer], config: Dict[str, Any]) -> Dict[str, Dataset]:
    """
    Tokenize and prepare datasets for training and evaluation.
    
    Args:
        datasets (Dataset): The raw datasets.
        tokenizers (Dict[str, PreTrainedTokenizer]): A dictionary of tokenizers.
        config (Dict[str, Any]): The configuration dictionary.
    
    Returns:
        Dict[str, Dataset]: A dictionary of tokenized datasets.
    """
    def tokenize_function(example, is_eval=False):
        policy_tokenizer = tokenizers['policy']
        gold_reward_tokenizer = tokenizers.get('gold_reward')
        max_length = config.max_length
        
        result = {}
        
        if config.method == 'dpo':
            if example['preference'] == 1:
                chosen = example['output_1']
                rejected = example['output_2']
            else:
                chosen = example['output_2']
                rejected = example['output_1']
            
            chosen_inputs = policy_tokenizer(
                example["instruction"] + example['input'] + chosen,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            rejected_inputs = policy_tokenizer(
                example["instruction"] + example['input'] + rejected,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            
            result.update({
                'chosen_input_ids': chosen_inputs['input_ids'].squeeze(0),
                'chosen_attention_mask': chosen_inputs['attention_mask'].squeeze(0),
                'rejected_input_ids': rejected_inputs['input_ids'].squeeze(0),
                'rejected_attention_mask': rejected_inputs['attention_mask'].squeeze(0),
            })
        
        prompt_inputs = policy_tokenizer(
            example["instruction"] + example['input'],
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        result.update({
            'prompt_policy_input_ids': prompt_inputs['input_ids'].squeeze(0),
            'prompt_policy_attention_mask': prompt_inputs['attention_mask'].squeeze(0)
        })
        
        if 'reward' in tokenizers:
            reward_tokenizer = tokenizers['reward']
            reward_inputs = reward_tokenizer(
                example["instruction"] + example['input'],
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            result.update({
                'prompt_reward_input_ids': reward_inputs['input_ids'].squeeze(0),
                'prompt_reward_attention_mask': reward_inputs['attention_mask'].squeeze(0)
            })
        
        
        return result

    tokenized_datasets = {}
    for split, dataset in datasets.items():
        is_eval = split != config.train_split

        tokenized_datasets[split] = dataset.map(
            lambda example: tokenize_function(example, is_eval),
            remove_columns=dataset.column_names,
            desc=f"Tokenizing {split} dataset"
        )
        tokenized_datasets[split].set_format(type="torch")

    return tokenized_datasets

def prepare_dataloaders(config, tokenized_datasets, data_collator):
    if config.val_split in tokenized_datasets.keys():
        # Use predefined validation split
        if config.method == 'rebel':
            train_dataloader = DataLoader(
                tokenized_datasets[config.train_split], 
                shuffle=True, 
                batch_size=config.rebel.rollout_batch_size, 
                collate_fn=data_collator
            )
        else:
            train_dataloader = DataLoader(
                tokenized_datasets[config.train_split], 
                shuffle=True, 
                batch_size=config.deepspeed.train_micro_batch_size_per_gpu, 
                collate_fn=data_collator
            )
        eval_dataloader = DataLoader(
            tokenized_datasets[config.val_split], 
            shuffle=False, 
            batch_size=config.eval_batch_size, 
            collate_fn=data_collator
        )
    else:
        # Create a validation split
        full_dataset = tokenized_datasets[config.train_split]
        train_size = int((1 - config.val_split_size) * len(full_dataset))
        val_size = len(full_dataset) - train_size
        
        train_dataset, eval_dataset = torch.utils.data.random_split(
            full_dataset, 
            [train_size, val_size],
            generator=torch.Generator().manual_seed(config.seed)  # For reproducibility
        )
        
        if config.method == 'rebel':
            train_dataloader = DataLoader(
                train_dataset, 
                shuffle=True, 
                batch_size=config.rebel.rollout_batch_size, 
                collate_fn=data_collator
            )
        else:
            train_dataloader = DataLoader(
                train_dataset, 
                shuffle=True, 
                batch_size=config.deepspeed.train_micro_batch_size_per_gpu, 
                collate_fn=data_collator
            )
        eval_dataloader = DataLoader(
            eval_dataset, 
            shuffle=False, 
            batch_size=config.eval_batch_size, 
            collate_fn=data_collator
        )
    
    return train_dataloader, eval_dataloader

class DataCollatorWithPadding:
    def __init__(self, tokenizer: PreTrainedTokenizer, reward_tokenizer: PreTrainedTokenizer = None, padding_side: str = "left"):
        self.tokenizer = tokenizer
        self.reward_tokenizer = reward_tokenizer
        self.padding_side = padding_side

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        batch = {}
        for key in features[0].keys():
            if key.endswith(("input_ids", "attention_mask")):
                if "reward" in key and self.reward_tokenizer:
                    padded = self.reward_tokenizer.pad(
                        [{"input_ids": f[key]} for f in features],
                        padding=True,
                        return_tensors="pt",
                        pad_to_multiple_of=8
                    )
                else:
                    padded = self.tokenizer.pad(
                        [{"input_ids": f[key]} for f in features],
                        padding=True,
                        return_tensors="pt",
                        pad_to_multiple_of=8
                    )
                batch[key] = padded["input_ids"]
                if key.endswith("input_ids"):
                    batch[key.replace("input_ids", "attention_mask")] = padded["attention_mask"]
        
        return batch

class DPODataCollator:
    def __init__(self, tokenizer: PreTrainedTokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        batch = {}
        for key in ['chosen_input_ids', 'chosen_attention_mask', 'rejected_input_ids', 'rejected_attention_mask', 'prompt_policy_input_ids', 'prompt_policy_attention_mask']:
            batch[key] = torch.stack([f[key] for f in features])
        return batch