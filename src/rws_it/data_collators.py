from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union
import torch
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

@dataclass
class DataCollatorWithPadding:
    """
    Data collator that dynamically pads the batch so that all elements have the same length.
    """
    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast]
    reward_tokenizer: Optional[Union[PreTrainedTokenizer, PreTrainedTokenizerFast]] = None
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    return_tensors: str = "pt"

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )

        if self.reward_tokenizer:
            reward_features = [{k.replace('policy', 'reward'): v for k, v in f.items() if 'policy' in k} for f in features]
            reward_batch = self.reward_tokenizer.pad(
                reward_features,
                padding=self.padding,
                max_length=self.max_length,
                pad_to_multiple_of=self.pad_to_multiple_of,
                return_tensors=self.return_tensors,
            )
            batch.update(reward_batch)

        if "label" in batch:
            batch["labels"] = batch["label"]
            del batch["label"]
        if "label_ids" in batch:
            batch["labels"] = batch["label_ids"]
            del batch["label_ids"]

        return batch

@dataclass
class DPODataCollator:
    """
    Data collator for Direct Preference Optimization (DPO) training.
    """
    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast]
    max_length: int
    padding: Union[bool, str] = True
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        chosen_features = [{"input_ids": f["chosen_input_ids"], "attention_mask": f["chosen_attention_mask"]} for f in features]
        rejected_features = [{"input_ids": f["rejected_input_ids"], "attention_mask": f["rejected_attention_mask"]} for f in features]

        chosen_batch = self.tokenizer.pad(
            chosen_features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        rejected_batch = self.tokenizer.pad(
            rejected_features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        return {
            "chosen_input_ids": chosen_batch["input_ids"],
            "chosen_attention_mask": chosen_batch["attention_mask"],
            "rejected_input_ids": rejected_batch["input_ids"],
            "rejected_attention_mask": rejected_batch["attention_mask"],
        }