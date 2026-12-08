from typing import Any, Dict, List

import torch
from datasets import DatasetDict, load_dataset
from torch.utils.data import DataLoader, Subset

from .utils import build_policy_prompt, format_instruction


def _load(config, dataset_config):
    kwargs = {}
    # tatsu-lab/alpaca_farm ships a loading script, which datasets>=4 refuses to run;
    # the Hub's auto-converted parquet branch loads without it.
    if config.get('dataset_revision'):
        kwargs['revision'] = config.dataset_revision
    return load_dataset(config.dataset_name, dataset_config, cache_dir=config.cache_dir, **kwargs)


def load_datasets(config):
    """(training DatasetDict, separate evaluation Dataset or None)."""
    train_datasets = _load(config, config.dataset_config)
    eval_dataset = None
    if config.get('eval_dataset_config'):
        eval_dataset = _load(config, config.eval_dataset_config)[config.eval_split]
    return train_datasets, eval_dataset


def get_tokenized_datasets(datasets: DatasetDict, tokenizers: Dict[str, Any], config, eval_dataset=None) -> Dict[str, Any]:
    """
    Tokenize the train split, the validation split if set, and the separate eval set if given
    (returned under the key "eval").

    Each example has:
      prompt_text                      instruction (+ input), as plain text, for the reward models
      prompt_policy_input_ids / _mask  the policy prompt, unpadded (the collator pads per batch)
    and for DPO training data, for each of chosen/rejected:
      {name}_input_ids / _attention_mask / _response_mask   prompt + response + EOS
    Prompts longer than `query_length` tokens are dropped.
    """
    policy_tokenizer = tokenizers['policy']
    add_special_tokens = not bool(policy_tokenizer.chat_template)

    def tokenize(example, with_pairs):
        prompt = build_policy_prompt(policy_tokenizer, example['instruction'], example.get('input'))
        prompt_ids = policy_tokenizer(prompt, add_special_tokens=add_special_tokens)['input_ids']
        result = {
            'prompt_text': format_instruction(example['instruction'], example.get('input')),
            'prompt_policy_input_ids': prompt_ids,
            'prompt_policy_attention_mask': [1] * len(prompt_ids),
        }

        if with_pairs:
            # alpaca_farm: preference == 1 means output_1 is preferred
            if example['preference'] == 1:
                chosen, rejected = example['output_1'], example['output_2']
            else:
                chosen, rejected = example['output_2'], example['output_1']
            for name, response in (('chosen', chosen), ('rejected', rejected)):
                response_ids = policy_tokenizer(response, add_special_tokens=False)['input_ids']
                response_ids = response_ids[:config.response_length - 1] + [policy_tokenizer.eos_token_id]
                result[f'{name}_input_ids'] = prompt_ids + response_ids
                result[f'{name}_attention_mask'] = [1] * (len(prompt_ids) + len(response_ids))
                result[f'{name}_response_mask'] = [0] * len(prompt_ids) + [1] * len(response_ids)
        return result

    def process(dataset, name, with_pairs):
        dataset = dataset.map(
            lambda ex: tokenize(ex, with_pairs), remove_columns=dataset.column_names, desc=f"Tokenizing {name}"
        )
        dataset = dataset.filter(
            lambda ex: len(ex['prompt_policy_input_ids']) <= config.query_length,
            desc=f"Dropping prompts over {config.query_length} tokens",
        )
        tensor_columns = [c for c in dataset.column_names if c != 'prompt_text']
        dataset.set_format(type="torch", columns=tensor_columns, output_all_columns=True)
        return dataset

    is_dpo = config.method == 'dpo'
    tokenized = {config.train_split: process(datasets[config.train_split], config.train_split, is_dpo)}
    if config.get('val_split'):
        tokenized[config.val_split] = process(datasets[config.val_split], config.val_split, is_dpo)
    if eval_dataset is not None:
        tokenized['eval'] = process(eval_dataset, 'eval', False)
    return tokenized


def prepare_dataloaders(config, tokenized_datasets, data_collator):
    """
    Returns (train, periodic eval, final eval) dataloaders.

    The eval set is, in order of preference: the separate eval set ("eval"), `val_split`, or a random
    `val_split_size` fraction held out from the training split. Periodic evaluations use one fixed
    `eval_subsample_size` subset of it, so they are comparable across steps; the final evaluation
    uses all of it.
    """
    train_dataset = tokenized_datasets[config.train_split]
    if 'eval' in tokenized_datasets:
        eval_dataset = tokenized_datasets['eval']
    elif config.get('val_split'):
        eval_dataset = tokenized_datasets[config.val_split]
    else:
        train_size = int((1 - config.val_split_size) * len(train_dataset))
        train_dataset, eval_dataset = torch.utils.data.random_split(
            train_dataset,
            [train_size, len(train_dataset) - train_size],
            generator=torch.Generator().manual_seed(config.seed),
        )

    periodic_eval_dataset = eval_dataset
    if config.get('eval_subsample_size') and config.eval_subsample_size < len(eval_dataset):
        # Fixed seed (not config.seed) so every run and every seed evaluates on the same prompts.
        generator = torch.Generator().manual_seed(0)
        indices = torch.randperm(len(eval_dataset), generator=generator)[:config.eval_subsample_size]
        periodic_eval_dataset = Subset(eval_dataset, indices.tolist())

    train_batch_size = config.rebel.rollout_batch_size if config.method == 'rebel' else config.batch_size
    train_dataloader = DataLoader(
        train_dataset, shuffle=True, batch_size=train_batch_size, collate_fn=data_collator, drop_last=True
    )
    eval_dataloader = DataLoader(
        periodic_eval_dataset, shuffle=False, batch_size=config.eval_batch_size, collate_fn=data_collator
    )
    final_eval_dataloader = DataLoader(
        eval_dataset, shuffle=False, batch_size=config.eval_batch_size, collate_fn=data_collator
    )
    return train_dataloader, eval_dataloader, final_eval_dataloader


def pad_sequences(sequences: List[torch.Tensor], value: int, padding_side: str = "left") -> torch.Tensor:
    max_len = max(s.size(0) for s in sequences)
    out = torch.full((len(sequences), max_len), value, dtype=sequences[0].dtype)
    for i, s in enumerate(sequences):
        if padding_side == "left":
            out[i, max_len - s.size(0):] = s
        else:
            out[i, :s.size(0)] = s
    return out


class PaddingCollator:
    """
    Pads every `*input_ids` field with the pad token and every `*_mask` field with 0, to the longest
    sequence in the batch. Other fields (e.g. prompt_text) are passed through as lists.

    Left padding is required: generation appends to the right, and the log-prob code
    expects responses in the last columns.
    """

    def __init__(self, pad_token_id: int, padding_side: str = "left"):
        self.pad_token_id = pad_token_id
        self.padding_side = padding_side

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = {}
        for key in features[0].keys():
            values = [f[key] for f in features]
            if key.endswith("input_ids"):
                batch[key] = pad_sequences([torch.as_tensor(v) for v in values], self.pad_token_id, self.padding_side)
            elif key.endswith("_mask"):
                batch[key] = pad_sequences([torch.as_tensor(v) for v in values], 0, self.padding_side)
            else:
                batch[key] = values
        return batch
