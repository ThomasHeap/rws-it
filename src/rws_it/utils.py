from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from torch.nn.utils.rnn import pad_sequence
import numpy as np

@dataclass
class RWSITDataCollatorWithPadding:
    r"""
    RWS-IT DataCollator class that pads the tokenized inputs to the maximum length of the batch.
    Args:
        pad_token_id (`int` defaults to 0):
            The tokenizer's pad_token_id.
        label_pad_token_id (`int`, defaults to -100):
            The label used for masking.
        is_encoder_decoder (`Optional[bool]`, `optional`, defaults to `None`):
            Whether or not you model has an encoder_decoder architecture.
    """

    pad_token_id: int = 0
    label_pad_token_id: int = -100
    is_encoder_decoder: Optional[bool] = False

    def __init__(self, Q_tokenizer, reward_tokenizer, label_pad_token_id: Optional[int] = None):
        self.Q_tokenizer = Q_tokenizer
        self.Q_pad_token_id = Q_tokenizer.eos_token_id
        self.reward_tokenizer = reward_tokenizer
        self.reward_pad_token_id = reward_tokenizer.eos_token_id
        self.label_pad_token_id = label_pad_token_id if label_pad_token_id is not None else -100
        
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
            # first, pad everything to the same length
            padded_batch = {}
            for k in features[0].keys():
                if k.endswith(("_input_ids", "_attention_mask", "_labels", "_pixel_values")):
                    if self.is_encoder_decoder:
                        to_pad = [torch.LongTensor(ex[k]) for ex in features]

                        if (k.startswith("prompt")) and (k.endswith("input_ids")):
                            if self.pad_token_id is None:
                                raise ValueError(
                                    "Padding is enabled, but the tokenizer is not configured with a padding token."
                                    " Explicitly set `tokenizer.pad_token` (e.g. `tokenizer.pad_token = tokenizer.eos_token`)"
                                    " before calling the trainer."
                                )
                            padding_value = self.pad_token_id
                        elif k.endswith("_attention_mask"):
                            padding_value = 0
                        elif k.startswith(("chosen", "rejected", "completion")) or ("decoder" in k):
                            padding_value = self.label_pad_token_id
                        else:
                            raise ValueError(f"Unexpected key in batch '{k}'")
                        padded_batch[k] = pad_sequence(to_pad, batch_first=True, padding_value=padding_value)
                    else:
                        # Set padding value based on the key
                        if k.endswith("_input_ids"):
                            if self.pad_token_id is None:
                                raise ValueError(
                                    "Padding is enabled, but the tokenizer is not configured with a padding token."
                                    " Explicitly set `tokenizer.pad_token` (e.g. `tokenizer.pad_token = tokenizer.eos_token`)"
                                    " before calling the trainer."
                                )
                            if k.startswith("prompt_Q"):
                                padding_value = self.Q_pad_token_id
                            elif k.startswith("prompt_reward"):
                                padding_value = self.reward_pad_token_id
                        elif k.endswith("_labels"):
                            padding_value = self.label_pad_token_id
                        elif k.endswith("_attention_mask"):
                            padding_value = 0
                        elif k.endswith("_pixel_values"):
                            padding_value = 0  # TODO: check if this is correct
                        else:
                            raise ValueError(f"Unexpected key in batch '{k}'")

                        # Set padding side based on the key
                        if "prompt" in k:
                            padding_side = "left"
                        else:
                            padding_side = "right"


                        dtype = torch.int64

                        # Convert to tensor and pad
                        to_pad = [torch.tensor(ex[k], dtype=dtype) for ex in features]
                        padded_batch[k] = pad(to_pad, padding_value=padding_value, padding_side=padding_side)

                padded_batch[k] = [ex[k] for ex in features]

            return padded_batch
        
@dataclass
class REBELDataCollatorWithPadding:
    r"""
    REBEL DataCollator class that pads the tokenized inputs to the maximum length of the batch.
    Args:
        pad_token_id (`int` defaults to 0):
            The tokenizer's pad_token_id.
        label_pad_token_id (`int`, defaults to -100):
            The label used for masking.
        is_encoder_decoder (`Optional[bool]`, `optional`, defaults to `None`):
            Whether or not you model has an encoder_decoder architecture.
    """

    pad_token_id: int = 0
    label_pad_token_id: int = -100
    is_encoder_decoder: Optional[bool] = False

    def __init__(self, Q_tokenizer, reward_tokenizer, label_pad_token_id: Optional[int] = None):
        self.Q_tokenizer = Q_tokenizer
        self.Q_pad_token_id = Q_tokenizer.eos_token_id
        self.reward_tokenizer = reward_tokenizer
        self.reward_pad_token_id = reward_tokenizer.eos_token_id
        self.label_pad_token_id = label_pad_token_id if label_pad_token_id is not None else -100
        
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
            # first, pad everything to the same length
            padded_batch = {}
            for k in features[0].keys():
                if k.endswith(("_input_ids", "_attention_mask", "_labels", "_pixel_values")):
                    if self.is_encoder_decoder:
                        to_pad = [torch.LongTensor(ex[k]) for ex in features]

                        if (k.startswith("prompt")) and (k.endswith("input_ids")):
                            if self.pad_token_id is None:
                                raise ValueError(
                                    "Padding is enabled, but the tokenizer is not configured with a padding token."
                                    " Explicitly set `tokenizer.pad_token` (e.g. `tokenizer.pad_token = tokenizer.eos_token`)"
                                    " before calling the trainer."
                                )
                            padding_value = self.pad_token_id
                        elif k.endswith("_attention_mask"):
                            padding_value = 0
                        elif k.startswith(("chosen", "rejected", "completion")) or ("decoder" in k):
                            padding_value = self.label_pad_token_id
                        else:
                            raise ValueError(f"Unexpected key in batch '{k}'")
                        padded_batch[k] = pad_sequence(to_pad, batch_first=True, padding_value=padding_value)
                    else:
                        # Set padding value based on the key
                        if k.endswith("_input_ids"):
                            if self.pad_token_id is None:
                                raise ValueError(
                                    "Padding is enabled, but the tokenizer is not configured with a padding token."
                                    " Explicitly set `tokenizer.pad_token` (e.g. `tokenizer.pad_token = tokenizer.eos_token`)"
                                    " before calling the trainer."
                                )
                            if k.startswith("prompt_Q"):
                                padding_value = self.Q_pad_token_id
                            elif k.startswith("prompt_reward"):
                                padding_value = self.reward_pad_token_id
                        elif k.endswith("_labels"):
                            padding_value = self.label_pad_token_id
                        elif k.endswith("_attention_mask"):
                            padding_value = 0
                        elif k.endswith("_pixel_values"):
                            padding_value = 0  # TODO: check if this is correct
                        else:
                            raise ValueError(f"Unexpected key in batch '{k}'")

                        # Set padding side based on the key
                        if "prompt" in k:
                            padding_side = "left"
                        else:
                            padding_side = "right"


                        dtype = torch.int64

                        # Convert to tensor and pad
                        to_pad = [torch.tensor(ex[k], dtype=dtype) for ex in features]
                        padded_batch[k] = pad(to_pad, padding_value=padding_value, padding_side=padding_side)

                padded_batch[k] = [ex[k] for ex in features]

            return padded_batch
        
def pad(tensors: List[torch.Tensor], padding_value: int = 0, padding_side: str = "right") -> torch.Tensor:
    """
    Pads a list of tensors to the same shape along the first dimension.

    Args:
        tensors (`List[torch.Tensor]`):
            List of input tensors to pad.
        padding_value (`int`):
            Value to use for padding. Default is 0.
        padding_side (`str`):
            Side on which to add padding. Must be 'left' or 'right'. Default is 'right'.

    Returns:
        `torch.Tensor`:
            A single tensor containing the padded tensors.

    Examples:
        >>> import torch
        >>> pad([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
        tensor([[1, 2, 3],
                [4, 5, 0]])
        >>> pad([torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6]])])
        tensor([[[1, 2],
                [3, 4]],

                [[5, 6],
                [0, 0]]])
    """
    # Determine the maximum shape for each dimension
    output_shape = np.max([t.shape for t in tensors], 0).tolist()

    # Create an output tensor filled with the padding value
    output = torch.full((len(tensors), *output_shape), padding_value, dtype=tensors[0].dtype, device=tensors[0].device)

    for i, t in enumerate(tensors):
        # Determine the slice for the sequence dimension
        if padding_side == "left":
            seq_slice = slice(output_shape[0] - t.shape[0], output_shape[0])
        elif padding_side == "right":
            seq_slice = slice(0, t.shape[0])
        else:
            raise ValueError("padding_side must be 'left' or 'right'")

        slices = (seq_slice,) + tuple(slice(0, s) for s in t.shape[1:])
        output[i][slices] = t

    return output