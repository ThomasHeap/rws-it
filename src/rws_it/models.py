from typing import Dict, Optional, Tuple

import torch
from accelerate import PartialState
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)


def _device_map():
    # One full copy per process (DDP), never "auto": "auto" shards a model across all GPUs.
    if torch.cuda.is_available():
        return {"": PartialState().local_process_index}
    return None


def _quantization_config(load_in_4bit: bool) -> Optional[BitsAndBytesConfig]:
    if not load_in_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def _ensure_pad_token(tokenizer, model=None):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model is not None and model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id


def _freeze(model):
    for p in model.parameters():
        p.requires_grad = False
    return model.eval()


def load_reward_model(model_id: str, cache_dir: Optional[str] = None, load_in_4bit: bool = False):
    """Frozen sequence-classification reward model and its tokenizer."""
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=1,
        dtype=torch.bfloat16,
        quantization_config=_quantization_config(load_in_4bit),
        device_map=_device_map(),
        cache_dir=cache_dir,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "left"  # if too long, keep the end of the response
    _ensure_pad_token(tokenizer, model)
    return _freeze(model), tokenizer


def get_models(config) -> Tuple[Dict[str, Optional[torch.nn.Module]], Dict[str, AutoTokenizer]]:
    models, tokenizers = {}, {}

    # Policy: base model (optionally 4-bit) + trainable LoRA adapter
    policy = AutoModelForCausalLM.from_pretrained(
        config.policy_model_id,
        dtype=torch.bfloat16,
        quantization_config=_quantization_config(config.load_in_4bit),
        device_map=_device_map(),
        attn_implementation=config.attn_implementation,
        cache_dir=config.cache_dir,
    )
    policy_tokenizer = AutoTokenizer.from_pretrained(
        config.policy_model_id, padding_side="left", cache_dir=config.cache_dir
    )
    _ensure_pad_token(policy_tokenizer, policy)

    gc_kwargs = {"use_reentrant": False}
    if config.load_in_4bit:
        policy = prepare_model_for_kbit_training(
            policy,
            use_gradient_checkpointing=config.gradient_checkpointing,
            gradient_checkpointing_kwargs=gc_kwargs,
        )
    elif config.gradient_checkpointing:
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
        policy.enable_input_require_grads()

    target_modules = config.lora.target_modules
    if not isinstance(target_modules, str):
        target_modules = list(target_modules)
    lora_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    policy = get_peft_model(policy, lora_config)
    if PartialState().is_main_process:
        policy.print_trainable_parameters()

    models['policy'] = policy
    tokenizers['policy'] = policy_tokenizer

    # Proxy reward model (frozen). RWS-IT and REBEL train on it; every method is evaluated on it,
    # so proxy-vs-gold reward (over-optimisation) can be compared across methods.
    if config.method in ['rws_it', 'rebel'] or config.eval:
        models['reward'], tokenizers['reward'] = load_reward_model(
            config.reward_model_id, config.cache_dir, config.get('reward_load_in_4bit', False)
        )

    # Reference model: None means "the policy with its LoRA adapter disabled",
    # which is exactly the initial policy and costs no extra memory.
    models['reference'] = None
    if config.get('reference_model_id'):
        reference = AutoModelForCausalLM.from_pretrained(
            config.reference_model_id,
            dtype=torch.bfloat16,
            quantization_config=_quantization_config(config.load_in_4bit),
            device_map=_device_map(),
            attn_implementation=config.attn_implementation,
            cache_dir=config.cache_dir,
        )
        models['reference'] = _freeze(reference)

    return models, tokenizers
