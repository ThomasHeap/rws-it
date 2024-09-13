from typing import Dict, Tuple
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def get_models(config: Dict) -> Tuple[Dict[str, torch.nn.Module], Dict[str, AutoTokenizer]]:
    """
    Initialize and return the required models and tokenizers based on the configuration.

    Args:
        config (Dict): Configuration dictionary containing model parameters.

    Returns:
        Tuple[Dict[str, torch.nn.Module], Dict[str, AutoTokenizer]]: 
            A tuple containing dictionaries of models and tokenizers.
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    models = {}
    tokenizers = {}

    # Load policy model and tokenizer
    policy = AutoModelForCausalLM.from_pretrained(
        config.policy_model_id, 
        quantization_config=bnb_config, 
        cache_dir=config.cache_dir,
        use_cache=False
    )
    policy = prepare_model_for_kbit_training(policy)
    policy_tokenizer = AutoTokenizer.from_pretrained(
        config.policy_model_id, 
        padding_side='left', 
        trust_remote_code=True, 
        cache_dir=config.cache_dir,
        use_cache=False
    )

    # Set up LoRA for policy model
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["query_key_value", "xxx"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    policy.enable_input_require_grads()
    policy.gradient_checkpointing_enable()
    policy = get_peft_model(policy, lora_config)

    models['policy'] = policy
    tokenizers['policy'] = policy_tokenizer

    # Load reward model and tokenizer if required
    if config.method in ['rws_it', 'rebel']:
        reward_model = AutoModelForSequenceClassification.from_pretrained(
            config.reward_model_id, 
            quantization_config=bnb_config, 
            cache_dir=config.cache_dir
        )
        reward_model = prepare_model_for_kbit_training(reward_model)
        reward_tokenizer = AutoTokenizer.from_pretrained(
            config.reward_model_id, 
            padding_side='left', 
            trust_remote_code=True, 
            cache_dir=config.cache_dir
        )

        reward_model_lora_config = LoraConfig(
            target_modules=['query_proj', 'value_proj'],
            r=4,
            lora_alpha=32,
        )
        reward_model = get_peft_model(reward_model, reward_model_lora_config)
        for p in reward_model.parameters():
            p.requires_grad = False

        models['reward'] = reward_model
        tokenizers['reward'] = reward_tokenizer

    # Load reference model if required
    if config.method in ['rws_it', 'rebel', 'dpo']:
        reference_model = AutoModelForCausalLM.from_pretrained(
            config.policy_model_id, 
            quantization_config=bnb_config, 
            cache_dir=config.cache_dir,
            use_cache=False
        )
        reference_model = prepare_model_for_kbit_training(reference_model)
        models['reference'] = reference_model

    return models, tokenizers