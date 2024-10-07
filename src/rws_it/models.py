from typing import Dict, Tuple, Optional
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    PreTrainedModel
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from copy import deepcopy

LAYER_PATTERNS = [
    "transformer.h.{layer}",
    "model.decoder.layers.{layer}",
    "gpt_neox.layers.{layer}",
    "model.layers.{layer}",
]

def create_reference_model(
    model: PreTrainedModel, 
    num_shared_layers: Optional[int] = None, 
    pattern: Optional[str] = None
) -> PreTrainedModel:
    parameter_names = [n for n, _ in model.named_parameters()]
    ref_model = deepcopy(model)
    
    if num_shared_layers is None:
        for param_name in parameter_names:
            param = ref_model.get_parameter(param_name)
            param.requires_grad = False
        return ref_model.eval()
    
    if pattern is not None:
        pattern = pattern.format(layer=num_shared_layers)
    else:
        for pattern_candidate in LAYER_PATTERNS:
            pattern_candidate = pattern_candidate.format(layer=num_shared_layers)
            if any(pattern_candidate in name for name in parameter_names):
                pattern = pattern_candidate
                break
    
    if pattern is None:
        raise ValueError("Layer pattern could not be matched.")
    
    shared_param_list = []
    unshared_param_list = []
    shared_parameter = True
    for name, _ in model.named_parameters():
        if pattern in name:
            shared_parameter = False
        if shared_parameter:
            shared_param_list.append(name)
        else:
            unshared_param_list.append(name)
    
    for param_name in shared_param_list:
        param = model.get_parameter(param_name)
        param.requires_grad = False
        ref_param = ref_model.get_parameter(param_name)
        ref_param.data = param.data
    
    for param_name in unshared_param_list:
        param = ref_model.get_parameter(param_name)
        param.requires_grad = False
    
    if pattern is not None and len(unshared_param_list) == 0:
        print("Warning: Pattern passed or found, but no layers matched in the model. Check for a typo.")
    
    return ref_model.eval()

def get_models(config: Dict) -> Tuple[Dict[str, torch.nn.Module], Dict[str, AutoTokenizer]]:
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
        use_cache=False,  # Set use_cache to False for causal language models
        device_map="auto",
        attn_implementation="flash_attention_2"
    )
    policy = prepare_model_for_kbit_training(policy)
    policy_tokenizer = AutoTokenizer.from_pretrained(
        config.policy_model_id, 
        padding_side='left', 
        trust_remote_code=True, 
        cache_dir=config.cache_dir
    )

    # Set up LoRA for policy model
    lora_config = LoraConfig(
        r=4,
        lora_alpha=32,
        target_modules=["query_key_value", "xxx"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    policy.enable_input_require_grads()
    if config.gradient_checkpointing:
        policy.gradient_checkpointing_enable()
    else:
        policy.gradient_checkpointing_disable()
    policy = get_peft_model(policy, lora_config)

    models['policy'] = policy
    tokenizers['policy'] = policy_tokenizer

    # Load reward model and tokenizer if required
    if config.method in ['rws_it', 'rebel']:
        reward_model = AutoModelForSequenceClassification.from_pretrained(
            config.reward_model_id, 
            quantization_config=bnb_config, 
            cache_dir=config.cache_dir,
            torch_dtype=torch.bfloat16
            # use_cache is not applicable for DebertaV2ForSequenceClassification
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
        if hasattr(config, 'reference_model_id') and config.reference_model_id:
            # Use a separate model for reference if specified
            reference_model = AutoModelForCausalLM.from_pretrained(
                config.reference_model_id, 
                quantization_config=bnb_config, 
                cache_dir=config.cache_dir,
                use_cache=False,  # Set use_cache to False for causal language models
            )
            reference_model = prepare_model_for_kbit_training(reference_model)
        else:
            # Create a reference model from the policy model
            reference_model = create_reference_model(
                policy, 
                num_shared_layers=config.get('num_shared_layers'),
                pattern=config.get('shared_layer_pattern')
            )
        
        models['reference'] = reference_model

    return models, tokenizers