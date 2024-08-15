import torch as t 
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoModelForSequenceClassification, AutoModel
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import numpy as np
from rws_it.data_collators import REBELDataCollatorWithPadding
from rws_it.evaluation import score
from rws_it.rebel import rebel
import bitsandbytes as bnb
from accelerate import Accelerator
import torch.nn.functional as F
from torch import nn
from transformers.trainer_pt_utils import get_parameter_names
import math 
import omegaconf
import json 
        

cache_dir = '../cache'

device = t.device("cuda" if t.cuda.is_available() else "cpu")


args = omegaconf.OmegaConf.load('configs/rebel.yaml')

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=t.bfloat16
)

def get_models(args):           
    # Load model
    policy = AutoModelForCausalLM.from_pretrained(args.policy_model_id, quantization_config=bnb_config, cache_dir=cache_dir)

    # Load tokenizer
    policy_tokenizer = AutoTokenizer.from_pretrained(args.policy_model_id, padding_side='left', trust_remote_code=True, cache_dir=cache_dir)   
    
    # Load reward model
    reward_model = AutoModelForSequenceClassification.from_pretrained(args.reward_model_id, quantization_config=bnb_config, cache_dir=cache_dir)
    
    # load reward tokenizer
    reward_tokenizer = AutoTokenizer.from_pretrained(args.reward_model_id, padding_side='left', trust_remote_code=True, cache_dir=cache_dir)
    
    #reference model
    reference_model = AutoModelForCausalLM.from_pretrained(args.policy_model_id, quantization_config=bnb_config, cache_dir=cache_dir)
    
    
    return policy, policy_tokenizer, reward_model, reward_tokenizer, reference_model
    
policy, policy_tokenizer, reward_model, reward_tokenizer, reference_model = get_models(args)

#Set up weights and biases
if args.wandb.use_wandb:
    import wandb

    wandb_name = 'REBEL'
    wandb.init(
        project="finetuning",
        entity=args.wandb.wandb_entity,
        resume=args.wandb.resume_from_checkpoint,
        name=f"{wandb_name}-{args.wandb.log_dir}-finetuned",
        config=args,
    )
    

#Set up LORA adapters

# Load LoRA configuration
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["query_key_value", "xxx"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# gradient_checkpointing_kwargs={"use_reentrant": False}
policy.enable_input_require_grads()
policy.gradient_checkpointing_enable()
policy = get_peft_model(policy, lora_config)

reward_model_lora_config = LoraConfig(
    target_modules=['query_proj', 'value_proj'],
    r=4,
    lora_alpha=32,
)
reward_model = get_peft_model(reward_model, reward_model_lora_config)
for p in reward_model.parameters(): p.requires_grad = False

#Load and prepare dataset
dataset = load_dataset("tatsu-lab/alpaca_farm", "alpaca_instructions", trust_remote_code=True, cache_dir=cache_dir)

def tokenize_function(examples):  
    batch = {}
    batch['prompt_policy_input_ids'] = policy_tokenizer(examples["instruction"] + examples['input'], add_special_tokens=False)['input_ids']
    batch['prompt_policy_attention_mask'] = policy_tokenizer(examples["instruction"] + examples['input'], add_special_tokens=False)['attention_mask']
    batch['prompt_reward_input_ids'] = reward_tokenizer(examples["instruction"] + examples['input'], add_special_tokens=False)['input_ids']
    batch['prompt_reward_attention_mask'] = reward_tokenizer(examples["instruction"] + examples['input'], add_special_tokens=False)['attention_mask']
    
    batch['prompt_reference_mask'] = policy_tokenizer(examples["instruction"] + examples['input'], add_special_tokens=False) == policy_tokenizer.pad_token_id
    return batch

tokenized_datasets = dataset.map(tokenize_function)

# print(tokenized_datasets)
cols = dataset['preference'].column_names
tokenized_datasets = tokenized_datasets.remove_columns(cols)
tokenized_datasets.set_format("torch")
del dataset

data_collator = REBELDataCollatorWithPadding(policy_tokenizer, reward_tokenizer, padding_side='left')
train_dataloader = DataLoader(tokenized_datasets['sft'], shuffle=True, batch_size=args.rollout_batch_size, collate_fn=data_collator)
val_dataloader = DataLoader(tokenized_datasets['val'], shuffle=False, batch_size=args.eval_batch_size, collate_fn=data_collator)
#Optimizer

# Prepare optimizer and schedule
decay_parameters = get_parameter_names(policy, [nn.LayerNorm])
decay_parameters = [name for name in decay_parameters if "bias" not in name]
optimizer_grouped_parameters = [
    {
        "params": [p for n, p in policy.named_parameters() if n in decay_parameters],
        "weight_decay": args.weight_decay,
    },
    {
        "params": [p for n, p in policy.named_parameters() if n not in decay_parameters],
        "weight_decay": 0.0,
    },
]

optimizer = bnb.optim.Adam8bit(
    optimizer_grouped_parameters,
    betas=(args.adam_beta1, args.adam_beta2),
    eps=args.adam_epsilon,
    lr=args.learning_rate,
)

num_epochs = 1




accelerator = Accelerator()
policy, optimizer, dataloader = accelerator.prepare(policy, optimizer, train_dataloader)

policy.train()

# Training loop

approxkl_stats, loss_stats, entropy_stats, ratio_stats = rebel(args, policy, reward_model, reward_tokenizer, optimizer, 
      train_dataloader, device, args.rebel.noptepochs, args.gradient_accumulation_steps)
            
            
#run and save evaluations
data = []
for step, batch in enumerate(val_dataloader):
    query = batch['prompt_policy_input_ids']
    
    query = query.to(device)
    rm_query = rm_query.to(device)
    context_length = query.shape[1]
    query_response = policy.generate(
        query,
        max_length=args.max_length,
        pad_token_id=policy_tokenizer.pad_token_id,
        num_beams=1,
        do_sample=True,
        temperature=args.temperature,
        top_k=args.eval_top_k,
        top_p=args.eval_top_p,
        eos_token_id=policy_tokenizer.eos_token_id,
        early_stopping=True,
        use_cache=True,
        return_dict_in_generate=True
    )
    
    response = query_response[:, context_length:]
    
    #save to json
    
    for j in range(len(batch)):
        data.append({
            "prompt": batch["instruction"][j],
            "answer": response[j]})
        
#Run evaluation
eval_dir = 'data/eval'   
json.dump(data, open(f"{eval_dir}/eval.json", "w"))

#unload models
del policy, policy_tokenizer, reward_model, reward_tokenizer, reference_model

#score
score(args.gold_reward_model_id, eval_dir, args.eval_batch_size)

            
        
