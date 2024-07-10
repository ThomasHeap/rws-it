import torch as t
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, DataCollatorWithPadding, AdamW, get_scheduler, TrainingArguments, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import numpy as np
import bitsandbytes as bnb
from accelerate import Accelerator
import torch.nn.functional as F
from src.rws_it.utils import RWSITDataCollatorWithPadding

from torch import nn
from transformers.trainer_pt_utils import get_parameter_names

import evaluate

cache_dir = '../cache'

device = t.device("cuda" if t.cuda.is_available() else "cpu")
device = t.device("cpu")
# Load the 8b llama model
#model_id = "google/gemma-1.1-2b-it"


Q_model_id = "meta-llama/Meta-Llama-3-8B"
reward_model_id = "OpenAssistant/reward-model-deberta-v3-large-v2"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=t.bfloat16
)


## Q

# Load model
model = AutoModelForCausalLM.from_pretrained(Q_model_id, quantization_config=bnb_config, cache_dir=cache_dir)

# Load tokenizer
Q_tokenizer = AutoTokenizer.from_pretrained(Q_model_id, trust_remote_code=True, cache_dir=cache_dir)
# Q_tokenizer.add_special_tokens({'pad_token': '<PAD>'})

# Reward model
reward_model = AutoModelForSequenceClassification.from_pretrained(reward_model_id, quantization_config=bnb_config, cache_dir=cache_dir)
reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_id, cache_dir=cache_dir)
# reward_tokenizer.add_special_tokens({'pad_token': '<PAD>'})

# Load LoRA configuration
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "o_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model.enable_input_require_grads()
Q_model = get_peft_model(model, lora_config)
P_model = get_peft_model(model, lora_config)

del model

reward_model_lora_config = LoraConfig(
    target_modules=['query_proj', 'value_proj'],
    r=8,
    lora_alpha=32,
)

reward_model = get_peft_model(reward_model, reward_model_lora_config)
for p in reward_model.parameters(): p.requires_grad = False
for p in P_model.parameters(): p.requires_grad = False
#Load and prepare dataset

dataset = load_dataset("alespalla/chatbot_instruction_prompts", trust_remote_code=True, cache_dir=cache_dir)


def tokenize_function(examples):  
    batch = {}
    batch['prompt_Q_input_ids'] = Q_tokenizer(examples["prompt"], add_special_tokens=False)['input_ids']
    batch['prompt_Q_attention_mask'] = Q_tokenizer(examples["prompt"], add_special_tokens=False)['attention_mask']
    batch['prompt_reward_input_ids'] = reward_tokenizer(examples["prompt"], add_special_tokens=False)['input_ids']
    batch['prompt_reward_attention_mask'] = reward_tokenizer(examples["prompt"], add_special_tokens=False)['attention_mask']
    
    return batch

tokenized_datasets = dataset.map(tokenize_function)

tokenized_datasets = tokenized_datasets.remove_columns(["prompt", "response"])
tokenized_datasets.set_format("torch")

batch_size = 4
data_collator = RWSITDataCollatorWithPadding(Q_tokenizer, reward_tokenizer)
train_dataloader = DataLoader(tokenized_datasets['train'], shuffle=True, batch_size=batch_size, collate_fn=data_collator)
eval_dataloader = DataLoader(tokenized_datasets['test'], batch_size=batch_size, collate_fn=data_collator)


# training arguments

default_args = {
    "output_dir": "tmp",
    "evaluation_strategy": "steps",
    "num_train_epochs": 1,
    "log_level": "error",
    "report_to": "none",
}   

training_args = TrainingArguments(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    fp16=False,
    optim="adafactor",
    **default_args,
)


# Prepare optimizer and schedule
decay_parameters = get_parameter_names(Q_model, [nn.LayerNorm])
decay_parameters = [name for name in decay_parameters if "bias" not in name]
optimizer_grouped_parameters = [
    {
        "params": [p for n, p in Q_model.named_parameters() if n in decay_parameters],
        "weight_decay": training_args.weight_decay,
    },
    {
        "params": [p for n, p in Q_model.named_parameters() if n not in decay_parameters],
        "weight_decay": 0.0,
    },
]

optimizer_kwargs = {
    "betas": (training_args.adam_beta1, training_args.adam_beta2),
    "eps": training_args.adam_epsilon,
}
optimizer_kwargs["lr"] = training_args.learning_rate
optimizer = bnb.optim.Adam8bit(
    optimizer_grouped_parameters,
    betas=(training_args.adam_beta1, training_args.adam_beta2),
    eps=training_args.adam_epsilon,
    lr=training_args.learning_rate,
)


num_epochs = 1
max_length = 256

num_training_steps = len(tokenized_datasets["train"]) * num_epochs
# lr_scheduler = get_scheduler(
#     "linear",
#     optimizer=optimizer,
#     num_warmup_steps=0,
#     num_training_steps=num_training_steps,
# )

def loss_fn(batch, Q_model, P_model, reward_model, num_samples=8, beta=0.1):
    
    wks = []
    log_Q_y_ks = []
    for _ in range(num_samples):
        prompt_length = batch['prompt_Q_input_ids'].shape[1]
        outputs = Q_model.generate(batch['prompt_Q_input_ids'], attention_mask=batch['prompt_Q_attention_mask'], 
                                 max_new_tokens=max_length - prompt_length, return_dict_in_generate=True, output_scores=True,
                                 pad_token_id=Q_tokenizer.eos_token_id)
        
        output_text = Q_tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)     
        output_reward_tokenized = reward_tokenizer(output_text, padding=True, truncation=True, return_tensors="pt")['input_ids']
        question_output = t.cat((batch['prompt_reward_input_ids'], output_reward_tokenized), dim=1)
        
        #Q
        inputs = outputs.sequences
        #mask out padding tokens
        mask = (inputs != Q_tokenizer.eos_token_id)
        logits = Q_model(input_ids=inputs, attention_mask=mask).logits
        all_logprob = F.log_softmax(logits, dim=-1)
        log_Q_y_k = t.gather(all_logprob, 2, inputs.unsqueeze(-1)).squeeze(-1).sum(-1)
       
        #P
        logits = P_model(input_ids=inputs, attention_mask=mask).logits
        all_logprob = F.log_softmax(logits, dim=-1)
        log_P_y_k = t.gather(all_logprob, 2, inputs.unsqueeze(-1)).squeeze(-1).sum(-1)
       
        w_k = ((log_P_y_k * t.exp(beta * reward_model(question_output).logits[0].squeeze(-1)))/(log_Q_y_k))
        
        wks.append(w_k)
        log_Q_y_ks.append(log_Q_y_k)
        del outputs, output_text, output_reward_tokenized, question_output, inputs, mask, logits, all_logprob, log_P_y_k
    
    wks = t.stack(wks)
    log_Q_y_ks = t.stack(log_Q_y_ks)
    
    loss = ((wks / wks.sum() - 1/wks.shape[0]) * log_Q_y_ks).sum()
    return loss

# gradient_checkpointing_kwargs={"use_reentrant": False}
Q_model.gradient_checkpointing_enable()

accelerator = Accelerator()
Q_model, optimizer, dataloader = accelerator.prepare(Q_model, optimizer, train_dataloader)

Q_model.train()


#GPT prompt
"For the following query to a chatbot, which response is more helpful? Query: <the user query> Response A: <either the test method or baseline> Response B: <the other response>"

eval_set = load_dataset("tatsu-lab/alpaca_eval", "alpaca_eval", trust_remote_code=True, cache_dir=cache_dir)["eval"]

for epoch in range(num_epochs):
    for step, batch in enumerate(train_dataloader):
        
        batch = {k: v.to(device) for k, v in batch.items()}
        
        
        loss = loss_fn(batch, Q_model, P_model, reward_model)
        loss = loss / training_args.gradient_accumulation_steps
        accelerator.backward(-loss)
        if step % training_args.gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        

    
    #make evaluation outputs
    for example in eval_set:
        output = Q_model.generate(Q_tokenizer(example['instruction']))
        example["output"] = Q_tokenizer.decode(output.sequences[0])
        example['generator'] = 'rws-it'
    
    eval_set.to_json("outputs.json")