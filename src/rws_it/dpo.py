import torch as t
import math
from .utils import truncate_response, first_true_indices
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoModelForSequenceClassification, AutoModel
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from torch.utils.data import DataLoader
from rws_it.data_collators import DataCollatorWithPadding
import bitsandbytes as bnb
from accelerate import Accelerator
from transformers.trainer_pt_utils import get_parameter_names

def train(models, train_loader, optimizer, accelerator, args, device):
    t.autograd.set_detect_anomaly(True)
    policy, policy_tokenizer, ref_policy = models
    def loss_fn(policy_chosen_logps,
                policy_rejected_logps,
                ref_chosen_logps,
                ref_rejected_logps,
                beta):
        """
        Compute the DPO loss.
        """
        # Compute the policy ratio
        policy_ratio = policy_chosen_logps - policy_rejected_logps
        ref_policy_ratio = ref_chosen_logps - ref_rejected_logps
        
        print(policy_ratio.shape)
        print(ref_policy_ratio.shape)
        
        logits = policy_ratio - ref_policy_ratio
        
        losses = -F.logsigmoid(beta * logits).mean()
        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps).detach()
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps).detach()

        return losses, chosen_rewards, rejected_rewards
        
    loss_stats = t.zeros(args.num_epochs, len(train_loader))
    
    for epoch in range(args.num_epochs):
        for step, batch in enumerate(train_loader):
            with t.no_grad():
                input_ids = batch['prompt_policy_input_ids'].to(device)
                gens = policy.generate(input_ids,
                                        min_new_tokens=args.task.response_length,
                                        max_new_tokens=args.task.response_length,
                                        pad_token_id=policy_tokenizer.pad_token_id,
                                        num_beams=1,
                                        do_sample=True,
                                        temperature=args.temperature,
                                        top_k=args.top_k,
                                        top_p=args.top_p,
                                        eos_token_id=policy_tokenizer.eos_token_id,
                                        early_stopping=True,
                                        use_cache=False,
                                        return_dict_in_generate=True
                                    )
                    
            batch = {k: v.to(device) for k, v in batch.items()}
            
            chosen = batch['chosen_input_ids']
            rejected = batch['rejected_input_ids']
            
            #if len(chosen) > len(rejected) or vice-versa then pad the shorter one
            if chosen.size(1) > rejected.size(1):
                rejected = t.cat([rejected, t.full((rejected.size(0), chosen.size(1) - rejected.size(1)), policy_tokenizer.pad_token_id, dtype=t.long, device=device)], dim=1)
            elif rejected.size(1) > chosen.size(1):
                chosen = t.cat([chosen, t.full((chosen.size(0), rejected.size(1) - chosen.size(1)), policy_tokenizer.pad_token_id, dtype=t.long, device=device)], dim=1)
            
            
            
            
            policy_chosen_logps = policy(input_ids=chosen,
                                        attention_mask= chosen != policy_tokenizer.pad_token_id,
                                        return_dict=True)
            policy_rejected_logps = policy(input_ids=rejected,
                                        attention_mask= rejected != policy_tokenizer.pad_token_id,
                                        return_dict=True)
            ref_chosen_logps = ref_policy(input_ids=chosen,
                                        attention_mask= chosen != policy_tokenizer.pad_token_id,
                                        return_dict=True)
            ref_rejected_logps = ref_policy(input_ids=rejected,
                                        attention_mask= rejected != policy_tokenizer.pad_token_id,
                                        return_dict=True)
            

            with accelerator.accumulate(policy):
            
                loss, chosen_rewards, rejected_rewards = loss_fn(policy_chosen_logps.logits,
                           policy_rejected_logps.logits,
                           ref_chosen_logps.logits,
                           ref_rejected_logps.logits,
                           args.beta)
                #loss = loss #/ args.gradient_accumulation_steps
                accelerator.backward(loss)
                loss.retain_grad()
                
                # # Print gradients of model parameters
                # for name, param in policy.named_parameters():
                #     if param.grad is not None:
                #         print(f"Gradient for {name}: {param.grad.norm()}")
                optimizer.step()
                optimizer.zero_grad()
                loss_stats[epoch, step] += loss.item()
                
            
            if accelerator.sync_gradients and accelerator.is_main_process:
                loss_stats[epoch, step] = accelerator.gather(loss_stats[epoch, step] / args.gradient_accumulation_steps)
                
            if step % args.eval_interval == 0:
                decoded_gens = policy_tokenizer.batch_decode(gens.sequences, skip_special_tokens=True)
                print(f"Generated responses at step {step}: {decoded_gens[0]}")
                # Write to file with 30*# between each line
                with open(f"{args.eval_dir}/generated_responses.txt", "a") as f:
                    for gen in decoded_gens:
                        f.write(gen + "\n" + ("#" * 30) + "\n")
                    
                print(f'Epoch {epoch} Step {step} Loss: {loss_stats[epoch, step].item()}')
                
                policy.save_pretrained(f"{args.eval_dir}/policy_model_{epoch}_{step}", from_pt=True)
                    
    return loss_stats

def get_models_and_dataloaders(args, cache_dir):  
    
    bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=t.bfloat16
    )
             
    # Load model
    policy = AutoModelForCausalLM.from_pretrained(args.policy_model_id, quantization_config=bnb_config, cache_dir=cache_dir)
    policy = prepare_model_for_kbit_training(policy)
    # Load tokenizer
    policy_tokenizer = AutoTokenizer.from_pretrained(args.policy_model_id, padding_side='left', trust_remote_code=True, cache_dir=cache_dir)   
    
    
    #reference model
    reference_model = AutoModelForCausalLM.from_pretrained(args.policy_model_id, quantization_config=bnb_config, cache_dir=cache_dir)
    reference_model = prepare_model_for_kbit_training(reference_model)
    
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


    #oad and prepare dataset
    dataset = load_dataset("tatsu-lab/alpaca_farm", "alpaca_human_preference", trust_remote_code=True, cache_dir=cache_dir)

    def tokenize_function(examples):  
        batch = {}
        preference = examples['preference']
        batch['prompt_policy_input_ids'] = policy_tokenizer(examples['instruction'] + examples['input'], add_special_tokens=False)['input_ids']
        if preference == 1:
            batch['chosen_input_ids'] = policy_tokenizer(examples['instruction'] + examples['input'] + examples['output_1'], add_special_tokens=False)['input_ids']
            batch['rejected_input_ids'] = policy_tokenizer(examples['instruction'] + examples['input'] + examples['output_2'], add_special_tokens=False)['input_ids']
        else:
            batch['chosen_input_ids'] = policy_tokenizer(examples['instruction'] + examples['input'] + examples['output_2'], add_special_tokens=False)['input_ids']
            batch['rejected_input_ids'] = policy_tokenizer(examples['instruction'] + examples['input'] + examples['output_1'], add_special_tokens=False)['input_ids']
        
        return batch

    tokenized_datasets = dataset.map(tokenize_function)

    # print(tokenized_datasets)
    cols = dataset['preference'].column_names
    tokenized_datasets = tokenized_datasets.remove_columns(cols)
    tokenized_datasets.set_format("torch")
    del dataset

    data_collator = DataCollatorWithPadding(policy_tokenizer, padding_side='left')
    #split dataset 80:20
    #train, val = tokenized_datasets['preference'].train_test_split(test_size=0.2)
    
    train_dataloader = DataLoader(tokenized_datasets['preference'], shuffle=True, batch_size=args.batch_size, collate_fn=data_collator)
    val_dataloader = None #DataLoader(val, shuffle=False, batch_size=args.eval_batch_size, collate_fn=data_collator)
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

    policy.generation_config.eos_token_id = None  # disable `pad_token_id` and `eos_token_id` because we just want to
    policy.generation_config.pad_token_id = None  # generate tokens without truncation / padding

    accelerator = Accelerator(args.gradient_accumulation_steps)
    policy, optimizer, dataloader = accelerator.prepare(policy, optimizer, train_dataloader)

    policy.train()
    return (policy, policy_tokenizer, reference_model), train_dataloader, val_dataloader, optimizer, accelerator