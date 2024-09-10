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
    policy, policy_tokenizer, reward_model, reward_tokenizer, reference_model = models
    t.autograd.set_detect_anomaly(True)
    def loss_fn(batch, policy, reference_model, reward_model):
    
        log_wks = []
        log_policy_y_ks = []
        responses = []
        for _ in range(args.num_samples):
            query = batch['prompt_policy_input_ids']
            context_length = query.shape[1]
            rm_query = batch['prompt_reward_input_ids']

            query_response = policy.generate(query,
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

            response = query_response.sequences[:, context_length:]
            
            with t.no_grad():
                #P
                output = reference_model(input_ids=query_response.sequences,
                                        attention_mask= query_response.sequences != policy_tokenizer.pad_token_id,
                                        return_dict=True)
  
  
                ref_logits = output.logits[:, context_length - 1 : -1]
                del output
                ref_logits /= args.temperature + 1e-7
                all_ref_logprob = F.log_softmax(ref_logits, dim=-1) #- 1e-7
                ref_logprob = t.gather(all_ref_logprob, 2, response.unsqueeze(-1)).squeeze(-1)

                del ref_logits, all_ref_logprob

            
                #postprocess response
                postprocessed_responses = truncate_response(args, policy_tokenizer, response)
                #get rewards of postprocessed responses
                sequence_lengths = first_true_indices(postprocessed_responses == policy_tokenizer.eos_token_id) - 1
                
                prompt = reward_tokenizer.batch_decode(rm_query, skip_special_tokens=False)
                responses = policy_tokenizer.batch_decode(postprocessed_responses, skip_special_tokens=False)
                text = [" ".join([p, r.replace(policy_tokenizer.eos_token, " " + reward_tokenizer.eos_token)]) for p, r in zip(prompt, responses)] #make sure this fits template of model we are using
                
                rm_response_tokens = reward_tokenizer(
                    text,
                    padding='max_length',
                    max_length=256,
                    truncation=True,
                    add_special_tokens=False, # For LLama2 they add start token. Do we need to add it?
                    return_tensors='pt'
                )
                
                input_ids = rm_response_tokens['input_ids'].to(device)
                attention_mask = rm_response_tokens['attention_mask'].to(device)
                reward_scores = reward_model(input_ids=input_ids, attention_mask=attention_mask).logits

                
            output = policy(input_ids=query_response.sequences,
                                    attention_mask= query_response.sequences != policy_tokenizer.pad_token_id,
                                    return_dict=True)

            policy_logits = output.logits[:, context_length - 1 : -1]
            policy_logits /= args.temperature + 1e-7
            all_policy_logprob = F.log_softmax(policy_logits, dim=-1) #- 1e-7
            policy_logprob = t.gather(all_policy_logprob, 2, response.unsqueeze(-1)).squeeze(-1)

            del output, policy_logits, all_policy_logprob

            log_w_k = ref_logprob - policy_logprob + args.beta * reward_scores

            #detach gradient from w_k
            log_w_k = log_w_k.detach()
            
            log_wks.append(log_w_k)
            log_policy_y_ks.append(policy_logprob)
            del ref_logprob, reward_scores, response, postprocessed_responses, rm_response_tokens, input_ids, attention_mask, text, sequence_lengths, prompt, responses
        

        log_wks = t.stack(log_wks)

        log_policy_y_ks = t.stack(log_policy_y_ks)


        loss = ((log_wks.exp() / log_wks.exp().sum(0) - 1/log_wks.shape[0]) * log_policy_y_ks).sum()
        return loss

    
    loss_stats = t.zeros(args.num_epochs, len(train_loader))
    
    
    for epoch in range(args.num_epochs):
        for p in reward_model.parameters(): p.requires_grad = False
        reward_model.eval().requires_grad_(False)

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
            
            
            
            with accelerator.accumulate(policy):
            
                loss = loss_fn(batch, policy, reference_model, reward_model)
                #loss = loss #/ args.gradient_accumulation_steps
                accelerator.backward(loss)
                # loss.retain_grad()
                
                # print("Parameter gradients")
                # for name, param in policy.named_parameters():
                #     if "lora" in name:
                #         print(name, param.grad)
                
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
    
    # Load reward model
    reward_model = AutoModelForSequenceClassification.from_pretrained(args.reward_model_id, quantization_config=bnb_config, cache_dir=cache_dir)
    reward_model = prepare_model_for_kbit_training(reward_model)
    # load reward tokenizer
    reward_tokenizer = AutoTokenizer.from_pretrained(args.reward_model_id, padding_side='left', trust_remote_code=True, cache_dir=cache_dir)
    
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

    reward_model_lora_config = LoraConfig(
        target_modules=['query_proj', 'value_proj'],
        r=4,
        lora_alpha=32,
    )
    reward_model = get_peft_model(reward_model, reward_model_lora_config)
    for p in reward_model.parameters(): p.requires_grad = False

    #oad and prepare dataset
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

    data_collator = DataCollatorWithPadding(policy_tokenizer, reward_tokenizer, padding_side='left')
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

    policy.generation_config.eos_token_id = None  # disable `pad_token_id` and `eos_token_id` because we just want to
    policy.generation_config.pad_token_id = None  # generate tokens without truncation / padding

    accelerator = Accelerator(args.gradient_accumulation_steps)
    policy, optimizer, dataloader = accelerator.prepare(policy, optimizer, train_dataloader)

    policy.train()
    return (policy, policy_tokenizer, reward_model, reward_tokenizer, reference_model), train_dataloader, val_dataloader, optimizer, accelerator