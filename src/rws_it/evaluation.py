import torch as t
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import json
from pathlib import Path

cache_dir = "../cache"

def score(reward_model_name: str,
          eval_dir: str,
          batch_size: int,):
    
    # Load the reward model
    reward_model = AutoModelForSequenceClassification.from_pretrained(reward_model_name, cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(reward_model_name, cache_dir=cache_dir)
    
    #eval files
    eval_files = [f for f in Path(f"{eval_dir}").iterdir() if f.is_file()]
    
    for file in eval_files:
        eval_dataset = load_dataset('json', data_files=file, field='data')
        
        data = []
        for i in range(0, len(eval_dataset), batch_size):
            batch = eval_dataset[i:i+batch_size]
            inputs = tokenizer.batch_encode(batch["answer"], padding=True, truncation=True, return_tensors="pt")
            with t.no_grad():
                outputs = reward_model(**inputs)
                predictions = outputs.logits[:, 0]
            for j in range(len(batch)):
                data.append({
                    "prompt": batch["prompt"][j],
                    "answer": batch["answer"][j],
                    "score": predictions[j].item()})
            
        # save the dataset
        json.dump(data, open(f"{file.stem}_scores.json", "w"))
        
        

def val_loop(val_dataloader, models, device, args):
    data = []
    policy, policy_tokenizer, _ = models
    for step, batch in enumerate(val_dataloader):
        query = batch['prompt_policy_input_ids']

        query = query.to(device)
        context_length = query.shape[1]
        query_response = policy.generate(
            query,
            min_new_tokens=args.task.response_length,
            max_new_tokens=args.task.response_length,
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
    eval_dir = args.eval_dir   
    json.dump(data, open(f"{eval_dir}/eval.json", "w"))

    #unload models
    del policy

