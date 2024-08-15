import torch as t
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import json
import Path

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
        json.dump(data, open(f"{file}_scored.json"data, "w"))
        
        
