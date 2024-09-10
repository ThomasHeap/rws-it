import torch as t 
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoModelForSequenceClassification, AutoModel
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from torch.utils.data import DataLoader
from rws_it.data_collators import DataCollatorWithPadding
from rws_it.evaluation import score, val_loop
import bitsandbytes as bnb
from accelerate import Accelerator
import torch.nn.functional as F
from torch import nn
from transformers.trainer_pt_utils import get_parameter_names
import omegaconf
import json 
import os
import random 
import numpy as np
import importlib
import sys
seed = 1

random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
t.manual_seed(seed)
t.backends.cudnn.deterministic = True
t.backends.cudnn.benchmark = False
  

cache_dir = '../cache'

device = t.device("cuda" if t.cuda.is_available() else "cpu")

#load config from command line argument
config = sys.argv[1]
#check if config is a file
if os.path.isfile(config):
    args = omegaconf.OmegaConf.load(config)
else:
    Exception(f"Config file {config} not found")



#import method based on args
method = importlib.import_module(f"rws_it.{args.method}")
    
models, train_dataloader, val_dataloader, optimizer, accelerator = method.get_models_and_dataloaders(args, cache_dir)
    
#Set up weights and biases
if args.wandb.use_wandb:
    import wandb

    wandb_name = 'RWS_IT'
    wandb.init(
        project="finetuning",
        entity=args.wandb.wandb_entity,
        resume=args.wandb.resume_from_checkpoint,
        name=f"{wandb_name}-{args.wandb.log_dir}-finetuned",
        config=args,
    )
    



# Training loop

#Make output folder if it doesn't exist
output_dir = args.eval_dir
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
loss_stats = method.train(models, train_dataloader, optimizer, accelerator, args, device)
            

val_loop(val_dataloader, models, device, args)

#unload models
del models

#score
score(args.gold_reward_model_id, args.eval_dir, args.eval_batch_size)

            
        
