import argparse
import os
from omegaconf import OmegaConf
import torch
from transformers import set_seed
from datasets import load_dataset
from accelerate import Accelerator
from rws_it import get_models, get_tokenized_datasets, prepare_dataloaders, DataCollatorWithPadding, DPODataCollator, Trainer, REBELTrainer, RWSITTrainer, DPOTrainer
import time 
import socket
import random
import bitsandbytes as bnb
os.environ['HF_HOME'] = '../cache/'

# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True

def load_config(config_path, cli_overrides):
    config = OmegaConf.load(config_path)
    if 'defaults' in config:
        base_config = OmegaConf.load(f'configs/{config.defaults[0]}.yaml')
        config = OmegaConf.merge(base_config, config)
    
    # Apply CLI overrides
    cli_config = OmegaConf.from_dotlist(cli_overrides)
    config = OmegaConf.merge(config, cli_config)
    
    OmegaConf.resolve(config)
    return config

def get_optimizer(model, config):
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": config.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    if config.optimizer.name == "adamw":
        return torch.optim.AdamW(optimizer_grouped_parameters, lr=config.learning_rate)
    elif config.optimizer.name == "adafactor":
        return torch.optim.Adafactor(optimizer_grouped_parameters, lr=config.learning_rate, scale_parameter=False, relative_step=False)
    elif config.optimizer.name == "adam8bit":
        return bnb.optim.Adam8bit(optimizer_grouped_parameters, lr=config.learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer: {config.optimizer.name}")

def get_parameter_groups(model):
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay) and p.requires_grad],
            "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay) and p.requires_grad],
            "weight_decay": 0.0,
        },
    ]
    return optimizer_grouped_parameters

def train(config):
    # Set up accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=config.mixed_precision
    )

    # Set seed for reproducibility
    set_seed(config.seed)

    # Load models and tokenizers
    models, tokenizers = get_models(config)

    # Prepare datasets
    datasets = load_dataset(config.dataset_name, config.dataset_config, trust_remote_code=True, cache_dir=config.cache_dir)
    tokenized_datasets = get_tokenized_datasets(datasets, tokenizers, config)

    # Create data loaders
    if config.method == 'dpo':
        data_collator = DPODataCollator(tokenizers['policy'], config.max_length)
    else:
        data_collator = DataCollatorWithPadding(tokenizers['policy'], tokenizers.get('reward'), padding_side='left')
    
    train_dataloader, eval_dataloader = prepare_dataloaders(config, tokenized_datasets, data_collator)

    # Initialize optimizer
    optimizer = get_optimizer(models['policy'], config)

    # Initialize learning rate scheduler
    from transformers import get_linear_schedule_with_warmup
    num_update_steps_per_epoch = len(train_dataloader) // config.gradient_accumulation_steps
    num_training_steps = config.num_epochs * num_update_steps_per_epoch
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=config.warmup_steps, 
        num_training_steps=num_training_steps
    )

    # Initialize trainer
    if config.method == 'rws_it':
        trainer = RWSITTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, lr_scheduler, accelerator)
    elif config.method == 'dpo':
        trainer = DPOTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, lr_scheduler, accelerator)
    elif config.method == 'rebel':
        trainer = REBELTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, lr_scheduler, accelerator)
    else:
        raise ValueError(f"Unsupported method: {config.method}")

    # Start training
    trainer.train()

    # Final evaluation
    final_reward, final_stats = trainer.evaluate()
    if torch.distributed.get_rank() == 0:
        print(f"Final evaluation reward: {final_reward:.4f}")
        print(f"Final evaluation stats: {final_stats}")
        
        # Log max GPU memory usage
        max_gpu_memory = max(trainer.metrics['gpu_memory_usage'])
        print(f"Max GPU memory usage: {max_gpu_memory:.2f} MB")

    # Save final model
    if torch.distributed.get_rank() == 0:
        trainer.save_checkpoint("final_model")

    # Close trainer
    trainer.close()

def main():
    parser = argparse.ArgumentParser(description="Train a model using various instruction tuning methods.")
    parser.add_argument("config", type=str, help="Path to the method-specific configuration file")
    parser.add_argument("-o", "--overrides", nargs="*", default=[], help="Configuration overrides in the format key=value")
    
    args = parser.parse_args()

    config = load_config(args.config, args.overrides)
    
    # Create output directory if it doesn't exist
    os.makedirs(config.output_dir, exist_ok=True)


    train(config)


if __name__ == "__main__":
    main()