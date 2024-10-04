import argparse
import os
from omegaconf import OmegaConf
import torch
from transformers import set_seed
from datasets import load_dataset
from accelerate import Accelerator
from rws_it import get_models, get_tokenized_datasets, prepare_dataloaders, DataCollatorWithPadding, DPODataCollator, Trainer, REBELTrainer, RWSITTrainer, DPOTrainer
import wandb
import deepspeed
import time 
import socket
import random

os.environ['HF_HOME'] = '../cache/'

def load_config(config_path):
    config = OmegaConf.load(config_path)
    if 'defaults' in config:
        base_config = OmegaConf.load(f'configs/{config.defaults[0]}.yaml')
        config = OmegaConf.merge(base_config, config)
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

def find_free_port(start_port=20000, end_port=29999, max_attempts=100):
    for attempt in range(max_attempts):
        port = random.randint(start_port, end_port)
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('', port))
                return port
        except OSError:
            continue
    raise RuntimeError("Unable to find a free port after {} attempts".format(max_attempts))

def train(config):
    if config.use_deepspeed:
        #Set up DeepSpeed
        if 'MASTER_PORT' not in os.environ:
            free_port = find_free_port()
            os.environ['MASTER_PORT'] = str(free_port)
        print(f"Using port: {os.environ['MASTER_PORT']}")
        
        max_init_attempts = 5
        for attempt in range(max_init_attempts):
            try:
                deepspeed.init_distributed()
                break
            except RuntimeError as e:
                if attempt == max_init_attempts - 1:
                    raise
                print(f"Attempt {attempt + 1} failed to initialize distributed environment. Retrying...")
                time.sleep(random.uniform(1, 5))  # Random delay before retry
                os.environ['MASTER_PORT'] = str(find_free_port())
                print(f"New port: {os.environ['MASTER_PORT']}")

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

        # Prepare model parameters
        param_groups = get_parameter_groups(models['policy'])

        # Calculate and set correct batch sizes and steps for DeepSpeed
        world_size = torch.distributed.get_world_size()
        train_batch_size = config.deepspeed.train_micro_batch_size_per_gpu * config.deepspeed.gradient_accumulation_steps * world_size
        num_update_steps_per_epoch = len(train_dataloader) // config.deepspeed.gradient_accumulation_steps
        num_training_steps = config.num_epochs * num_update_steps_per_epoch

        # Update DeepSpeed config
        ds_config = OmegaConf.to_container(config.deepspeed, resolve=True)
        ds_config['train_batch_size'] = train_batch_size
        ds_config['scheduler']['params']['total_num_steps'] = num_training_steps

        # Initialize DeepSpeed engine
        model_engine, optimizer, _, _ = deepspeed.initialize(
            model=models['policy'],
            model_parameters=param_groups,
            config=ds_config
        )

        # Initialize trainer
        if config.method == 'rws_it':
            trainer = RWSITTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, None, model_engine, None)
        elif config.method == 'dpo':
            trainer = DPOTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, None, model_engine, None)
        elif config.method == 'rebel':
            trainer = REBELTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, None, model_engine, None)
        else:
            raise ValueError(f"Unsupported method: {config.method}")
    else:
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
            trainer = RWSITTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, lr_scheduler, None, accelerator)
        elif config.method == 'dpo':
            trainer = DPOTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, lr_scheduler, None, accelerator)
        elif config.method == 'rebel':
            trainer = REBELTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, lr_scheduler, None, accelerator)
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
        if config.wandb.use_wandb:
            wandb.log({"max_gpu_memory_usage": max_gpu_memory})

    # Save final model
    if torch.distributed.get_rank() == 0:
        trainer.save_checkpoint("final_model")

    # Close trainer
    trainer.close()

def main():
    parser = argparse.ArgumentParser(description="Train a model using various instruction tuning methods.")
    parser.add_argument("config", type=str, help="Path to the method-specific configuration file")
    
    args = parser.parse_args()

    config = load_config(args.config)
    
    
    
    # Create output directory if it doesn't exist
    os.makedirs(config.output_dir, exist_ok=True)

    # Create TensorBoard log directory if it doesn't exist
    if config.tensorboard.use_tensorboard:
        os.makedirs(config.tensorboard.log_dir, exist_ok=True)

    train(config)

    # Close wandb run if it was used
    if config.wandb.use_wandb:
        wandb.finish()

if __name__ == "__main__":
    main()