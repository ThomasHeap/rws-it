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

def train(config):
    # Set up DeepSpeed
    deepspeed.init_distributed()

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

    # Initialize DeepSpeed engine
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=models['policy'],
        optimizer=optimizer,
        config=config.deepspeed
    )

    # Initialize learning rate scheduler
    from transformers import get_linear_schedule_with_warmup
    num_update_steps_per_epoch = len(train_dataloader)
    num_training_steps = config.num_epochs * num_update_steps_per_epoch
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=config.warmup_steps, 
        num_training_steps=num_training_steps
    )

    # Initialize trainer
    if config.method == 'rws_it':
        trainer = RWSITTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, lr_scheduler, model_engine)
    elif config.method == 'dpo':
        trainer = DPOTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, lr_scheduler, model_engine)
    elif config.method == 'rebel':
        trainer = REBELTrainer(config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, lr_scheduler, model_engine)
    else:
        raise ValueError(f"Unsupported method: {config.method}")

    # Start training
    trainer.train()

    # Final evaluation
    final_reward, final_stats = trainer.evaluate()
    if torch.distributed.get_rank() == 0:
        print(f"Final evaluation reward: {final_reward:.4f}")
        print(f"Final evaluation stats: {final_stats}")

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