import argparse
import os
from omegaconf import OmegaConf
import torch
from transformers import set_seed, get_linear_schedule_with_warmup
from datasets import load_dataset
from torch.utils.data import DataLoader
from accelerate import Accelerator
from rws_it import get_models, get_tokenized_datasets, prepare_dataloaders, DataCollatorWithPadding, DPODataCollator, RWSIT, DPO, REBEL, Evaluator
import wandb
from torch.utils.tensorboard import SummaryWriter
from peft import PeftModel

import sys
import functools
print = functools.partial(print, flush=True)


def debug_info(accelerator, model, loss, step):
    print(f"\nStep {step}:")
    print(f"Loss: {loss.item():.4f}")
    
    # Unwrap the model if it's wrapped by accelerator
    if hasattr(accelerator, "unwrap_model"):
        model = accelerator.unwrap_model(model)
    
    # Function to get trainable parameters
    def get_trainable_params(model):
        if isinstance(model, PeftModel):
            # For PEFT models, we need to look at the modules of the base model
            return [(name, param) for name, param in model.named_parameters() if param.requires_grad]
        else:
            return [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    
    trainable_params = get_trainable_params(model)
    
    # Check if gradients are being computed
    has_grad = any(param.grad is not None for _, param in trainable_params)
    print(f"Gradients are being computed: {has_grad}")
    
    if has_grad:
        # Print gradient statistics for trainable parameters
        for name, param in trainable_params:
            if param.grad is not None:
                grad_mean = param.grad.mean().item()
                grad_std = param.grad.std().item()
                print(f"{name} - Grad mean: {grad_mean:.4e}, Grad std: {grad_std:.4e}")
            else:
                print(f"{name} - No gradient")
    
    # Print a sample of trainable parameter values
    for name, param in trainable_params:
        param_mean = param.mean().item()
        param_std = param.std().item()
        print(f"{name} - Param mean: {param_mean:.4e}, Param std: {param_std:.4e}")
    
    # Print total number of trainable parameters
    total_trainable_params = sum(p.numel() for _, p in trainable_params)
    print(f"Total trainable parameters: {total_trainable_params}")


def load_config(config_path):
    # Load the specified config file
    config = OmegaConf.load(config_path)
    
    # If it has a 'defaults' key, it's a method-specific config
    if 'defaults' in config:
        # Load the base config
        base_config = OmegaConf.load(f'configs/{config.defaults[0]}.yaml')
        # Merge the method-specific config with the base config
        config = OmegaConf.merge(base_config, config)
    
    # Resolve any variables (like ${method} in output_dir)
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
    #set huggingface cache dir
    os.environ['HF_HOME'] = config.cache_dir
    
    # Set up accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=config.mixed_precision
    )

    # Set seed for reproducibility
    set_seed(config.seed)

    # Load models and tokenizers
    models, tokenizers = get_models(config)
    policy_model = models['policy']
    policy_tokenizer = tokenizers['policy']

    # Prepare datasets
    datasets = load_dataset(config.dataset_name, config.dataset_config, trust_remote_code=True, cache_dir=config.cache_dir)
    tokenized_datasets = get_tokenized_datasets(datasets, tokenizers, config)

    # Create data loaders
    if config.method == 'dpo':
        data_collator = DPODataCollator(policy_tokenizer, config.max_length)
    else:
        data_collator = DataCollatorWithPadding(policy_tokenizer, tokenizers.get('reward'), padding_side='left')
    
    train_dataloader, eval_dataloader = prepare_dataloaders(config, tokenized_datasets, data_collator)
        
        

    # Initialize optimizer
    optimizer = get_optimizer(policy_model, config)

    # Initialize learning rate scheduler
    num_update_steps_per_epoch = len(train_dataloader) // config.gradient_accumulation_steps
    num_training_steps = config.num_epochs * num_update_steps_per_epoch
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=config.warmup_steps, 
        num_training_steps=num_training_steps
    )

    # Initialize training method
    if config.method == 'rws_it':
        method = RWSIT(config, models, tokenizers)
    elif config.method == 'dpo':
        method = DPO(config, models, tokenizers)
    elif config.method == 'rebel':
        method = REBEL(config, models, tokenizers)
    else:
        raise ValueError(f"Unsupported method: {config.method}")

    # Prepare everything with accelerator
    policy_model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        policy_model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )

    # Initialize evaluator
    evaluator = Evaluator(config, policy_model, policy_tokenizer)

    # Initialize wandb
    if config.wandb.use_wandb:
        wandb.init(project=config.wandb.project, entity=config.wandb.entity, config=OmegaConf.to_container(config, resolve=True))

    # Initialize TensorBoard
    if config.tensorboard.use_tensorboard:
        writer = SummaryWriter(log_dir=config.tensorboard.log_dir)

    # Training loop
    global_step = 0
    for epoch in range(config.num_epochs):
        policy_model.train()
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(policy_model):
                loss, stats = method.compute_loss(batch)
                accelerator.backward(loss)
                
                
                if config.debug.enabled and step % config.debug.print_frequency == 0:
                    debug_info(accelerator, policy_model, loss, global_step)
                
                
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(policy_model.parameters(), config.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if global_step % config.log_steps == 0:
                accelerator.print(f"Epoch {epoch}, Step {global_step}: loss = {loss.item():.4f}")
                if config.wandb.use_wandb:
                    wandb.log({"loss": loss.item(), "lr": lr_scheduler.get_last_lr()[0], **stats})
                if config.tensorboard.use_tensorboard:
                    writer.add_scalar("Loss/train", loss.item(), global_step)
                    writer.add_scalar("LR", lr_scheduler.get_last_lr()[0], global_step)
                    for key, value in stats.items():
                        writer.add_scalar(f"Stats/{key}", value, global_step)

            if global_step % config.eval_steps == 0 and config.eval:
                eval_results = evaluator.evaluate(eval_dataloader)
                accelerator.print(f"Evaluation results: {eval_results}")
                policy_model.train()
                if config.wandb.use_wandb:
                    wandb.log(eval_results)
                if config.tensorboard.use_tensorboard:
                    for key, value in eval_results.items():
                        writer.add_scalar(f"Eval/{key}", value, global_step)

            if global_step % config.save_steps == 0:
                accelerator.wait_for_everyone()
                unwrapped_model = accelerator.unwrap_model(policy_model)
                unwrapped_model.save_pretrained(
                    f"{config.output_dir}/checkpoint-{step}-{epoch}",
                    is_main_process=accelerator.is_main_process,
                    save_function=accelerator.save
                )

            global_step += 1

    # Final evaluation
    eval_results = evaluator.evaluate(eval_dataloader)
    accelerator.print(f"Final evaluation results: {eval_results}")
    if config.wandb.use_wandb:
        wandb.log(eval_results)
    if config.tensorboard.use_tensorboard:
        for key, value in eval_results.items():
            writer.add_scalar(f"FinalEval/{key}", value, global_step)

    # Save final model
    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(policy_model)
    unwrapped_model.save_pretrained(
        f"{config.output_dir}/final_model",
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save
    )

    # Close TensorBoard writer
    if config.tensorboard.use_tensorboard:
        writer.close()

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