import os

# Must be set before any Hugging Face library is imported to have an effect.
os.environ.setdefault('HF_HOME', '../cache/')

import argparse
import math
from pathlib import Path

import torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from transformers import get_scheduler, set_seed

from rws_it import (
    DPOTrainer,
    PaddingCollator,
    REBELTrainer,
    RWSITTrainer,
    get_models,
    get_tokenized_datasets,
    load_datasets,
    prepare_dataloaders,
)
from rws_it.trainer import rebel_minibatches_per_rollout


def load_config(config_path, cli_overrides):
    config = OmegaConf.load(config_path)
    if 'defaults' in config:
        # Base configs are looked up next to the method config, not relative to the working directory.
        base_path = Path(config_path).parent / f"{config.defaults[0]}.yaml"
        config = OmegaConf.merge(OmegaConf.load(base_path), config)
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(cli_overrides))
    OmegaConf.resolve(config)
    return config


def get_optimizer(model, config):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "bias" in name or "norm" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

    opt = config.optimizer
    lr = config.learning_rate
    betas = (float(opt.beta1), float(opt.beta2))
    eps = float(opt.eps)
    if opt.name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)
    if opt.name == "adam8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(groups, lr=lr, betas=betas, eps=eps)
    if opt.name == "adafactor":
        return torch.optim.Adafactor(groups, lr=lr)
    raise ValueError(f"Unsupported optimizer: {opt.name}")


def num_optimizer_steps(config, train_dataloader, gradient_accumulation_steps):
    micro_steps_per_epoch = len(train_dataloader)
    if config.method == 'rebel':
        micro_steps_per_epoch *= config.rebel.noptepochs * rebel_minibatches_per_rollout(config)
    return config.num_epochs * math.ceil(micro_steps_per_epoch / gradient_accumulation_steps)


def train(config):
    gradient_accumulation_steps = config.gradient_accumulation_steps if config.use_gradient_accumulation else 1
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision=config.mixed_precision,
    )
    set_seed(config.seed)

    models, tokenizers = get_models(config)

    datasets, eval_dataset = load_datasets(config)
    tokenized_datasets = get_tokenized_datasets(datasets, tokenizers, config, eval_dataset)
    data_collator = PaddingCollator(tokenizers['policy'].pad_token_id, padding_side='left')
    train_dataloader, eval_dataloader, final_eval_dataloader = prepare_dataloaders(
        config, tokenized_datasets, data_collator
    )

    optimizer = get_optimizer(models['policy'], config)
    lr_scheduler = get_scheduler(
        config.scheduler.name,
        optimizer=optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=num_optimizer_steps(config, train_dataloader, gradient_accumulation_steps),
    )

    trainer_classes = {'rws_it': RWSITTrainer, 'dpo': DPOTrainer, 'rebel': REBELTrainer}
    if config.method not in trainer_classes:
        raise ValueError(f"Unsupported method: {config.method}")
    trainer = trainer_classes[config.method](
        config, models, tokenizers, train_dataloader, eval_dataloader, optimizer, lr_scheduler, accelerator,
        final_eval_dataloader=final_eval_dataloader,
    )

    trainer.train()

    if config.eval:
        # Full eval set; also writes final_metrics.json and AlpacaEval-format generations
        _, final_stats = trainer.evaluate(final=True)
        if accelerator.is_main_process:
            print(f"Final evaluation: {final_stats}")
    if accelerator.is_main_process and trainer.metrics['gpu_memory_usage']:
        print(f"Max GPU memory usage: {max(trainer.metrics['gpu_memory_usage']):.2f} GB")

    trainer.save_checkpoint("final_model")
    trainer.close()


def main():
    parser = argparse.ArgumentParser(description="Train a model using various instruction tuning methods.")
    parser.add_argument("config", type=str, help="Path to the method-specific configuration file")
    parser.add_argument("-o", "--overrides", nargs="*", default=[], help="Configuration overrides in the format key=value")
    args = parser.parse_args()

    config = load_config(args.config, args.overrides)
    os.makedirs(config.output_dir, exist_ok=True)
    train(config)


if __name__ == "__main__":
    main()
