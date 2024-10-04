import torch
from tqdm import tqdm
from typing import Dict, Any
import wandb
from torch.utils.tensorboard import SummaryWriter
import json
import os
import time
import matplotlib.pyplot as plt
from .rebel import REBEL
from .rws_it import RWSIT
from .dpo import DPO
import random
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import datetime
from pathlib import Path
import deepspeed
from omegaconf import OmegaConf
from .utils import get_gpu_memory_usage

class Trainer:
    def __init__(self, config: Dict[str, Any], models: Dict[str, torch.nn.Module], 
                 tokenizers: Dict[str, Any], train_dataloader, eval_dataloader, 
                 optimizer, lr_scheduler, model_engine=None, accelerator=None):
        self.config = config
        self.models = models
        self.tokenizers = tokenizers
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.model_engine = model_engine
        self.accelerator = accelerator
        
        self.global_step = 0
        
        # Create time-stamped output directory
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(config.output_dir) / f"run_{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save full config
        with open(self.output_dir / "config.json", "w") as f:
            json.dump(OmegaConf.to_container(config, resolve=True), f, indent=2)
        
        self.use_wandb = config.wandb.use_wandb
        if self.use_wandb:
            wandb.init(project=config.wandb.project, config=OmegaConf.to_container(config, resolve=True), dir=str(self.output_dir))
        
        self.use_tensorboard = config.tensorboard.use_tensorboard
        if self.use_tensorboard:
            self.writer = SummaryWriter(log_dir=self.output_dir / "tensorboard")
        
        self.log_dir = self.output_dir / "logs"
        self.log_dir.mkdir(exist_ok=True)
        
        self.metrics = {
            'train_loss': [],
            'time_per_iter': [],
            'eval_gold_reward': [],
            'eval_non_gold_reward': []
        }
        
        self.metrics['gpu_memory_usage'] = []
        
        self.start_time = time.time()

        # Initialize gold reward model and tokenizer as None
        self.gold_reward_model = None
        self.gold_reward_tokenizer = None

        # Load gold reward model if keep_loaded is True
        if self.config.eval_keep_gold_model_loaded:
            self.load_gold_reward_model()
        
        if self.config.use_deepspeed:
            self.params_require_grad = any(p.requires_grad for p in self.model_engine.module.parameters())
        else:
            self.params_require_grad = any(p.requires_grad for p in self.models['policy'].parameters())
        if not self.params_require_grad:
            print("Warning: None of the model parameters require gradients. Training may not have any effect.")
        
        # Check if we're using distributed training
        self.is_distributed = isinstance(self.model_engine, torch.nn.parallel.DistributedDataParallel) or \
                              hasattr(self.model_engine, 'module')

    def load_gold_reward_model(self):
        self.gold_reward_model = AutoModelForSequenceClassification.from_pretrained(self.config.gold_reward_model_id).to(self.model_engine.device)
        self.gold_reward_tokenizer = AutoTokenizer.from_pretrained(self.config.gold_reward_model_id)

    def unload_gold_reward_model(self):
        del self.gold_reward_model
        del self.gold_reward_tokenizer
        torch.cuda.empty_cache()
        self.gold_reward_model = None
        self.gold_reward_tokenizer = None

    def is_main_process(self):
        if self.is_distributed:
            return torch.distributed.get_rank() == 0
        return True
    
    def train(self):
        for epoch in range(self.config.num_epochs):
            if self.config.use_deepspeed:
                self.train_epoch_deepspeed(epoch)
            else:
                self.train_epoch(epoch)
            self.save_checkpoint(f"checkpoint_epoch_{epoch}")

    def train_epoch_deepspeed(self, epoch):
        self.model_engine.train()
        total_loss = 0
        
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}", disable=not self.is_main_process())
        for step, batch in enumerate(progress_bar):
            batch = {k: v.to(self.model_engine.device) for k, v in batch.items()}

            torch.cuda.synchronize()  # Synchronize before the step
            step_start_time = time.time()
                    
            # Forward pass
            loss, stats = self.compute_loss(batch)

            # Backward pass
            self.model_engine.backward(loss)

            # Optimizer step
            self.model_engine.step()
            
            total_loss += loss.item()
            
            torch.cuda.synchronize()  # Synchronize after the step
            step_time = time.time() - step_start_time
            
            if self.config.eval and self.global_step % self.config.eval_steps == 0:
                _,_,eval_stats = self.evaluate()
                for key, value in eval_stats.items():
                    if key not in self.metrics:
                        self.metrics[key] = []
                    self.metrics[key].append(value)
                self.model_engine.train()
                
            if self.is_main_process():
                self.metrics['train_loss'].append(loss.item())
                self.metrics['time_per_iter'].append(step_time)
                
                for key, value in stats.items():
                    if key not in self.metrics:
                        self.metrics[key] = []
                    self.metrics[key].append(value)
                    
                # Log GPU memory usage
                gpu_memory = get_gpu_memory_usage()
                self.metrics['gpu_memory_usage'].append(gpu_memory)
                self.log_scalar('gpu_memory_usage', gpu_memory, self.global_step)
                
                if self.global_step % self.config.log_steps == 0:
                    self.log_stats(epoch, step, loss.item(), stats)
                    self.save_metrics()
                    self.plot_metrics()
                    print(f"GPU Memory Usage: {gpu_memory:.4f} GB")
                    print("Time per iteration: {:.4f} s".format(step_time))
            
            progress_bar.set_postfix({'loss': loss.item()})
            self.global_step += 1

        avg_loss = total_loss / len(self.train_dataloader)
        if self.is_main_process():
            print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    def train_epoch(self, epoch):
        self.models['policy'].train()
        total_loss = 0
        
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}", disable=not self.accelerator.is_local_main_process)
        for step, batch in enumerate(progress_bar):
            # Check if gradient accumulation is enabled
            if self.config.use_gradient_accumulation:
                with self.accelerator.accumulate(self.models['policy']):
                    
                    torch.cuda.synchronize()  # Synchronize before the step
                    step_start_time = time.time()
                    
                    loss, stats = self.compute_loss(batch)
                    
                    self.accelerator.backward(loss)
                    
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.models['policy'].parameters(), self.config.max_grad_norm)
                    
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
            else:
                # If gradient accumulation is disabled, perform regular training step
                torch.cuda.synchronize()  # Synchronize before the step
                step_start_time = time.time()
                loss, stats = self.compute_loss(batch)
                self.accelerator.backward(loss)
                self.accelerator.clip_grad_norm_(self.models['policy'].parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()
            
            total_loss += loss.item()
            
            torch.cuda.synchronize()  # Synchronize after the step
            step_time = time.time() - step_start_time
            
            if self.config.debug.enabled and self.accelerator.is_main_process:
                if (self.global_step % self.config.debug.print_frequency) == 0:
                    #print parameter gradients
                    for name, param in self.models['policy'].named_parameters():
                        if param.grad is not None:
                            #print to file
                            #make output folder '/grads' if it doesn't exist
                            if not os.path.exists(f"{self.config.output_dir}/grads"):
                                os.makedirs(f"{self.config.output_dir}/grads")
                                
                            with open(f"{self.config.output_dir}/grads/{name}.txt", "a") as f:
                                f.write(f"Step {self.global_step}: {param.grad}\n")
            
            # Run evaluation every eval_steps
            if self.config.eval and self.global_step % self.config.eval_steps == 0:
                self.models['policy'].eval()
                _,_,eval_stats = self.evaluate()
                for key, value in eval_stats.items():
                    if key not in self.metrics:
                        self.metrics[key] = []
                    self.metrics[key].append(value)
                self.models['policy'].train()
                    
            if self.accelerator.is_main_process:
                self.metrics['train_loss'].append(loss.item())
                self.metrics['time_per_iter'].append(step_time)
                
                for key, value in stats.items():
                    if key not in self.metrics:
                        self.metrics[key] = []
                    self.metrics[key].append(value)
                    
                # Log GPU memory usage
                gpu_memory = get_gpu_memory_usage()
                self.metrics['gpu_memory_usage'].append(gpu_memory)
                self.log_scalar('gpu_memory_usage', gpu_memory, self.global_step)
                
                if self.global_step % self.config.log_steps == 0:
                    self.log_stats(epoch, step, loss.item(), stats)
                    self.save_metrics()
                    self.plot_metrics()
                    print(f"GPU Memory Usage: {gpu_memory:.4f} GB")
                    print("Time per iteration: {:.4f} s".format(step_time))
            
            progress_bar.set_postfix({'loss': loss.item()})
            self.global_step += 1

        avg_loss = total_loss / len(self.train_dataloader)
        if self.is_main_process():
            print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

        
    def evaluate(self):
        self.model_engine.eval()
        total_gold_reward = 0
        total_non_gold_reward = 0
        eval_stats = {}
        
        if not self.config.eval_keep_gold_model_loaded:
            self.load_gold_reward_model()
        
        eval_subset = self.subsample_eval_data()
        
        with torch.no_grad():
            for batch in tqdm(eval_subset, desc="Evaluating"):
                responses = self.generate_responses(batch)
                gold_rewards, non_gold_rewards = self.compute_rewards(batch, responses)
                total_gold_reward += gold_rewards.sum().item()
                total_non_gold_reward += non_gold_rewards.sum().item()
                
                stats = self.collect_eval_stats(batch, responses, gold_rewards, non_gold_rewards)
                for key, value in stats.items():
                    if key not in eval_stats:
                        eval_stats[key] = []
                    eval_stats[key].extend(value)
        
        avg_gold_reward = total_gold_reward / len(eval_subset.dataset)
        avg_non_gold_reward = total_non_gold_reward / len(eval_subset.dataset)
        print(f"Average evaluation gold reward: {avg_gold_reward:.4f}")
        print(f"Average evaluation non-gold reward: {avg_non_gold_reward:.4f}")
        
        self.log_scalar('eval_gold_reward', avg_gold_reward, self.global_step)
        self.log_scalar('eval_non_gold_reward', avg_non_gold_reward, self.global_step)
        self.metrics['eval_gold_reward'].append(avg_gold_reward)
        self.metrics['eval_non_gold_reward'].append(avg_non_gold_reward)
        
        for key, values in eval_stats.items():
            avg_value = sum(values) / len(values)
            self.log_scalar(f'eval_{key}', avg_value, self.global_step)
        
        if not self.config.eval_keep_gold_model_loaded:
            self.unload_gold_reward_model()
        
        return avg_gold_reward, avg_non_gold_reward, eval_stats

    def subsample_eval_data(self):
        if hasattr(self.config, 'eval_subsample_size'):
            subsample_size = min(self.config.eval_subsample_size, len(self.eval_dataloader.dataset))
            indices = random.sample(range(len(self.eval_dataloader.dataset)), subsample_size)
            subset = torch.utils.data.Subset(self.eval_dataloader.dataset, indices)
            return torch.utils.data.DataLoader(subset, batch_size=self.config.eval_batch_size, collate_fn=self.eval_dataloader.collate_fn)
        else:
            return self.eval_dataloader

    def generate_responses(self, batch):
        self.model_engine.eval()
        
        responses = self.model_engine.module.generate(
            input_ids=batch['prompt_policy_input_ids'].to(self.model_engine.device),
            attention_mask=batch['prompt_policy_attention_mask'].to(self.model_engine.device),
            max_new_tokens=self.config.eval_response_length,
            num_beams=self.config.eval_num_beams,
            do_sample=self.config.eval_do_sample,
            temperature=self.config.eval_temperature,
            top_k=self.config.eval_top_k,
            top_p=self.config.eval_top_p,
            repetition_penalty=self.config.eval_repetition_penalty,
            length_penalty=self.config.eval_length_penalty,
            early_stopping=True
        )
        
        prompt_length = batch['prompt_policy_input_ids'].shape[1]
        responses = responses[:, prompt_length:]
        
        return responses

    def compute_rewards(self, batch, responses):
        prompts = self.tokenizers['policy'].batch_decode(batch['prompt_policy_input_ids'], skip_special_tokens=True)
        responses_text = self.tokenizers['policy'].batch_decode(responses, skip_special_tokens=True)
        inputs = [f"{prompt} {response}" for prompt, response in zip(prompts, responses_text)]

        inputs_gold = self.gold_reward_tokenizer(inputs, return_tensors="pt", padding=True, truncation=True).to(self.model_engine.device)
        if 'reward' in self.tokenizers:
            inputs = self.tokenizers['reward'](inputs, return_tensors="pt", padding=True, truncation=True).to(self.model_engine.device)

        with torch.no_grad():
            rewards_gold = self.gold_reward_model(**inputs_gold).logits.squeeze(-1)
            if 'reward' in self.tokenizers:
                rewards_train = self.models['reward'](**inputs).logits.squeeze(-1)
            else:
                rewards_train = torch.zeros_like(rewards_gold)

        return rewards_gold, rewards_train

    def collect_eval_stats(self, batch, responses, gold_rewards, non_gold_rewards):
        return {
            'response_length': responses.ne(self.tokenizers['policy'].pad_token_id).sum(1).tolist(),
            'gold_reward': gold_rewards.tolist(),
            'non_gold_reward': non_gold_rewards.tolist()
        }

    def compute_loss(self, batch):
        raise NotImplementedError("Subclasses must implement compute_loss method")

    def calculate_additional_stats(self, **kwargs):
        stats = {}
        for key, value in kwargs.items():
            if isinstance(value, torch.Tensor):
                stats.update({
                    f'{key}_std': torch.std(value).item(),
                    f'{key}_min': torch.min(value).item(),
                    f'{key}_max': torch.max(value).item(),
                })
        return stats

    def log_stats(self, epoch, step, loss, stats):
        print(f"Epoch {epoch+1}, Step {step}, Loss: {loss:.4f}")
        self.log_scalar('train/loss', loss, self.global_step)
        
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                self.log_scalar(f'train/{key}', value, self.global_step)
        
        # Log histograms
        for key, value in stats.items():
            if isinstance(value, torch.Tensor) and value.ndim == 1:
                if self.use_wandb:
                    wandb.log({
                        f"train/{key}_hist": wandb.Histogram(value.cpu().numpy()),
                    }, step=self.global_step)
                
                if self.use_tensorboard:
                    self.writer.add_histogram(f'train/{key}_hist', value.cpu(), self.global_step)

    def log_scalar(self, name, value, step):
        if self.use_wandb:
            wandb.log({name: value}, step=step)
        if self.use_tensorboard:
            self.writer.add_scalar(name, value, step)

    def save_metrics(self):
        with open(self.log_dir / 'metrics.json', 'w') as f:
            json.dump(self.metrics, f)

    def plot_metrics(self):
        metrics_to_plot = [
            'train_loss', 'eval_gold_reward', 'eval_non_gold_reward', 'learning_rate',
            'mean_reward', 'mean_score', 'mean_kl',
            'kl_coef', 'reward_std', 'score_std', 'kl_std', 'time_per_iter', 'chosen_rewards', 'rejected_rewards'
        ]
        
        metrics_to_plot = [m for m in metrics_to_plot if m in self.metrics and len(self.metrics[m]) > 0]
        
        n_metrics = len(metrics_to_plot)
        n_cols = min(3, n_metrics)
        n_rows = (n_metrics + n_cols - 1) // n_cols

        fig, axs = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
        if n_rows == 1 and n_cols == 1:
            axs = [axs]
        else:
            axs = axs.flatten()

        for i, metric in enumerate(metrics_to_plot):
            ax = axs[i]
            values = self.metrics[metric]
            if 'eval' in metric:
                x = list(range(0, len(values) * self.config.eval_steps, self.config.eval_steps))
            else:
                x = list(range(len(values)))
                
            #Smoothing the plot
            if len(values) > 10:
                #as len(values) increases, the window size increases
                window = len(values) // 10
                values = [sum(values[i:i+window])/window for i in range(len(values)-window)]
                x = x[:len(values)]
                
            ax.plot(x, values)
            ax.set_title(metric)
            ax.set_xlabel('Steps')
            ax.set_ylabel('Value')

        for i in range(n_metrics, len(axs)):
            fig.delaxes(axs[i])

        plt.tight_layout()
        plt.savefig(f"{self.log_dir}/metrics_plot.png")
        plt.close()

        if self.use_wandb:
            wandb.log({"metrics_plot": wandb.Image(f"{self.log_dir}/metrics_plot.png")}, step=self.global_step)

    def plot_gpu_memory_usage(self, values):
            plt.figure(figsize=(10, 5))
            plt.plot(values)
            plt.title('GPU Memory Usage')
            plt.xlabel('Steps')
            plt.ylabel('Memory Usage (GB)')
            plt.savefig(self.log_dir / 'gpu_memory_usage.png')
            plt.close()
        
    def save_checkpoint(self, name):
        self.model_engine.save_checkpoint(self.output_dir, name)
        print(f"Checkpoint saved: {name}")

    def load_checkpoint(self, path):
        _, client_state = self.model_engine.load_checkpoint(path)
        print(f"Checkpoint loaded: {path}")
        return client_state

    def close(self):
        if self.use_tensorboard:
            self.writer.close()
        self.save_metrics()
        self.plot_metrics()
        if self.use_wandb:
            wandb.finish()

class RWSITTrainer(Trainer):
    def __init__(self, config: Dict[str, Any], models: Dict[str, torch.nn.Module], 
                 tokenizers: Dict[str, Any], train_dataloader, eval_dataloader, 
                 optimizer, lr_scheduler, model_engine):
        super().__init__(config, models, tokenizers, train_dataloader, eval_dataloader, 
                         optimizer, lr_scheduler, model_engine)
        self.rwsit = RWSIT(config, models, tokenizers)

    def compute_loss(self, batch):
        loss, stats = self.rwsit.compute_loss(batch)
        return loss, {'reward': stats['mean_reward']}

class DPOTrainer(Trainer):
    def __init__(self, config: Dict[str, Any], models: Dict[str, torch.nn.Module], 
                 tokenizers: Dict[str, Any], train_dataloader, eval_dataloader, 
                 optimizer, lr_scheduler, model_engine):
        super().__init__(config, models, tokenizers, train_dataloader, eval_dataloader, 
                         optimizer, lr_scheduler, model_engine)
        self.dpo = DPO(config, models, tokenizers)

    def compute_loss(self, batch):
        return self.dpo.compute_loss(batch)

class REBELTrainer(Trainer):
    def __init__(self, config: Dict[str, Any], models: Dict[str, torch.nn.Module], 
                 tokenizers: Dict[str, Any], train_dataloader, eval_dataloader, 
                 optimizer, lr_scheduler, model_engine):
        super().__init__(config, models, tokenizers, train_dataloader, eval_dataloader, 
                         optimizer, lr_scheduler, model_engine)
        self.rebel = REBEL(config, models, tokenizers)

    def train_epoch_deepspeed(self, epoch):
        self.model_engine.train()
        total_loss = 0
        
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}", disable=not self.is_main_process())
        
        
        for step, batch in enumerate(progress_bar):
            batch = {k: v.to(self.model_engine.device) for k, v in batch.items()}

            # Generate rollouts
            rollouts = self.rebel.collect_rollouts(batch)

            for _ in range(self.config.rebel.noptepochs):
                # Random shuffle rollouts
                perm = torch.randperm(rollouts[0].size(0))
                rollouts = [r[perm] for r in rollouts]
                for i in range(0, rollouts[0].size(0), self.config.batch_size):
                    
                    torch.cuda.synchronize()  # Synchronize before the step
                    step_start_time = time.time()
                    
                    batch_slice = [r[i:i+self.config.batch_size] for r in rollouts]
                    # Compute loss
                    loss, stats = self.rebel.compute_rebel_loss(batch_slice)

                    # Calculate additional statistics
                    additional_stats = self.calculate_additional_stats(
                        scores=stats['mean_score'],
                        rewards=stats['mean_reward'],
                        kl=stats['kl_coef']
                    )
                    stats.update(additional_stats)
                    
                    # Backward pass
                    self.model_engine.backward(loss)

                    # Optimizer step
                    self.model_engine.step()
                    
                    total_loss += loss.item()
                    
                    torch.cuda.synchronize()  # Synchronize after the step
                    step_time = time.time() - step_start_time
                    self.global_step += 1
                
                    if self.config.rebel.use_kl_ctl:
                        self.rebel.update_kl_controller(stats['mean_kl'], self.config.batch_size)
                    
                    if self.config.eval and self.global_step % self.config.eval_steps == 0:
                        _,_,eval_stats = self.evaluate()
                        for key, value in eval_stats.items():
                            if key not in self.metrics:
                                self.metrics[key] = []
                            self.metrics[key].append(value)
                        self.model_engine.train()
                        
                        
                    if self.is_main_process():
                        self.metrics['train_loss'].append(loss.item())
                        self.metrics['time_per_iter'].append(step_time)
                        
                        for key, value in stats.items():
                            if isinstance(value, (int, float)):
                                if key not in self.metrics:
                                    self.metrics[key] = []
                                self.metrics[key].append(value)
                        
                        gpu_memory = get_gpu_memory_usage()
                        self.metrics['gpu_memory_usage'].append(gpu_memory)
                        self.log_scalar('gpu_memory_usage', gpu_memory, self.global_step)
                        
                        if self.global_step % self.config.log_steps == 0:
                            self.log_stats(epoch, self.global_step, loss.item(), stats)
                            self.save_metrics()
                            self.plot_metrics()
                            print(f"GPU Memory Usage: {gpu_memory:.4f} GB")
                            print("Time per iteration: {:.4f} s".format(step_time))
                
                    progress_bar.set_postfix({'loss': loss.item()})
                
        
            avg_loss = total_loss / len(self.train_dataloader)
            if self.is_main_process():
                print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    def train_epoch(self, epoch):
        self.models['policy'].train()
        total_loss = 0
        
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}", disable=not self.accelerator.is_local_main_process)
        for step, batch in enumerate(progress_bar):
            batch = {k: v.to(self.model_engine.device) for k, v in batch.items()}

            # Generate rollouts
            rollouts = self.rebel.collect_rollouts(batch)

            for _ in range(self.config.rebel.noptepochs):
                if self.config.use_gradient_accumulation:
                    with self.accelerator.accumulate(self.models['policy']):
                        # Random shuffle rollouts
                        perm = torch.randperm(rollouts[0].size(0))
                        rollouts = [r[perm] for r in rollouts]
                        for i in range(0, rollouts[0].size(0), self.config.batch_size):
                            
                            torch.cuda.synchronize()  # Synchronize before the step
                            step_start_time = time.time()
                    
                            batch_slice = [r[i:i+self.config.batch_size] for r in rollouts]
                    
                            # Compute loss
                            loss, stats = self.rebel.compute_rebel_loss(batch_slice)

                            # Calculate additional statistics
                            additional_stats = self.calculate_additional_stats(
                                scores=stats['mean_score'],
                                rewards=stats['mean_reward'],
                                kl=stats['kl_coef']
                            )
                            stats.update(additional_stats)
                            
                            self.accelerator.backward(loss)
                    
                            if self.accelerator.sync_gradients:
                                self.accelerator.clip_grad_norm_(self.models['policy'].parameters(), self.config.max_grad_norm)
                            
                            self.optimizer.step()
                            self.lr_scheduler.step()
                            self.optimizer.zero_grad()
                            
                            total_loss += loss.item()
                            
                            
                            torch.cuda.synchronize()  # Synchronize after the step
                            step_time = time.time() - step_start_time
                    
                            self.global_step += 1
                else:
                    # Random shuffle rollouts
                    perm = torch.randperm(rollouts[0].size(0))
                    rollouts = [r[perm] for r in rollouts]
                    for i in range(0, rollouts[0].size(0), self.config.batch_size):
                        
                        torch.cuda.synchronize()  # Synchronize before the step
                        step_start_time = time.time()
                            
                        batch_slice = [r[i:i+self.config.batch_size] for r in rollouts]
                        # Compute loss
                        loss, stats = self.rebel.compute_rebel_loss(batch_slice)

                        # Calculate additional statistics
                        additional_stats = self.calculate_additional_stats(
                            scores=stats['mean_score'],
                            rewards=stats['mean_reward'],
                            kl=stats['kl_coef']
                        )
                        stats.update(additional_stats)
                        
                        self.accelerator.backward(loss)
                
                        if self.accelerator.sync_gradients:
                            self.accelerator.clip_grad_norm_(self.models['policy'].parameters(), self.config.max_grad_norm)
                        
                        self.optimizer.step()
                        self.lr_scheduler.step()
                        self.optimizer.zero_grad()
                        
                        total_loss += loss.item()
                        
                        torch.cuda.synchronize()  # Synchronize after the step
                        step_time = time.time() - step_start_time
                            
                        self.global_step += 1
            
            if self.config.rebel.use_kl_ctl:
                self.rebel.update_kl_controller(stats['mean_kl'], self.config.batch_size)
            
            if self.config.eval and self.global_step % self.config.eval_steps == 0:
                _,_,eval_stats = self.evaluate()
                for key, value in eval_stats.items():
                    if key not in self.metrics:
                        self.metrics[key] = []
                    self.metrics[key].append(value)
                self.model_engine.train()
                
                
            if self.is_main_process():
                self.metrics['train_loss'].append(loss.item())
                
                for key, value in stats.items():
                    if isinstance(value, (int, float)):
                        if key not in self.metrics:
                            self.metrics[key] = []
                        self.metrics[key].append(value)
                        
                gpu_memory = get_gpu_memory_usage()
                self.metrics['gpu_memory_usage'].append(gpu_memory)
                self.log_scalar('gpu_memory_usage', gpu_memory, self.global_step)
                
                if self.global_step % self.config.log_steps == 0:
                    self.log_stats(epoch, self.global_step, loss.item(), stats)
                    self.save_metrics()
                    self.plot_metrics()
                    print(f"GPU Memory Usage: {gpu_memory:.4f} GB")
                    print("Time per iteration: {:.4f} s".format(step_time))
        
            progress_bar.set_postfix({'loss': loss.item()})
        

        avg_loss = total_loss / len(self.train_dataloader)
        if self.is_main_process():
            print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")
                
        
    def generate_rollouts(self, batch):
        self.model_engine.eval()
        
        rollouts = []
        for i in range(0, batch['prompt_policy_input_ids'].size(0), self.config.rebel.rollout_batch_size):
            batch_slice = {k: v[i:i+self.config.rebel.rollout_batch_size] for k, v in batch.items()}
            rollout = self.rebel.collect_rollouts(batch_slice)
            rollouts.append(rollout)
        
        combined_rollouts = [torch.cat(r, dim=0) for r in zip(*rollouts)]
        
        self.model_engine.train()
        return combined_rollouts

    def compute_loss(self, rollouts):
        return self.rebel.compute_rebel_loss(rollouts)
    

