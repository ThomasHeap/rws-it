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
from .rebel import REBEL
import random
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from accelerate import Accelerator
import datetime
from pathlib import Path

class Trainer:
    def __init__(self, config: Dict[str, Any], models: Dict[str, torch.nn.Module], 
                 tokenizers: Dict[str, Any], train_dataloader, eval_dataloader, 
                 optimizer, lr_scheduler, accelerator: Accelerator):
        self.config = config
        self.models = models
        self.tokenizers = tokenizers
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator
        
        self.device = accelerator.device
        self.global_step = 0
        
        # Create time-stamped output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(config.output_dir) / f"run_{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save full config
        with open(self.output_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)
        
        self.use_wandb = config.wandb.use_wandb
        if self.use_wandb and accelerator.is_main_process:
            wandb.init(project=config.wandb.project, config=config, dir=str(self.output_dir))
        
        self.use_tensorboard = config.tensorboard.use_tensorboard
        if self.use_tensorboard and accelerator.is_main_process:
            self.writer = SummaryWriter(log_dir=self.output_dir / "tensorboard")
        
        self.log_dir = self.output_dir / "logs"
        if accelerator.is_main_process:
            self.log_dir.mkdir(exist_ok=True)
        
        self.metrics = {
            'train_loss': [],
            'time_per_iter': [],
            'eval_reward': []
        }
        self.start_time = time.time()

        # Initialize gold reward model and tokenizer as None
        self.gold_reward_model = None
        self.gold_reward_tokenizer = None

        # Prepare everything with accelerator
        self.models['policy'], self.optimizer, self.train_dataloader, self.eval_dataloader, self.lr_scheduler = accelerator.prepare(
            self.models['policy'], self.optimizer, self.train_dataloader, self.eval_dataloader, self.lr_scheduler
        )

        # Load gold reward model if keep_loaded is True
        if self.config.eval_keep_gold_model_loaded:
            self.load_gold_reward_model()

    def load_gold_reward_model(self):
        self.gold_reward_model = AutoModelForSequenceClassification.from_pretrained(self.config.gold_reward_model_id).to(self.device)
        self.gold_reward_tokenizer = AutoTokenizer.from_pretrained(self.config.gold_reward_model_id)
        self.gold_reward_model = self.accelerator.prepare(self.gold_reward_model)

    def unload_gold_reward_model(self):
        del self.gold_reward_model
        del self.gold_reward_tokenizer
        torch.cuda.empty_cache()
        self.gold_reward_model = None
        self.gold_reward_tokenizer = None

    def train(self):
            for epoch in range(self.config.num_epochs):
                self.train_epoch(epoch)
                self.save_checkpoint(f"checkpoint_epoch_{epoch}")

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
                eval_reward, eval_stats = self.evaluate()
                self.models['policy'].train()  # Set model back to training mode
                #save eval_reward to file
                # with open(f"{self.config.output_dir}/eval_rewards.txt", "a") as f:
                #     f.write(f"Step {self.global_step}: {eval_reward}\n")
                #     for key, value in eval_stats.items():
                #         f.write(f"{key}: {value}\n")
                #     f.write("\n")
                    
            if self.accelerator.is_main_process:
                self.metrics['time_per_iter'].append(step_time)
                self.metrics['train_loss'].append(loss.item())
                
                for key, value in stats.items():
                    if key not in self.metrics:
                        self.metrics[key] = []
                    self.metrics[key].append(value)
                
                if self.global_step % self.config.log_steps == 0:
                    self.log_stats(epoch, step, loss.item(), stats)
                    self.save_metrics()
                    self.plot_metrics()
            
            progress_bar.set_postfix({'loss': loss.item()})
            self.global_step += 1

            
                    
        avg_loss = total_loss / len(self.train_dataloader)
        self.accelerator.print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    def evaluate(self):
        self.models['policy'].eval()
        total_reward = 0
        eval_stats = {}
        
        # Load gold reward model if it's not kept loaded
        if not self.config.eval_keep_gold_model_loaded:
            self.load_gold_reward_model()
        
        # Subsample the evaluation dataset
        eval_subset = self.subsample_eval_data()
        
        print(eval_subset.batch_size)
        with torch.no_grad():
            for batch in tqdm(eval_subset, desc="Evaluating", disable=not self.accelerator.is_local_main_process):
                # Generate responses
                responses = self.generate_responses(batch)
                
                # Compute rewards
                rewards = self.compute_rewards(batch, responses)
                total_reward += rewards.sum().item()
                
                # Collect any additional statistics
                stats = self.collect_eval_stats(batch, responses, rewards)
                for key, value in stats.items():
                    if key not in eval_stats:
                        eval_stats[key] = []
                    eval_stats[key].extend(value)
        
        avg_reward = total_reward / len(eval_subset.dataset)
        self.accelerator.print(f"Average evaluation reward: {avg_reward:.4f}")
        
        if self.accelerator.is_main_process:
            self.log_scalar('eval_reward', avg_reward, self.global_step)
            self.metrics['eval_reward'].append(avg_reward)
            
            for key, values in eval_stats.items():
                avg_value = sum(values) / len(values)
                self.log_scalar(f'eval_{key}', avg_value, self.global_step)
        
        # Unload gold reward model if it's not kept loaded
        if not self.config.eval_keep_gold_model_loaded:
            self.unload_gold_reward_model()
        
        return avg_reward, eval_stats

    def subsample_eval_data(self):
        if hasattr(self.config, 'eval_subsample_size'):
            subsample_size = min(self.config.eval_subsample_size, len(self.eval_dataloader.dataset))
            indices = random.sample(range(len(self.eval_dataloader.dataset)), subsample_size)
            subset = torch.utils.data.Subset(self.eval_dataloader.dataset, indices)
            return torch.utils.data.DataLoader(subset, batch_size=self.config.eval_batch_size, collate_fn=self.eval_dataloader.collate_fn)
        else:
            return self.eval_dataloader

    def generate_responses(self, batch):
        self.models['policy'].eval()
        
        responses = self.models['policy'].generate(
            input_ids=batch['prompt_policy_input_ids'],
            attention_mask=batch['prompt_policy_attention_mask'],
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
        
        # Remove the prompt from the responses
        prompt_length = batch['prompt_policy_input_ids'].shape[1]
        responses = responses[:, prompt_length:]
        
        return responses

    def compute_rewards(self, batch, responses):
        # Prepare input for the reward model
        prompts = self.tokenizers['policy'].batch_decode(batch['prompt_policy_input_ids'], skip_special_tokens=True)
        responses_text = self.tokenizers['policy'].batch_decode(responses, skip_special_tokens=True)
        inputs = [f"{prompt} {response}" for prompt, response in zip(prompts, responses_text)]

        # Tokenize inputs
        inputs = self.gold_reward_tokenizer(inputs, return_tensors="pt", padding=True, truncation=True).to(self.device)

        # Compute rewards
        with torch.no_grad():
            rewards = self.gold_reward_model(**inputs).logits.squeeze(-1)

        return rewards

    def collect_eval_stats(self, batch, responses, rewards):
        # Default implementation, can be overridden by subclasses
        return {
            'response_length': responses.ne(self.tokenizers['policy'].pad_token_id).sum(1).tolist(),
            'reward': rewards.tolist()
        }

    def compute_loss(self, batch):
        raise NotImplementedError("Subclasses must implement compute_loss method")

    def log_stats(self, epoch, step, loss, stats):
        print(f"Epoch {epoch+1}, Step {step}, Loss: {loss:.4f}")
        self.log_scalar('train_loss', loss, self.global_step)
        for key, value in stats.items():
            self.log_scalar(key, value, self.global_step)

    def log_scalar(self, name, value, step):
        if self.use_wandb:
            wandb.log({name: value}, step=step)
        if self.use_tensorboard:
            self.writer.add_scalar(name, value, step)

    def save_metrics(self):
        with open(self.log_dir / 'metrics.json', 'w') as f:
            json.dump(self.metrics, f)

    def plot_metrics(self):
        n_metrics = len(self.metrics)
        n_cols = 3
        n_rows = (n_metrics + n_cols - 1) // n_cols
        
        fig, axs = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axs = axs.flatten()
        
        for i, (key, values) in enumerate(self.metrics.items()):
            axs[i].plot(values)
            axs[i].set_title(key)
            axs[i].set_xlabel('Steps')
            axs[i].set_ylabel('Value')
        
        # Remove any unused subplots
        for i in range(n_metrics, len(axs)):
            fig.delaxes(axs[i])
        
        plt.tight_layout()
        plt.savefig(self.log_dir / f'metrics_step_{self.global_step}.png')
        plt.close()

    def save_checkpoint(self, name):
        checkpoint = {
            'policy_state_dict': self.models['policy'].state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }
        torch.save(checkpoint, self.output_dir / f"{name}.pt")
        print(f"Checkpoint saved: {name}")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path)
        self.models['policy'].load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Checkpoint loaded: {path}")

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
                 optimizer, lr_scheduler, accelerator):
        super().__init__(config, models, tokenizers, train_dataloader, eval_dataloader, 
                         optimizer, lr_scheduler, accelerator)
        self.rwsit = RWSIT(config, models, tokenizers)

    def compute_loss(self, batch):
        loss, stats = self.rwsit.compute_loss(batch)
        return loss, {'reward': stats['mean_reward']}
    


class DPOTrainer(Trainer):
    def __init__(self, config: Dict[str, Any], models: Dict[str, torch.nn.Module], 
                 tokenizers: Dict[str, Any], train_dataloader, eval_dataloader, 
                 optimizer, lr_scheduler, accelerator):
        super().__init__(config, models, tokenizers, train_dataloader, eval_dataloader, 
                         optimizer, lr_scheduler, accelerator)
        self.dpo = DPO(config, models, tokenizers)

    def compute_loss(self, batch):
        return self.dpo.compute_loss(batch)


class REBELTrainer(Trainer):
    def __init__(self, config: Dict[str, Any], models: Dict[str, torch.nn.Module], 
                 tokenizers: Dict[str, Any], train_dataloader, eval_dataloader, 
                 optimizer, lr_scheduler, accelerator):
        super().__init__(config, models, tokenizers, train_dataloader, eval_dataloader, 
                         optimizer, lr_scheduler, accelerator)
        self.rebel = REBEL(config, models, tokenizers)

    def train_epoch(self, epoch):
        self.models['policy'].train()
        total_loss = 0
        
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}")
        for step, batch in enumerate(progress_bar):
            torch.cuda.synchronize()
            step_start_time = time.time()
            
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Generate rollouts
            rollouts = self.generate_rollouts(batch)
            
            # Perform multiple training steps on the collected rollouts
            for _ in range(self.config.rebel.noptepochs):
                with self.accelerator.accumulate(self.models['policy']):
                    loss, stats = self.compute_loss(rollouts)
                    self.accelerator.backward(loss)
                    
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.models['policy'].parameters(), self.config.max_grad_norm)
                    
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
            
            torch.cuda.synchronize()
            step_time = time.time() - step_start_time
            
            total_loss += loss.item()
            
            self.metrics['time_per_iter'].append(step_time)
            self.metrics['train_loss'].append(loss.item())
            
            for key, value in stats.items():
                if key not in self.metrics:
                    self.metrics[key] = []
                self.metrics[key].append(value)
            
            if self.global_step % self.config.log_steps == 0:
                self.log_stats(epoch, step, loss.item(), stats)
                self.save_metrics()
                self.plot_metrics()
            
            progress_bar.set_postfix({'loss': loss.item()})
            self.global_step += 1

            if self.config.rebel.use_kl_ctl:
                self.rebel.kl_ctl.update(stats['kl_coef'], self.config.batch_size)
        
        avg_loss = total_loss / len(self.train_dataloader)
        print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    @torch.no_grad()
    def generate_rollouts(self, batch):
        self.models['policy'].eval()
        
        rollouts = []
        for i in range(0, batch['prompt_policy_input_ids'].size(0), self.config.rebel.rollout_batch_size):
            batch_slice = {k: v[i:i+self.config.rebel.rollout_batch_size] for k, v in batch.items()}
            rollout = self.rebel.collect_rollouts(batch_slice)
            rollouts.append(rollout)
        
        # Combine rollouts
        combined_rollouts = [torch.cat(r, dim=0) for r in zip(*rollouts)]
        
        self.models['policy'].train()
        return combined_rollouts

    def compute_loss(self, rollouts):
        return self.rebel.compute_rebel_loss(rollouts)
    


