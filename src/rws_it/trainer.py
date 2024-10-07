import torch
from tqdm import tqdm
from typing import Dict, Any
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
from omegaconf import OmegaConf
from .utils import get_gpu_memory_usage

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
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(config.output_dir) / f"run_{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save full config
        with open(self.output_dir / "config.json", "w") as f:
            json.dump(OmegaConf.to_container(config, resolve=True), f, indent=2)
        
        
        self.log_dir = self.output_dir / "logs"
        if accelerator.is_main_process:
            self.log_dir.mkdir(exist_ok=True)
        
        self.metrics = {
            'train_loss': [],
            'time_per_iter': [],
            'eval_gold_reward': [],
            'eval_non_gold_reward': [],
            'gpu_memory_usage': []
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
        
        total_loss = 0
        
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}", disable=not self.accelerator.is_local_main_process)
        for step, batch in enumerate(progress_bar):
            self.models['policy'].train()
            # Check if gradient accumulation is enabled
            if self.config.use_gradient_accumulation:
                with self.accelerator.accumulate(self.models['policy']):
                    torch.cuda.synchronize()  # Synchronize before the step
                    step_start_time = time.time()
                    loss, stats = self.compute_loss(batch)
                    self.accelerator.backward(loss)
                    

                        
                    if self.global_step % self.config.gradient_accumulation_steps == 0:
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

                    
                if self.global_step % self.config.gradient_accumulation_steps == 0:
                    if self.accelerator.sync_gradients:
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
                self.evaluate()
                self.models['policy'].train()  # Set model back to training mode
                
                    
            if self.accelerator.is_main_process:
                self.metrics['time_per_iter'].append(step_time)
                self.metrics['train_loss'].append(loss.item())
                
                for key, value in stats.items():
                    if key not in self.metrics:
                        self.metrics[key] = []
                    self.metrics[key].append(value)
                
                
                # Log GPU memory usage
                gpu_memory = get_gpu_memory_usage()
                self.metrics['gpu_memory_usage'].append(gpu_memory)
                
                
                if self.global_step % self.config.eval_steps == 0:
                    self.save_metrics()
                    self.plot_metrics()
                    print(f"GPU Memory Usage: {gpu_memory:.4f} GB")
                    print("Time per iteration: {:.4f} s".format(step_time))
            
            progress_bar.set_postfix({'loss': loss.item()})
            self.global_step += 1

            
                    
        avg_loss = total_loss / len(self.train_dataloader)
        self.accelerator.print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    def evaluate(self):
        self.models['policy'].eval()
        total_gold_reward = 0
        total_non_gold_reward = 0
        
        # Load gold reward model if it's not kept loaded
        if not self.config.eval_keep_gold_model_loaded:
            self.load_gold_reward_model()
        
        # Subsample the evaluation dataset
        eval_subset = self.subsample_eval_data()
        
        with torch.no_grad():
            for batch in tqdm(eval_subset, desc="Evaluating", disable=not self.accelerator.is_local_main_process):
                # if method is rws-it or rebel generate num_samples responses
                responses = []
                
                #copy batch eval_num_samples times
                sample_batch = {k: v.repeat(self.config.eval_num_samples, 1) for k, v in batch.items()}
                # for _ in range(self.config.eval_num_samples):
                #     responses.append(self.generate_responses(batch))
                # responses = torch.cat(responses, dim=0)
                responses = self.generate_responses(sample_batch)

                
                gold_rewards, non_gold_rewards = self.compute_rewards(sample_batch, responses)
                
                # for each sample only keep the best response according to gold reward
                #reshape rewards to (num_samples, batch_size)
                gold_rewards = gold_rewards.view(self.config.eval_num_samples, self.config.eval_batch_size, -1)
                non_gold_rewards = non_gold_rewards.view(self.config.eval_num_samples, self.config.eval_batch_size, -1)
                
                #pick the best response for each sample according to non-gold reward
                best_idx = torch.argmax(non_gold_rewards, dim=0)
                gold_rewards = gold_rewards[best_idx, torch.arange(gold_rewards.size(1))]
                non_gold_rewards = non_gold_rewards[best_idx, torch.arange(non_gold_rewards.size(1))]
                
                total_gold_reward += gold_rewards.sum().item()
                total_non_gold_reward += non_gold_rewards.sum().item()
                
                # stats = self.collect_eval_stats(batch, responses, gold_rewards, non_gold_rewards)
                # for key, value in stats.items():
                #     if key not in eval_stats:
                #         eval_stats[key] = []
                #     eval_stats[key].extend(value)
        
        avg_gold_reward = total_gold_reward / len(eval_subset.dataset)
        avg_non_gold_reward = total_non_gold_reward / len(eval_subset.dataset)
        self.accelerator.print(f"Average evaluation gold reward: {avg_gold_reward:.4f}")
        self.accelerator.print(f"Average evaluation non-gold reward: {avg_non_gold_reward:.4f}")
        
        if self.accelerator.is_main_process:
            self.metrics['eval_gold_reward'].append(avg_gold_reward)
            self.metrics['eval_non_gold_reward'].append(avg_non_gold_reward)
            
        
        # Unload gold reward model if it's not kept loaded
        if not self.config.eval_keep_gold_model_loaded:
            self.unload_gold_reward_model()
            
        self.models['policy'].train()

    def subsample_eval_data(self):
        if hasattr(self.config, 'eval_subsample_size'):
            subsample_size = min(self.config.eval_subsample_size, len(self.eval_dataloader.dataset))
            indices = random.sample(range(len(self.eval_dataloader.dataset)), subsample_size)
            subset = torch.utils.data.Subset(self.eval_dataloader.dataset, indices)
            return torch.utils.data.DataLoader(subset, batch_size=self.config.eval_batch_size, collate_fn=self.eval_dataloader.collate_fn)
        else:
            return self.eval_dataloader

    def generate_responses(self, batch):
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
        prompts = self.tokenizers['policy'].batch_decode(batch['prompt_policy_input_ids'], skip_special_tokens=True)
        responses_text = self.tokenizers['policy'].batch_decode(responses, skip_special_tokens=True)
        inputs = [f"{prompt} {response}" for prompt, response in zip(prompts, responses_text)]

        inputs_gold = self.gold_reward_tokenizer(inputs, return_tensors="pt", padding=True, truncation=True).to(self.device)
        if 'reward' in self.tokenizers:
            inputs = self.tokenizers['reward'](inputs, return_tensors="pt", padding=True, truncation=True).to(self.device)

        with torch.no_grad():
            rewards_gold = self.gold_reward_model(**inputs_gold).logits.squeeze(-1)
            if 'reward' in self.tokenizers:
                rewards = self.models['reward'](**inputs).logits.squeeze(-1)
            else:
                rewards = torch.zeros_like(rewards_gold)

        return rewards_gold, rewards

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
    

    def save_metrics(self):
        with open(self.log_dir / 'metrics.json', 'w') as f:
            json.dump(self.metrics, f)

    def plot_metrics(self):
        metrics_to_plot = [
            'train_loss', 'eval_gold_reward', 'eval_non_gold_reward', 'learning_rate',
            'mean_reward', 'mean_score', 'mean_kl',
            'kl_coef', 'reward_std', 'score_std', 'kl_std', 'time_per_iter', 'chosen_rewards', 'rejected_rewards',
            'weight_entropy'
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
            ax.set_ylabel(f'{metric}')
            #rotate y_label
            plt.setp(ax.get_xticklabels(), rotation=90)

        for i in range(n_metrics, len(axs)):
            fig.delaxes(axs[i])

        # title with method
        fig.suptitle(self.config.method)
        plt.tight_layout()
        plt.savefig(f"{self.log_dir}/metrics_plot.png")
        plt.close()


    def plot_gpu_memory_usage(self, values):
            plt.figure(figsize=(10, 5))
            plt.plot(values)
            plt.title('GPU Memory Usage')
            plt.xlabel('Steps')
            plt.ylabel('Memory Usage (GB)')
            plt.savefig(self.log_dir / 'gpu_memory_usage.png')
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
        self.save_metrics()
        self.plot_metrics()

        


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
            self.models['policy'].train()
            torch.cuda.synchronize()
            step_start_time = time.time()
            
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Generate rollouts
            rollouts = self.generate_rollouts(batch)
            
            # Perform multiple training steps on the collected rollouts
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
                self.evaluate()

                self.models['policy'].train()
                
                
            if self.accelerator.is_main_process:
                self.metrics['train_loss'].append(loss.item())
                
                for key, value in stats.items():
                    if isinstance(value, (int, float)):
                        if key not in self.metrics:
                            self.metrics[key] = []
                        self.metrics[key].append(value)
                        
                gpu_memory = get_gpu_memory_usage()
                self.metrics['gpu_memory_usage'].append(gpu_memory)
                
                if self.global_step % self.config.eval_steps == 0:
                    self.save_metrics()
                    self.plot_metrics()
                    self.accelerator.print(f"GPU Memory Usage: {gpu_memory:.4f} GB")
                    self.accelerator.print("Time per iteration: {:.4f} s".format(step_time))
        
            progress_bar.set_postfix({'loss': loss.item()})
        

        avg_loss = total_loss / len(self.train_dataloader)
        if self.is_main_process():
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
    

