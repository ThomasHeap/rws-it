import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from typing import Dict, Any
from tqdm import tqdm
import wandb
from torch.utils.tensorboard import SummaryWriter
from .rws_it import RWSIT
from .dpo import DPO
from .rebel import REBEL

class Trainer:
    def __init__(self, config: Dict[str, Any], models: Dict, tokenizers: Dict, 
                 train_dataloader: DataLoader, val_dataloader: DataLoader, 
                 optimizer: torch.optim.Optimizer, accelerator):
        self.config = config
        self.models = models
        self.tokenizers = tokenizers
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.optimizer = optimizer
        self.accelerator = accelerator
        
        self.device = next(models['policy'].parameters()).device
        
        # Initialize the appropriate training method
        if config['method'] == 'rws_it':
            self.method = RWSIT(config, models, tokenizers)
        elif config['method'] == 'dpo':
            self.method = DPO(config, models, tokenizers)
        elif config['method'] == 'rebel':
            self.method = REBEL(config, models, tokenizers)
        else:
            raise ValueError(f"Unknown method: {config['method']}")
        
        # Set up learning rate scheduler
        self.lr_scheduler = get_linear_schedule_with_warmup(
            optimizer, 
            num_warmup_steps=config['warmup_steps'],
            num_training_steps=len(train_dataloader) * config['num_epochs']
        )
        
        # Initialize wandb if enabled
        self.use_wandb = config['wandb']['use_wandb']
        if self.use_wandb:
            wandb.init(project=config['wandb']['project'], config=config)
        
        # Initialize TensorBoard if enabled
        self.use_tensorboard = config['tensorboard']['use_tensorboard']
        if self.use_tensorboard:
            self.writer = SummaryWriter(log_dir=config['tensorboard']['log_dir'])
        
        self.global_step = 0
    
    def train(self):
        best_val_loss = float('inf')
        
        for epoch in range(self.config['num_epochs']):
            self.train_epoch(epoch)
            val_loss = self.validate()
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(f"best_model_epoch_{epoch}")
            
            self.save_checkpoint(f"model_epoch_{epoch}")
    
    def train_epoch(self, epoch):
        self.models['policy'].train()
        total_loss = 0
        
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}")
        for step, batch in enumerate(progress_bar):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            with self.accelerator.accumulate(self.models['policy']):
                loss, stats = self.method.train_step(batch)
                self.accelerator.backward(loss)
                
                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.models['policy'].parameters(), self.config['max_grad_norm'])
                
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()
            
            total_loss += loss.item()
            
            if step % self.config['log_interval'] == 0:
                self.log_stats(epoch, step, loss.item(), stats)
            
            if step % self.config['eval_interval'] == 0:
                self.generate_samples(batch)
            
            progress_bar.set_postfix({'loss': loss.item()})
            self.global_step += 1
        
        avg_loss = total_loss / len(self.train_dataloader)
        print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")
    
    def validate(self):
        self.models['policy'].eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Validating"):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                loss, _ = self.method.train_step(batch)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_dataloader)
        print(f"Validation loss: {avg_loss:.4f}")
        
        self.log_scalar('val_loss', avg_loss, self.global_step)
        
        return avg_loss
    
    def generate_samples(self, batch):
        self.models['policy'].eval()
        with torch.no_grad():
            input_ids = batch['prompt_policy_input_ids'][:1]  # Take just one sample
            generated = self.models['policy'].generate(
                input_ids, 
                max_new_tokens=self.config['task']['response_length'],
                num_beams=4,
                temperature=0.7,
                no_repeat_ngram_size=3,
                do_sample=True
            )
            generated_text = self.tokenizers['policy'].decode(generated[0], skip_special_tokens=True)
            print(f"Generated sample: {generated_text}")
            
            self.log_text('generated_sample', generated_text, self.global_step)
    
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
    
    def log_text(self, name, text, step):
        if self.use_wandb:
            wandb.log({name: text}, step=step)
        if self.use_tensorboard:
            self.writer.add_text(name, text, step)
    
    def save_checkpoint(self, name):
        checkpoint = {
            'policy_state_dict': self.models['policy'].state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }
        torch.save(checkpoint, f"{self.config['output_dir']}/{name}.pt")
        print(f"Checkpoint saved: {name}")
    
    def load_checkpoint(self, path):
        checkpoint = torch.load(path)
        self.models['policy'].load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Checkpoint loaded: {path}")
    
    def close(self):
        if self.use_tensorboard:
            self.writer.close()