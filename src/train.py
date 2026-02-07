"""
Training script for flow matching model.
Includes pretraining on large datasets and fine-tuning on specific cell lines.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from pathlib import Path
import json
import time
from typing import Dict, Optional, Tuple, List
import numpy as np
from tqdm import tqdm
import logging

from flow_matching import FlowMatchingModel, FlowMatchingWithPerturbation
from data import GeneExpressionDataset, PerturbationPairDataset, create_dataloader

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingConfig:
    """Configuration for training."""
    
    def __init__(self,
                 gene_dim: int = 2000,
                 batch_size: int = 128,
                 learning_rate: float = 1e-3,
                 num_epochs: int = 10,
                 weight_decay: float = 1e-5,
                 grad_clip: float = 1.0,
                 warmup_steps: int = 1000,
                 save_interval: int = 5,
                 device: str = 'cpu'):
        self.gene_dim = gene_dim
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.warmup_steps = warmup_steps
        self.save_interval = save_interval
        self.device = device
    
    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items()}
    
    @staticmethod
    def from_dict(config_dict: Dict) -> 'TrainingConfig':
        return TrainingConfig(**config_dict)


class Trainer:
    """Trainer class for flow matching models."""
    
    def __init__(self,
                 model: nn.Module,
                 config: TrainingConfig,
                 checkpoint_dir: Optional[Path] = None):
        """
        Args:
            model: the model to train
            config: training configuration
            checkpoint_dir: directory to save checkpoints
        """
        self.model = model.to(config.device)
        self.config = config
        self.device = config.device
        
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else Path("./checkpoints")
        self.checkpoint_dir.mkdir(exist_ok=True, parents=True)
        
        # Optimizer with warmup
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.num_epochs
        )
        
        self.global_step = 0
        self.training_losses = []
        self.validation_losses = []
    
    def train_step(self, batch: Dict) -> torch.Tensor:
        """Single training step."""
        self.model.train()
        
        x0 = batch['x0'].to(self.device)
        x1 = batch['x1'].to(self.device)
        perturbation_id = batch.get('perturbation_id')
        
        # Warmup
        if self.global_step < self.config.warmup_steps:
            lr_scale = min(1.0, self.global_step / self.config.warmup_steps)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.config.learning_rate * lr_scale
        
        self.optimizer.zero_grad()
        
        # Forward pass
        if isinstance(self.model, FlowMatchingWithPerturbation):
            loss = self.model.compute_loss(x0, x1, perturbation_id)
        else:
            loss = self.model.compute_loss(x0, x1)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.grad_clip
            )
        
        self.optimizer.step()
        self.global_step += 1
        
        return loss.detach()
    
    def validate(self, val_loader: DataLoader) -> float:
        """Validation step."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                x0 = batch['x0'].to(self.device)
                x1 = batch['x1'].to(self.device)
                perturbation_id = batch.get('perturbation_id')
                
                if isinstance(self.model, FlowMatchingWithPerturbation):
                    loss = self.model.compute_loss(x0, x1, perturbation_id)
                else:
                    loss = self.model.compute_loss(x0, x1)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
    
    def train(self,
              train_loader: DataLoader,
              val_loader: Optional[DataLoader] = None,
              num_epochs: Optional[int] = None) -> Dict:
        """
        Train the model.
        
        Args:
            train_loader: training data loader
            val_loader: optional validation data loader
            num_epochs: number of epochs (uses config if not specified)
        
        Returns:
            training history
        """
        num_epochs = num_epochs or self.config.num_epochs
        history = {'train_loss': [], 'val_loss': [], 'learning_rate': []}
        
        logger.info(f"Starting training for {num_epochs} epochs")
        logger.info(f"Device: {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(num_epochs):
            # Training
            epoch_losses = []
            with tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}") as pbar:
                for batch in pbar:
                    loss = self.train_step(batch)
                    epoch_losses.append(loss.item())
                    pbar.set_postfix({'loss': loss.item():.4f})
            
            avg_train_loss = np.mean(epoch_losses)
            history['train_loss'].append(avg_train_loss)
            history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            # Validation
            if val_loader is not None:
                val_loss = self.validate(val_loader)
                history['val_loss'].append(val_loss)
                logger.info(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f}, val_loss={val_loss:.4f}")
            else:
                logger.info(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f}")
            
            # Learning rate schedule
            self.scheduler.step()
            
            # Save checkpoint
            if (epoch + 1) % self.config.save_interval == 0:
                self.save_checkpoint(epoch + 1)
        
        logger.info("Training completed!")
        return history
    
    def save_checkpoint(self, epoch: int):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / f"model_epoch_{epoch}.pt"
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config.to_dict(),
            'global_step': self.global_step,
        }, checkpoint_path)
        
        logger.info(f"Checkpoint saved to {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']
        
        logger.info(f"Checkpoint loaded from {checkpoint_path}")
    
    def save_history(self, history: Dict, save_path: str = "training_history.json"):
        """Save training history."""
        # Convert numpy arrays to lists for JSON serialization
        history_dict = {
            k: [float(v) for v in hist_list] if isinstance(hist_list, np.ndarray) else hist_list
            for k, hist_list in history.items()
        }
        
        with open(save_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        logger.info(f"History saved to {save_path}")


class PretrainingTrainer(Trainer):
    """Specialized trainer for pretraining on large datasets."""
    
    def train_with_multiple_datasets(self,
                                     train_loaders: List[DataLoader],
                                     val_loader: Optional[DataLoader] = None,
                                     num_epochs: Optional[int] = None) -> Dict:
        """
        Train on multiple datasets sequentially.
        
        Args:
            train_loaders: list of training data loaders
            val_loader: optional validation data loader
            num_epochs: number of epochs
        
        Returns:
            training history
        """
        num_epochs = num_epochs or self.config.num_epochs
        history = {'train_loss': [], 'val_loss': [], 'learning_rate': []}
        
        logger.info(f"Starting pretraining with {len(train_loaders)} datasets")
        
        for epoch in range(num_epochs):
            epoch_losses = []
            
            # Iterate through all train loaders
            for loader_idx, train_loader in enumerate(train_loaders):
                logger.info(f"Epoch {epoch+1}/{num_epochs}, Dataset {loader_idx+1}/{len(train_loaders)}")
                
                with tqdm(train_loader, desc=f"Dataset {loader_idx+1}") as pbar:
                    for batch in pbar:
                        loss = self.train_step(batch)
                        epoch_losses.append(loss.item())
                        pbar.set_postfix({'loss': loss.item():.4f})
            
            avg_train_loss = np.mean(epoch_losses)
            history['train_loss'].append(avg_train_loss)
            history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            # Validation
            if val_loader is not None:
                val_loss = self.validate(val_loader)
                history['val_loss'].append(val_loss)
            
            self.scheduler.step()
            
            # Save checkpoint
            if (epoch + 1) % self.config.save_interval == 0:
                self.save_checkpoint(epoch + 1)
        
        logger.info("Pretraining completed!")
        return history


def create_dummy_train_data(n_samples: int = 10000,
                           n_genes: int = 2000,
                           seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Create synthetic training data."""
    np.random.seed(seed)
    
    # Source distribution
    x0 = np.random.poisson(3, (n_samples, n_genes)).astype(np.float32)
    
    # Target distribution (with transformation)
    x1 = x0 + np.random.normal(0, 0.5, (n_samples, n_genes)).astype(np.float32)
    x1 = np.clip(x1, 0, None)
    
    return x0, x1


if __name__ == "__main__":
    # Test training
    print("Creating test data...")
    x0, x1 = create_dummy_train_data(n_samples=1000, n_genes=500)
    
    print("Creating dataset and dataloader...")
    dataset = PerturbationPairDataset(x0, x1)
    loader = create_dataloader(dataset, batch_size=32)
    
    print("Creating model...")
    model = FlowMatchingModel(gene_dim=500)
    
    print("Creating trainer...")
    config = TrainingConfig(
        gene_dim=500,
        batch_size=32,
        learning_rate=1e-3,
        num_epochs=2,
        device='cpu'
    )
    
    trainer = Trainer(model, config)
    
    print("Training...")
    history = trainer.train(loader, num_epochs=2)
    
    print("\nTraining completed!")
    print(f"Final loss: {history['train_loss'][-1]:.4f}")
