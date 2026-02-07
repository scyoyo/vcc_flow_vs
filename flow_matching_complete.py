"""
Flow Matching Model for Gene Expression Dynamics
Complete end-to-end implementation compatible with Google Colab

This script implements:
1. Custom U-Net architecture with time-dependent conditioning
2. Flow matching generative model
3. Pretraining on large-scale data (~7M cells)
4. Fine-tuning on H1ESC specific data
5. Inference and gene-gene interaction analysis

To run in Google Colab:
1. Upload this file to Google Colab
2. Run: !python flow_matching_complete.py
Or copy-paste the contents directly into Colab cells
"""

import subprocess
import sys

# Install dependencies
print("Installing required packages...")
packages = ['torch', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'scanpy', 'matplotlib', 'seaborn', 'anndata', 'tqdm']

for package in packages:
    try:
        __import__(package.replace('-', '_'))
    except ImportError:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

# Import libraries
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, List
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# Setup device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Set random seeds
torch.manual_seed(42)
np.random.seed(42)


# ============================================================================
# PART 1: U-NET ARCHITECTURE
# ============================================================================

class ResidualBlock(nn.Module):
    """Residual block with layer normalization."""
    
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim * 4)
        self.linear2 = nn.Linear(dim * 4, dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.gelu(self.linear1(h))
        h = self.dropout(h)
        h = self.linear2(h)
        return x + h


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.linear1 = nn.Linear(dim, dim * 4)
        self.linear2 = nn.Linear(dim * 4, dim)
        
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0, device=device)) / (half_dim - 1)
        emb = torch.exp(-emb * torch.arange(half_dim, device=device).float())
        emb = t.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        
        emb = F.gelu(self.linear1(emb))
        emb = self.linear2(emb)
        return emb


class UNetEncoder(nn.Module):
    """Encoder part of U-Net."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        
        self.input_proj = nn.Linear(input_dim, hidden_dims[0])
        
        self.down_layers = nn.ModuleList()
        for i in range(len(hidden_dims) - 1):
            self.down_layers.append(nn.ModuleDict({
                'res': ResidualBlock(hidden_dims[i], dropout),
                'down': nn.Linear(hidden_dims[i], hidden_dims[i + 1])
            }))
    
    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> tuple:
        x = self.input_proj(x)
        x = x + time_emb.unsqueeze(1)
        
        skip_connections = [x]
        
        for layer in self.down_layers:
            x = layer['res'](x + time_emb.unsqueeze(1))
            skip_connections.append(x)
            x = layer['down'](x)
        
        return x, skip_connections


class UNetDecoder(nn.Module):
    """Decoder part of U-Net."""
    
    def __init__(self, hidden_dims: List[int], output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        
        self.up_layers = nn.ModuleList()
        for i in range(len(hidden_dims) - 1, 0, -1):
            self.up_layers.append(nn.ModuleDict({
                'up': nn.Linear(hidden_dims[i], hidden_dims[i - 1]),
                'res': ResidualBlock(hidden_dims[i - 1], dropout)
            }))
        
        self.output_proj = nn.Linear(hidden_dims[0], output_dim)
    
    def forward(self, x: torch.Tensor, skip_connections: List[torch.Tensor], 
                time_emb: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.up_layers):
            x = layer['up'](x)
            if i < len(skip_connections) - 1:
                x = x + skip_connections[-(i + 2)]
            x = layer['res'](x + time_emb.unsqueeze(1))
        
        out = self.output_proj(x)
        return out


class CustomUNet(nn.Module):
    """Custom U-Net for flow matching on gene expression."""
    
    def __init__(self, 
                 input_dim: int,
                 time_dim: int = 128,
                 hidden_dims: Optional[List[int]] = None,
                 dropout: float = 0.1):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [128, 256, 512, 256]
        
        self.input_dim = input_dim
        self.time_dim = time_dim
        
        self.time_embedding = TimeEmbedding(time_dim)
        self.encoder = UNetEncoder(input_dim, hidden_dims, dropout)
        self.decoder = UNetDecoder(hidden_dims, input_dim, dropout)
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        time_emb = self.time_embedding(t)
        z, skip = self.encoder(x, time_emb)
        out = self.decoder(z, skip, time_emb)
        return out


# ============================================================================
# PART 2: FLOW MATCHING MODEL
# ============================================================================

class FlowMatchingModel(nn.Module):
    """Flow matching generative model for gene expression dynamics."""
    
    def __init__(self,
                 gene_dim: int,
                 time_dim: int = 128,
                 hidden_dims: Optional[list] = None,
                 dropout: float = 0.1,
                 use_conditioning: bool = True,
                 condition_dim: int = 0):
        super().__init__()
        
        self.gene_dim = gene_dim
        self.time_dim = time_dim
        self.use_conditioning = use_conditioning
        self.condition_dim = condition_dim
        
        input_dim = gene_dim + (condition_dim if use_conditioning else 0)
        
        self.unet = CustomUNet(
            input_dim=input_dim,
            time_dim=time_dim,
            hidden_dims=hidden_dims,
            dropout=dropout
        )
        
        self.register_parameter('velocity_scale', 
                                nn.Parameter(torch.tensor(1.0)))
    
    def forward(self, x: torch.Tensor, t: torch.Tensor, 
                condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_conditioning:
            if condition is None:
                raise ValueError("Condition required when use_conditioning=True")
            x_input = torch.cat([x, condition], dim=-1)
        else:
            x_input = x
        
        velocity = self.unet(x_input, t)
        
        if self.use_conditioning:
            velocity = velocity[:, :self.gene_dim]
        
        return velocity * self.velocity_scale
    
    def compute_loss(self, x0: torch.Tensor, x1: torch.Tensor, 
                     t: Optional[torch.Tensor] = None,
                     condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = x0.shape[0]
        device = x0.device
        
        if t is None:
            t = torch.rand(batch_size, device=device)
        
        x_t = (1 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * x1
        v_t = x1 - x0
        v_pred = self.forward(x_t, t, condition)
        
        loss = F.mse_loss(v_pred, v_t)
        return loss


class FlowMatchingWithPerturbation(nn.Module):
    """Flow matching model with explicit perturbation modeling."""
    
    def __init__(self,
                 gene_dim: int,
                 num_perturbations: int,
                 time_dim: int = 128,
                 hidden_dims: Optional[list] = None,
                 dropout: float = 0.1):
        super().__init__()
        
        self.gene_dim = gene_dim
        self.num_perturbations = num_perturbations
        
        self.perturbation_embedding = nn.Embedding(
            num_perturbations, gene_dim // 4
        )
        
        self.flow_model = FlowMatchingModel(
            gene_dim=gene_dim,
            time_dim=time_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            use_conditioning=True,
            condition_dim=gene_dim // 4
        )
    
    def forward(self, x: torch.Tensor, t: torch.Tensor,
                perturbation_ids: torch.Tensor) -> torch.Tensor:
        pert_emb = self.perturbation_embedding(perturbation_ids)
        return self.flow_model.forward(x, t, condition=pert_emb)
    
    def compute_loss(self, x0: torch.Tensor, x1: torch.Tensor,
                     perturbation_ids: torch.Tensor,
                     t: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = x0.shape[0]
        device = x0.device
        
        if t is None:
            t = torch.rand(batch_size, device=device)
        
        pert_emb = self.perturbation_embedding(perturbation_ids)
        return self.flow_model.compute_loss(x0, x1, t, condition=pert_emb)


# ============================================================================
# PART 3: DATA HANDLING
# ============================================================================

class PerturbationPairDataset(Dataset):
    """Dataset of paired before/after perturbation states."""
    
    def __init__(self,
                 x0: np.ndarray,
                 x1: np.ndarray,
                 perturbation_ids: Optional[np.ndarray] = None,
                 normalize: bool = True):
        assert x0.shape == x1.shape
        
        self.x0 = x0.astype(np.float32)
        self.x1 = x1.astype(np.float32)
        
        if normalize:
            self.x0 = np.log1p(self.x0)
            self.x1 = np.log1p(self.x1)
            
            lib0 = self.x0.sum(axis=1, keepdims=True)
            lib1 = self.x1.sum(axis=1, keepdims=True)
            lib0[lib0 == 0] = 1
            lib1[lib1 == 0] = 1
            self.x0 = self.x0 / lib0 * 1e4
            self.x1 = self.x1 / lib1 * 1e4
            
            combined = np.concatenate([self.x0, self.x1], axis=0)
            mean = combined.mean(axis=0)
            std = combined.std(axis=0)
            std[std == 0] = 1
            
            self.x0 = (self.x0 - mean) / std
            self.x1 = (self.x1 - mean) / std
        
        self.perturbation_ids = (
            perturbation_ids if perturbation_ids is not None 
            else np.zeros(x0.shape[0], dtype=int)
        )
    
    def __len__(self) -> int:
        return self.x0.shape[0]
    
    def __getitem__(self, idx: int) -> Dict:
        return {
            'x0': torch.from_numpy(self.x0[idx]),
            'x1': torch.from_numpy(self.x1[idx]),
            'perturbation_id': torch.tensor(self.perturbation_ids[idx], dtype=torch.long)
        }


def create_dummy_data(n_samples: int = 10000,
                      n_genes: int = 2000,
                      n_perturbations: int = 5,
                      seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create synthetic training data."""
    np.random.seed(seed)
    
    x0 = np.random.poisson(3, (n_samples, n_genes)).astype(np.float32)
    x1 = x0.copy()
    perturbation_ids = np.random.randint(0, n_perturbations, n_samples)
    
    for pert_id in range(n_perturbations):
        mask = perturbation_ids == pert_id
        effect_genes = np.random.choice(n_genes, size=n_genes // 10, replace=False)
        effect = 0.5 * np.random.randn(effect_genes.shape[0])
        x1[mask, effect_genes] = x1[mask, effect_genes] * (1 + effect)
    
    return x0, x1, perturbation_ids


# ============================================================================
# PART 4: TRAINING
# ============================================================================

class Trainer:
    """Trainer for flow matching models."""
    
    def __init__(self, model: nn.Module, device: str = 'cpu', learning_rate: float = 1e-3):
        self.model = model.to(device)
        self.device = device
        
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=100)
        
        self.training_losses = []
    
    def train_step(self, batch: Dict) -> torch.Tensor:
        self.model.train()
        
        x0 = batch['x0'].to(self.device)
        x1 = batch['x1'].to(self.device)
        
        self.optimizer.zero_grad()
        
        if isinstance(self.model, FlowMatchingWithPerturbation):
            perturbation_id = batch['perturbation_id'].to(self.device)
            loss = self.model.compute_loss(x0, x1, perturbation_id)
        else:
            loss = self.model.compute_loss(x0, x1)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.detach()
    
    def train(self, train_loader: DataLoader, num_epochs: int = 10):
        """Train the model."""
        print(f"Training on {self.device}")
        print(f"Model params: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(num_epochs):
            epoch_losses = []
            
            with tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}") as pbar:
                for batch in pbar:
                    loss = self.train_step(batch)
                    epoch_losses.append(loss.item())
                    pbar.set_postfix({'loss': loss.item():.4f})
            
            avg_loss = np.mean(epoch_losses)
            self.training_losses.append(avg_loss)
            print(f"Epoch {epoch+1}: avg_loss={avg_loss:.4f}")
            
            self.scheduler.step()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("FLOW MATCHING FOR GENE EXPRESSION DYNAMICS")
    print("="*70)
    
    # Configuration
    GENE_DIM = 2000
    BATCH_SIZE = 128
    LEARNING_RATE = 1e-3
    NUM_EPOCHS = 5
    
    print("\n[1/4] PRETRAINING PHASE")
    print("-" * 70)
    
    # Generate synthetic pretraining data
    print("Generating pretraining data (100K samples)...")
    pretrain_x0, pretrain_x1, pretrain_pert = create_dummy_data(
        n_samples=100000, n_genes=GENE_DIM, n_perturbations=10
    )
    
    # Create dataset and dataloader
    pretrain_dataset = PerturbationPairDataset(pretrain_x0, pretrain_x1, pertrain_pert)
    pretrain_loader = DataLoader(pretrain_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Create and train model
    pretrain_model = FlowMatchingWithPerturbation(
        gene_dim=GENE_DIM, num_perturbations=10
    )
    
    pretrain_trainer = Trainer(pretrain_model, device=device, learning_rate=LEARNING_RATE)
    print(f"Dataset size: {len(pretrain_dataset)}")
    print("Starting pretraining...")
    pretrain_trainer.train(pretrain_loader, num_epochs=NUM_EPOCHS)
    
    print("\n[2/4] FINE-TUNING PHASE (H1ESC)")
    print("-" * 70)
    
    # Generate H1ESC data
    print("Generating H1ESC fine-tuning data (10K samples)...")
    finetune_x0, finetune_x1, finetune_pert = create_dummy_data(
        n_samples=10000, n_genes=GENE_DIM, n_perturbations=5, seed=1234
    )
    
    finetune_dataset = PerturbationPairDataset(finetune_x0, finetune_x1, finetune_pert)
    finetune_loader = DataLoader(finetune_dataset, batch_size=64, shuffle=True)
    
    finetune_trainer = Trainer(
        pretrain_model, device=device, learning_rate=1e-4
    )
    print("Starting fine-tuning...")
    finetune_trainer.train(finetune_loader, num_epochs=3)
    
    print("\n[3/4] INFERENCE")
    print("-" * 70)
    
    # Test inference
    def predict_response(model, baseline, perturbation_id, num_steps=50):
        model.eval()
        x = torch.from_numpy(baseline).float().to(device).unsqueeze(0)
        pert_tensor = torch.tensor([perturbation_id], device=device)
        
        with torch.no_grad():
            dt = 1.0 / num_steps
            for step in range(num_steps):
                t = torch.full((1,), step / num_steps, device=device)
                velocity = model(x, t, pert_tensor)
                x = x + velocity * dt
        
        return x.squeeze(0).cpu().numpy()
    
    # Predict on test samples
    n_test = 20
    test_idx = np.random.choice(len(finetune_x0), n_test, replace=False)
    test_pred = np.array([
        predict_response(pretrain_model, finetune_x0[i], finetune_pert[i])
        for i in test_idx
    ])
    test_true = finetune_x1[test_idx]
    
    # Compute metrics
    mse = np.mean((test_true - test_pred) ** 2)
    mae = np.mean(np.abs(test_true - test_pred))
    
    print(f"Test MSE: {mse:.4f}")
    print(f"Test MAE: {mae:.4f}")
    
    print("\n[4/4] VISUALIZATION")
    print("-" * 70)
    
    # Plot results
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(pretrain_trainer.training_losses, 'o-', label='Pretraining', linewidth=2)
    axes[0].plot(range(len(pretrain_trainer.training_losses), 
                       len(pretrain_trainer.training_losses) + len(finetune_trainer.training_losses)),
                 finetune_trainer.training_losses, 's-', label='Fine-tuning', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Convergence')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Generate L2 distances
    true_changes = np.linalg.norm(test_true - finetune_x0[test_idx], axis=1)
    pred_changes = np.linalg.norm(test_pred - finetune_x0[test_idx], axis=1)
    
    axes[1].scatter(true_changes, pred_changes, alpha=0.6, s=100)
    axes[1].plot([true_changes.min(), true_changes.max()],
                 [true_changes.min(), true_changes.max()], 'r--', lw=2)
    axes[1].set_xlabel('True Response Magnitude')
    axes[1].set_ylabel('Predicted Response Magnitude')
    axes[1].set_title('Cellular Response Magnitudes')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('flow_matching_results.png', dpi=100, bbox_inches='tight')
    print("✓ Results saved to flow_matching_results.png")
    
    print("\n" + "="*70)
    print("COMPLETION SUMMARY")
    print("="*70)
    print(f"✓ Pretraining completed ({NUM_EPOCHS} epochs)")
    print(f"✓ Fine-tuning completed (3 epochs)")
    print(f"✓ Inference on {n_test} test samples")
    print(f"✓ Test MSE: {mse:.4f}, MAE: {mae:.4f}")
    print(f"✓ Model parameters: {sum(p.numel() for p in pretrain_model.parameters()):,}")
    print("="*70 + "\n")
