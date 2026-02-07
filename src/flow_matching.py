"""
Flow Matching model for heterogeneous cellular responses to perturbations.
Based on Altos Lab's approach to gene expression inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
import numpy as np

from unet import CustomUNet


class FlowMatchingModel(nn.Module):
    """Flow matching generative model for gene expression dynamics."""
    
    def __init__(self,
                 gene_dim: int,
                 time_dim: int = 128,
                 hidden_dims: Optional[list] = None,
                 dropout: float = 0.1,
                 use_conditioning: bool = True,
                 condition_dim: int = 0):
        """
        Args:
            gene_dim: dimension of gene expression vectors
            time_dim: dimension of time embedding
            hidden_dims: list of hidden dimensions for U-Net
            dropout: dropout rate
            use_conditioning: whether to use condition vectors (perturbations)
            condition_dim: dimension of condition vectors
        """
        super().__init__()
        
        self.gene_dim = gene_dim
        self.time_dim = time_dim
        self.use_conditioning = use_conditioning
        self.condition_dim = condition_dim
        
        # For conditioning, we concatenate condition with gene expression
        input_dim = gene_dim + (condition_dim if use_conditioning else 0)
        
        self.unet = CustomUNet(
            input_dim=input_dim,
            time_dim=time_dim,
            hidden_dims=hidden_dims,
            dropout=dropout
        )
        
        # Velocity matching weight (optional)
        self.register_parameter('velocity_scale', 
                                nn.Parameter(torch.tensor(1.0)))
    
    def forward(self, x: torch.Tensor, t: torch.Tensor, 
                condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Predict velocity/drift for flow matching.
        
        Args:
            x: gene expression vectors (batch_size, gene_dim)
            t: time tensor (batch_size,)
            condition: optional condition vectors (batch_size, condition_dim)
        
        Returns:
            velocity vectors (batch_size, gene_dim)
        """
        if self.use_conditioning:
            if condition is None:
                raise ValueError("Condition required when use_conditioning=True")
            x_input = torch.cat([x, condition], dim=-1)
        else:
            x_input = x
        
        velocity = self.unet(x_input, t)
        
        if self.use_conditioning:
            # Extract only the gene expression component of velocity
            velocity = velocity[:, :self.gene_dim]
        
        return velocity * self.velocity_scale
    
    def compute_loss(self, x0: torch.Tensor, x1: torch.Tensor, 
                     t: Optional[torch.Tensor] = None,
                     condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute flow matching loss.
        
        Args:
            x0: source samples (batch_size, gene_dim)
            x1: target samples (batch_size, gene_dim)
            t: optional time tensor, will be sampled if not provided
            condition: optional condition for perturbations
        
        Returns:
            scalar loss
        """
        batch_size = x0.shape[0]
        device = x0.device
        
        # Sample time from uniform distribution
        if t is None:
            t = torch.rand(batch_size, device=device)
        
        # Interpolate between x0 and x1
        x_t = (1 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * x1
        
        # Ground truth velocity
        v_t = x1 - x0  # Time-normalized velocity
        
        # Predicted velocity
        v_pred = self.forward(x_t, t, condition)
        
        # Flow matching loss (MSE)
        loss = F.mse_loss(v_pred, v_t)
        
        return loss
    
    def sample(self, num_samples: int, 
               condition: Optional[torch.Tensor] = None,
               device: str = 'cpu',
               num_steps: int = 50,
               start_from_zero: bool = True) -> torch.Tensor:
        """
        Sample from the generative model using ODE integration.
        
        Args:
            num_samples: number of samples to generate
            condition: optional condition for guided generation
            device: device to use
            num_steps: number of integration steps
            start_from_zero: if True, start from zero mean Gaussian
        
        Returns:
            generated samples (num_samples, gene_dim)
        """
        self.eval()
        
        with torch.no_grad():
            if start_from_zero:
                x = torch.randn(num_samples, self.gene_dim, device=device)
            else:
                # Or start from random initialization in [-1, 1]
                x = 2 * torch.rand(num_samples, self.gene_dim, device=device) - 1
            
            # Expand condition if needed
            if condition is None and self.use_conditioning:
                condition = torch.zeros(num_samples, self.condition_dim, 
                                       device=device)
            elif condition is not None and condition.shape[0] == 1:
                condition = condition.expand(num_samples, -1)
            
            # ODE integration from t=0 to t=1
            dt = 1.0 / num_steps
            t_steps = torch.arange(0, 1.0, dt, device=device)
            
            for t_curr in t_steps:
                t_tensor = torch.full((num_samples,), t_curr, device=device)
                velocity = self.forward(x, t_tensor, condition)
                x = x + velocity * dt
        
        return x
    
    def interpolate(self, x0: torch.Tensor, x1: torch.Tensor,
                    num_steps: int = 10,
                    condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Interpolate between two gene expression states.
        
        Args:
            x0: source gene expression
            x1: target gene expression
            num_steps: number of interpolation steps
            condition: optional condition
        
        Returns:
            interpolated trajectory (num_steps, gene_dim)
        """
        self.eval()
        trajectory = [x0.cpu().numpy()]
        
        with torch.no_grad():
            x_current = x0.clone()
            
            for step in range(1, num_steps):
                t = step / num_steps
                t_tensor = torch.full((x0.shape[0],), t, device=x0.device)
                
                velocity = self.forward(x_current, t_tensor, condition)
                dt = 1 / num_steps
                x_current = x_current + velocity * dt
                
                trajectory.append(x_current.cpu().numpy())
        
        trajectory.append(x1.cpu().numpy())
        return np.array(trajectory)


class FlowMatchingWithPerturbation(nn.Module):
    """
    Extended Flow Matching model that explicitly models perturbation effects.
    """
    
    def __init__(self,
                 gene_dim: int,
                 num_perturbations: int,
                 time_dim: int = 128,
                 hidden_dims: Optional[list] = None,
                 dropout: float = 0.1):
        """
        Args:
            gene_dim: dimension of gene expression
            num_perturbations: number of different perturbations
            time_dim: time embedding dimension
            hidden_dims: hidden dimensions for U-Net
            dropout: dropout rate
        """
        super().__init__()
        
        self.gene_dim = gene_dim
        self.num_perturbations = num_perturbations
        
        # Perturbation embedding
        self.perturbation_embedding = nn.Embedding(
            num_perturbations, gene_dim // 4
        )
        
        # Flow matching model with condition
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
        """
        Args:
            x: gene expression (batch_size, gene_dim)
            t: time (batch_size,)
            perturbation_ids: perturbation indices (batch_size,)
        
        Returns:
            velocity (batch_size, gene_dim)
        """
        # Get perturbation embeddings
        pert_emb = self.perturbation_embedding(perturbation_ids)
        
        # Forward through flow model
        return self.flow_model.forward(x, t, condition=pert_emb)
    
    def compute_loss(self, x0: torch.Tensor, x1: torch.Tensor,
                     perturbation_ids: torch.Tensor,
                     t: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute loss for perturbation-specific flow matching.
        """
        batch_size = x0.shape[0]
        device = x0.device
        
        if t is None:
            t = torch.rand(batch_size, device=device)
        
        pert_emb = self.perturbation_embedding(perturbation_ids)
        
        return self.flow_model.compute_loss(x0, x1, t, condition=pert_emb)


if __name__ == "__main__":
    # Test the model
    device = 'cpu'
    batch_size = 16
    gene_dim = 1000
    
    # Test basic flow matching
    model = FlowMatchingModel(gene_dim=gene_dim)
    model = model.to(device)
    
    x0 = torch.randn(batch_size, gene_dim, device=device)
    x1 = torch.randn(batch_size, gene_dim, device=device)
    
    loss = model.compute_loss(x0, x1)
    print(f"Flow Matching Loss: {loss.item():.4f}")
    
    # Test sampling
    samples = model.sample(num_samples=8, device=device, num_steps=20)
    print(f"Generated samples shape: {samples.shape}")
    
    # Test perturbation model
    model_pert = FlowMatchingWithPerturbation(gene_dim=gene_dim, 
                                              num_perturbations=10)
    model_pert = model_pert.to(device)
    
    pert_ids = torch.randint(0, 10, (batch_size,), device=device)
    loss_pert = model_pert.compute_loss(x0, x1, pert_ids)
    print(f"Perturbation Flow Matching Loss: {loss_pert.item():.4f}")
