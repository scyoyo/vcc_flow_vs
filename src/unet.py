"""
U-Net architecture for flow matching in gene expression space.
Customized U-Net for processing gene expression vectors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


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
        """
        Args:
            t: time tensor of shape (batch_size,)
        Returns:
            time embedding of shape (batch_size, dim)
        """
        # Create sinusoidal embeddings
        device = t.device
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0, device=device)) / (half_dim - 1)
        emb = torch.exp(-emb * torch.arange(half_dim, device=device).float())
        emb = t.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        
        # Project through MLPs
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
        """
        Args:
            x: input tensor of shape (batch_size, input_dim)
            time_emb: time embedding of shape (batch_size, time_dim)
        Returns:
            output, skip_connections
        """
        x = self.input_proj(x)
        x = x + time_emb.unsqueeze(1)  # Add time embedding
        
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
        """
        Args:
            x: latent tensor
            skip_connections: list of skip connection tensors
            time_emb: time embedding
        Returns:
            output tensor of shape (batch_size, output_dim)
        """
        for i, layer in enumerate(self.up_layers):
            x = layer['up'](x)
            # Add skip connection
            if i < len(skip_connections) - 1:
                x = x + skip_connections[-(i + 2)]
            x = layer['res'](x + time_emb.unsqueeze(1))
        
        # Final projection
        out = self.output_proj(x)
        return out


class CustomUNet(nn.Module):
    """Custom U-Net for flow matching on gene expression."""
    
    def __init__(self, 
                 input_dim: int,
                 time_dim: int = 128,
                 hidden_dims: Optional[List[int]] = None,
                 dropout: float = 0.1):
        """
        Args:
            input_dim: dimension of gene expression vectors
            time_dim: dimension of time embedding
            hidden_dims: list of hidden dimensions for encoder/decoder
            dropout: dropout rate
        """
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [128, 256, 512, 256]
        
        self.input_dim = input_dim
        self.time_dim = time_dim
        
        self.time_embedding = TimeEmbedding(time_dim)
        self.encoder = UNetEncoder(input_dim, hidden_dims, dropout)
        self.decoder = UNetDecoder(hidden_dims, input_dim, dropout)
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: gene expression vectors (batch_size, input_dim)
            t: time tensor (batch_size,)
        Returns:
            velocity/drift vectors (batch_size, input_dim)
        """
        time_emb = self.time_embedding(t)
        
        # Encoder
        z, skip = self.encoder(x, time_emb)
        
        # Decoder
        out = self.decoder(z, skip, time_emb)
        
        return out


if __name__ == "__main__":
    # Test the model
    batch_size = 32
    gene_dim = 1000
    
    model = CustomUNet(input_dim=gene_dim, time_dim=128)
    x = torch.randn(batch_size, gene_dim)
    t = torch.rand(batch_size)
    
    output = model(x, t)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
