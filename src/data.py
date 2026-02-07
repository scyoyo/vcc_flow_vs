"""
Data processing and loading utilities for single-cell gene expression data.
Handles loading, normalization, and perturbation data preparation.
"""

import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional, Dict, List, Union
import scanpy as sc
import warnings

warnings.filterwarnings('ignore')


class GeneExpressionDataset(Dataset):
    """
    Single-cell gene expression dataset with optional perturbation annotations.
    """
    
    def __init__(self, 
                 expression: np.ndarray,
                 perturbations: Optional[np.ndarray] = None,
                 gene_names: Optional[list] = None,
                 perturbation_names: Optional[dict] = None,
                 log_transform: bool = True,
                 normalize: bool = True):
        """
        Args:
            expression: gene expression matrix (n_cells, n_genes)
            perturbations: perturbation indices (n_cells,)
            gene_names: list of gene names
            perturbation_names: mapping from perturbation name to index
            log_transform: apply log1p transformation
            normalize: apply library size normalization
        """
        self.expression = expression.astype(np.float32)
        self.n_cells, self.n_genes = self.expression.shape
        
        # Preprocessing
        if log_transform:
            self.expression = np.log1p(self.expression)
        
        if normalize:
            # Library size normalization
            lib_size = self.expression.sum(axis=1, keepdims=True)
            lib_size[lib_size == 0] = 1
            self.expression = self.expression / lib_size * 1e4
        
        # Z-score normalization
        self.expression_mean = self.expression.mean(axis=0)
        self.expression_std = self.expression.std(axis=0)
        self.expression_std[self.expression_std == 0] = 1
        
        self.expression_normalized = (
            (self.expression - self.expression_mean) / self.expression_std
        )
        
        self.perturbations = (
            perturbations if perturbations is not None else np.zeros(self.n_cells, dtype=int)
        )
        self.gene_names = gene_names if gene_names is not None else [f"Gene_{i}" for i in range(self.n_genes)]
        self.perturbation_names = perturbation_names or {}
    
    def __len__(self) -> int:
        return self.n_cells
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            'expression': torch.from_numpy(self.expression_normalized[idx]),
            'perturbation': torch.tensor(self.perturbations[idx], dtype=torch.long),
            'gene_names': self.gene_names
        }
    
    def get_batch_by_perturbation(self, pert_id: int) -> 'GeneExpressionDataset':
        """Get a subset of the dataset for a specific perturbation."""
        mask = self.perturbations == pert_id
        return GeneExpressionDataset(
            expression=self.expression[mask],
            perturbations=self.perturbations[mask],
            gene_names=self.gene_names,
            perturbation_names=self.perturbation_names,
            log_transform=False,
            normalize=False
        )


class PerturbationPairDataset(Dataset):
    """
    Dataset of paired before/after perturbation states for supervised learning.
    """
    
    def __init__(self,
                 x0: np.ndarray,  # Baseline/control
                 x1: np.ndarray,  # After perturbation
                 perturbation_ids: Optional[np.ndarray] = None,
                 normalize: bool = True):
        """
        Args:
            x0: baseline expression (n_pairs, n_genes)
            x1: perturbed expression (n_pairs, n_genes)
            perturbation_ids: perturbation indices (n_pairs,)
            normalize: normalize before pairing
        """
        assert x0.shape == x1.shape
        
        self.x0 = x0.astype(np.float32)
        self.x1 = x1.astype(np.float32)
        self.n_pairs = x0.shape[0]
        self.n_genes = x0.shape[1]
        
        if normalize:
            # Log transform
            self.x0 = np.log1p(self.x0)
            self.x1 = np.log1p(self.x1)
            
            # Library size norm
            lib0 = self.x0.sum(axis=1, keepdims=True)
            lib1 = self.x1.sum(axis=1, keepdims=True)
            lib0[lib0 == 0] = 1
            lib1[lib1 == 0] = 1
            self.x0 = self.x0 / lib0 * 1e4
            self.x1 = self.x1 / lib1 * 1e4
            
            # Z-score norm on combined data
            combined = np.concatenate([self.x0, self.x1], axis=0)
            mean = combined.mean(axis=0)
            std = combined.std(axis=0)
            std[std == 0] = 1
            
            self.x0 = (self.x0 - mean) / std
            self.x1 = (self.x1 - mean) / std
        
        self.perturbation_ids = (
            perturbation_ids if perturbation_ids is not None 
            else np.zeros(self.n_pairs, dtype=int)
        )
    
    def __len__(self) -> int:
        return self.n_pairs
    
    def __getitem__(self, idx: int) -> Dict:
        return {
            'x0': torch.from_numpy(self.x0[idx]),
            'x1': torch.from_numpy(self.x1[idx]),
            'perturbation_id': torch.tensor(self.perturbation_ids[idx], dtype=torch.long)
        }


class DataProcessor:
    """
    Utilities for processing and preparing single-cell and perturbation data.
    """
    
    @staticmethod
    def load_h5ad(filepath: str) -> sc.AnnData:
        """Load AnnData object from h5ad file."""
        return sc.read_h5ad(filepath)
    
    @staticmethod
    def load_csv(filepath: str, 
                 gene_names_col: int = 0,
                 cell_names_col: Optional[int] = None) -> Tuple[np.ndarray, list, list]:
        """
        Load gene expression from CSV.
        
        Returns:
            expression: gene expression matrix
            gene_names: list of gene names
            cell_names: list of cell names
        """
        df = pd.read_csv(filepath, index_col=gene_names_col)
        
        gene_names = df.index.tolist()
        cell_names = df.columns.tolist()
        expression = df.values
        
        return expression, gene_names, cell_names
    
    @staticmethod
    def highly_variable_genes(expression: np.ndarray,
                              n_genes: int = 2000) -> Tuple[np.ndarray, list]:
        """
        Select highly variable genes.
        
        Args:
            expression: expression matrix (n_cells, n_genes)
            n_genes: number of genes to select
        
        Returns:
            filtered_expression: (n_cells, n_genes)
            selected_indices: indices of selected genes
        """
        # Calculate mean and variance for each gene
        means = expression.mean(axis=0)
        vars = expression.var(axis=0)
        
        # Dispersion = variance / mean
        dispersions = vars / (means + 1e-6)
        
        # Select top genes by dispersion
        top_indices = np.argsort(dispersions)[-n_genes:]
        
        return expression[:, top_indices], top_indices
    
    @staticmethod
    def create_random_pairs(control_data: np.ndarray,
                           treated_data: np.ndarray,
                           n_pairs: int,
                           random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create random paired samples from control and treated data.
        
        Args:
            control_data: baseline expression (n_control, n_genes)
            treated_data: treated expression (n_treated, n_genes)
            n_pairs: number of pairs to create
            random_state: random seed
        
        Returns:
            x0: paired baseline (n_pairs, n_genes)
            x1: paired treated (n_pairs, n_genes)
        """
        np.random.seed(random_state)
        
        n_control = control_data.shape[0]
        n_treated = treated_data.shape[0]
        
        control_indices = np.random.choice(n_control, size=n_pairs, replace=True)
        treated_indices = np.random.choice(n_treated, size=n_pairs, replace=True)
        
        x0 = control_data[control_indices]
        x1 = treated_data[treated_indices]
        
        return x0, x1
    
    @staticmethod
    def match_genes(expr1: np.ndarray, genes1: list,
                   expr2: np.ndarray, genes2: list) -> Tuple[np.ndarray, np.ndarray]:
        """
        Match and align genes between two datasets.
        
        Args:
            expr1: expression matrix (n_cells1, n_genes1)
            genes1: gene names for dataset 1
            expr2: expression matrix (n_cells2, n_genes2)
            genes2: gene names for dataset 2
        
        Returns:
            expr1_matched: matched expression
            expr2_matched: matched expression
        """
        common_genes = list(set(genes1) & set(genes2))
        
        idx1 = [genes1.index(g) for g in common_genes]
        idx2 = [genes2.index(g) for g in common_genes]
        
        return expr1[:, idx1], expr2[:, idx2]


def create_dataloader(dataset: Dataset,
                      batch_size: int = 32,
                      shuffle: bool = True,
                      num_workers: int = 0) -> DataLoader:
    """Create a DataLoader from a dataset."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )


# Helper function to create dummy data for testing
def create_dummy_data(n_cells: int = 10000,
                      n_genes: int = 2000,
                      n_perturbations: int = 5,
                      seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Create synthetic gene expression data for testing."""
    np.random.seed(seed)
    
    # Create base expression with Poisson-like distribution
    expression = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    
    # Add perturbation effects
    perturbations = np.random.randint(0, n_perturbations, n_cells)
    
    for pert_id in range(n_perturbations):
        mask = perturbations == pert_id
        # Add effect to a subset of genes
        effect_genes = np.random.choice(n_genes, size=n_genes // 10, replace=False)
        expression[mask, effect_genes] *= (1 + 0.5 * np.random.randn(effect_genes.shape[0]))
    
    expression = np.clip(expression, 0, None)
    
    return expression, perturbations


if __name__ == "__main__":
    # Test data creation
    print("Creating dummy data...")
    expr, pert_ids = create_dummy_data(n_cells=1000, n_genes=500, n_perturbations=3)
    print(f"Expression shape: {expr.shape}")
    print(f"Perturbations: {np.unique(pert_ids)}")
    
    # Test dataset
    print("\nCreating dataset...")
    dataset = GeneExpressionDataset(expr, pert_ids)
    print(f"Dataset size: {len(dataset)}")
    print(f"Sample: {dataset[0]['expression'].shape}")
    
    # Test dataloader
    print("\nCreating dataloader...")
    loader = create_dataloader(dataset, batch_size=32)
    batch = next(iter(loader))
    print(f"Batch expression shape: {batch['expression'].shape}")
