"""
Inference and evaluation utilities for flow matching models.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, List
from pathlib import Path
from sklearn.metrics import mean_squared_error, cosine_similarity
from scipy.spatial.distance import euclidean
import logging

logger = logging.getLogger(__name__)


class FlowMatchingInference:
    """Inference utilities for flow matching models."""
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Args:
            model: trained flow matching model
            device: device to use for inference
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def predict_dynamics(self, 
                        x0: np.ndarray,
                        num_steps: int = 50,
                        condition: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Predict cellular response trajectory.
        
        Args:
            x0: initial gene expression (n_samples, n_genes)
            num_steps: number of ODE integration steps
            condition: optional perturbation condition
        
        Returns:
            final state after evolution (n_samples, n_genes)
        """
        x0_tensor = torch.from_numpy(x0).float().to(self.device)
        
        if condition is not None:
            condition_tensor = torch.from_numpy(condition).float().to(self.device)
        else:
            condition_tensor = None
        
        with torch.no_grad():
            # ODE integration
            x = x0_tensor.clone()
            dt = 1.0 / num_steps
            
            for step in range(num_steps):
                t = torch.full((x.shape[0],), step / num_steps, device=self.device)
                
                if hasattr(self.model, 'flow_model'):
                    velocity = self.model.flow_model.forward(x, t, condition_tensor)
                else:
                    velocity = self.model.forward(x, t, condition_tensor)
                
                x = x + velocity * dt
        
        return x.cpu().numpy()
    
    def generate_samples(self,
                        num_samples: int,
                        num_steps: int = 50,
                        condition: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Generate new samples from the model.
        
        Args:
            num_samples: number of samples to generate
            num_steps: number of ODE steps
            condition: optional condition
        
        Returns:
            generated samples (num_samples, n_genes)
        """
        if hasattr(self.model, 'flow_model'):
            samples = self.model.flow_model.sample(
                num_samples=num_samples,
                condition=condition,
                device=self.device,
                num_steps=num_steps
            )
        else:
            samples = self.model.sample(
                num_samples=num_samples,
                condition=condition,
                device=self.device,
                num_steps=num_steps
            )
        
        return samples
    
    def interpolate_states(self,
                          x0: np.ndarray,
                          x1: np.ndarray,
                          num_steps: int = 10,
                          condition: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Interpolate between two expression states.
        
        Args:
            x0: source expression (n_cells, n_genes)
            x1: target expression (n_cells, n_genes)
            num_steps: number of interpolation steps
            condition: optional condition
        
        Returns:
            trajectory (num_steps, n_cells, n_genes) or (num_steps, n_genes) if single cell
        """
        x0_tensor = torch.from_numpy(x0).float().to(self.device)
        x1_tensor = torch.from_numpy(x1).float().to(self.device)
        
        if condition is not None:
            condition_tensor = torch.from_numpy(condition).float().to(self.device)
        else:
            condition_tensor = None
        
        with torch.no_grad():
            trajectory = []
            x = x0_tensor.clone()
            dt = 1.0 / num_steps
            
            for step in range(num_steps):
                trajectory.append(x.cpu().numpy())
                t = torch.full((x.shape[0],), step / num_steps, device=self.device)
                
                if hasattr(self.model, 'flow_model'):
                    velocity = self.model.flow_model.forward(x, t, condition_tensor)
                else:
                    velocity = self.model.forward(x, t, condition_tensor)
                
                x = x + velocity * dt
            
            trajectory.append(x1_tensor.cpu().numpy())
        
        return np.array(trajectory)


class PerformanceEvaluator:
    """Evaluate model performance on various metrics."""
    
    @staticmethod
    def correlation_distance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute correlation-based distance between predictions and ground truth.
        
        Args:
            y_true: ground truth (n_samples, n_genes)
            y_pred: predictions (n_samples, n_genes)
        
        Returns:
            correlation distance (0-1, where 0 is perfect)
        """
        correlations = []
        for i in range(y_true.shape[0]):
            corr = np.corrcoef(y_true[i], y_pred[i])[0, 1]
            if not np.isnan(corr):
                correlations.append(corr)
        
        avg_corr = np.mean(correlations)
        return 1 - avg_corr  # Convert to distance
    
    @staticmethod
    def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute mean squared error."""
        return mean_squared_error(y_true, y_pred)
    
    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute mean absolute error."""
        return np.mean(np.abs(y_true - y_pred))
    
    @staticmethod
    def cosine_distance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute average cosine distance."""
        distances = []
        for i in range(y_true.shape[0]):
            dist = 1 - cosine_similarity([y_true[i]], [y_pred[i]])[0, 0]
            distances.append(dist)
        return np.mean(distances)
    
    @staticmethod
    def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Compute multiple evaluation metrics.
        
        Args:
            y_true: ground truth
            y_pred: predictions
        
        Returns:
            dictionary of metrics
        """
        return {
            'mse': PerformanceEvaluator.mse(y_true, y_pred),
            'mae': PerformanceEvaluator.mae(y_true, y_pred),
            'cosine_distance': PerformanceEvaluator.cosine_distance(y_true, y_pred),
            'correlation_distance': PerformanceEvaluator.correlation_distance(y_true, y_pred),
        }


class GeneInteractionAnalyzer:
    """Analyze learned gene-gene interactions."""
    
    @staticmethod
    def compute_interaction_matrix(model: nn.Module,
                                   expression: np.ndarray,
                                   perturbation_genes: List[str],
                                   num_samples: int = 100) -> np.ndarray:
        """
        Estimate gene-gene interaction matrices by perturbing each gene.
        
        Args:
            model: trained flow matching model
            expression: base expression (n_genes,)
            perturbation_genes: list of gene names to perturb
            num_samples: number of perturbations per gene
        
        Returns:
            interaction matrix (n_genes, n_genes)
        """
        n_genes = expression.shape[0]
        interaction_matrix = np.zeros((n_genes, n_genes))
        
        device = next(model.parameters()).device
        
        for gene_idx, gene_name in enumerate(perturbation_genes):
            # Perturb this gene
            perturbed_exp = []
            
            for _ in range(num_samples):
                exp = expression.copy()
                # Small perturbation
                exp[gene_idx] += np.random.normal(0, 0.1)
                
                x = torch.from_numpy(exp.reshape(1, -1)).float().to(device)
                t = torch.zeros(1, device=device)
                
                with torch.no_grad():
                    velocity = model(x, t)
                
                perturbed_exp.append(velocity.cpu().numpy()[0])
            
            # Average response across perturbations
            avg_response = np.mean(perturbed_exp, axis=0)
            interaction_matrix[gene_idx, :] = avg_response
        
        return interaction_matrix
    
    @staticmethod
    def identify_regulatory_genes(interaction_matrix: np.ndarray,
                                  gene_names: List[str],
                                  top_k: int = 20) -> pd.DataFrame:
        """
        Identify most influential regulatory genes.
        
        Args:
            interaction_matrix: gene-gene interactions
            gene_names: list of gene names
            top_k: top genes to return
        
        Returns:
            DataFrame with gene importance scores
        """
        # Compute importance as sum of absolute interactions
        importance = np.sum(np.abs(interaction_matrix), axis=1)
        
        top_indices = np.argsort(importance)[-top_k:][::-1]
        
        results = pd.DataFrame({
            'gene': [gene_names[i] for i in top_indices],
            'importance': importance[top_indices],
            'index': top_indices
        })
        
        return results


class PerturbationResponseAnalyzer:
    """Analyze cellular responses to perturbations."""
    
    @staticmethod
    def compute_response_magnitude(baseline: np.ndarray,
                                  perturbed: np.ndarray) -> float:
        """Compute L2 distance between states."""
        return np.linalg.norm(perturbed - baseline)
    
    @staticmethod
    def identify_affected_genes(baseline: np.ndarray,
                               perturbed: np.ndarray,
                               gene_names: List[str],
                               threshold: float = 1.0) -> pd.DataFrame:
        """
        Identify genes with significant changes.
        
        Args:
            baseline: baseline expression
            perturbed: perturbed expression
            gene_names: list of gene names
            threshold: minimum change to consider significant
        
        Returns:
            DataFrame of affected genes
        """
        changes = np.abs(perturbed - baseline)
        affected_mask = changes > threshold
        
        results = pd.DataFrame({
            'gene': [gene_names[i] for i in np.where(affected_mask)[0]],
            'change': changes[affected_mask],
            'direction': ['up' if perturbed[i] > baseline[i] else 'down' 
                         for i in np.where(affected_mask)[0]]
        })
        
        return results.sort_values('change', ascending=False)


if __name__ == "__main__":
    print("Inference and evaluation module loaded")
