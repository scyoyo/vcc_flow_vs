"""Flow Matching Model for Gene Expression Dynamics."""

from .unet import CustomUNet, ResidualBlock, TimeEmbedding
from .flow_matching import FlowMatchingModel, FlowMatchingWithPerturbation
from .data import (
    GeneExpressionDataset,
    PerturbationPairDataset,
    DataProcessor,
    create_dataloader,
    create_dummy_data
)
from .train import Trainer, TrainingConfig, PretrainingTrainer
from .inference import FlowMatchingInference, PerformanceEvaluator, GeneInteractionAnalyzer

__version__ = "0.1.0"
__all__ = [
    "CustomUNet",
    "ResidualBlock",
    "TimeEmbedding",
    "FlowMatchingModel",
    "FlowMatchingWithPerturbation",
    "GeneExpressionDataset",
    "PerturbationPairDataset",
    "DataProcessor",
    "create_dataloader",
    "create_dummy_data",
    "Trainer",
    "TrainingConfig",
    "PretrainingTrainer",
    "FlowMatchingInference",
    "PerformanceEvaluator",
    "GeneInteractionAnalyzer",
]
