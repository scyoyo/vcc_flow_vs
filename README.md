# Flow Matching for Gene Expression Dynamics

A PyTorch implementation of a flow matching generative model for predicting heterogeneous cellular responses to perturbations, based on the Altos Lab approach from Virtual Cell Challenge 2025.

## Overview

This project implements a flow matching model that:

- **Operates in gene expression space**: Directly learns dynamics in the space of gene expression vectors
- **Captures complex interactions**: Uses a U-Net architecture to model gene-gene interactions and fine-grained expression details
- **Supports perturbation-specific responses**: Conditions on perturbation type to predict cell-type-specific responses
- **Scalable to large datasets**: Designed for pretraining on millions of cells followed by fine-tuning

## Key Features

### 1. **Flow Matching Model**
- **CustomUNet**: Tailored U-Net architecture for gene expression data
- **Time-dependent dynamics**: Uses sinusoidal time embeddings to capture temporal evolution
- **Residual connections**: Enables training of deeper models

### 2. **Data Handling**
- Support for single-cell RNA-seq data (H5AD, CSV formats)
- Gene selection (highly variable genes)
- Automatic normalization and log-transformation
- Perturbation-aware data loading

### 3. **Training**
- Pretraining on large public datasets (~7M cells)
- Fine-tuning on cell-type specific data
- Multiple datasets support
- Checkpoint management

### 4. **Inference**
- ODE-based trajectory generation
- Perturbation response prediction
- Gene-gene interaction analysis
- Interpolation between expression states

## Installation

### Local Setup

```bash
git clone <repo>
cd vcc_flow_ag
pip install -r requirements.txt
```

### Google Colab

The repository includes a Google Colab notebook that sets up everything automatically.

## Usage

### Quick Start with Dummy Data

```python
import torch
from src import FlowMatchingModel, TrainingConfig, Trainer
from src import PerturbationPairDataset, create_dataloader
from src import create_dummy_train_data

# Create dummy data
x0, x1 = create_dummy_train_data(n_samples=10000, n_genes=2000)
dataset = PerturbationPairDataset(x0, x1)
loader = create_dataloader(dataset, batch_size=128)

# Create model and trainer
model = FlowMatchingModel(gene_dim=2000)
config = TrainingConfig(
    gene_dim=2000,
    batch_size=128,
    learning_rate=1e-3,
    num_epochs=50,
    device='cuda'
)

trainer = Trainer(model, config, checkpoint_dir='./checkpoints')
history = trainer.train(loader)
```

### With Real Data

```python
import scanpy as sc
from src import DataProcessor, GeneExpressionDataset, PerturbationPairDataset

# Load data
adata = sc.read_h5ad('data.h5ad')
expression = adata.X

# Select highly variable genes
expr_hv, hv_indices = DataProcessor.highly_variable_genes(expression, n_genes=2000)

# Create dataset
dataset = GeneExpressionDataset(expr_hv, perturbations=adata.obs['perturbation'].values)
```

### Inference

```python
from src import FlowMatchingInference

# Load trained model
model = FlowMatchingModel(gene_dim=2000)
model.load_state_dict(torch.load('checkpoints/model_epoch_50.pt'))

# Create inference object
inference = FlowMatchingInference(model, device='cuda')

# Predict response
initial_state = np.random.randn(1, 2000)
response = inference.predict_dynamics(initial_state, num_steps=50)
```

## Model Architecture

### U-Net Components

1. **TimeEmbedding**: Sinusoidal positional encoding of time parameter
2. **ResidualBlock**: Residual MLPs with layer normalization
3. **UNetEncoder**: Progressive dimensionality reduction with skip connections
4. **UNetDecoder**: Progressive reconstruction with skip connections

### Flow Matching Loss

The model is trained to match predicted velocities with ground truth:

$$\mathcal{L} = \mathbb{E}_{x_0, x_1, t} \| v_\theta(x_t, t) - (x_1 - x_0) \|^2$$

where:
- $x_t = (1-t)x_0 + tx_1$ (interpolation)
- $v_\theta$ is the predicted velocity
- $(x_1 - x_0)$ is the ground truth velocity

## Project Structure

```
vcc_flow_ag/
├── src/
│   ├── __init__.py             # Package exports
│   ├── unet.py                 # U-Net architecture
│   ├── flow_matching.py        # Flow matching models
│   ├── data.py                 # Data handling
│   ├── train.py                # Training utilities
│   └── inference.py            # Inference and evaluation
├── notebooks/
│   └── flow_matching_colab.ipynb  # Google Colab notebook
├── configs/
│   └── default_config.json     # Default configuration
├── data/                       # Data directory
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## Configuration

Edit `configs/default_config.json` to customize:
- Model architecture (hidden dimensions, dropout, etc.)
- Training parameters (learning rate, batch size, epochs)
- Data processing (gene selection, normalization)

## Training on Virtual Cell Challenge Data

### Step 1: Load Challenge Data

```python
# Load training data
import anndata
adata_train = anndata.read_h5ad('training_data.h5ad')
adata_test = anndata.read_h5ad('test_data.h5ad')
```

### Step 2: Pretraining

```python
# Pretrain on larger dataset (7M cells)
from src import PretrainingTrainer

trainer = PretrainingTrainer(model, config)
history = trainer.train_with_multiple_datasets(
    [loader1, loader2, loader3],  # Multiple datasets
    num_epochs=100
)
```

### Step 3: Fine-tuning

```python
# Fine-tune on H1ESC-specific data
config.learning_rate = 1e-4
config.num_epochs = 20

trainer.load_checkpoint('checkpoints/model_epoch_100.pt')
history = trainer.train(h1esc_loader)
```

## Evaluation Metrics

- **MSE**: Mean Squared Error
- **MAE**: Mean Absolute Error  
- **Cosine Distance**: Directional similarity
- **Correlation Distance**: Gene expression correlation

```python
from src import PerformanceEvaluator

metrics = PerformanceEvaluator.evaluate(y_true, y_pred)
print(f"MSE: {metrics['mse']:.4f}")
print(f"Cosine Distance: {metrics['cosine_distance']:.4f}")
```

## References

Based on the Altos Lab approach from Virtual Cell Challenge 2025:

> The team developed a flow matching generative model to infer heterogeneous cellular responses to perturbations. Operating directly in the gene expression space, the model learns time-dependent dynamics, parameterized through a customized U-Net architecture.

## Citation

If you use this implementation, please cite:

```bibtex
@software{flow_matching_vcc,
  title={Flow Matching for Gene Expression Dynamics},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/vcc_flow_ag}
}
```

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit pull requests.

## Issues

For issues or questions, please open an issue on GitHub.
