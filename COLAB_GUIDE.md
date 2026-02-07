# Google Colab Setup Guide

## Quick Start in Google Colab

### 1. Open the Notebook

1. Go to [Google Colab](https://colab.research.google.com/)
2. Click "File" → "Open notebook"
3. Go to "GitHub" tab
4. Search for the repository or paste the direct link to the notebook

Alternatively, you can upload the notebook directly:
```
https://colab.research.google.com/notebook
```

### 2. Runtime Configuration

For optimal performance, use a GPU:

1. Click "Runtime" → "Change runtime type"
2. Select "T4 GPU" or "A100 GPU"
3. Click "Save"

### 3. Run the Notebook

Simply execute the cells in order. The first cell will:
- Install all required dependencies
- Import necessary libraries
- Verify GPU availability

### 4. Expected Execution Time

- **Full notebook**: ~15-30 minutes (with GPU)
- Pretraining: ~5-10 minutes
- Fine-tuning: ~5 minutes
- Inference and analysis: ~5 minutes

## Features Available in This Colab Notebook

✅ **Complete Flow Matching Implementation**
- U-Net architecture for gene expression
- Flow matching loss function
- Time-dependent dynamics modeling

✅ **Data Processing**
- Highly variable gene selection
- Normalization and preprocessing
- Synthetic data generation

✅ **Training Pipeline**
- Pretraining on large datasets (~100K samples)
- Fine-tuning on H1ESC data
- Loss tracking and visualization

✅ **Inference**
- ODE integration for trajectory prediction
- Batch prediction support
- Performance evaluation

✅ **Analysis**
- Gene-gene interaction analysis
- Perturbation effect visualization
- Comprehensive metrics

## Working with Real Data

To use the notebook with your own data:

### Option 1: Upload From Local Machine
```python
from google.colab import files
uploaded = files.upload()
# Then load with scanpy or pandas
```

### Option 2: Download From Public Sources
```python
import subprocess
subprocess.run(['wget', 'url_to_your_data'])
```

### Option 3: Use Google Drive
```python
from google.colab import drive
drive.mount('/content/drive')
# Access files from /content/drive/My Drive/
```

## Saving Results

Save your trained models and results:

```python
# Save model
torch.save(final_model.state_dict(), '/content/flow_model.pt')

# Download to local machine
from google.colab import files
files.download('/content/flow_model.pt')
```

## Troubleshooting

### Memory Issues
- Reduce batch size (e.g., 64 → 32)
- Reduce dataset size
- Use gradient checkpointing for larger models

### GPU Memory Exceeded
- Clear cache: `torch.cuda.empty_cache()`
- Reduce model hidden dimensions

### Slow Training
- Ensure GPU is being used: `torch.cuda.is_available()` should return `True`
- Check GPU memory: `torch.cuda.memory_allocated()`

## Customization

### Adjust Model Hyperparameters

```python
PRETRAIN_CONFIG = {
    'gene_dim': 2000,           # Change to your number of genes
    'hidden_dims': [256, 512, 256],  # Deeper/wider network
    'learning_rate': 1e-3,      # Adjust for stability
    'num_epochs': 20,           # More training
    'batch_size': 256,          # Larger batches
}
```

### Use Different Architecture

```python
# Use a simpler U-Net
unet = CustomUNet(
    input_dim=2000,
    hidden_dims=[128, 256, 128],  # Shallower
    time_dim=64,  # Smaller time embedding
)
```

## Advanced Tips

1. **Multi-GPU Training** (if available):
   - Use `DataParallel` or `DistributedDataParallel`

2. **Mixed Precision Training**:
   ```python
   from torch.cuda.amp import autocast
   with autocast():
       loss = model.compute_loss(x0, x1)
   ```

3. **Learning Rate Scheduling**:
   - Implemented with cosine annealing
   - Adjust `T_max` in scheduler

4. **Checkpoint Management**:
   - Save best models based on validation loss
   - Continue training from checkpoints

## Next Steps

After running the notebook:

1. **Validate with Real Data**: Load actual single-cell data
2. **Extend for Production**: Deploy the model as a service
3. **Optimize Architecture**: Experiment with different designs
4. **Biological Validation**: Compare predictions with experimental results

## For Questions or Issues

- Check the README.md for detailed documentation
- Review the code comments for implementation details
- Experiment with hyperparameters to understand model behavior

## Citation

If you use this implementation in your research:

```bibtex
@software{flow_matching_vcc,
  title={Flow Matching for Gene Expression Dynamics},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/vcc_flow_ag}
}
```

Happy modeling! 🧬🔬
