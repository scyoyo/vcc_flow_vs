#!/usr/bin/env python3
"""
Quick test script to verify Flow Matching implementation
Run this to ensure everything is working correctly
"""

import sys
import torch
import numpy as np
from pathlib import Path

def test_imports():
    """Test if all modules can be imported."""
    print("Testing imports...")
    try:
        from src import (
            CustomUNet, FlowMatchingModel, FlowMatchingWithPerturbation,
            PerturbationPairDataset, Trainer, TrainingConfig
        )
        print("✓ All modules imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_device():
    """Test if GPU is available."""
    print(\"\nTesting device...\")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f\"✓ Using device: {device}\")
    if device.type == 'cuda':
        print(f\"  GPU: {torch.cuda.get_device_name(0)}\")
        print(f\"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\")
    return device

def test_unet():
    \"\"\"Test U-Net architecture.\"\"\"
    print("\\nTesting U-Net architecture...")
    try:
        from src import CustomUNet
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = CustomUNet(input_dim=100, time_dim=128)
        model = model.to(device)
        
        x = torch.randn(16, 100, device=device)
        t = torch.rand(16, device=device)
        
        output = model(x, t)
        
        assert output.shape == (16, 100), f"Expected shape (16, 100), got {output.shape}"
        print(f"✓ U-Net works correctly (params: {sum(p.numel() for p in model.parameters()):,})\")
        return True
    except Exception as e:
        print(f"✗ U-Net test failed: {e}")
        return False

def test_flow_matching():
    \"\"\"Test flow matching model.\"\"\"
    print("\\nTesting Flow Matching Model...")
    try:
        from src import FlowMatchingModel
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = FlowMatchingModel(gene_dim=100)
        model = model.to(device)
        
        x0 = torch.randn(8, 100, device=device)
        x1 = torch.randn(8, 100, device=device)
        
        loss = model.compute_loss(x0, x1)
        
        assert loss.item() > 0, "Loss should be positive"
        assert not torch.isnan(loss), "Loss contains NaN"
        print(f"✓ Flow Matching model works (loss: {loss.item():.4f})")
        return True
    except Exception as e:
        print(f"✗ Flow Matching test failed: {e}")
        return False

def test_dataset():
    \"\"\"Test dataset creation.\"\"\"
    print("\\nTesting Dataset...")
    try:
        from src import PerturbationPairDataset
        
        x0 = np.random.poisson(3, (100, 50)).astype(np.float32)
        x1 = x0 + np.random.randn(100, 50).astype(np.float32)
        
        dataset = PerturbationPairDataset(x0, x1)
        
        assert len(dataset) == 100, f"Expected 100 samples, got {len(dataset)}"
        
        sample = dataset[0]
        assert sample['x0'].shape[0] == 50, "Sample shape mismatch"
        
        print(f"✓ Dataset works correctly (size: {len(dataset)})")
        return True
    except Exception as e:
        print(f"✗ Dataset test failed: {e}")
        return False

def test_training():
    \"\"\"Test training step.\"\"\"
    print("\\nTesting Training...")
    try:
        from src import FlowMatchingModel, Trainer
        from torch.utils.data import DataLoader, TensorDataset
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create simple data
        x0 = torch.randn(32, 50)
        x1 = torch.randn(32, 50)
        pert = torch.zeros(32, dtype=torch.long)
        
        # Create dataset
        dataset = TensorDataset(x0, x1, pert)
        loader = DataLoader(dataset, batch_size=16)
        
        # Create trainer
        model = FlowMatchingModel(gene_dim=50)
        trainer = Trainer(model, device=device, learning_rate=1e-3)
        
        # Train one step
        for batch in loader:
            x0_batch, x1_batch, _ = batch
            batch_dict = {'x0': x0_batch, 'x1': x1_batch}
            loss = trainer.train_step(batch_dict)
            break
        
        assert loss.item() > 0, "Loss should be positive"
        print(f"✓ Training works (initial loss: {loss.item():.4f})")
        return True
    except Exception as e:
        print(f"✗ Training test failed: {e}")
        return False

def main():
    \"\"\"Run all tests.\"\"\"
    print(\"=\"*60)
    print(\"Flow Matching Implementation Test Suite\")
    print(\"=\"*60)
    
    results = {
        'Imports': test_imports(),
        'Device': test_device() is not None,
        'U-Net': test_unet(),
        'Flow Matching': test_flow_matching(),
        'Dataset': test_dataset(),
        'Training': test_training(),
    }
    
    print("\\n\" + \"=\"*60)
    print(\"Test Summary\")
    print(\"=\"*60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = \"✓ PASS\" if result else \"✗ FAIL\"
        print(f\"{test_name:20s}: {status}\")
    
    print(\"=\"*60)
    print(f\"Results: {passed}/{total} tests passed\")
    print(\"=\"*60)
    
    if passed == total:
        print("\\n🎉 All tests passed! Ready to use.\")
        return 0
    else:
        print(f"\\n⚠️  {total - passed} test(s) failed. Check the errors above.\")
        return 1

if __name__ == '__main__':
    sys.exit(main())
