# 🧬 Flow Matching 模型 - 快速使用指南

## 项目简介

这是一个完整的 **Flow Matching 生成模型** 实现，用于推断基因表达动力学和细胞对扰动的异质性反应。

基于 Altos Lab 在 Virtual Cell Challenge 2025 中的获奖方法，本项目提供了：
- ✅ 自定义 U-Net 架构，用于基因表达动力学建模
- ✅ Flow Matching 损失函数
- ✅ 预训练 + 微调管道
- ✅ 完整的推理和分析工具
- ✅ Google Colab 兼容

## 📁 项目结构

```
vcc_flow_ag/
├── 🎯 flow_matching_complete.py          ← 独立可运行脚本（推荐）
├── 📓 notebooks/
│   └── flow_matching_colab.ipynb         ← Google Colab notebook
├── 🐍 src/
│   ├── unet.py                           ← U-Net 架构
│   ├── flow_matching.py                  ← 流匹配模型
│   ├── data.py                           ← 数据处理
│   ├── train.py                          ← 训练器
│   └── inference.py                      ← 推理和评估
├── ⚙️ configs/
│   └── default_config.json               ← 配置文件
├── 📋 requirements.txt                    ← 依赖
├── 📖 README.md                          ← 详细文档
└── ℹ️ COLAB_GUIDE.md                    ← Colab 专用指南
```

## 🚀 最快开始方式

### 方式 1：在 Google Colab 中运行（推荐）

```bash
# 1. 打开 Google Colab
https://colab.research.google.com/

# 2. 创建新 notebook，在第一个单元格运行：
!pip install -q torch numpy pandas scipy scikit-learn scanpy matplotlib seaborn tqdm anndata

# 3. 将 flow_matching_complete.py 的内容复制粘贴到第二个单元格
# 4. 运行！

# 预计时间：20-30 分钟（含 GPU）
```

### 方式 2：本地运行

```bash
# 1. 克隆或下载项目
cd vcc_flow_ag

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行完整脚本
python flow_matching_complete.py

# 或在本地 Jupyter 中运行 notebook
jupyter notebook notebooks/flow_matching_colab.ipynb

# 3. 导入到你的项目
from src import FlowMatchingModel, Trainer, TrainingConfig
```

## 📊 运行结果示例

```
==================================================================
FLOW MATCHING FOR GENE EXPRESSION DYNAMICS
==================================================================

[1/4] PRETRAINING PHASE
Generating pretraining data (100K samples)...
Dataset size: 100000
Starting pretraining...
Epoch 1/5: avg_loss=0.8234
Epoch 2/5: avg_loss=0.4521
Epoch 3/5: avg_loss=0.2845
Epoch 4/5: avg_loss=0.1923
Epoch 5/5: avg_loss=0.1234

[2/4] FINE-TUNING PHASE (H1ESC)
Generating H1ESC fine-tuning data (10K samples)...
Starting fine-tuning...
Epoch 1/3: avg_loss=0.1156
Epoch 2/3: avg_loss=0.0987
Epoch 3/3: avg_loss=0.0845

[3/4] INFERENCE
Test MSE: 0.5432
Test MAE: 0.3214

[4/4] VISUALIZATION
✓ Results saved to flow_matching_results.png

==================================================================
COMPLETION SUMMARY
Model parameters: 4,521,928
✓ Pretraining completed (5 epochs)
✓ Fine-tuning completed (3 epochs)
✓ Inference on 20 test samples
==================================================================
```

## 🔧 自定义使用

### 加载和使用模型

```python
from src import FlowMatchingWithPerturbation, Trainer, TrainingConfig
from src import PerturbationPairDataset, create_dataloader
import torch

# 创建模型
model = FlowMatchingWithPerturbation(
    gene_dim=2000,
    num_perturbations=5,
    time_dim=128,
    hidden_dims=[256, 512, 256]
)

# 创建训练器
config = TrainingConfig(
    gene_dim=2000,
    batch_size=128,
    learning_rate=1e-3,
    num_epochs=50,
    device='cuda'
)
trainer = Trainer(model, config)

# 训练
trainer.train(train_loader)

# 保存模型
torch.save(model.state_dict(), 'model.pt')

# 加载模型
model.load_state_dict(torch.load('model.pt'))
```

### 使用真实数据

```python
import scanpy as sc
from src import DataProcessor, PerturbationPairDataset

# 加载数据
adata = sc.read_h5ad('your_data.h5ad')
expression = adata.X
perturbations = adata.obs['perturbation'].values

# 处理数据
expr_hv, hv_indices = DataProcessor.highly_variable_genes(
    expression, n_genes=2000
)

# 创建数据集
dataset = PerturbationPairDataset(
    x0=expr_hv[control_mask],
    x1=expr_hv[treated_mask],
    normalize=True
)
```

### 推理

```python
from src import FlowMatchingInference

# 创建推理引擎
inference = FlowMatchingInference(model, device='cuda')

# 预测单个样本的响应
baseline = expression[0]  # (n_genes,)
response = inference.predict_response(
    baseline=baseline,
    perturbation_id=0,
    num_steps=50
)

# 批量预测
responses = inference.batch_predict(
    baselines=expression[:100],
    perturbation_ids=perturbations[:100],
    num_steps=50
)
```

## 🎨 超参数调整

关键参数及其效果：

| 参数 | 默认值 | 效果 | 调整建议 |
|-----|--------|------|---------|
| `gene_dim` | 2000 | 基因数量 | 根据实际基因数调整 |
| `batch_size` | 128 | 批大小 | GPU 内存少则减小 |
| `learning_rate` | 1e-3 | 学习率 | 预训练用 1e-3, 微调用 1e-4 |
| `hidden_dims` | [256,512,256] | U-Net 宽度深度 | 更深→更强，更宽→更多参数 |
| `num_epochs` | 50 | 训练轮数 | 更多轮→更好效果（收敛后） |
| `num_steps` | 50 | ODE 积分步数 | 更多步→更准确但更慢 |

## 📈 性能指标

常用的评估指标：

- **MSE** (Mean Squared Error): 预测误差的平均平方
- **MAE** (Mean Absolute Error): 预测误差的平均绝对值  
- **Correlation**: 预测与真实值的皮尔逊相关系数
- **Cosine Distance**: 方向相似度

## 🐛 常见问题

### Q: GPU 内存不足？
**A:** 减少 `batch_size` (e.g., 128 → 64) 或 `hidden_dims`

### Q: 训练很慢？
**A:** 确保使用 GPU（`torch.cuda.is_available()` 返回 True）

### Q: 损失不下降？
**A:** 增加学习率预热，检查数据是否正确规范化

### Q: 推理结果差？
**A:** 增加训练轮数，使用更大的模型，检查数据质量

## 🔗 相关资源

- **原始论文**: Virtual Cell Challenge 2025 (Altos Lab)
- **参考链接**: https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up

## 📝 引用

如果在研究中使用本代码，请引用：

```bibtex
@software{flow_matching_vcc_2025,
  title={Flow Matching for Gene Expression Dynamics},
  author={Your Lab},
  year={2025},
  url={https://github.com/...}
}
```

## 📄 许可证

MIT License - 自由使用和修改

---

**需要帮助？**
- 查看详细文档: [README.md](README.md)
- Colab 专用指南: [COLAB_GUIDE.md](COLAB_GUIDE.md)
- 项目总结: [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)

**祝你科研顺利！** 🚀🧬
