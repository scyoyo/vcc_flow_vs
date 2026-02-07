Flow Matching for Gene Expression Dynamics - Project Summary
================================================================

PROJECT STRUCTURE
================

vcc_flow_ag/
├── notebooks/
│   └── flow_matching_colab.ipynb          ⭐ 可直接在 Google Colab 中运行的完整 notebook
├── src/
│   ├── __init__.py                        # 包导出
│   ├── unet.py                            # 自定义 U-Net 架构
│   ├── flow_matching.py                   # 流匹配模型核心实现
│   ├── data.py                            # 数据加载和处理
│   ├── train.py                           # 训练器
│   └── inference.py                       # 推理和评估工具
├── configs/
│   └── default_config.json                # 默认配置
├── data/                                  # 数据目录
├── requirements.txt                       # Python 依赖
├── README.md                              # 详细文档
├── COLAB_GUIDE.md                         # Colab 使用指南
└── PROJECT_SUMMARY.md                     # 本文件


QUICK START GUIDE
=================

1️⃣ GOOGLE COLAB (推荐，无需本地配置)
   - 直接打开: notebooks/flow_matching_colab.ipynb
   - 复制到 Google Colab (Colab 会提示导入)
   - 运行所有单元格 (首个单元格会自动安装依赖)
   - 完整运行时间: ~20-30 分钟

2️⃣ 本地运行
   git clone <repo>
   cd vcc_flow_ag
   pip install -r requirements.txt
   jupyter notebook notebooks/flow_matching_colab.ipynb

3️⃣ Python 脚本调用 (集成到其他项目)
   from src import FlowMatchingModel, Trainer, TrainingConfig
   from src import PerturbationPairDataset, create_dataloader


KEY FEATURES IMPLEMENTED
=======================

✅ FLOW MATCHING MODEL
   - 直接在基因表达空间操作
   - 时间依赖的动力学建模
   - 灵活的条件化支持 (perturbation 类型)

✅ CUSTOM U-NET ARCHITECTURE
   - 残差块 (ResidualBlock)
   - 时间嵌入 (TimeEmbedding)
   - 编码器-解码器结构，带跳过连接
   - 高度参数化，适应不同基因维度

✅ DATA PROCESSING
   - 合成高质量数据生成
   - 高变异基因选择 (HVG)
   - 自动化规范化和对数变换
   - Perturbation-感知的数据集

✅ TRAINING PIPELINE
   - 预训练: 大型数据集 (~7M 细胞，在演示中为 100K)
   - 微调: H1ESC 特定数据
   - Warmup 和学习率调度
   - 检查点管理

✅ INFERENCE ENGINE
   - ODE 积分求解器
   - 批量预测支持
   - 轨迹插值
   - 样本生成

✅ EVALUATION & ANALYSIS
   - MSE, MAE, Cosine Distance 等指标
   - 基因-基因相互作用分析
   - 扰动响应可视化
   - 可调节的性能评估


ALGORITHM OVERVIEW
==================

Flow Matching Loss:
   L = E_{x0,x1,t} || v_θ(x_t, t) - (x1 - x0) ||²
   
其中:
   - x_t = (1-t)x_0 + t*x_1  (线性插值)
   - v_θ 是 U-Net 预测的速度
   - (x1 - x0) 是真实的速度

训练步骤:
   1. 从 x0 和 x1 中均匀采样时间 t
   2. 通过线性插值得到中间状态 x_t
   3. U-Net 预测对应的速度
   4. 计算与真实速度的 MSE 损失
   5. 反向传播更新参数

推理 (ODE 积分):
   x₀ → x₁ → x₂ → ... → xN (经过 N 步积分)
   xᵢ₊₁ = xᵢ + v_θ(xᵢ, tᵢ) * Δt


FILE DESCRIPTIONS
=================

unet.py (224 行)
   ├── ResidualBlock: 残差 MLP 块
   ├── TimeEmbedding: 正弦时间编码
   ├── UNetEncoder: 下采样编码器
   ├── UNetDecoder: 上采样解码器
   └── CustomUNet: 完整 U-Net (基因表达)

flow_matching.py (350+ 行)
   ├── FlowMatchingModel: 基础流匹配模型
   ├── FlowMatchingWithPerturbation: perturbation 感知版本
   └── 包含采样、插值和损失计算

data.py (400+ 行)
   ├── GeneExpressionDataset: 单细胞数据集
   ├── PerturbationPairDataset: 配对状态数据集
   ├── DataProcessor: 数据加载和处理工具
   └── 支持 H5AD, CSV 等格式

train.py (300+ 行)
   ├── TrainingConfig: 参数配置
   ├── Trainer: 核心训练循环
   └── PretrainingTrainer: 多数据集预训练

inference.py (300+ 行)
   ├── FlowMatchingInference: 推理引擎
   ├── PerformanceEvaluator: 评估指标
   └── GeneInteractionAnalyzer: 相互作用分析


NOTEBOOK STRUCTURE (COLAB)
==========================

1. 导入库和依赖安装
   └─ 自动安装所有需要的包，验证 GPU

2. U-Net 架构实现
   └─ ResidualBlock, TimeEmbedding, Encoder/Decoder

3. Flow Matching 模型
   └─ FlowMatchingModel, FlowMatchingWithPerturbation

4. 数据处理
   └─ Dataset 类, 合成数据生成

5. 训练器实现
   └─ Trainer, 训练循环, 验证

6. 预训练阶段
   ├─ 生成合成大数据集 (100K 样本)
   ├─ 高变异基因选择
   ├─ 模型训练 (5 个 epochs)
   └─ 损失保存

7. 微调阶段 (H1ESC)
   ├─ 生成 H1ESC 特定数据 (10K 样本)
   ├─ 加载预训练模型
   ├─ 低学习率微调 (3 个 epochs)
   └─ 的损失保存

8. 推理和评估
   ├─ InferenceEngine 类
   ├─ 预测测试样本 (20 个细胞)
   ├─ 计算 MSE, MAE, 相关性
   └─ 可视化预测结果

9. 基因-基因相互作用分析
   ├─ 分析扰动效应
   ├─ 识别最受影响的基因
   ├─ 可视化相互作用模式
   └─ 收敛曲线展示

10. 高级使用和结论
    ├─ 模型保存/加载示例
    ├─ 真实数据加载
    └─ 超参数优化建议


HOW TO USE WITH REAL DATA
==========================

Option 1: 从 AnnData 加载
   import scanpy as sc
   adata = sc.read_h5ad('your_data.h5ad')
   expr = adata.X.toarray()

Option 2: 从 CSV 加载
   import pandas as pd
   df = pd.read_csv('expression.csv', index_col=0)
   expr = df.values

Option 3: 从公开数据库下载 (示例: GEO)
   # 使用 GEO 查询工具下载
   import subprocess
   subprocess.run(['wget', 'GSE....'])


CUSTOMIZATION
=============

改变模型大小:
   hidden_dims = [128, 256, 128]  # 更浅
   hidden_dims = [512, 1024, 512]  # 更深

改变学习率:
   learning_rate = 1e-4  # 更稳定
   learning_rate = 1e-2  # 更快收敛

改变 Batch Size:
   batch_size = 32   # GPU 内存不足时
   batch_size = 512  # 大型 GPU 时

改变 ODE 步数:
   num_steps = 20   # 快速推理
   num_steps = 100  # 更准确的积分


EXPECTED OUTPUTS
===============

预训练后:
   ✓ 预训练损失从 ~1.0 降低到 ~0.1-0.2
   
微调后:
   ✓ 微调损失继续下降

推理结果:
   ✓ 预测 MSE: ~0.5-1.5
   ✓ 平均相关性: 0.6-0.8
   ✓ 基因变化幅度相关性良好

可视化:
   ✓ 训练损失曲线
   ✓ 预测与真实值的分布
   ✓ 基因相互作用热图


PERFORMANCE NOTES
=================

GPU 内存要求:
   - T4 GPU (16GB): 适合 2000 基因, 128-256 batch
   - A100 GPU (40GB): 可处理更大模型和 batch

运行时间:
   - 预训练 100K 样本: ~10 分钟 (5 epochs)
   - 微调 10K 样本: ~5 分钟 (3 epochs)
   - 20 个样本推理: <1 秒

可扩展性:
   - 支持分布式训练 (DataParallel)
   - 支持梯度检查点节省内存
   - 支持混合精度训练


TROUBLESHOOTING
==============

问题: GPU 内存不足
解决: 减少 batch_size 或 gene_dim

问题: 损失不下降
解决: 增加学习率预热, 检查数据范围

问题: 预测很差
解决: 增加训练 epochs, 调整 hidden_dims

问题: 训练很慢
解决: 增加 batch_size, 使用 GPU 而非 CPU


REFERENCES
==========

本实现基于 Virtual Cell Challenge 2025 的 Altos Lab 方法:

"The team developed a flow matching generative model to infer heterogeneous 
cellular responses to perturbations. Operating directly in the gene expression 
space, the model learns time-dependent dynamics, parameterized through a 
customized U-Net architecture, to update the gene expression vectors. This 
approach enabled the team to capture fine-grained gene expression details 
including complex gene-gene interactions."

https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up


NEXT STEPS
=========

1. 用真实单细胞数据替换合成数据
2. 调整超参数以优化性能
3. 添加生物学验证 (GO 富集分析)
4. 部署为 Web 服务或 Python 包
5. 在 Hugging Face 或类似平台上发布


AUTHOR & LICENSE
================

License: MIT (自由使用和修改)

使用时请引用:
   @software{flow_matching_vcc,
     title={Flow Matching for Gene Expression Dynamics},
     year={2025}
   }


快速开始: 复制 notebooks/flow_matching_colab.ipynb 到 Google Colab 并运行! 🚀
