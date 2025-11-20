# 统一多模态卒中分诊系统 (Unified Multimodal Learning for Stroke Triage)

## 🧠 系统概述

本系统实现了"Unified Multimodal Learning for Stroke Triage: Joint Detection, Scoring, and Segmentation of Acute Ischemic Stroke"的统一多模态学习框架，整合了多个先进的深度学习模型组件。

## 🔹 核心创新

### 1. 跨模态统一决策架构
- **多模态融合**: 同时处理NCCT、CTA、CTP三种CT影像模态
- **三任务联合推理**: 检测(LVO)、评分(侧支)、分割(梗死)统一输出
- **信息共享**: 多任务间权重共享，提升预测一致性

### 2. 对称差分编码 (NCCT分支)
- **半脑镜像差分**: `X_sym = |X_left - flip(X_right)|`
- **早期缺血识别**: 捕捉左右半球信号强度不对称性
- **Swin-UNETR backbone**: 基于窗口注意力的Transformer架构

### 3. 血管图神经网络 (CTA分支)
- **Frangi滤波**: 提取血管结构特征
- **中心线提取**: 构造血管拓扑图
- **GAT聚合**: 图注意力网络聚合血管信息
- **侧支循环量化**: 定量刻画侧支循环情况

### 4. 时空卷积编码 (CTP分支)
- **3D-UNETR**: 提取空间特征
- **时序卷积**: 1D卷积处理时间维度
- **血流动力学**: 精确恢复TTP、CBF、CBV变化

### 5. 跨模态注意力融合
- **Query-Key交互**: 自动权衡多模态贡献
- **上下文共享**: 不同模态间信息交互
- **注意力机制**: 软注意力权重分配

## 🏗️ 系统架构

```
输入: NCCT + CTA + CTP
    ↓
模态特征编码:
├── NCCT: 对称差分编码器 (Swin-UNETR)
├── CTA: 血管图神经网络 (GAT)
└── CTP: 时空卷积编码器 (3D-UNETR + 1D Conv)
    ↓
跨模态注意力融合:
├── Cross-Modal Attention
└── 多模态特征对齐
    ↓
多任务共享解码器:
├── U-Net上采样结构
└── 权重共享策略
    ↓
多任务预测头:
├── 分割头: 梗死区域分割 (Dice + BCE)
├── 检测头: LVO检测 (CrossEntropy)
└── 评分头: 侧支循环评分 (MSE)
    ↓
输出: 分割mask + LVO概率 + 侧支评分
```

## 📁 文件结构

```
ncct/
├── unified_multimodal_stroke_triage.py  # 主模型架构
├── train_unified_model.py              # 训练脚本
├── inference_unified_model.py          # 推理脚本
├── config.json                         # 配置文件
└── README.md                           # 说明文档
```

## 🚀 快速开始

### 1. 环境配置

```bash
# 安装依赖
pip install torch torchvision torchaudio
pip install monai
pip install nibabel
pip install wandb
pip install tensorboard
pip install scipy
pip install einops
```

### 2. 数据准备

数据目录结构：
```
data/
├── train/
│   ├── case_001/
│   │   ├── ncct.nii.gz
│   │   ├── cta.nii.gz
│   │   ├── ctp.nii.gz
│   │   ├── segmentation.nii.gz
│   │   ├── lvo_label.txt
│   │   └── collateral_score.txt
│   └── ...
├── val/
│   └── ...
└── test/
    └── ...
```

### 3. 训练模型

```bash
# 单GPU训练
python train_unified_model.py \
    --config config.json \
    --data_dir /path/to/your/data \
    --checkpoint_dir checkpoints \
    --log_dir logs \
    --use_wandb

# 多GPU训练
python -m torch.distributed.launch \
    --nproc_per_node=4 \
    train_unified_model.py \
    --config config.json \
    --data_dir /path/to/your/data \
    --checkpoint_dir checkpoints \
    --log_dir logs \
    --use_wandb
```

### 4. 模型推理

```bash
# 单例推理
python inference_unified_model.py \
    --model_path checkpoints/best_model.pth \
    --config_path config.json \
    --ncct_path /path/to/ncct.nii.gz \
    --cta_path /path/to/cta.nii.gz \
    --ctp_path /path/to/ctp.nii.gz \
    --output_dir results

# 批量推理
python inference_unified_model.py \
    --model_path checkpoints/best_model.pth \
    --config_path config.json \
    --data_list data_list.json \
    --output_dir results
```

## ⚙️ 配置说明

### 模型配置
```json
{
    "model": {
        "ncct_channels": 1,      # NCCT输入通道数
        "cta_channels": 1,       # CTA输入通道数
        "ctp_channels": 1,       # CTP输入通道数
        "feature_size": 48,     # 特征维度
        "num_classes": 2,       # 分割类别数
        "dropout_rate": 0.1     # Dropout率
    }
}
```

### 训练配置
```json
{
    "training": {
        "max_epochs": 300,      # 最大训练轮数
        "batch_size": 2,         # 批次大小
        "learning_rate": 1e-4,   # 学习率
        "weight_decay": 1e-5,    # 权重衰减
        "optimizer": "adamw",    # 优化器
        "scheduler": "cosine"    # 学习率调度器
    }
}
```

### 损失权重
```json
{
    "loss_weights": {
        "lambda_seg": 2.0,           # 分割损失权重
        "lambda_det": 1.0,           # 检测损失权重
        "lambda_score": 1.0,         # 评分损失权重
        "lambda_consistency": 1.0    # 一致性损失权重
    }
}
```

## 📊 评估指标

### 分割任务
- **Dice Score**: 分割重叠度
- **Hausdorff Distance**: 边界距离
- **Sensitivity**: 敏感性
- **Specificity**: 特异性

### 检测任务
- **Accuracy**: 准确率
- **Precision**: 精确率
- **Recall**: 召回率
- **F1-Score**: F1分数

### 评分任务
- **MAE**: 平均绝对误差
- **MSE**: 均方误差
- **R²**: 决定系数

## 🔧 模型组件

### 1. SymmetricDifferenceEncoder
```python
# NCCT对称差分编码器
encoder = SymmetricDifferenceEncoder(in_channels=1, feature_size=48)
features = encoder(ncct_input)
```

### 2. CTAVesselExtractor
```python
# CTA血管特征提取器
extractor = CTAVesselExtractor(feature_size=48)
vessel_features = extractor(cta_input)
```

### 3. TemporalConvolution3D
```python
# CTP时空卷积编码器
encoder = TemporalConvolution3D(in_channels=1, feature_size=48)
temporal_features = encoder(ctp_input)
```

### 4. CrossModalAttention
```python
# 跨模态注意力融合
attention = CrossModalAttention(feature_size=48, num_heads=8)
fused_features = attention(ncct_feat, cta_feat, ctp_feat)
```

## 📈 训练监控

### TensorBoard
```bash
tensorboard --logdir logs
```

### WandB
- 自动记录训练指标
- 模型性能可视化
- 超参数调优

## 🎯 应用场景

### 1. 临床诊断
- **快速分诊**: 自动识别LVO大血管闭塞
- **风险评估**: 侧支循环评分
- **治疗规划**: 梗死区域精确定位

### 2. 研究应用
- **多模态融合**: 研究不同影像模态的互补性
- **多任务学习**: 探索任务间的信息共享
- **注意力机制**: 分析模型关注区域

### 3. 系统集成
- **PACS集成**: 与医院信息系统对接
- **实时推理**: 支持临床实时诊断
- **批量处理**: 支持大规模数据分析

## 🔬 技术特点

### 1. 多模态融合
- **异构信息**: 处理不同模态的影像特征
- **语义对齐**: 跨模态特征空间对齐
- **注意力机制**: 自适应权重分配

### 2. 多任务学习
- **联合优化**: 同时优化三个任务
- **权重共享**: 减少模型参数
- **一致性约束**: 保证预测一致性

### 3. 端到端训练
- **统一架构**: 端到端优化
- **梯度传播**: 支持反向传播
- **自动微分**: 自动计算梯度

## 📚 参考文献

1. **Swin-UNETR**: "Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images"
2. **GAT**: "Graph Attention Networks"
3. **nnU-Net**: "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation"
4. **PerfU-Net**: "PerfU-Net: A Deep Learning Approach for Perfusion Analysis"

## 🤝 贡献指南

1. Fork项目
2. 创建特性分支
3. 提交更改
4. 推送到分支
5. 创建Pull Request

## 📄 许可证

本项目采用MIT许可证，详见LICENSE文件。

## 📞 联系方式



---

**注意**: 本系统仅用于研究目的，临床使用前请进行充分的验证和测试。
