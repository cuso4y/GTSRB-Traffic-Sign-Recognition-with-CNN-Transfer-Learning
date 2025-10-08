# 🚦 基于卷积神经网络与迁移学习的交通标志识别

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-red)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🧩 项目简介

本项目基于 **PyTorch** 实现德国交通标志识别（**GTSRB**）任务，包含从 **自定义 CNN 模型** 到 **预训练模型微调（Transfer Learning）** 的多种方法，并探索了 **类别不平衡处理（Focal Loss / Class Weights）** 与 **训练可视化** 等技术。

---

## 📁 项目结构

```
├── CNN.py                      # 基础CNN模型（含类别加权损失）
├── CNN_FocusLoss.py            # 使用Focal Loss改进类间不平衡
├── CNN_pretrained_adjust_v1.py    # 微调ResNet/VGG/MobileNet等预训练模型
├── CNN_pretrained_v1.py        # 统一测试多个预训练模型版本
├── visualize.ipynb             # 模型训练结果可视化
└── data/                       # GTSRB数据集目录
```

---

## 🧠 核心功能

### 1️⃣ 数据预处理与增强
- 图像尺寸：`32x32`（CNN）或 `224x224`（预训练模型）  
- 标准化：`Normalize(mean, std)`  
- 自动下载或导入 GTSRB 数据集

### 2️⃣ 模型架构

| 模型类型 | 说明 | 文件 |
|-----------|-----------|-----------|
| 🧱 **SimpleCNN** | 三层卷积 + 全连接 + Dropout | `CNN.py` |
| ⚖️ **Focal Loss CNN** | 改进类间不平衡，使用 Focal Loss | `CNN_FocusLoss.py` |
| 🚀 **预训练模型** | 微调 `ResNet18` / `VGG16` / `MobileNetV2` | `CNN_pretrained_adjust.py`, `CNN_pretrained_v1.py` |

### 3️⃣ 训练与评估
- 优化器：`Adam`
- 学习率：`0.001`（CNN） / `0.0005`（预训练模型）
- 损失函数：`CrossEntropyLoss` 或 `FocalLoss(alpha, gamma=2)`
- 自动保存最佳模型权重（`best_*.pth`）

---

## 📊 实验结果

| 模型 | 方法 | 最佳验证准确率 |
|------|------|----------------|
| SimpleCNN | 类别加权 | ~94% |
| SimpleCNN | Focal Loss | ~95% |
| ResNet18 | 微调 | ~98% |
| VGG16 | 微调 | ~97% |
| MobileNetV2 | 微调 | ~97.5% |

> 实际结果可能因硬件或epoch数略有差异。

---

## 🖼️ 可视化

`visualize.ipynb` 提供以下功能：
- 📈 训练与验证损失曲线  
- 🧩 混淆矩阵  
- 🔍 错误样本可视化  
- 🧾 分类报告

---

## ⚙️ 使用方法

### 1️⃣ 安装依赖
```bash
pip install torch torchvision pandas numpy pillow matplotlib
```

### 2️⃣ 下载数据集
从以下地址下载 GTSRB 数据集：  
👉 http://benchmark.ini.rub.de/?section=gtsrb&subsection=dataset

```
data/
├── GTSRB_Final_Training_Images/
├── GTSRB_Final_Test_Images/
└── GTSRB_Final_Test_GT/
```

### 3️⃣ 运行脚本
```bash
python CNN.py
python CNN_FocusLoss.py
python CNN_pretrained_adjust_v1.py
```

---

## 📈 未来改进
- 模型集成（融合多模型结果）  
- 可解释性（Grad-CAM 可视化）  
- 模型轻量化与部署（ONNX / TensorRT）  
- 自定义数据集支持

---

## 📚 参考
- [GTSRB Dataset](http://benchmark.ini.rub.de/?section=gtsrb&subsection=dataset)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Focal Loss Paper (ICCV 2017)](https://arxiv.org/abs/1708.02002)

---

## 🪪 许可证
本项目基于 **MIT License** 开源。
