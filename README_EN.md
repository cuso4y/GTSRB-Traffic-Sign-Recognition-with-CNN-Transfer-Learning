# 🚦 GTSRB Traffic Sign Recognition with CNN & Transfer Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-red)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🧩 Overview

This project implements **German Traffic Sign Recognition (GTSRB)** using **PyTorch**, covering both **custom CNN architectures** and **transfer learning with pre-trained models**. It also explores **class imbalance handling** (via Focal Loss / Class Weights) and **visualization techniques**.

---

## 📁 Project Structure

```
├── CNN.py                      # Basic CNN model with class-weighted loss
├── CNN_FocusLoss.py            # CNN using Focal Loss
├── CNN_pretrained_adjust_v1.py    # Fine-tuning ResNet/VGG/MobileNet models
├── CNN_pretrained_v1.py        # Unified pretrained model testing
├── visualize.ipynb             # Visualization notebook
└── data/                       # Dataset folder (GTSRB)
```

---

## 🧠 Key Features

### 1️⃣ Data Preprocessing & Augmentation
- Image size: `32x32` (CNN) or `224x224` (pretrained models)
- Normalization: `Normalize(mean, std)`
- Auto-download or import of the GTSRB dataset

### 2️⃣ Model Architectures

| Model Type | Description | File |
|-------------|--------------|------|
| 🧱 **SimpleCNN** | Three convolution layers + FC + Dropout | `CNN.py` |
| ⚖️ **Focal Loss CNN** | Handles imbalance using Focal Loss | `CNN_FocusLoss.py` |
| 🚀 **Pretrained Models** | Fine-tuning `ResNet18`, `VGG16`, `MobileNetV2` | `CNN_pretrained_adjust.py`, `CNN_pretrained_v1.py` |

### 3️⃣ Training & Evaluation
- Optimizer: `Adam`
- Learning rate: `0.001` (CNN) / `0.0005` (pretrained)
- Loss: `CrossEntropyLoss` or `FocalLoss(alpha, gamma=2)`
- Automatically saves best model weights (`best_*.pth`)

---

## 📊 Experimental Results

| Model | Method | Best Accuracy |
|--------|--------|---------------|
| SimpleCNN | Class Weights | ~94% |
| SimpleCNN | Focal Loss | ~95% |
| ResNet18 | Fine-tuning | ~98% |
| VGG16 | Fine-tuning | ~97% |
| MobileNetV2 | Fine-tuning | ~97.5% |

> Results may vary slightly depending on hardware and training epochs.

---

## 🖼️ Visualization

The `visualize.ipynb` notebook provides:
- 📈 Loss and accuracy curves  
- 🧩 Confusion matrix  
- 🔍 Misclassified sample analysis  
- 🧾 Classification report

---

## ⚙️ Usage

### 1️⃣ Install Dependencies
```bash
pip install torch torchvision pandas numpy pillow matplotlib
```

### 2️⃣ Download Dataset
Download GTSRB dataset from:  
👉 http://benchmark.ini.rub.de/?section=gtsrb&subsection=dataset

Expected structure:
```
data/
├── GTSRB_Final_Training_Images/
├── GTSRB_Final_Test_Images/
└── GTSRB_Final_Test_GT/
```

### 3️⃣ Run Scripts
```bash
python CNN.py
python CNN_FocusLoss.py
python CNN_pretrained_adjust_v1.py
```

---

## 📈 Future Work
- Model ensemble  
- Grad-CAM visualization  
- Model compression & deployment (ONNX / TensorRT)  
- Custom dataset adaptation

---

## 📚 References
- [GTSRB Dataset](http://benchmark.ini.rub.de/?section=gtsrb&subsection=dataset)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Focal Loss Paper (ICCV 2017)](https://arxiv.org/abs/1708.02002)

---

## 🪪 License
This project is released under the **MIT License**.
