import os
import pandas as pd
import numpy as np
from PIL import Image
from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.datasets import GTSRB


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_dataset = GTSRB(root='./data', split='test', download=False, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

# 2. 定义统一的模型框架
class PretrainedWrapper(nn.Module):
    def __init__(self, backbone):
        super(PretrainedWrapper, self).__init__()
        self.backbone = backbone
    def forward(self, x):
        return self.backbone(x)

# 3. 定义加载和修改预训练模型的函数
def get_pretrained_model(model_name, num_classes=43):
    if model_name == 'resnet18':
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_name == 'vgg16':
        model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
    elif model_name == 'mobilenet_v2':
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"未知模型: {model_name}")
    return model

# 4. 测试函数
def test(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return correct / total

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_names = ['resnet18', 'vgg16', 'mobilenet_v2']
    for name in model_names:
        print(f"\n正在测试模型: {name}")
        backbone = get_pretrained_model(name).to(device)
        model = PretrainedWrapper(backbone).to(device)
        acc = test(model, test_loader, device)
        print(f"模型 {name} 在测试集上的准确率: {acc:.4f}")
 