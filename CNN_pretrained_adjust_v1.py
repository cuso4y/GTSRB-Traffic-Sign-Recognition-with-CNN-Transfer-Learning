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

# 2. 数据增强与预处理（适配预训练模型）
pretrained_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_dir = 'data/GTSRB_Final_Training_Images/GTSRB/Final_Training/Images/'
test_dir = 'data/GTSRB_Final_Test_Images/GTSRB/Final_Test/Images/'
test_csv = 'data/GTSRB_Final_Test_GT/GT-final_test.csv'

# 训练集和测试集
train_dataset = GTSRB(root='./data', split='train', download=False, transform=pretrained_transform)
test_dataset = GTSRB(root='./data', split='test', download=False, transform=pretrained_transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

# 3. 计算类别权重，解决不平衡
labels = [label for _, label in train_dataset._samples]
class_counts = Counter(labels)
num_classes = 43
class_weights = [0.0] * num_classes
for i in range(num_classes):
    class_weights[i] = 1.0 / class_counts[i]

# 4. 定义加载和修改预训练模型的函数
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

# 5. FocalLoss实现
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            if self.alpha.type() != inputs.data.type():
                self.alpha = self.alpha.type_as(inputs.data)
            at = self.alpha.gather(0, targets.data.view(-1))
            focal_loss = at * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# 6. 训练和测试函数
def train(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return running_loss / total, correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return running_loss / total, correct / total

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_names = ['resnet18', 'vgg16', 'mobilenet_v2']
    num_epochs = 20
    for name in model_names:
        print(f"\n{name}")
        # 模型初始化
        model = get_pretrained_model(name).to(device)
        for param in model.parameters():
            param.requires_grad = True
        
        # FocusLoss参数初始化
        class_counts = torch.tensor([class_counts[i] for i in range(43)])
        alpha = 1.0 / class_counts  # 逆频率加权
        alpha = alpha / alpha.sum()  # 归一化
        alpha = alpha.to(device)
        
        criterion = FocalLoss(alpha=alpha, gamma=2)  # gamma=2是常用值
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
        best_acc = 0.0
        for epoch in range(num_epochs):
            train_loss, train_acc = train(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = evaluate(model, test_loader, criterion, device)
            print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), f'best_{name}.pth')
        print(f"{name} : 最佳测试集准确率: {best_acc:.4f}") 