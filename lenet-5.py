# -*- coding: utf-8 -*-
"""
LeNet-5 在 MNIST 上的完整训练代码（PyTorch）
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# =========================
# 1. 超参数设置
# =========================
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# =========================
# 2. 数据准备
# =========================
# LeNet-5 原始输入是 32x32，MNIST 是 28x28，这里 pad 到 32x32
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root="./data", train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =========================
# 3. 定义 LeNet-5
# =========================
class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()
        # C1: 卷积层，输入 1 通道，输出 6 通道，5x5 卷积核
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6,
                               kernel_size=5, stride=1, padding=0)
        # S2: 平均汇聚层，2x2 窗口，步长 2
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        # C3: 卷积层，输入 6 通道，输出 16 通道，5x5 卷积核
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16,
                               kernel_size=5, stride=1, padding=0)
        # S4: 平均汇聚层
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        # C5: 卷积层，输入 16 通道，输出 120 通道，5x5 卷积核
        # 经过前面下采样，特征图已经是 5x5，所以这里输出是 120x1x1
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=120,
                               kernel_size=5, stride=1, padding=0)
        # F6: 全连接层，120 -> 84
        self.fc1 = nn.Linear(120, 84)
        # 输出层：84 -> 10
        self.fc2 = nn.Linear(84, num_classes)

    def forward(self, x):
        # C1 + tanh
        x = torch.tanh(self.conv1(x))      # [B, 6, 28, 28]
        # S2
        x = self.pool1(x)                   # [B, 6, 14, 14]
        # C3 + tanh
        x = torch.tanh(self.conv2(x))      # [B, 16, 10, 10]
        # S4
        x = self.pool2(x)                   # [B, 16, 5, 5]
        # C5 + tanh
        x = torch.tanh(self.conv3(x))      # [B, 120, 1, 1]
        # 展平
        x = x.view(x.size(0), -1)           # [B, 120]
        # F6 + tanh
        x = torch.tanh(self.fc1(x))        # [B, 84]
        # 输出层
        x = self.fc2(x)                     # [B, 10]
        return x


model = LeNet5(num_classes=10).to(DEVICE)
print(model)

# =========================
# 4. 损失函数与优化器
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
# 如果你想更贴近原始 LeNet-5，可以用 SGD:
# optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# =========================
# 5. 训练函数
# =========================
def train(model, device, train_loader, optimizer, criterion, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        if batch_idx % 100 == 0:
            print(f"Epoch {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] "
                  f"Loss: {loss.item():.4f}")

    train_loss = running_loss / len(train_loader)
    train_acc = 100. * correct / total
    print(f"Epoch {epoch} 训练完成，平均损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%")
    return train_loss, train_acc

# =========================
# 6. 测试函数
# =========================
def test(model, device, test_loader, criterion):
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    test_loss /= len(test_loader)
    test_acc = 100. * correct / total
    print(f"测试集：平均损失: {test_loss:.4f}, 准确率: {test_acc:.2f}%\n")
    return test_loss, test_acc

# =========================
# 7. 开始训练
# =========================
train_losses, train_accs = [], []
test_losses, test_accs = [], []

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = train(model, DEVICE, train_loader, optimizer, criterion, epoch)
    te_loss, te_acc = test(model, DEVICE, test_loader, criterion)
    train_losses.append(tr_loss)
    train_accs.append(tr_acc)
    test_losses.append(te_loss)
    test_accs.append(te_acc)

# =========================
# 8. 可视化训练曲线
# =========================
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(range(1, EPOCHS + 1), train_losses, label="Train Loss")
plt.plot(range(1, EPOCHS + 1), test_losses, label="Test Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Loss Curve")

plt.subplot(1, 2, 2)
plt.plot(range(1, EPOCHS + 1), train_accs, label="Train Acc")
plt.plot(range(1, EPOCHS + 1), test_accs, label="Test Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.title("Accuracy Curve")

plt.tight_layout()
plt.savefig("lenet5_training_curve.png")
plt.show()

# =========================
# 9. 保存模型
# =========================
torch.save(model.state_dict(), "lenet5_mnist.pth")
print("模型已保存为 lenet5_mnist.pth")