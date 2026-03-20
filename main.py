"""
卷积神经网络
预测0-9手写数字
A Convolutional Network (ConvNet/CNN) is a Deep Learning algorithm that can take in an
input image,assign importance (learnable weights and biases) to various aspects/objects
in the image, and be able to differentiate one from the other. The pre-processing required
in a ConvNet is much lower as compared to other classification algorithms.
"""

import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 1. 定义算法CNN模型
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # 初始化一些组建
        # 第一个卷积层：输入通道数1，输出通道32，卷积核大小：3
        # kernel_size=3,padding=1卷积前的面积和卷积之后的面积是一样的
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3,padding=1)
        # 第二个卷积层：输入通道数32，输出通道64，卷积核大小：3
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3,padding=1)
        # 池化层
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # dropout层防止过拟合
        self.dropout1 = nn.Dropout(0.25)
        self.dropout1 = nn.Dropout(0.5)

        # 全连接层
        self.fc1 = nn.Linear(64 * 7 * 7,128)
        self.fc2 = nn.Linear(128, 10) #输出10个类别


    def forward(self, x):
        # 第一个卷积块
        x = self.pool(F.relu(self.conv1(x)))
        # 第二个卷积块
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout1(x)
        # flatted 4D ---> 2D pytorch 来说和 reshape一样 view需要张量是连续的 -1代表是batch_size
        x = x.view(-1, 64 * 7 * 7)
        # 全连接
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        # 这里没有softmax . 故不是概率是分值
        x = self.fc2(x)


# 2 数据预处理 . Compose函数将一些数据预处理的逻辑组合在一起
transform = transforms.Compose([
    transforms.ToTensor(),   #把数据转化为Tensor
    transforms.Normalize((0.1307,), (0.3081,)) #数据标准归一化 防止过拟合 减少噪声
])

# 3 加载数据集  下载并加载训练数据集和测试数据集，同时也应用transform逻辑对图片进行预处理
train_dataset = datasets.MNIST('./mnist_data', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST('./mnist_data', train=False, transform=transform, download=True)

# 创建数据加载器   DataLoader会从dataset中读取数据构成一个批次，如果是训练集会打乱数据
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

# 4.是否有可用的GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"适用设备：{device}")

# 5.初始化模型/损失函数/优化器
model = CNN().to(device)
criterion = nn.CrossEntropyLoss()   #多分类交叉熵损失函数
optimizer = optim.Adam(model.parameters(), lr=0.001, momentum=0.9)

# 6.训练函数逻辑
def train(epoch, device, train_loader, model, optimizer):
    """
    epoch:当前训练第几轮了，训练都是分轮次分批次进行训练
    device：基于CPU还是GPU
    train_loader：通过它获得训练数据
    model:针对哪个模型进行训练
    optimizer：通过它对模型参数进行update更新
    """
    model.train()           # 将模型设置为训练模式
    train_loss = 0
    correct = 0             # 记录训练过程中模型的正确率
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()    # 清零梯度
        output = model(data)
        loss = criterion(output, target)
        loss.backward() # 反向传播，本质就是会用loss对每个参数求偏导
        optimizer.step() # 参数更新，也就是应用相对应的公式

        train_loss += loss.item()   # 每个批次的loss累加
        prediction = output.argmax(dim=1, keepdim=True)    # 获取最终的预测结果  得到分值最大的
        correct += prediction.eq(target.view_as(prediction)).sum().item()

        if batch_idx % 100 == 0:
            print(f"训练Epoch:{epoch}[{batch_idx * len(data)}/{len(train_loader.dataset)}"
                  f"({100 * batch_idx /len(train_loader):.2f}%)]\tLoss: {loss.item():.6f}")
    train_loss /= len(train_loader)  # 平均批次损失
    accuracy = 100. * correct / len(train_loader.dataset)
    print(f"训练集平均损失：{train_loss:.4f},准确率：{accuracy:.4f}%")
    return train_loss, accuracy




