---
title: 使用 PyTorch 的实操
description: 从零搭一个三层网络，在 MNIST 上完成训练与验证
---

# 使用 PyTorch 的实操

`Torch` 是一个非常流行的深度学习框架，它提供了丰富的 API 和工具，使得我们可以方便地构建和训练神经网络模型，并且利用动态计算图，实现了自动求导等功能；使用者既不需要关心其中的具体实现细节，也不需要手写复杂的反向传播。使用 Python 的 `Torch` 也叫做 `PyTorch`。

我们将带着大家从头构建一个有三个线性层的神经网络，它在 MNIST-10 数据集上表现良好。

## 划分数据并加载

首先导入相关的库：

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

dataset_all = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
```

因为 `torchvision` 提供了很多常用的数据集和数据增强方法，所以我们可以直接使用它来加载 MNIST 数据集。`dataset_all` 是一个包含所有训练数据的 `Dataset` 对象。

下一步，将其划分为三块。

```python
train_size = int(0.8 * len(dataset_all))
val_size = int(0.1 * len(dataset_all))
test_size = len(dataset_all) - train_size - val_size
train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(dataset_all, [train_size, val_size, test_size])
```

接下来，为每个数据集创建一个 `DataLoader`，用于批量加载数据。

```python
BATCH_SIZE = 64
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
```

`BATCH_SIZE` 是批大小，是重要的超参数之一。事实上，分批处理本意是希望在算力充足的前提下加大并行、尽可能压榨计算机的算力；后来，批大小被发现对模型的训练有着重要的影响。一般来说，较小的批大小可以使模型更好地泛化，但训练时间可能会更长；而较大的批大小可以加快训练速度，但可能会导致模型泛化能力变差。[[30]](./references.md#ref-30)这是因为，小批相比大批，会带来一定的梯度噪声，可以看作是一种隐含的正则化机制。这种噪声驱动着参数向“证据”更大的区域（即平坦极小值）移动。

关于最优批大小，Smith 与 Le 从贝叶斯视角给出了一个解释[[31]](./references.md#ref-31)：当学习率固定时，存在一个使测试集表现最好的批大小，它与学习率、训练集规模以及模型复杂度都有关系，而不是一个固定的常数。实践中不必记公式，按经验选取即可。

在现实情况下，批大小的选择通常是一个经验性的过程，需要根据具体任务和数据集进行调整。一般来说，常用的批大小都是 2 的若干次幂，如 32、64、128 等。

如果要调整批大小，最好同步地调整学习率。如果使用 SGD 优化器，通常采用线性缩放：若 $B_{\text{new}} = k \cdot B_{\text{old}}$，则 $\eta_{\text{new}} = k \cdot \eta_{\text{old}}$。如果使用 Adam 优化器，则通常采用平方根缩放：若 $B_{\text{new}} = k \cdot B_{\text{old}}$，则 $\eta_{\text{new}} = \sqrt{k} \cdot \eta_{\text{old}}$。[[32]](./references.md#ref-32)

不过我们这个是非常玩具的模型，所以暂不考虑这个问题，先设成 64。

另外，当数据集非常大的时候，必须允许 CPU 进行多线程搬运，即设置 `num_workers` 参数。这个参数的设置需要根据 CPU 的核心数和内存带宽来调整，一般来说，设置为 CPU 核心数的 2~4 倍是一个不错的起点。这里没有写的主要原因是，MNIST 数据集非常小，并不需要多线程搬运数据。

## 定义模型、损失函数、优化器和学习率调度器

接下来就需要定义一个模型。我们将定义一个简单的三层全连接神经网络，每一层都是线性层，激活函数使用 ReLU。

```python
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(28*28, 800)  # 第一层线性层，输入维度为28*28，输出维度为800
        self.fc2 = nn.Linear(800, 64)     # 第二层线性层，输入维度为800，输出维度为64
        self.fc3 = nn.Linear(64, 10)      # 第三层线性层，输入维度为64，输出维度为10（对应10个类别）
        self.relu = nn.ReLU()             # ReLU激活函数

    def forward(self, x):
        x = x.view(-1, 28*28)  # 输入是形如 (N, 1, 28, 28) 的四阶张量，展平成 (N, 784) 的二维张量
        x = self.relu(self.fc1(x))  # 第一层线性变换 + ReLU激活
        x = self.relu(self.fc2(x))  # 第二层线性变换 + ReLU激活
        x = self.fc3(x)  # 第三层线性变换（输出层）
        return x
```

第三次线性变换这里不要写 `self.softmax`，这是 PyTorch 的内部实现导致的：PyTorch 经常将损失函数和最后一层的激活函数结合在一起，尤其是交叉熵损失函数，它内部已经包含了 softmax 操作，所以我们不需要在模型中显式地添加 softmax 层。

之后，我们使用交叉熵损失函数、Adam 优化器和阶梯衰减的学习率调度器来训练模型。

```python
LEARNING_RATE = 0.001
model = SimpleNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)  # 每10个epoch将学习率降低为原来的0.1倍
```

## 训练循环

```python
NUM_EPOCHS = 20
for epoch in range(NUM_EPOCHS):
    model.train()  # 设置模型为训练模式
    running_loss = 0.0
    for i, (inputs, labels) in enumerate(train_loader):
        optimizer.zero_grad()  # 清空模型参数中累积的梯度
        outputs = model(inputs)  # 前向传播
        loss = criterion(outputs, labels)  # 计算损失
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        running_loss += loss.item()  # 累加损失
    # scheduler.step()  # 更新学习率
    print(f'Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {running_loss/len(train_loader):.4f}')
```

这里将学习率调度器注释掉了，因为 epoch 数量太少了，学习率调度器的作用不明显，反而增加了理解负担。

在这段代码里，我们并没有定义 `loss.backward()` 内部的求导过程，但代码仍能运行。这是因为 PyTorch 的自动求导机制会在计算图中自动记录操作，并在调用 `loss.backward()` 时自动计算梯度，不需要手动定义，极为方便。

随着训练的进行，我们可以在每个 epoch 结束后打印出当前的平均损失，以便观察模型的训练情况。

## 验证和测试

验证和测试的过程与训练类似，只是我们不需要进行梯度更新，所以可以使用 `torch.no_grad()` 来关闭梯度计算，从而节省内存和计算资源。我们在这里只给出验证集上的代码，测试集上的代码模仿即可。

```python
model.eval()  # 设置模型为评估模式
correct = 0
total = 0
with torch.no_grad():  # 关闭梯度计算
    for inputs, labels in val_loader:
        outputs = model(inputs)  # 前向传播
        _, predicted = torch.max(outputs.data, 1)  # 获取预测结果
        total += labels.size(0)  # 累加样本总数
        correct += (predicted == labels).sum().item()  # 累加预测正确的样本数
accuracy = 100 * correct / total  # 计算准确率
print(f'Validation Accuracy: {accuracy:.2f}%')
```
