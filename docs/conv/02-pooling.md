---
title: 池化层
description: 最大池化与平均池化的前向传播、反向传播，以及 PyTorch 中的实现
---

# 池化层

卷积层虽然大大降低了参数量，但仍然需要一个核函数来进行局部加权映射，这个核函数是可学习的。既然可以学习，那就需要算力。对于多数任务而言，我们并不需要那么精确的局部映射，而是希望在空间上进行降采样，保留主要特征，此时卷积层就“太重了”。而池化层，正是为此而设计的。

## 池化层及其前向传播

池化层的思路和卷积层差不多：在输入特征图上滑动一个窗口，计算窗口内的某种统计量（如最大值、平均值）作为输出。不同的是，池化层没有可学习的参数，它只执行固定的操作，因此计算开销更小。

最常见的池化方式就是求最大值和平均值，对应叫做“最大池化”和“平均池化”。设输入特征图为 $\mathbf{X} \in \mathbb{R}^{C \times H \times W}$，池化窗口大小为 $k_h \times k_w$，步长为 $s$，则输出特征图 $\mathbf{Y} \in \mathbb{R}^{C \times H_{\text{out}} \times W_{\text{out}}}$ 的每个元素计算如下：

$$
\mathbf{Y}_{c,i,j} = \operatorname{pool}\left(\mathbf{X}_{c,\; is-p : is-p+k_h,\; js-p : js-p+k_w}\right),
$$

其中 $\operatorname{pool}$ 可以是 $\max$ 或 $\operatorname{mean}$，表示在窗口内取最大值或平均值。可以看到这个公式和卷积层如出一辙。

所以自然可以引入池化窗口的填充和步长这两个超参数，最终输出特征图的空间尺寸和卷积层的式 (2.6) 完全一致！只是输出的通道数和输入通道数一致而已。注意填充的取值语义：`MaxPool2d` 用 $-\infty$ 填充（边界不会被误选为最大值），`AvgPool2d` 默认 `count_include_pad=True`（$p>0$ 时分母仍是 $k_hk_w$，边界均值会被压小），需要时改成 `False`。

池化层没有可以学习的参数（现代框架如此；LeNet-5 的 S2/S4 子采样层还带可训练的缩放与偏置，那是历史特例），因此它不会像卷积层那样通过梯度下降来更新权重。它的主要作用是降低特征图的空间尺寸，从而减少计算量和内存占用，同时也能在一定程度上提供**平移不变性**：只要最大值还在窗口内，小幅平移不会改变最大池化的输出。注意这里是“不变性”而不是“等变性”——池化会丢掉精确位置，这恰恰是分类任务想要的。

一般不会堆叠多个池化层。我们更多的是将池化层放在卷积层的后面，将较繁琐的卷积层输出的特征图进行降采样，减少后续层的计算负担。

## 池化层的反向传播

池化层虽然不参与学习，但依然是神经网络的组成部分（类似激活函数），所以依然需要反向传播、计算梯度。

对于最大池化，反向传播的关键是找到在前向传播中被选为最大值的那个输入位置。设上游梯度为 $\frac{\partial \mathcal{L}}{\partial \mathbf{Y}}$，则对于每个池化窗口，只有最大值对应的输入位置会接收到梯度，其余位置的梯度为零。

对于平均池化，反向传播则是将上游梯度均匀分配到池化窗口内的所有输入位置。当窗口互不重叠（即 $s = k_h$、$s = k_w$）时，每个输入位置接收到的梯度为

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{X}_{c, i, j}} = \frac{1}{k_h \cdot k_w} \cdot \frac{\partial \mathcal{L}}{\partial \mathbf{Y}_{c, \lfloor i/s \rfloor, \lfloor j/s \rfloor}} .
$$

如果窗口之间有重叠（$s < k$），同一个输入位置会出现在多个窗口里，此时要把来自各窗口的贡献**累加**，而不能只乘一次系数。

## PyTorch 中的池化层

在 PyTorch 中，池化层由 `torch.nn.MaxPool2d` 和 `torch.nn.AvgPool2d` 类实现。其构造函数的主要参数包括：

- `kernel_size`：池化窗口的空间尺寸 $(k_h, k_w)$，可以是单个整数（表示方形窗口）或一个二元组。
- `stride`：步长 $s$，默认为池化窗口大小。
- `padding`：边界填充 $p$，默认为 0（`MaxPool2d` 填 $-\infty$，`AvgPool2d` 填 0，见上文）。

使用示例：

```python
import torch
import torch.nn as nn
max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
input_tensor = torch.randn(1, 3, 32, 32)  # Batch size 1, 3 channels, 32x32 image
output_tensor = max_pool(input_tensor)
print(output_tensor.shape)  # torch.Size([1, 3, 16, 16])，因为 stride=2
```

在神经网络中一般放在卷积层的后面，作为特征图的降采样操作。例如：

```python
class CNNWithPooling(nn.Module):
    def __init__(self):
        super(CNNWithPooling, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, stride=2)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=1, padding=1)
        self.fc = nn.Linear(32 * 8 * 8, 10)  # 假设输入图像为 32x32

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.fc(x)
        return x
```
