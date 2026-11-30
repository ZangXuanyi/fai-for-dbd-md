---
title: PyTorch 实践
description: nn.RNN/LSTM/GRU 的用法、变长序列、梯度裁剪与截断 BPTT
---

# PyTorch 实践

PyTorch 把 RNN、LSTM、GRU 都封装好了，连计算图都不用自己画。这一节讲清楚三件事：**张量形状**、**变长序列怎么处理**、以及**训练循环网络的几个必备技巧**。

## 基本用法与形状

`nn.RNN`、`nn.LSTM`、`nn.GRU` 的接口几乎一致。以 `nn.RNN` 为例：

```python
import torch
import torch.nn as nn

rnn = nn.RNN(input_size=32, hidden_size=64, num_layers=2,
             batch_first=True, bidirectional=False)

x = torch.randn(8, 20, 32)      # (batch, seq_len, input_size)
out, h_n = rnn(x)
print(out.shape, h_n.shape)     # (8, 20, 64)  (2, 8, 64)
```

几个容易混淆的点：

- `batch_first=True` 时输入是 `(B, T, d_x)`，否则是 `(T, B, d_x)`。**默认是 `False`**，这是新手最常踩的坑。
- `out` 是每个时间步的隐藏状态，形状 `(B, T, d_h)`（双向时最后一维是 `2*d_h`）。
- `h_n` 是每一层各自的最终状态（`h_n[-1]` 才是最后一层），形状 `(num_layers, B, d_h)`。做 Many-to-One 分类时通常用 `h_n[-1]`，而不是 `out[:, -1, :]`——两者在单向、无 dropout 时相同，但用 `h_n` 更稳妥（尤其是多层/双向时）。
- LSTM 还会多返回一个细胞状态 `c_n`，形状与 `h_n` 相同。

一个最小的 Many-to-One 分类器：

```python
class RNNClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, (h_n, c_n) = self.rnn(x)
        return self.fc(h_n[-1])
```

## 变长序列：pack 与 pad

真实数据里每条序列长度不同。最朴素的做法是补零到同一长度，但这样会把大量无效的零喂进 RNN，既浪费计算，也会污染最终状态。

PyTorch 的方案是 `pack_padded_sequence`：

```python
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# lengths 须在 CPU 上；顺序任意，enforce_sorted=False 会自动排序
lengths = torch.tensor([20, 17, 9, 5])
x = torch.randn(4, 20, 32)

packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
out, h_n = rnn(packed)          # 若 rnn 是 LSTM，则为 out, (h_n, c_n)
out, _ = pad_packed_sequence(out, batch_first=True, total_length=20)
```

`enforce_sorted=False` 会自动排序并在内部还原顺序，省去手工排序的麻烦。**注意**：`h_n` 取的是每条序列最后一个**有效**时间步的状态，而不是补零后的最后一步——这正是我们要的。

如果需要的是“每个时间步的输出”，记得用 `pad_packed_sequence` 还原成 `(B, T, d_h)`，无效位置会是零。

## 三个训练技巧

### 1. 梯度裁剪

第 3.2 节说过，梯度爆炸可以用范数裁剪控制。PyTorch 一行搞定：

```python
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

`max_norm` 通常取 1 到 5。裁剪要放在 `backward()` 之后、`step()` 之前。

### 2. 遗忘门偏置初始化

这是训练 LSTM 时最实用、也最容易被忽略的技巧：把遗忘门的偏置初始化为 1（甚至 2），让训练开始时 $f_t\approx\sigma(1)\approx0.73$ 而不是 $0.5$。这样模型一开始就倾向于“记住”，长程梯度更容易传起来。

```python
def init_lstm(model):
    for name, p in model.named_parameters():
        if 'weight_ih' in name:
            nn.init.xavier_uniform_(p)
        elif 'weight_hh' in name:
            nn.init.orthogonal_(p)
        elif 'bias' in name:
            nn.init.zeros_(p)
            n = p.size(0)
            # 四个门的偏置按 [input, forget, cell, output] 排列
            p.data[n // 4 : n // 2].fill_(1.0)
```

### 3. 截断 BPTT

序列很长（比如整本书）时，整条反传会 OOM。做法是把序列切成定长片段，每段反传一次，但**状态要跨段传递、梯度只在段内回传**：

```python
state = None
for chunk in chunks:                 # 每段形状 (B, k, d_x)
    if state is not None:
        state = tuple(s.detach() for s in state)   # 断开历史梯度
    out, state = model(chunk, state)
    loss = criterion(out, target_chunk)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

`detach()` 是关键：它让状态继续往前传，但不把梯度带回上一段。代价是超过 $k$ 步的依赖学不到——这是显存与长程依赖之间的取舍。

## 性能提示

- **优先用 cuDNN 实现**：`nn.LSTM`/`nn.GRU` 在 GPU 上会调用 cuDNN 的融合 kernel，比手写循环快得多；`nn.RNN` 也有优化实现。
- **批大小比层数更重要**：RNN 的每一步都是小矩阵乘，批越大、GPU 占用率越高。显存不够时，优先减层数、用梯度检查点，而不是把 batch 降到 1。
- **少用 `dropout` 堆叠**：`nn.LSTM(..., dropout=0.1)` 只在层与层之间生效，单层网络加 dropout 不会起作用。
- **不要在 batch 之间复用隐藏状态**：除非你确实在做一个连续的长流，否则每个 batch 都要重置 `h0`（默认就是零），否则样本之间会“串味”。

## 一个完整的训练循环

把上面的技巧拼起来，就是一个可以跑的例子（以字符级语言模型为例）：

```python
class CharLM(nn.Module):
    def __init__(self, vocab_size, hidden_size=256):
        super().__init__()
        self.lstm = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size,
                            num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden_size, vocab_size)   # 隐状态 → 词表 logits

    def forward(self, x):
        out, _ = self.lstm(x)           # (B, T, hidden_size)
        return self.head(out)           # (B, T, vocab_size)

model = CharLM(vocab_size)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

for epoch in range(num_epochs):
    model.train()
    for x, y in loader:                 # x: (B, T), y: (B, T)
        x_onehot = torch.nn.functional.one_hot(x, vocab_size).float()
        logits = model(x_onehot)
        loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
```

这里的训练方式本身就是 teacher forcing：每一步输入的都是真实的前缀，而不是模型自己上一步的输出，输入与目标天然错开一位。Seq2Seq 里的 teacher forcing 及其带来的训练/推理不一致，会在下一节展开。

## 小结

PyTorch 把循环层的实现细节都藏起来了，但**形状、变长处理、状态管理**这三件事仍然要自己操心。写 RNN 代码时，先确认 `batch_first`、再确认 `h_n` 的取法、最后确认状态有没有被错误地跨 batch 复用——大部分“模型不收敛”的 bug 都出在这三处。
