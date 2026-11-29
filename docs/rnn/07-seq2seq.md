---
title: 序列到序列与 Bahdanau 注意力
description: 编码器–解码器、教师强制、上下文瓶颈，以及注意力如何通向 Transformer
---

# 序列到序列与 Bahdanau 注意力

前面的 RNN 默认输入输出等长（同步 Many-to-Many），或者把整条序列压成一个标签（Many-to-One）。但机器翻译、摘要、语音识别这类任务，**输入和输出都是变长的，而且长度彼此不同**：中文“你好”是两个词，英文“Hello”是一个词；古文译成现代汉语往往更长。

这类问题的形式化描述是：给定源序列 $\mathbf{x}=(x_1,\dots,x_T)$，生成目标序列 $\mathbf{y}=(y_1,\dots,y_{T'})$，其中 $T$ 与 $T'$ 不必相等。传统的 RNN 分类器只能处理 $T'=1$，同步结构要求 $T'=T$，都不够用。

2014 年，Sutskever 等人[[18]](./references.md#ref-18) 与 Cho 等人[[19]](./references.md#ref-19) 几乎同时独立地提出了**序列到序列模型**（Seq2Seq）：用两个 RNN 级联，一个负责“读”，一个负责“写”。

## 编码器–解码器框架

Seq2Seq 的核心思想一句话就能概括：**先用一个 RNN 把任意长的输入压缩成固定长度的上下文向量，再用另一个 RNN 把它解压成任意长的输出。**

设编码器为 $f_{\text{enc}}$、解码器为 $f_{\text{dec}}$，则

$$
\mathbf{h}_t^{\text{enc}} = f_{\text{enc}}\bigl(x_t, \mathbf{h}_{t-1}^{\text{enc}}\bigr),
\qquad t=1,\dots,T,
\tag{3.32}
$$

$$
\mathbf{c} = q\bigl(\mathbf{h}_1^{\text{enc}},\dots,\mathbf{h}_T^{\text{enc}}\bigr),
\tag{3.33}
$$

$$
\mathbf{s}_0 = \phi(\mathbf{c}),
\tag{3.34}
$$

$$
\mathbf{s}_i = f_{\text{dec}}\bigl(y_{i-1}, \mathbf{s}_{i-1}, \mathbf{c}\bigr),
\qquad i=1,\dots,T',
\tag{3.35}
$$

$$
P(y_i \mid y_{<i}, \mathbf{x}) = \operatorname{softmax}\bigl(W_o \mathbf{s}_i + b_o\bigr).
\tag{3.36}
$$

其中 $q(\cdot)$ 把编码器的全部隐藏状态汇总成上下文向量，最简单的取法是 $q=\mathbf{h}_T^{\text{enc}}$（只取最后一个状态）；$\phi(\cdot)$ 把上下文映射成解码器的初始状态，可以取恒等映射，也可以加一层线性变换。

解码器每一步接收三个信号：上一步生成的 token $y_{i-1}$、自己的上一步状态 $\mathbf{s}_{i-1}$、以及上下文向量 $\mathbf{c}$。

<figure class="fai-fig">
  <img src="../assets/figures/rnn/recursive-structures.svg" alt="编码器–解码器结构" width="620">
  <figcaption>图 3.7　序列到序列的编码器–解码器结构（对应图 3.1 中的异步 Many-to-Many）。</figcaption>
</figure>

### 教师强制

训练时有一个关键技巧：**教师强制**（teacher forcing）[[20]](./references.md#ref-20)。

按式 (3.35)，解码器本应把上一步**自己预测**的 token 作为当前输入。但训练初期预测几乎必错，错误会沿着时间步累积，导致训练极慢甚至发散。教师强制的做法是：无论模型上一步预测了什么，当前步的输入**一律使用真实的 $y_{i-1}$**。

用概率的语言说，训练时最大化的不是模型自己轨迹上的似然，而是真实前缀上的条件似然：

$$
\max_{\theta}\ \sum_{i=1}^{T'} \log P_\theta\bigl(y_i \mid y_{1:i-1}, \mathbf{x}\bigr),
$$

其中条件里的 $y_{1:i-1}$ 始终是真实 token。这让每一步的预测都锚定在正确的历史上，梯度更稳定、收敛更快。

代价是**训练与推理不一致**：推理时没有真实 token，模型只能吃自己的预测，一旦早期出错就会一路错下去。这被称为**曝光偏差**（exposure bias）。常见的缓解手段包括 scheduled sampling（训练时按概率混入模型自己的预测）、beam search、以及强化学习式的序列级目标。

### 上下文瓶颈

Seq2Seq 的结构性问题在于式 (3.33)：**整条源序列被压进一个固定维度的向量 $\mathbf{c}$**。

源句越长，$\mathbf{c}$ 要装的信息越多；而 $\mathbf{c}$ 的维度是固定的。这和 3.1 节说的“固定状态容量有限”是同一个问题，只是发生在句子级别。实验上，Seq2Seq 的翻译质量会随句子长度明显下降，长句尤其糟糕。

解决思路很自然：**不要把所有信息压进一个向量，而是让解码器在每一步自己去“查”编码器的状态**。这就是注意力。

## Bahdanau 注意力

Bahdanau 等人[[21]](./references.md#ref-21) 在 2015 年提出：解码第 $i$ 步时，不再使用单一的 $\mathbf{c}$，而是根据当前解码状态 $\mathbf{s}_{i-1}$ 对编码器的每个隐藏状态 $\mathbf{h}_j^{\text{enc}}$ 计算一个权重，再加权求和：

$$
e_{ij} = a\bigl(\mathbf{s}_{i-1}, \mathbf{h}_j^{\text{enc}}\bigr)
= \mathbf{v}_a^\top \tanh\bigl(W_a \mathbf{s}_{i-1} + U_a \mathbf{h}_j^{\text{enc}}\bigr),
\tag{3.37}
$$

$$
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T}\exp(e_{ik})},
\tag{3.38}
$$

$$
\mathbf{c}_i = \sum_{j=1}^{T} \alpha_{ij}\, \mathbf{h}_j^{\text{enc}} .
\tag{3.39}
$$

然后把这个**随解码步变化的上下文**送进解码器：

$$
\mathbf{s}_i = f_{\text{dec}}\bigl(y_{i-1}, \mathbf{s}_{i-1}, \mathbf{c}_i\bigr).
\tag{3.40}
$$

这里的 $a(\cdot,\cdot)$ 称为**对齐模型**，是一个小型的可学习网络；$\alpha_{ij}$ 是注意力权重，表示“生成第 $i$ 个目标词时，源句第 $j$ 个位置有多重要”。

### 它到底改变了什么

从计算上看，注意力做了三件事：

1. **打破固定瓶颈**：上下文从“一个向量”变成“一组向量的加权和”，信息容量随源句长度增长；
2. **提供可解释的对齐**：$\alpha_{ij}$ 构成的矩阵常常呈现出近似对角线的结构——模型自己学会了词对齐，这在当时非常震撼；
3. **缩短梯度路径**：解码器到编码器任意位置的梯度不再需要穿过整条编码链，而是通过注意力权重直接连过去，长句的梯度传播更好。

第 3 点尤其重要。回顾 3.2 节：RNN 的梯度要穿过 $T$ 个 Jacobian 连乘；而注意力把“任意两个位置”的路径长度从 $O(T)$ 降到了 $O(1)$。这其实就是 Transformer 后来做的事，只是 Bahdanau 还把它挂在 RNN 上。

### 从注意力到 Transformer

把式 (3.37)–(3.39) 抽象一下：查询（query）$\mathbf{s}_{i-1}$ 去和一组键（key）$\mathbf{h}_j$ 算相似度，得到权重，再对值（value，这里与 key 相同）加权求和。这正是 $Q,K,V$ 三元组的雏形：

$$
\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V .
$$

Bahdanau 用的是加性注意力（一个小 MLP），Luong 等人[[22]](./references.md#ref-22) 随后提出乘性注意力（直接内积），计算更快、也更容易并行。而 2017 年的 Transformer[[23]](./references.md#ref-23) 做了最后一步跳跃：**既然注意力已经能直接连接任意两个位置，为什么还要 RNN？** 于是它把循环整个拿掉，只保留注意力、前馈层和位置编码——序列建模的范式从此改写。下一章会详细展开 Transformer。

从 RNN 到 Seq2Seq 再到注意力，这条线索其实很清晰：每一代都在**缩短信息与梯度传播的路径**。RNN 让信息沿时间一步一步走；Seq2Seq 把整条序列压成一个向量；注意力让解码器直接看到每个源位置；Transformer 则让所有位置两两直接相连。

## 复杂度小结

- 无注意力的 Seq2Seq：编码 $O(Td^2)$、解码 $O(T'd^2)$，但上下文容量固定为 $O(d)$；
- 加 Bahdanau 注意力：对齐与加权求和每步 $O(Td)$（合计 $O(TT'd)$），上下文向量存储 $O(T'd)$，长句质量显著提升；
- 这也埋下了 $O(T^2)$ 的种子——当 $T$ 很大时，注意力本身的二次成本会成为新瓶颈，这正是第 3.4 节表格里 Transformer 那一行。

## 本章回顾

这一章从“序列不是 i.i.d.”出发，走了这样一条路：

1. 用隐藏状态把历史带进现在（3.1）；
2. 用 BPTT 训练，发现梯度要穿过 Jacobian 连乘，指数消失/爆炸（3.2）；
3. 用门控与细胞状态造一条梯度高速通路（3.3）；
4. 算清训练/推理的时间、显存与并行度，理解 RNN 为什么输给 Transformer（3.4）；
5. 又看到线性递归、并行扫描与 SSM 如何把“循环”以另一种形式带回来（3.5）；
6. 最后用 Seq2Seq 与注意力，把故事接到 Transformer 的门口（3.6–3.7）。

循环网络的故事并没有结束。它只是从“唯一的序列模型”，变成了“序列模型工具箱里的一件工具”——在流式、长上下文、端侧这些场景里，它仍然是很难被替代的那一件。
