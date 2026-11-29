---
title: 沿时间反向传播与梯度病理
description: BPTT 的完整推导、Jacobian 连乘，以及梯度消失与爆炸的定量分析
---

# 沿时间反向传播与梯度病理

要把 RNN 训练起来，仍然用梯度下降。但参数在所有时间步共享，所以求梯度时必须把网络沿时间展开成一张深度为 $T$ 的前馈计算图，再反向传播。这种特殊的反向传播称为**沿时间反向传播**（Backpropagation Through Time, BPTT）。

本节把 BPTT 的推导写完整，然后用 Jacobian 的连乘把“梯度为什么会消失/爆炸”量化出来。这部分看起来只是矩阵求导，但它决定了后面所有门控结构的设计动机。

## 损失与记号

设第 $t$ 步的损失为 $\mathcal{L}_t(\hat{y}_t,y_t)$，整条序列的损失是各步之和：

$$
\mathcal{L} = \sum_{t=1}^{T}\mathcal{L}_t(\hat{y}_t,y_t).
\tag{3.3}
$$

记

$$
z_t = W x_t + U h_{t-1} + b,
\qquad
h_t = \tanh(z_t),
\qquad
\hat{y}_t = V h_t + \theta .
$$

在 BPTT 中，最重要的一组量是**状态梯度**

$$
\delta_t \equiv \frac{\partial \mathcal{L}}{\partial h_t}.
$$

它衡量“如果把第 $t$ 步的隐藏状态改动一点，总损失会变多少”。所有参数的梯度最终都可以由 $\delta_t$ 拼出来。

## 状态梯度的递推

$h_t$ 会影响两件事：当前的输出 $\hat{y}_t$，以及下一步的状态 $h_{t+1}$。由多元链式法则，

$$
\delta_t
= \underbrace{\left(\frac{\partial \hat{y}_t}{\partial h_t}\right)^{\!\top}
\frac{\partial \mathcal{L}_t}{\partial \hat{y}_t}}_{\text{来自当前输出}}
\;+\;
\underbrace{\left(\frac{\partial h_{t+1}}{\partial h_t}\right)^{\!\top}\delta_{t+1}}_{\text{来自未来}} .
\tag{3.4}
$$

其中第一项是 $V^\top \frac{\partial \mathcal{L}_t}{\partial \hat{y}_t}$，第二项把未来传回来的梯度“逆着时间”搬回来。当 $t=T$ 时没有未来，$\delta_T = V^\top \frac{\partial \mathcal{L}_T}{\partial \hat{y}_T}$。

把式 (3.4) 按分量写出来会更清楚。设 $h_{t+1}=f(z_{t+1})$、$z_{t+1}=Wh_t+\cdots$，则

$$
\frac{\partial h_{t+1,k}}{\partial h_{t,i}}
=\tanh'(z_{t+1,k})\,U_{ki},
$$

代回链式法则：

$$
\delta_{t,i}
=\frac{\partial\mathcal{L}_t}{\partial h_{t,i}}
+\sum_k \delta_{t+1,k}\,\tanh'(z_{t+1,k})\,U_{ki}.
$$

写成矩阵就是

$$
\delta_t
=\Bigl(\frac{\partial \mathcal{L}_t}{\partial h_t}\Bigr)
+\operatorname{diag}\bigl(1-h_{t+1}^{\odot 2}\bigr)U^{\top}\delta_{t+1},
$$

它与式 (3.6) 的连乘形式完全等价——只是把“未来所有步的贡献”写成了递推。

关键的因子是**单步 Jacobian**

$$
J_t \equiv \frac{\partial h_t}{\partial h_{t-1}}
= \operatorname{diag}\!\bigl(1-h_t^{\odot 2}\bigr)\, U,
\tag{3.5}
$$

其中 $h_t^{\odot 2}$ 表示逐元素平方。注意它是“对角矩阵乘 $U$”：对角阵来自 $\tanh$ 的导数 $1-\tanh^2$，$U$ 来自线性项。

把式 (3.4) 递归展开，就得到显式表达式：

$$
\delta_t
= \sum_{s=t}^{T}
\left(\prod_{j=t+1}^{s} J_j\right)^{\!\top}
V^\top \frac{\partial \mathcal{L}_s}{\partial \hat{y}_s}.
\tag{3.6}
$$

这里约定空乘积为单位阵。式 (3.6) 说明：**第 $s$ 步的误差要影响第 $t$ 步的参数，中间必须穿过 $s-t$ 个 Jacobian 的连乘**。序列越长，这段乘积就越长——梯度消失或爆炸的全部秘密都在这里。

## 参数梯度

有了 $\delta_t$，参数的梯度非常规整。先算对 $z_t$ 的梯度：

$$
\frac{\partial \mathcal{L}}{\partial z_t}
= \operatorname{diag}\!\bigl(1-h_t^{\odot 2}\bigr)\, \delta_t
\equiv \tilde{\delta}_t .
$$

再由 $z_t = W x_t + U h_{t-1} + b$ 且参数共享，对所有时间步求和：

$$
\frac{\partial \mathcal{L}}{\partial U} = \sum_{t=1}^{T} \tilde{\delta}_t\, h_{t-1}^{\top},
\qquad
\frac{\partial \mathcal{L}}{\partial W} = \sum_{t=1}^{T} \tilde{\delta}_t\, x_t^{\top},
\qquad
\frac{\partial \mathcal{L}}{\partial b} = \sum_{t=1}^{T} \tilde{\delta}_t .
\tag{3.7}
$$

输出层的梯度是普通的单步反传：$\frac{\partial \mathcal{L}}{\partial V}=\sum_t \frac{\partial \mathcal{L}_t}{\partial \hat{y}_t} h_t^\top$。

注意式 (3.7) 的结构：**每个时间步贡献一个外积，再全部相加**。这就是 BPTT 的全部计算。它的代价与序列长度成正比，我们会在第 3.4 节仔细算这笔账。

## 梯度消失与爆炸的定量刻画

现在来看式 (3.6) 里那段连乘。取算子范数（最大奇异值），由次乘性：

$$
\left\|\prod_{j=t+1}^{s} J_j\right\|_2
\le \prod_{j=t+1}^{s}\|J_j\|_2
\le \prod_{j=t+1}^{s}\Bigl(\underbrace{\sup_z|\tanh'(z)|}_{\le 1}\cdot \|U\|_2\Bigr)
\le \|U\|_2^{\,s-t}.
\tag{3.8}
$$

更精细地，记 $\gamma_U=\|U\|_2$、$\gamma_{\tanh}=\sup_z|\tanh'(z)|\le 1$，则

$$
\left\|\prod_{j=t+1}^{s} J_j\right\|_2
\le \bigl(\gamma_U\,\gamma_{\tanh}\bigr)^{s-t}.
\tag{3.9}
$$

于是有三种命运：

- **$\gamma_U\gamma_{\tanh}<1$**：连乘随距离指数衰减，远处的误差传不回来——**梯度消失**。
- **$\gamma_U\gamma_{\tanh}>1$**：连乘指数增长，梯度爆炸，训练出现 loss 尖峰甚至 NaN。
- **恰好等于 1**：理论上可以保持，但这要求 $\tanh$ 始终工作在线性区，实际上几乎不可能。

这里有一个容易被忽略的点：即使 $\|U\|_2$ 略大于 1，只要 $\tanh$ 饱和（$\gamma_{\tanh}$ 很小），乘积仍然会衰减。**$\tanh$ 的饱和是梯度消失的第二个源头**，它与 $U$ 的谱性质叠加在一起。Bengio 等人[[2]](./references.md#ref-2) 系统分析了这一点，Pascanu 等人[[3]](./references.md#ref-3) 则给出了爆炸的判定与裁剪方案。

<Box type="example" title="例 3.1（梯度衰减有多快）" id="ex-3-1">

取 $U=0.9$，并乐观地假设每一步 $\tanh'$ 都是 $0.9$，则单步缩放因子是 $0.81$：

| 间隔 $\Delta t$ | 10 | 20 | 50 | 100 |
|---|---|---|---|---|
| $0.81^{\Delta t}$ | $0.12$ | $0.015$ | $2.6\times10^{-5}$ | $6.6\times10^{-10}$ |

也就是说，**十几步之前的误差信号就已经衰减到不足原来的十分之一**，五十步之后基本为零。真实网络里 $\tanh'$ 往往更小（0.5 甚至更低），衰减只会更快。

反过来，若 $U=1.19$、$\tanh'=1$，则 $1.19^{50}\approx 5.4\times10^{3}$，$1.19^{100}\approx 3\times10^{7}$——梯度爆炸同样是指数级的。

</Box>

<figure class="fai-fig">
  <img src="../assets/figures/rnn/grad.svg" alt="梯度缩放因子随时间间隔的变化" width="620">
  <figcaption>图 3.3　梯度缩放因子随“时间间隔”的变化（对数纵轴）。$0.81^{\Delta t}$ 快速消失，$1.19^{\Delta t}$ 快速爆炸，只有恰好在 1 附近才能把信号传远。</figcaption>
</figure>

## 三条常见的补救思路

面对式 (3.9)，工业界和学术界摸索出三条路，它们分别对应“改 $U$”“改梯度”“改结构”。

**第一，约束 $U$ 的谱。** 如果让 $U$ 是正交矩阵，则 $\|U\|_2=1$，连乘只剩下 $\tanh'$ 的衰减。这就是正交 RNN（uRNN）等工作的出发点。但正交性只能消除 $U$ 带来的指数项，$\tanh$ 的饱和仍在，所以它只能延缓、不能根治。实践中另一种等价做法是把 $U$ 初始化为单位阵或正交阵，让训练起点落在“梯度不爆炸”的区域。

**第二，裁剪梯度。** 梯度爆炸比消失好处理得多：只要把梯度范数限制在一个阈值内即可。设当前梯度为 $g$、阈值为 $c$，做

$$
g \leftarrow
\begin{cases}
g, & \|g\|_2 \le c,\\[2pt]
\dfrac{c}{\|g\|_2}\,g, & \|g\|_2 > c .
\end{cases}
\tag{3.10}
$$

这相当于把更新步长限制在 $c$ 以内，避免一次异常的大梯度把参数打飞。注意它**只解决爆炸，不解决消失**：梯度已经接近零时，裁剪无能为力。

**第三，截断 BPTT。** 不在整条序列上反传，而是每 $k$ 步截断一次（$k$ 通常取几十到几百），只在这 $k$ 步内计算梯度。代价是梯度有偏——超过 $k$ 步的依赖被强行忽略；收益是显存从 $O(T)$ 降到 $O(k)$，训练可以处理任意长的序列。实践中常配合“状态 detach”：每 $k$ 步把隐藏状态从计算图中摘出来，继续往后跑，但不再回传。

这三条思路都有明显天花板：正交约束保不住 $\tanh$ 的饱和，裁剪救不了消失，截断则直接放弃长依赖。真正从结构上解决问题的，是下一节的门控。

## 一个信息论的视角

在进入 LSTM 之前，值得从信息量上理解“为什么朴素 RNN 记不住长历史”。

隐藏状态 $h_t\in\mathbb{R}^d$ 是一个 $d$ 维实向量。即使每个分量都理想地携带 1 bit 信息，整个状态也只有 $O(d)$ bit 的容量。而长度为 $T$ 的输入序列，其信息量随 $T$ 线性增长。当 $T\gg d$ 时，**用固定维度的状态去无损概括历史是不可能的**——这不是优化问题，而是容量问题。

所以循环网络注定要做“有损压缩”：它必须学会丢弃不重要的信息、保留重要的信息。朴素 RNN 没有“选择”的机制，只能把所有信息一视同仁地压进同一个向量，再由 $\tanh$ 非线性强行 squash；而 LSTM 的门控，本质上就是给这个压缩过程加上了**可学习的取舍**。

下一节我们就把这个“取舍”写成公式。
