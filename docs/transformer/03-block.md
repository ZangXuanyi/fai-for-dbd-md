---
title: Transformer Block
description: 残差流、LayerNorm 与 RMSNorm、FFN，以及 Pre-LN 与 Post-LN 的梯度差异
---

# Transformer Block

单层注意力只是一个“混合 token”的操作。真正堆成 100 层还能训练，靠的是外面这一圈结构：残差、归一化、前馈网络。这一节把它们逐个写清楚，并解释 Pre-LN 为什么成了现代大模型的默认选择。

## 残差流

把第 $\ell$ 层的输入记作 $\mathbf{x}^{(\ell)}\in\mathbb{R}^{n\times d}$。一个 Block 可以抽象成

$$
\mathbf{x}^{(\ell+1)}=\mathbf{x}^{(\ell)}+F_\ell\bigl(\mathbf{x}^{(\ell)}\bigr),
\tag{4.12}
$$

其中 $F_\ell$ 是“注意力或 FFN + 归一化”组成的子层。所有层共享同一条宽度为 $d$ 的**残差流**（residual stream），子层只是往里“读”和“写”。

这个结构对梯度的意义是直接的：

$$
\frac{\partial\mathbf{x}^{(L)}}{\partial\mathbf{x}^{(\ell)}}
=\prod_{j=\ell}^{L-1}\Bigl(\mathbf{I}+\frac{\partial F_j}{\partial\mathbf{x}^{(j)}}\Bigr).
\tag{4.13}
$$

展开后，乘积里始终包含一个恒等项 $\mathbf{I}$：**即使所有 $\partial F_j$ 都很小，梯度也能沿恒等路径原样传回去**。这是 ResNet 思想在 Transformer 里的延续，也是“100 层还能训”的第一个前提。

<figure class="fai-fig">
  <img src="../assets/figures/transformer/block.svg" alt="经典 Transformer Block 的结构" width="420">
  <figcaption>图 4.2　一个经典 Transformer Block：Pre-LN 排列下的“归一化 → 子层 → 残差相加”，注意力与 FFN 各占一半。</figcaption>
</figure>

## 归一化：LayerNorm 与 RMSNorm

### LayerNorm

对每个 token 的 $d$ 维向量 $\mathbf{x}$，LayerNorm 做

$$
\operatorname{LN}(\mathbf{x})
=\boldsymbol{\gamma}\odot\frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\epsilon}}+\boldsymbol{\beta},
\qquad
\mu=\frac{1}{d}\sum_i x_i,\quad
\sigma^2=\frac{1}{d}\sum_i (x_i-\mu)^2,
\tag{4.14}
$$

其中 $\boldsymbol{\gamma},\boldsymbol{\beta}\in\mathbb{R}^d$ 是可学习的缩放与平移。

它做的是“逐样本、跨特征”的标准化：把每个 token 的表示拉到均值 0、方差 1，再让模型学回一个合适的尺度。为什么这有用？一个常见的解释是它让每一层的输入分布保持稳定，从而允许更大的学习率；更严格的分析（Ba 等人[[9]](./references.md#ref-9)）指出，LayerNorm 对参数的梯度具有尺度不变性——把 $\mathbf{W}$ 乘上一个常数，损失不变，梯度会被自动修正。这解释了它对初始化和学习率的鲁棒性。

### RMSNorm

RMSNorm（Zhang 与 Sennrich[[10]](./references.md#ref-10)）去掉了去均值与平移：

$$
\operatorname{RMSNorm}(\mathbf{x})
=\boldsymbol{\gamma}\odot\frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_i x_i^2+\epsilon}}.
\tag{4.15}
$$

它假设“均值偏移不重要，重要的是尺度”。好处是少了一次求均值和减法，kernel 更简单；在 LLaMA 等模型里实测效果与 LayerNorm 相当，速度略快。这个改动本身没有深刻的理论，更多是工程上的取舍。

## 前馈网络

每个 Block 的第二个子层是逐 token 的 MLP：

$$
\operatorname{FFN}(\mathbf{x})
=\sigma\bigl(\mathbf{x}\mathbf{W}_1+\mathbf{b}_1\bigr)\mathbf{W}_2+\mathbf{b}_2,
\qquad
\mathbf{W}_1\in\mathbb{R}^{d\times d_{ff}},\;
\mathbf{W}_2\in\mathbb{R}^{d_{ff}\times d},
\tag{4.16}
$$

原始 Transformer 取 $d_{ff}=4d$，激活 $\sigma$ 为 ReLU；后来常用 GELU。参数量是 $2\cdot 4d^2=8d^2$，是注意力层（$4d^2$）的两倍。

现代模型多用 **SwiGLU**（Shazeer[[11]](./references.md#ref-11)）：

$$
\operatorname{FFN}_{\text{SwiGLU}}(\mathbf{x})
=\bigl(\operatorname{Swish}(\mathbf{x}\mathbf{W}_1)\odot\mathbf{x}\mathbf{W}_3\bigr)\mathbf{W}_2,
\tag{4.17}
$$

它有三个矩阵，为了保持参数量不变，通常取 $d_{ff}=\tfrac{8}{3}d$ 而不是 $4d$。GLU 类结构让“门控”进入了 FFN：一个分支做非线性，另一个分支做线性门，逐元素相乘。这和第 3 章 LSTM 的门控是同一个思想——**用数据决定放行多少**。

为什么 FFN 要这么宽？一个直观的解释是：注意力负责“在 token 之间搬运信息”，FFN 负责“对每个 token 做非线性变换”，后者需要更大的中间空间来存储知识。这个说法有实验支持（FFN 参数占了模型的大部分，剪掉 FFN 对知识类任务伤害最大），但“为什么恰好是 $4d$”同样是一个经验常数，没有第一性原理。

## Pre-LN 与 Post-LN

归一化放在残差的哪里，决定了深层训练的性质。两种排列：

$$
\text{Post-LN:}\quad
\mathbf{x}^{(\ell+1)}=\operatorname{LN}\Bigl(\mathbf{x}^{(\ell)}+F_\ell\bigl(\mathbf{x}^{(\ell)}\bigr)\Bigr),
\tag{4.18}
$$

$$
\text{Pre-LN:}\quad
\mathbf{x}^{(\ell+1)}=\mathbf{x}^{(\ell)}+F_\ell\bigl(\operatorname{LN}(\mathbf{x}^{(\ell)})\bigr).
\tag{4.19}
$$

<figure class="fai-fig">
  <img src="../assets/figures/transformer/preln.svg" alt="Pre-LN 与 Post-LN 的结构对比" width="620">
  <figcaption>图 4.3　Pre-LN（左）与 Post-LN（右）：前者把归一化放在子层入口，残差路径上没有任何归一化；后者在残差相加之后归一化。</figcaption>
</figure>

差别在梯度上。对 Pre-LN，残差路径是纯恒等：

$$
\frac{\partial\mathbf{x}^{(\ell+1)}}{\partial\mathbf{x}^{(\ell)}}
=\mathbf{I}+\frac{\partial F_\ell(\operatorname{LN}(\mathbf{x}^{(\ell)}))}{\partial\mathbf{x}^{(\ell)}},
$$

恒等项没有任何缩放，梯度可以无衰减地跨层回传。对 Post-LN，路径上多了一个 $\operatorname{LN}$ 的 Jacobian：

$$
\frac{\partial\mathbf{x}^{(\ell+1)}}{\partial\mathbf{x}^{(\ell)}}
=\mathbf{J}_{\operatorname{LN}}\Bigl(\mathbf{I}+\frac{\partial F_\ell}{\partial\mathbf{x}^{(\ell)}}\Bigr),
$$

而 $\mathbf{J}_{\operatorname{LN}}$ 在“均值方向”与“归一化方向”上的特征值为 0，其余方向为 $\gamma_i/\sigma$；Post-LN 的输入是 $\mathbf{x}+F(\mathbf{x})$，其 $\sigma=\sqrt{1+\operatorname{Var}F}>1$，所以这些特征值的模通常小于 1，连乘之后梯度会衰减（这与“初始化时输出端梯度偏大”作用于不同位置，并不矛盾）。Xiong 等人[[12]](./references.md#ref-12) 的分析指出：Post-LN 在初始化时输出层附近的梯度很大，需要**学习率预热**（warmup）才能稳住；Pre-LN 则对 warmup 不敏感，可以直接用较大的学习率。

这就是为什么 GPT-2 之后的模型几乎都用 Pre-LN（或它的变体），而原始 Transformer 用的是 Post-LN + warmup。

## 参数量账本

一层（Pre-LN、$d_{ff}=4d$）的参数量：

| 组件 | 参数量 |
|---|---|
| $\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V,\mathbf{W}_O$ | $4d^2$ |
| FFN（两层） | $8d^2$ |
| 两个 LayerNorm | $4d$ |
| 合计 | $\approx 12d^2$ |

加上词嵌入 $Vd$（若输出层与嵌入共享权重，则不再另算），总参数量约为

$$
N\approx 12\,L\,d^2+2Vd .
\tag{4.20}
$$

举个数：$L=32$、$d=4096$、$V=32000$，则 $12\times32\times4096^2\approx6.4\times10^{9}$，加上嵌入约 $2.6\times10^{8}$，总计约 6.7B——与 LLaMA-7B 的量级吻合（实际 6.7B）。

这个账本说明：**大模型的参数主要花在 FFN 上（$8d^2$ 对 $4d^2$），而不是注意力上**。所以“注意力是 Transformer 的核心”说的是计算结构，不是参数分布。

## 一个旁证：Block 的通用性

这套“归一化 → 子层 → 残差”的 Block 并不只用于语言模型。扩散模型的去噪主干最初是 UNet，后来也被换成了纯 Transformer 的 DiT（Peebles 与 Xie）：把潜变量切成 patch、用 adaLN 注入时间步条件，其余结构与语言模型里的 Block 几乎一致。同一个 Block 能在图像与文本上通用，说明它抓住的是“深度残差 + 注意力 + 逐位置非线性”这个通用骨架，而不是某种模态特有的归纳偏置。

## 小结

- 残差提供恒等路径，是深层可训练的前提；
- LayerNorm 稳定尺度、提供尺度不变的梯度；RMSNorm 是它的轻量版；
- FFN 占参数大头，SwiGLU 把门控引入 FFN；
- Pre-LN 的残差路径更“干净”，是现代大模型的默认选择；Post-LN 需要 warmup。
