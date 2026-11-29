---
title: Transformer 架构
description: 注意力机制的数学、多头与 d_k 之谜、残差与归一化、位置编码、推理优化与当代大模型
---

# Transformer 架构

<Box type="intro" title="本章导读">

- 单头注意力的前向与反向：把 softmax 的 Jacobian 写清楚；
- 缩放因子 $\sqrt{d_k}$ 的方差论证，以及它到底保证了什么；
- 多头注意力的数学结构，以及**为什么 $d_k\approx64$ 或 $128$ 最好——这个问题至今没有完整答案**；
- 残差、LayerNorm/RMSNorm、FFN、Pre-LN 与 Post-LN 的梯度流动；
- 正弦位置编码与 RoPE 的推导、长度外推；
- Tokenizer、词嵌入与 BERT/GPT/T5 三种预训练范式；
- 推理优化：KV cache、MQA/GQA、FlashAttention；
- GPT-2（稠密）与 DeepSeek-V2（稀疏 MoE + MLA）的架构与预训练流程；
- 明确列出**尚未被数学解释**的问题，不用类比糊弄过去。

</Box>

RNN 的梯度消失是绕不开的坎。从 LSTM 到 Seq2Seq 再到 Bahdanau 注意力，人们一直在给“信息沿时间传递”打补丁。Transformer 换了个问法：**既然 RNN 的问题都出在“必须按顺序传”，那为什么还要顺序？**

2017 年的论文《Attention Is All You Need》[[1]](./references.md#ref-1) 给出了答案：把序列中任意两个位置直接用注意力连起来，路径长度从 $O(T)$ 降到 $O(1)$，训练时整条序列可以一次算完。这个改动看起来只是“换了个模块”，实际上把序列建模从“串行计算”改成了“并行计算”，从而让 GPU 真正被喂饱——过去十年大模型的发展，很大程度上建立在这一步之上。

本章的写法与前几章一致：能推导的就推导；推导不出来的，明确标为“尚未解决”，只在最后用直觉补一句。

## 单头自注意力

### 从查询、键、值说起

给定输入序列的表示矩阵 $\mathbf{X}\in\mathbb{R}^{n\times d}$（$n$ 个 token，每个 $d$ 维），注意力先做三个线性投影：

$$
\mathbf{Q}=\mathbf{X}\mathbf{W}_Q,\qquad
\mathbf{K}=\mathbf{X}\mathbf{W}_K,\qquad
\mathbf{V}=\mathbf{X}\mathbf{W}_V,
\tag{4.1}
$$

其中 $\mathbf{W}_Q,\mathbf{W}_K\in\mathbb{R}^{d\times d_k}$，$\mathbf{W}_V\in\mathbb{R}^{d\times d_v}$。然后

$$
\operatorname{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V})
=\operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}\right)\mathbf{V},
\tag{4.2}
$$

softmax 按行进行。把中间的分数矩阵记作 $\mathbf{S}=\mathbf{Q}\mathbf{K}^{\top}/\sqrt{d_k}\in\mathbb{R}^{n\times n}$，注意力权重 $\mathbf{P}=\operatorname{softmax}(\mathbf{S})$，则输出 $\mathbf{O}=\mathbf{P}\mathbf{V}\in\mathbb{R}^{n\times d_v}$。

形状上：$\mathbf{Q}\mathbf{K}^\top$ 是 $n\times n$，$\mathbf{P}$ 是 $n\times n$，$\mathbf{O}$ 是 $n\times d_v$。若 $d_v=d$，输出与输入同形，可以直接接残差。

<figure class="fai-fig">
  <img src="../assets/figures/transformer/attn.svg" alt="单头注意力的计算流程" width="760">
  <figcaption>图 4.1　单头注意力的计算流程：X 投影出 Q、K、V，QKᵀ/√d_k 经 softmax 得到权重 P，再对 V 加权求和。</figcaption>
</figure>

从“检索”的角度看，$\mathbf{Q}$ 是查询、$\mathbf{K}$ 是索引、$\mathbf{V}$ 是内容：每个查询拿自己的向量去和所有键做内积，得到一组相关度，softmax 归一化成权重，再对内容加权平均。与之前 Seq2Seq 的 Bahdanau 注意力[[2]](./references.md#ref-2) 相比，区别在于这里的 $\mathbf{Q},\mathbf{K},\mathbf{V}$ 都由同一个 $\mathbf{X}$ 投影而来（自注意力），且相似度用内积而不是小 MLP。

### 为什么需要三个独立的投影

一个常见的问题是：既然 $\mathbf{Q},\mathbf{K},\mathbf{V}$ 都来自 $\mathbf{X}$，为什么不直接用 $\mathbf{X}\mathbf{X}^\top$？

**第一，相似度不再是固定的。** 直接内积 $\mathbf{X}\mathbf{X}^\top$ 只能表达一种“欧氏相似度”；而

$$
\mathbf{Q}\mathbf{K}^\top=\mathbf{X}\,\mathbf{W}_Q\mathbf{W}_K^\top\,\mathbf{X}^\top
$$

相当于让模型自己学一个**度量矩阵** $\mathbf{M}=\mathbf{W}_Q\mathbf{W}_K^\top$。注意 $\mathbf{M}$ 一般不是对称的，所以“$i$ 关注 $j$”与“$j$ 关注 $i$”的分数可以不同——这正是语言里需要的方向性（主语看谓语与谓语看主语并不对等）[[3]](./references.md#ref-3)。

**第二，路由与内容分离。** $\mathbf{Q},\mathbf{K}$ 只决定“信息往哪流”，$\mathbf{V}$ 决定“流过去的是什么”。这种分离让模型可以在不同头里用不同的度量，而共享同一份内容表示。

### 一个容易被忽略的性质：置换等变

若 $\pi$ 是任意置换，把输入的序列顺序打乱，注意力的输出也会被同样打乱：

$$
\operatorname{Attn}(\mathbf{P}_\pi\mathbf{X})=\mathbf{P}_\pi\operatorname{Attn}(\mathbf{X}).
\tag{4.3}
$$

因为注意力只依赖两两内积，不依赖位置。**这意味着自注意力本身完全不知道词的顺序**——所以必须额外注入位置信息，这正是第 4 节位置编码的动机；而“只能看左边”的因果掩码，则要等到第 6 节讲 GPT 时再引入。


### 反向传播：把 softmax 的 Jacobian 写清楚

设上游传来 $\mathrm{d}\mathbf{O}$。由 $\mathbf{O}=\mathbf{P}\mathbf{V}$：

$$
\mathrm{d}\mathbf{V}=\mathbf{P}^{\top}\mathrm{d}\mathbf{O},
\qquad
\mathrm{d}\mathbf{P}=\mathrm{d}\mathbf{O}\,\mathbf{V}^{\top}.
\tag{4.4}
$$

接下来要穿过 softmax。对一行 $\mathbf{p}=\operatorname{softmax}(\mathbf{s})$，其 Jacobian 是

$$
\frac{\partial p_i}{\partial s_j}=p_i(\delta_{ij}-p_j),
$$

写成矩阵形式，对矩阵 $\mathbf{P}$ 的每一行分别作用：

$$
\mathrm{d}\mathbf{S}
=\mathbf{P}\odot\Bigl(\mathrm{d}\mathbf{P}-\bigl(\mathrm{d}\mathbf{P}\odot\mathbf{P}\bigr)\mathbf{1}\mathbf{1}^{\top}\Bigr),
\tag{4.5}
$$

这个式子也可以逐行推出来。对一行 $\mathbf{p}=\operatorname{softmax}(\mathbf{s})$，由 $p_i=e^{s_i}/\sum_k e^{s_k}$ 求导：

$$
\frac{\partial p_i}{\partial s_j}
=\frac{e^{s_i}\delta_{ij}\sum_k e^{s_k}-e^{s_i}e^{s_j}}{\bigl(\sum_k e^{s_k}\bigr)^2}
=p_i\delta_{ij}-p_ip_j
=p_i(\delta_{ij}-p_j).
$$

于是对任意上游梯度 $g_i=\partial\mathcal{L}/\partial p_i$，

$$
\frac{\partial\mathcal{L}}{\partial s_j}
=\sum_i g_i\,p_i(\delta_{ij}-p_j)
=p_j\Bigl(g_j-\sum_i g_i p_i\Bigr),
$$

写成矩阵就是 $\mathrm{d}\mathbf{S}=\mathbf{P}\odot(\mathrm{d}\mathbf{P}-(\mathrm{d}\mathbf{P}\odot\mathbf{P})\mathbf{1}\mathbf{1}^\top)$。其中 $\mathbf{1}\mathbf{1}^\top$ 把每行的和广播回整行，$\odot$ 是逐元素乘。这一步是注意力反向传播的核心，也是最容易被写错的地方：**减去的不是 $\mathrm{d}\mathbf{P}$ 的行和，而是 $\mathrm{d}\mathbf{P}\odot\mathbf{P}$ 的行和**。

有了 $\mathrm{d}\mathbf{S}$，再用 $\mathbf{S}=\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k}$：

$$
\mathrm{d}\mathbf{Q}=\frac{1}{\sqrt{d_k}}\,\mathrm{d}\mathbf{S}\,\mathbf{K},
\qquad
\mathrm{d}\mathbf{K}=\frac{1}{\sqrt{d_k}}\,\mathrm{d}\mathbf{S}^{\top}\mathbf{Q}.
\tag{4.6}
$$

最后回传到输入和权重：

$$
\mathrm{d}\mathbf{X}
=\mathrm{d}\mathbf{Q}\mathbf{W}_Q^\top+\mathrm{d}\mathbf{K}\mathbf{W}_K^\top+\mathrm{d}\mathbf{V}\mathbf{W}_V^\top,
\qquad
\mathrm{d}\mathbf{W}_Q=\mathbf{X}^\top\mathrm{d}\mathbf{Q},\;
\mathrm{d}\mathbf{W}_K=\mathbf{X}^\top\mathrm{d}\mathbf{K},\;
\mathrm{d}\mathbf{W}_V=\mathbf{X}^\top\mathrm{d}\mathbf{V}.
\tag{4.7}
$$

如果 $\mathbf{Q},\mathbf{K}$ 来自不同的输入（交叉注意力），则 $\mathrm{d}\mathbf{X}_q=\mathrm{d}\mathbf{Q}\mathbf{W}_Q^\top$、$\mathrm{d}\mathbf{X}_{kv}=\mathrm{d}\mathbf{K}\mathbf{W}_K^\top+\mathrm{d}\mathbf{V}\mathbf{W}_V^\top$，两者分别回传。

反向传播需要在前向时保存 $\mathbf{P}$（$n\times n$）——这正是长序列显存爆炸的直接原因：**注意力矩阵本身要占 $O(n^2)$ 的显存**。

### 复杂度

- $\mathbf{Q}\mathbf{K}^\top$：$n^2d_k$ 次乘加；
- softmax：$O(n^2)$；
- $\mathbf{P}\mathbf{V}$：$n^2d_v$。

合计时间 $O(n^2(d_k+d_v))$，显存 $O(n^2)$。当 $n$ 从 512 涨到 32k 时，$n^2$ 涨了 4000 倍——这是所有“高效注意力”工作的出发点，也是第 6 节 KV cache 与 FlashAttention 要解决的问题。

## 本章目录

4.2 [多头注意力与 $d_k$ 之谜](./02-multihead.md) —— 多头的数学结构、头的功能分化，以及那个没有完整答案的问题
4.3 [Transformer Block](./03-block.md) —— 残差、LayerNorm/RMSNorm、FFN、Pre-LN 与 Post-LN
4.4 [位置编码](./04-position.md) —— 正弦编码、可学习编码、RoPE 与长度外推
4.5 [文本的表示](./05-nlp.md) —— Tokenizer 与词嵌入
4.6 [经典架构：T5、BERT 与 GPT](./06-architectures.md) —— 编码器/解码器是什么、因果掩码、三种预训练范式
4.7 [推理与工程优化](./07-inference.md) —— KV cache、MQA/GQA、FlashAttention
4.8 [现代大语言模型](./08-llm.md) —— GPT-2、LLaMA、DeepSeek-V2 及后续演进
4.9 [尚未解决的问题](./09-open.md) —— $d_k$ 最优尺寸、可解释性、长度外推与 MoE 的经验规律
[参考文献](./references.md)
