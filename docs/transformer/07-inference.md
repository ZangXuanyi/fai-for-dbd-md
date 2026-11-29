---
title: 推理与工程优化
description: KV cache、MQA/GQA、FlashAttention，以及解码为什么是显存带宽瓶颈
---

# 推理与工程优化

训练是一次性的大矩阵乘，推理是“一个 token 一个 token 地挤”。两者的瓶颈完全不同：训练吃算力，解码吃显存带宽。这一节把推理的成本算清楚，再介绍 KV cache、MQA/GQA、FlashAttention 这些工程手段。

## 两阶段：prefill 与 decode

自回归推理分两段：

- **prefill**：把整段提示词一次性喂进去，计算所有位置的 KV，并生成第一个 token。这一步是大的矩阵乘，**算力受限**；
- **decode**：每次只喂一个新 token，用它去 attend 之前所有位置的 KV，生成下一个 token。这一步是向量–矩阵乘，**显存带宽受限**。

同一份模型，两段的性能特征截然不同。很多“推理优化”其实只优化了其中一段。

## KV cache：为什么必须有

没有 cache 时，生成第 $t$ 个 token 要把前 $t$ 个 token 重新算一遍，总计算量 $O(T^3)$。有了 cache，历史 token 的 $\mathbf{K},\mathbf{V}$ 只算一次、存起来，每步只算新 token：

$$
\mathbf{k}_t=\mathbf{x}_t\mathbf{W}_K,\quad
\mathbf{v}_t=\mathbf{x}_t\mathbf{W}_V,\quad
\mathbf{q}_t=\mathbf{x}_t\mathbf{W}_Q,
$$

$$
\mathbf{o}_t=\operatorname{softmax}\!\left(\frac{\mathbf{q}_t[\mathbf{K}_{1:t}]^\top}{\sqrt{d_k}}\right)[\mathbf{V}_{1:t}].
$$

每步计算量降到 $O(td)$，总计算量 $O(T^2d)$。

代价是显存。每层、每个 token 要存 $\mathbf{k}$ 和 $\mathbf{v}$ 两份，每个头 $d_k$ 维：

$$
\text{Mem}_{\text{KV}}
=2\cdot L\cdot T\cdot h\cdot d_k\cdot b
=4\,L\,T\,h\,d_k\ \text{bytes}\quad(\text{FP16}, b=2).
\tag{4.28}
$$

代个数：$L=32$、$h=64$、$d_k=128$、$T=32768$，则每个 token 约 $1$ MB，总共约 **32 GB**——已经超过一张 24 GB 显卡的容量。这就是长上下文推理的第一道墙。

<figure class="fai-fig">
  <img src="../assets/figures/transformer/kvcache.svg" alt="KV cache 显存随上下文长度增长" width="620">
  <figcaption>图 4.6　KV cache 显存随上下文长度线性增长（L=32、d_k=128、FP16）。MHA 在 3 万 token 左右就逼近 32 GB；GQA/MQA 把 KV 头数降下来，曲线随之下降。</figcaption>
</figure>

## MQA 与 GQA

既然显存花在“每个头都存一份 KV”上，一个直接的想法是：**让多个查询头共享同一份 K、V**。

**MQA**（Multi-Query Attention，Shazeer[[24]](./references.md#ref-24)）：所有头共享一组 $\mathbf{K},\mathbf{V}$，只保留 $h$ 组 $\mathbf{Q}$。KV 显存降到 $1/h$，解码时的访存量也降到 $1/h$，速度显著提升。代价是表达能力下降——所有头只能用同一套“索引”，路由多样性被压缩。

**GQA**（Grouped-Query Attention，Ainslie 等人[[25]](./references.md#ref-25)）：折中方案。把 $h$ 个查询头分成 $g$ 组，每组共享一组 KV：

$$
\text{Mem}_{\text{KV}}^{\text{GQA}}=\frac{g}{h}\,\text{Mem}_{\text{KV}}^{\text{MHA}},
\qquad
1\le g\le h .
\tag{4.29}
$$

$g=1$ 退化为 MQA，$g=h$ 就是普通 MHA。LLaMA-2 70B、LLaMA-3 等都用 GQA（例如 $h=64$、$g=8$），在几乎不损失质量的前提下把 KV 显存降到 1/8。

GQA 还能从已有的 MHA 检查点“转换”得到：把同一组内的 KV 头做平均，再继续预训练少量步数。这比从头训练便宜得多——这也是它能迅速普及的原因之一。

## FlashAttention：不改公式，改访存

标准注意力要把 $n\times n$ 的 $\mathbf{S}$ 和 $\mathbf{P}$ 写进显存（HBM），再读回来做 softmax 和乘法。当 $n$ 很大时，**瓶颈不是算力，而是 HBM 的读写**。

FlashAttention（Dao 等人[[26]](./references.md#ref-26)）的做法是**分块 + 在线 softmax**：把 $\mathbf{Q},\mathbf{K},\mathbf{V}$ 切成能放进 SRAM 的小块，逐块计算分数、增量更新 softmax 的分子分母与输出，整个过程不把完整的 $n\times n$ 矩阵写回 HBM。

关键是在线 softmax 的递推。设已经处理了前 $b$ 个块，当前的最大值为 $m$、分母为 $\ell$、输出累加为 $\mathbf{o}$；新来一个块，分数为 $\mathbf{s}$，则

$$
m'=\max(m,\max \mathbf{s}),\quad
\ell'=e^{m-m'}\ell+\sum_j e^{s_j-m'},\quad
\mathbf{o}'=e^{m-m'}\mathbf{o}+\sum_j e^{s_j-m'}\mathbf{v}_j .
\tag{4.30}
$$

每一步只用当前块的统计量，最后再除以 $\ell'$ 即可。**结果与标准 softmax 完全相同**（不是近似），但 HBM 访问量从 $O(n^2)$ 降到 $O(n^2d^2/M)$（$M$ 是 SRAM 大小），显存占用从 $O(n^2)$ 降到 $O(n)$，速度提升数倍。

这也是一个很好的例子：**同样的数学，换一种计算顺序，性能可以差一个数量级**。

## 解码为什么是带宽瓶颈

看 decode 阶段一个 token、一层的成本：

- 计算量：注意力四个 $d\times d$ 投影约 $8d^2$ FLOPs，FFN 约 $16d^2$，合计约 $24d^2$；
- 访存量：要读这 $12d^2$ 个权重，FP16 下约 $24d^2$ 字节。

于是**算术强度**（FLOPs / bytes）约为

$$
\frac{24d^2}{24d^2}=1\ \text{FLOP/byte}.
\tag{4.31}
$$

而现代 GPU 的算力/带宽比通常在 100 FLOP/byte 量级。也就是说，解码时 GPU 绝大部分时间在**等显存**，而不是在算。批处理（batch）能缓解这一点：同一份权重服务多个请求，把算术强度乘以批大小。

这解释了几件事：

- 为什么 decode 的吞吐随 batch 增大而提升，直到显存带宽打满；
- 为什么量化（FP16→INT8/FP8）能显著加速解码——它直接减少了要搬运的字节数；
- 为什么 MoE 的推理不一定更快：虽然每 token 只激活部分专家，但**所有专家的权重都要放在显存里**，显存容量与带宽的压力并没有按激活比例下降。

## 公开报告的数字

下面这些数字来自论文或技术报告，**不是本书的实测数据**；列出来是为了给前面的机制分析一个量级参照。读者若要复现，请以原文的实验设置为准。

| 技术 | 报告的效果 | 来源 |
|---|---|---|
| FlashAttention | 注意力部分 2–4× 加速、显存 5–20× 降低 | Dao 等人[[26]](./references.md#ref-26) |
| MQA | KV cache 降到 $1/h$，解码访存同比下降 | Shazeer[[24]](./references.md#ref-24) |
| GQA | 质量接近 MHA，速度接近 MQA；70B 上 KV 降为 $1/8$ | Ainslie 等人[[25]](./references.md#ref-25) |
| MLA | KV cache 降低约 93%，推理吞吐提升约 5.76× | DeepSeek-V2[[31]](./references.md#ref-31) |
| GPTQ 4-bit | 相对 FP16 约 3.25× 推理加速（A100） | Frantar 等人[[27]](./references.md#ref-27) |

一个提醒：这些加速比都是在特定硬件、特定 batch/序列长度下测的，换一个场景可能差很远。这也是为什么本节反复强调“先判断瓶颈是算力还是带宽”——**同一项技术在不同瓶颈下的收益完全不同**。

## 其他常用手段

**PagedAttention / 连续批处理**：把 KV cache 按块管理，像操作系统的虚拟内存一样按需分配，避免为每个请求预留最大长度造成的浪费；同时让不同请求的 decode 动态拼批，提高 GPU 利用率。

**量化**：把权重和/或 KV cache 从 FP16 降到 INT8、FP8、INT4。GPTQ[[27]](./references.md#ref-27) 用二阶信息做逐层量化，在 4-bit 下仍能保持较好质量。量化对 decode 的收益来自“少搬字节”，对 prefill 的收益则有限。

**前缀缓存（prefix caching）**：系统提示、few-shot 示例这些公共前缀的 KV 只算一次，多个请求复用，省掉重复的 prefill。

**投机解码（speculative decoding）**：用一个小模型先草拟 $k$ 个 token，大模型一次前向并行验证，接受其中匹配的部分。它把“串行 decode”变成“并行验证”，在输出分布不变的前提下提速。代价是需要额外的小模型和接受率调优。

**算子融合与编译**：把 LayerNorm、残差、激活融合进一个 kernel，减少 kernel 启动与中间张量的读写。对 decode 这种小算子密集的场景，收益往往比换算法还大。

## 小结

- 推理分 prefill（算力受限）与 decode（带宽受限）两段；
- KV cache 把生成从 $O(T^3)$ 降到 $O(T^2)$，但显存随 $T$ 线性增长；
- MQA/GQA 用共享 KV 把显存降一个量级，是现代大模型的标配；
- FlashAttention 不改数学、只改访存顺序，把注意力从“显存爆炸”里救出来；
- decode 的算术强度极低，量化、批处理、前缀缓存都是在减少“搬字节”。
