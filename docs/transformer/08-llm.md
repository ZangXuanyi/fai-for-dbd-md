---
title: 现代大语言模型
description: GPT-2、LLaMA、DeepSeek-V2 的架构细读，以及 V3/R1/V3.2/V4.1-Flash 的演进
---

# 现代大语言模型

前面的小节讲的是“一个 Block 怎么算”。真实的大模型是几十上百个 Block 的堆叠，再加上一整套训练与推理工程。这一节挑三个有代表性的模型做细读：**GPT-2**（纯稠密解码器）、**LLaMA**（现代稠密解码器的标配组件）、**DeepSeek-V2**（稀疏 MoE + MLA），最后再看 2025–2026 年这条线是怎么继续演进的。

三个模型的 Block 对比如图 4.7：它们共享同一个骨架，差别在于归一化、位置编码、注意力压缩与 FFN 的组织方式。

<figure class="fai-fig">
  <img src="../assets/figures/transformer/variants.svg" alt="GPT-2、LLaMA、DeepSeek-V2 的 Block 对比" width="860">
  <figcaption>图 4.7　三种 Block 的对比：GPT-2 是 LayerNorm + MHA + 4d FFN；LLaMA 换成 RMSNorm、RoPE/GQA、SwiGLU；DeepSeek-V2 进一步把注意力换成 MLA、把 FFN 换成 MoE。</figcaption>
</figure>

## GPT-2：把“预训练 + 提示”跑通

GPT-2[[28]](./references.md#ref-28)（2019）是“生成式预训练”路线的里程碑。它的结构并不复杂，就是 48 层 Transformer 解码器：

| 配置 | 数值 |
|---|---|
| 参数量 | 1.5B |
| 层数 $L$ | 48 |
| $d_{\text{model}}$ | 1600 |
| 头数 | 25（$d_k=64$） |
| 上下文 | 1024 |
| 词表 | 50257 |
| 训练数据 | WebText，约 40 GB、800 万篇文档 |

相比 GPT-1，它的改动集中在“让深层训练稳定”上：

- **Pre-LN**：把 LayerNorm 移到每个子块的入口，使残差路径上没有归一化；
- **最后一个自注意力后加一个 LayerNorm**，再送进输出层；
- **残差分支初始化缩放**：按 $1/\sqrt{N}$（$N$ 为残差层数，即 2 倍的 block 数）缩小，控制深层激活的方差增长；
- **更大的词表与上下文**：50257 的 BPE 词表、1024 的上下文。

训练目标就是最朴素的下一个 token 预测。GPT-2 真正的影响不在于结构，而在于它展示了：**一个只在“预测下一个词”上训练的模型，可以通过提示零样本地做翻译、摘要、问答**。论文报告它在 8 个语言建模基准中的 7 个上取得了零样本 SOTA（当时的最佳结果），这在 2019 年是相当反直觉的——此前大家默认“下游任务必须微调”。

GPT-2 的局限也很明显：上下文只有 1024，长文生成容易重复、跑题；没有指令微调，对“任务格式”很敏感。这些问题要等到 GPT-3 的上下文学习与后续的 RLHF 才被系统性解决。

## LLaMA：现代稠密解码器的标配

LLaMA[[29]](./references.md#ref-29)（2023）把当时散落在各篇论文里的改进组合成了一套“标准配置”，之后几乎被所有开源模型沿用：

- **RMSNorm**：去掉 LayerNorm 的均值中心化，只保留缩放；
- **SwiGLU**：FFN 用门控激活，$d_{ff}=\tfrac{8}{3}d$ 以保持参数量；
- **RoPE**：旋转位置编码，代替可学习/正弦编码；
- **无偏置**：线性层与归一化都不加 bias，减少参数、提升稳定性；
- **GQA**（LLaMA-2 34B/70B 起，LLaMA-3 全系列）：分组查询注意力，降低推理时的 KV cache。

论文里做了几组关键消融，结论值得记住：

1. **RoPE 优于可学习位置编码与 ALiBi**（在同等训练量下）；
2. **SwiGLU 优于 ReLU/GELU**，即使把参数量对齐；
3. **去掉 bias 不损失性能**，但更省参数、更稳；
4. **RMSNorm 与 LayerNorm 质量相当**，但前者更快。

训练上，LLaMA-7B/13B 用了 1.0T token，33B/65B 用了 1.4T，远超“参数量的 20 倍”这一 Chinchilla 经验法则[[30]](./references.md#ref-30)。这个“超训练”（over-training）是刻意的：**推理成本由参数量决定，训练成本只付一次**，所以用更多数据换更小的模型是划算的。

LLaMA-2 把上下文扩到 4096、70B 加入 GQA、用 2T token 训练，并引入 RLHF；LLaMA-3 进一步把词表扩到 128k、上下文到 8k（后续版本更长）。这条路线证明了：**在固定推理预算下，数据量比参数量更值得投入**。

## DeepSeek-V2：稀疏 MoE 与 MLA

DeepSeek-V2[[31]](./references.md#ref-31)（2024）走的是另一条路：**总参数很大，但每个 token 只激活一小部分**。

| 配置 | 数值 |
|---|---|
| 总参数 / 激活参数 | 236B / 21B |
| 层数 | 60 |
| $d_{\text{model}}$ | 5120 |
| 注意力头数 | 128 |
| 上下文 | 128k |
| 预训练 token | 8.1T |

### MoE：把 FFN 换成“专家池”

标准 Transformer 的每个 token 都要过同一个 FFN。MoE 把它换成 $N$ 个专家，每个 token 只选其中 $k$ 个：

$$
\operatorname{MoE}(\mathbf{x})
=\sum_{i\in\operatorname{TopK}(\mathbf{x})} g_i(\mathbf{x})\,E_i(\mathbf{x}),
\qquad
g_i=\operatorname{softmax}\bigl(\operatorname{TopK}(\mathbf{s}(\mathbf{x}))\bigr)_i,
\tag{4.32}
$$

其中 $\mathbf{s}(\mathbf{x})$ 是路由分数，$E_i$ 是第 $i$ 个专家（通常就是一个 FFN）。这样**总参数量可以随专家数增长，而每 token 的计算量只随 $k$ 增长**。

DeepSeekMoE 的两个改动值得注意：

1. **细粒度专家**：把每个专家切得更小、数量更多，同样激活参数量下组合更灵活；
2. **共享专家**：留几个“所有人都用”的专家，专门承载通用知识，路由专家只负责特化知识，减少冗余。

V2 的配置是 2 个共享专家 + 160 个路由专家、每个 token 激活 6 个路由专家；路由还加了“设备受限”约束（一个 token 最多被送到 $M$ 张卡上的专家），以控制跨卡通信。

MoE 的代价在工程上：

- **显存**：所有专家都要驻留显存，容量压力不随激活比例下降；
- **负载均衡**：路由容易塌缩到少数专家，需要辅助损失或偏置调整来均衡；
- **通信**：专家并行（EP）要把 token 发到不同 GPU，跨卡带宽成为瓶颈。

### MLA：把 KV cache 压成潜向量

第 4.7 节算过，KV cache 是长上下文推理的主要显存开销。DeepSeek-V2 的 **MLA**（Multi-head Latent Attention）做了两件事：

**（1）低秩压缩 KV。** 不直接缓存每个头的 $\mathbf{K},\mathbf{V}$，而是缓存一个低维潜向量：

$$
\mathbf{c}_t=\mathbf{x}_t\mathbf{W}_{DKV}\in\mathbb{R}^{d_c},
\qquad
\mathbf{k}_t=\mathbf{c}_t\mathbf{W}_{UK},\quad
\mathbf{v}_t=\mathbf{c}_t\mathbf{W}_{UV},
\tag{4.33}
$$

其中 $d_c=512$ 远小于 $h\cdot d_k$。推理时只存 $\mathbf{c}_t$（每层每 token 512 维），需要时再“解压”出 K、V。KV cache 因此缩小了一个数量级——论文报告约 93% 的降幅，推理吞吐提升约 5.76 倍。

**（2）解耦 RoPE。** RoPE 是位置相关的旋转，无法直接塞进低秩压缩（压缩后再旋转会破坏相对性）。MLA 的做法是额外保留一份**小的、带 RoPE 的键** $\mathbf{k}^R_t\in\mathbb{R}^{64}$，与压缩部分拼接：

$$
\mathbf{k}_t=\bigl[\mathbf{k}^{C}_t;\ \mathbf{k}^{R}_t\bigr],
\qquad
\mathbf{k}^{R}_t=\operatorname{RoPE}(\mathbf{x}_t\mathbf{W}_{KR}).
\tag{4.34}
$$

这样既享受了低秩压缩的显存收益，又保留了 RoPE 的相对位置性质。

这也是一个很有代表性的设计：**当数学上“必须保留”的东西（RoPE）与工程上“想要压缩”的东西（KV）冲突时，就把它们拆开，各存各的。**

## 2025–2026：从 V3 到 V4.1-Flash

V2 之后，这条线又走了几步，每一步都改在 Block、注意力或训练目标上。下面依据 DeepSeek 自己的技术报告（V3.2-Exp[[36]](./references.md#ref-36)、V4.1-Flash[[37]](./references.md#ref-37)）来梳理，不再依赖二手报道。

### V3：把 MoE 的工程问题逐个拆掉

DeepSeek-V3[[34]](./references.md#ref-34)（2024 年底）总参数 671B、每 token 激活 37B，61 层、$d=7168$、128 头，MLA 与 DeepSeekMoE 都保留。相对 V2，它改了三处关键点：

1. **无辅助损失的负载均衡**：不再用辅助损失强行均衡，而是给每个专家维护一个偏置项，根据负载动态调整路由分数。这样既均衡了负载，又避免了辅助损失对主任务的干扰。
2. **多 token 预测（MTP）**：训练时让模型一次预测多个未来 token（V3 用 1 个额外 token），增加训练信号密度，也让模型在推理时可以做投机解码。
3. **FP8 混合精度训练**：大部分矩阵乘用 FP8 计算，关键算子保留更高精度，大幅降低训练成本。

R1[[35]](./references.md#ref-35) 则把重点从“预训练”转到“后训练”：用强化学习（GRPO）直接优化推理能力，R1-Zero 甚至跳过了 SFT 冷启动；R1 则用少量冷启动数据 + 强化学习，再蒸馏到小模型。

### V3.2-Exp：用 DSA 把注意力变稀疏

V3.2-Exp[[36]](./references.md#ref-36) 相对 V3.1-Terminus **唯一的架构改动**，是引入 DeepSeek Sparse Attention（DSA），并且是通过继续训练（continued training）加上去的。DSA 由两部分组成：

**（1）闪电索引器（lightning indexer）**。对每个查询 $\mathbf{h}_t$ 和它可见的每个位置 $\mathbf{h}_s$，索引器给出一个分数：

$$
I_{t,s}=\sum_{j=1}^{H_I} w^{I}_{t,j}\cdot \operatorname{ReLU}\bigl(\mathbf{q}^{I}_{t,j}\cdot \mathbf{k}^{I}_{s}\bigr),
\tag{4.35}
$$

其中 $H_I$ 是索引器头数，$\mathbf{q}^{I},\mathbf{k}^{I}$ 是索引器自己的投影，$w^{I}$ 是逐头的权重。索引器头数很少、可以用 FP8 实现，因此虽然它仍要扫描全部位置，计算量却远小于主注意力。

**（2）细粒度 token 选择**。对每个查询，只保留索引分数最高的 $k$ 个键值条目，再做注意力：

$$
\mathbf{u}_t=\operatorname{Attn}\Bigl(\mathbf{h}_t,\ \bigl\{\mathbf{c}_s \mid I_{t,s}\in \operatorname{Top\text{-}k}(I_{t,:})\bigr\}\Bigr).
\tag{4.36}
$$

这两步把主注意力的复杂度从 $O(L^2)$ 降到 $O(Lk)$（$k\ll L$），而索引器仍是 $O(L^2)$——但它的常数小得多，所以端到端仍然显著加速。报告给出的实测（H800，按 2 美元/GPU 时计价）显示：在 128K 位置，prefill 与 decode 的每百万 token 成本都明显低于 V3.1-Terminus。

实现上有一个值得注意的细节：DSA 是**在 MLA 的 MQA 模式下实例化的**。因为 kernel 层面要求一个键值条目被多个查询头共享，MLA 的潜向量恰好可以充当这个共享条目，这既保留了 MLA 的压缩收益，又满足了稀疏选择的工程约束。

训练分两段，都是从 V3.1-Terminus 的 128K 检查点继续：

- **稠密预热**：冻结除索引器外的所有参数，用主注意力的分布（对头求和、沿序列 L1 归一化）作为目标，最小化 KL 散度。学习率 $10^{-3}$，1000 步 × 16 条 128K 序列 ≈ **2.1B token**；
- **稀疏训练**：打开 top-$k$（$k=2048$）选择，全参数训练，索引器仍用 KL 对齐（只在被选中的集合上）。学习率 $7.3\times10^{-6}$，15000 步 × 480 条 128K 序列 ≈ **943.7B token**。索引器的输入从计算图中 detach，主模型只按语言建模损失优化。

后训练沿用 V3.1-Terminus 的专家蒸馏 + 混合 RL（GRPO），作者特意保持管线一致，以便干净地评估“只换注意力”的影响。评测显示各项基准与 V3.1-Terminus 基本持平（部分推理基准略降，报告解释为生成的推理 token 更少）。

### V4.1-Flash：CED + CSA2，把 KV cache 压到极限

V4.1-Flash[[37]](./references.md#ref-37) 的报告标题就是“把 KV cache 压缩推到极限”。它是一个多模态 MoE：

| 配置 | 数值 |
|---|---|
| 语言主干 | 40 层（20 层 causal encoder + 20 层 decoder） |
| 参数 | 552B 主干 + 196B Engram |
| 每 token 激活 | prefill 8B / decode 16B |
| 上下文 | 约 100 万 token |
| 预训练 | 45T 多模态 token |

每层同时有全局注意力与滑动窗口注意力（SWA），但前两层只有 SWA。真正的两个新结构是 **CED** 与 **CSA2**。

**CED（Causal Encoder–Decoder）** 针对的是“prefill 太贵”。在 agent 场景里，工具调用会反复把长上下文重新送进模型，KV cache 一 miss 就要重算。CED 的做法是：把前 $L/2$ 层当作因果编码器，后 $L/2$ 层（解码器）的全局 KV 不再由本层隐状态算出，而是**直接由第 $L/2$ 层的隐状态投影得到**：

$$
\mathbf{C}^{l}=\mathbf{H}^{L/2}\mathbf{W}^{KV}_{l},\qquad
\mathbf{Z}^{l}=\mathbf{H}^{L/2}\mathbf{W}^{Z}_{l},\qquad l>\tfrac{L}{2},
\tag{4.37}
$$

其中 $\mathbf{C}^{l}$ 是 KV 条目、$\mathbf{Z}^{l}$ 是对应的压缩权重。这样 prefill 只需要算前一半层，后一半层的全局 KV 几乎“免费”得到；SWA 仍逐层计算（它需要局部细节），并用“有界重放”只 prefill 最后 $n_{\text{win}}$ 个 token。总体 prefill 复杂度从 $O(N^2L)$ 降到

$$
O\bigl(N^2L/2+N n_{\text{win}}L/2\bigr)\approx O(N^2L/2),
\tag{4.38}
$$

**几乎减半**。

**CSA2（Compressed Sparse Attention 2）** 针对的是“KV cache 太大”。它沿着三个可乘的维度同时压缩：

1. **条目维度**：GQA/MLA 式的多头共享，减少每个 KV 条目的头数；
2. **序列维度**：每 $m$ 个 token 压缩成一个条目；
3. **层维度**：相邻层之间复用 KV 与索引，而不是每层各存一份。

层维度的复用被做成三种模式：

- **Full**：本层自己算主 KV、自己跑索引器、产生新的 Top-$K$；
- **Reindex**：复用最近一层的主 KV 与索引器 K，但用本层的查询重新打分，得到新的 Top-$K$；
- **Reuse**：连 Top-$K$ 也复用，不再跑索引器。

这样“KV 存储”与“索引计算”可以分别复用。再叠一个**层次化稀疏索引器**：解码器里第一个 Full 层先扫全量、选出候选块（例如 2048 块 × 每块 8 个位置 ≈ 16384 个候选），后续 Reindex 层只在候选池里选 Top-512，于是每层索引器的打分成本从“随上下文线性”变成“与上下文无关”（首个 Full 层除外）。

最后是 **FP4 KV cache**：主 KV 用 MXFP4（E2M1 元素，每 32 个元素共享一个 E8M0 的 2 的幂 scale，无二级全局 scale），SWA 的 KV 因对量化更敏感而保留 FP8。配合跨层复用，报告给出的全局 KV cache 是 **890 字节/token**，约为 V4-Flash 的 $1/4$、V1 的 $1/437$；常驻在 SSD/主存的那部分通过“SWA 有界重放”压到约 V4-Flash 的 $1/8$。

此外还有几个“效率型”扩展：

- **Engram**：条件记忆模块，196B 参数，放在第 1、14 层，用 n-gram 哈希查表，把“记忆”从计算里解耦出来；
- **Single-Pass mHC**：多条残差流（$n$ 条）之间的混合，通过把输入混合系数平移一个 block，使残差更新、系数预测、输入混合能在一个 kernel 里完成，激活访存从 $(4n+4)d$ 降到 $(2n+2)d$；
- **DSpark**：投机解码模块，3 层 drafter + 置信度调度，在预训练之后单独训练，不回传梯度到主干；
- **多模态**：自研 DeepSeek-ViT，2D-RoPE，3×3 pixel unshuffle（视觉 token 减为 1/9），最高约 1344×1344 分辨率。

一句话总结这两代：**V3.2 解决“注意力算得太慢”，V4.1-Flash 解决“KV 存得太多、prefill 太贵”**。两者都不是单纯换模块，而是把“训练目标、kernel、缓存布局”一起重设计。

### 一张表

| | V2 | V3 | V3.2-Exp | V4.1-Flash |
|---|---|---|---|---|
| 总参数 / 激活 | 236B / 21B | 671B / 37B | 继承 V3.1 | 552B 主干 + 196B Engram；8B（prefill）/ 16B（decode） |
| 注意力 | MLA | MLA | MLA + DSA（top-2048） | CED + CSA2（跨层复用、Top-512、FP4 KV） |
| 上下文 | 128k | 128k | 128K 长上下文优化 | 约 1M |
| 预训练 | 8.1T | 14.8T | 继续训练约 0.94T | 45T（多模态） |
| 核心动机 | 降 KV | 降训练成本 | 降长上下文注意力成本 | 降 KV 存储与 prefill 成本 |

## 稠密与稀疏的取舍

| | 稠密（GPT-2/LLaMA） | 稀疏 MoE（DeepSeek-V2/V3） |
|---|---|---|
| 每 token 计算 | 全部参数参与 | 只激活 top-k 专家 |
| 总参数 | 即激活参数 | 远大于激活参数 |
| 显存 | 与参数同比例 | 所有专家都要驻留 |
| 训练 | 简单、通信少 | 路由 + 专家并行，工程复杂 |
| 推理 | 带宽压力大但可预测 | 激活少、算力省，但显存与调度复杂 |

一句话：**稠密模型用“更多计算”换简单；稀疏模型用“更复杂的工程”换更低的每 token 计算成本。** 两者没有绝对优劣，取决于你的瓶颈是算力、显存还是通信。

## 预训练流程

不管稠密还是稀疏，现代大模型的预训练流程大体一致：

1. **数据**：网页、代码、书籍、论文等多源语料，经过去重、质量过滤、毒性过滤、领域配比；tokenizer 通常在语料上单独训练（BPE/Unigram）。
2. **目标**：下一个 token 预测（式 4.27），所有 token 都贡献损失。
3. **规模**：用 scaling law 估算参数量与数据量的配比。Kaplan 等人[[32]](./references.md#ref-32) 给出幂律，Chinchilla 修正为“参数量与 token 数大致同比例增长”（约 20 token/参数）；实际工业界往往“超训练”，用更多数据换更小模型。
4. **并行**：数据并行 + 张量并行 + 流水并行；MoE 再加专家并行。显存不够时用 ZeRO/FSDP 分片优化器状态与参数。
5. **精度与稳定性**：BF16/FP8 混合精度、梯度裁剪、warmup、z-loss、损失尖峰的回滚与重启。
6. **后训练**：监督微调（SFT）→ 偏好优化（RLHF / DPO / GRPO），把“会续写”变成“会对话、听指令”。

MoE 在这一套流程里多出两个环节：**路由均衡**（辅助损失、偏置调整或无辅助损失方案）与**专家并行通信**。

## 小结

- GPT-2 用 Pre-LN + 更大数据 + 提示，跑通了“预训练—零样本”的范式；
- LLaMA 把 RMSNorm、SwiGLU、RoPE、GQA 组合成现代稠密解码器的标配，并用“超训练”换推理效率；
- DeepSeek-V2 用 MoE 扩大总参数、用 MLA 压缩 KV cache；V3 用无辅助损失均衡、MTP、FP8 把工程问题逐个拆掉；V3.2 用稀疏注意力打长上下文；V4.1-Flash 把低精度 KV 存储推到前台；
- 预训练流程大同小异，真正的差异在数据、并行策略与后训练。
