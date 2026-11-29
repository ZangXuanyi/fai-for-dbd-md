---
title: 位置编码
description: 正弦编码、可学习编码、RoPE 的推导，以及长度外推为什么难
---

# 位置编码

上一节开头提到：自注意力对置换是等变的。换句话说，**把句子里的词打乱顺序，注意力输出也只是跟着打乱，模型本身察觉不到任何异常**。这对语言是灾难性的——“狗咬人”和“人咬狗”的词完全相同，只是顺序不同。

所以必须在输入里注入位置信息。这一节从正弦编码讲到 RoPE，并说明长度外推为什么至今仍是个开放问题。

## 为什么必须加位置

形式化地，若 $\mathbf{P}_\pi$ 是置换矩阵，则

$$
\operatorname{Attn}(\mathbf{P}_\pi\mathbf{X})
=\mathbf{P}_\pi\operatorname{Attn}(\mathbf{X}),
$$

因为 $\mathbf{Q}\mathbf{K}^\top$ 只依赖行与行的内积，而内积对行的顺序不敏感。加上位置编码后，输入变成 $\mathbf{X}+\mathbf{E}$（$\mathbf{E}$ 的第 $i$ 行是位置 $i$ 的编码），置换等变性才被打破。

## 正弦位置编码

原始 Transformer 的定义是（$pos$ 从 0 开始，$i$ 是维度下标）：

$$
\operatorname{PE}_{pos,2i}=\sin\!\left(\frac{pos}{10000^{2i/d}}\right),
\qquad
\operatorname{PE}_{pos,2i+1}=\cos\!\left(\frac{pos}{10000^{2i/d}}\right).
\tag{4.21}
$$

把每一对维度看成一个二维向量，记频率 $\omega_i=10000^{-2i/d}$，则

$$
\begin{pmatrix}\operatorname{PE}_{pos,2i}\\ \operatorname{PE}_{pos,2i+1}\end{pmatrix}
=
\begin{pmatrix}\sin(\omega_i\,pos)\\ \cos(\omega_i\,pos)\end{pmatrix}.
$$

它有一个漂亮的性质：**位置平移 $k$ 等价于旋转**。

$$
\begin{pmatrix}\operatorname{PE}_{pos+k,2i}\\ \operatorname{PE}_{pos+k,2i+1}\end{pmatrix}
=
\begin{pmatrix}
\cos(\omega_i k) & \sin(\omega_i k)\\
-\sin(\omega_i k) & \cos(\omega_i k)
\end{pmatrix}
\begin{pmatrix}\operatorname{PE}_{pos,2i}\\ \operatorname{PE}_{pos,2i+1}\end{pmatrix}.
\tag{4.22}
$$

也就是说，$\operatorname{PE}_{pos+k}=\mathbf{R}(\omega_i k)\,\operatorname{PE}_{pos}$，旋转矩阵只依赖 $k$、不依赖 $pos$。这让模型有可能通过线性变换学到“相对位置”——但注意，**这是编码本身的性质，不是注意力的性质**：位置编码是加在输入上的，经过 $\mathbf{W}_Q,\mathbf{W}_K$ 之后，内积里还会混入内容项，相对性并不能严格保持。

不同频率 $\omega_i$ 覆盖了从 $2\pi$ 到 $10000\cdot2\pi$ 的尺度：低频维度区分远近，高频维度区分相邻。这种“多尺度”设计与傅里叶特征、小波分析里的思想一致，也是它能泛化到比训练更长的序列的部分原因。但“部分原因”不等于保证——第 4 节末尾会看到，正弦编码的外推能力其实有限。

## 可学习位置编码

另一种做法更直接：把位置编码当作参数矩阵 $\mathbf{E}\in\mathbb{R}^{L_{\max}\times d}$，与词嵌入相加，一起训练。BERT[[13]](./references.md#ref-13) 与 GPT[[14]](./references.md#ref-14) 早期版本用的就是这种方案。

优点是简单、灵活，模型可以自己决定每个位置该长什么样；缺点也明显：**超过 $L_{\max}$ 就没有对应的行**，完全无法外推。而且它把“绝对位置”硬编码进参数，和“语言更依赖相对位置”的直觉相悖。

## 相对位置与 RoPE

既然语言更关心“相隔多远”，自然希望注意力分数只依赖相对距离。Shaw 等人[[3]](./references.md#ref-3) 的做法是在注意力分数里直接加一个相对位置偏置；T5 则把偏置加到 softmax 之前。这些方法都有效，但要改注意力公式本身。

RoPE（Su 等人[[15]](./references.md#ref-15)）换了一个更优雅的角度：**不改分数，改向量**。把 $\mathbf{q}$（或 $\mathbf{k}$）按二维一组切开，用位置 $m$ 对应的角度旋转：

$$
\mathbf{q}_m\to \mathbf{R}_{\Theta,m}\,\mathbf{q}_m,
\qquad
\mathbf{k}_n\to \mathbf{R}_{\Theta,n}\,\mathbf{k}_n,
$$

其中 $\mathbf{R}_{\Theta,m}$ 是由 $\cos(m\theta_i),\sin(m\theta_i)$ 组成的块对角旋转矩阵。于是

$$
\bigl(\mathbf{R}_{\Theta,m}\mathbf{q}\bigr)^\top
\bigl(\mathbf{R}_{\Theta,n}\mathbf{k}\bigr)
=\mathbf{q}^\top\mathbf{R}_{\Theta,m}^{\top}\mathbf{R}_{\Theta,n}\mathbf{k}
=\mathbf{q}^\top\mathbf{R}_{\Theta,n-m}\,\mathbf{k}.
\tag{4.23}
$$

最后一步用了旋转矩阵的性质 $\mathbf{R}_m^\top\mathbf{R}_n=\mathbf{R}_{n-m}$。**内积只依赖 $n-m$**，相对位置被严格编码进了分数里，而且不需要改注意力公式、不增加参数。

RoPE 的另一个好处是“远程衰减”：不同频率的旋转叠加后，内积可写成 $\sum_j S_j\cos((m-n)\theta_j)$ 的形式，这个和的**上界**随 $|m-n|$ 增大而衰减（并不保证单调递减）。这让模型天然地更关注近处，但不强制局部性。

<Box type="remark" title="RoPE 不能自动解决长度外推">

RoPE 保证的是“相对位置”，不是“训练长度之外仍然正确”。训练时只见过 $|m-n|\le L_{\text{train}}$ 的角度差；推理时若 $|m-n|$ 超出这个范围，旋转角度会进入训练时没见过的区域，分数分布随之漂移。

常见的补救手段有：位置插值（把长位置压缩回训练范围）、NTK-aware 缩放（按频率调整 base）、YaRN 等。它们都在改 $\theta_i$ 的取值，本质上是**让外推区域的角度差落在训练分布内**。这些方法有效，但都是经验性的，没有“保证外推正确”的理论。

</Box>

ALiBi（Press 等人[[16]](./references.md#ref-16)）走了另一条路：不加位置编码，而是在注意力分数上直接减一个与距离成正比的偏置 $-\lambda_h|i-j|$，每个头有自己的斜率。它的外推表现不错，但表达的是“距离越远越不重要”这一种先验，灵活性不如 RoPE。

## 长度外推为什么难

把所有方案放在一起看，会发现一个共同的困境：

- **绝对位置编码**：训练长度之外没有定义（可学习）或分布漂移（正弦）；
- **相对位置编码**：相对关系定义良好，但模型只在有限的相对距离上训练过，长距离的分数分布不可控；
- **RoPE 类**：相对性最好，但频率基一旦固定，外推就变成“角度插值”问题。

更深层的原因是：**注意力分数的分布会随长度变化**。softmax 的分母随 $n$ 增大，即使单个分数不变，归一化后的权重也会被摊薄；模型的“有效温度”随长度漂移。这不是加一个位置编码就能解决的，需要训练时就让模型见过不同长度，或在推理时校准。

这也是为什么“长上下文”至今仍是一个工程与理论都未完全解决的问题：位置编码只是其中一环，后面还有注意力分布、KV cache、训练数据长度分布等一系列问题。

## 小结

- 自注意力本身对置换等变，位置信息必须显式注入；
- 正弦编码的多尺度旋转性质优雅，但不保证外推；
- 可学习编码简单，但完全不能外推；
- RoPE 把相对位置写进旋转，是当代大模型的默认选择；
- 长度外推仍是开放问题，现有方法都是经验性的。
