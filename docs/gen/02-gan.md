---
title: 生成对抗网络
description: 极小极大博弈、最优判别器与 JS 散度、WGAN、GigaGAN，以及对抗思想的遗产
---

# 生成对抗网络

GAN（Goodfellow 等[[1]](./references.md#ref-1)，2014）的出发点是：既然我们写不出数据的密度，那就**让两个网络互相为难**——生成器负责造假，判别器负责识破，二者在训练中共同进步。

这个想法极其简洁，也极其难训。这一节先把博弈写成数学，再说明它为什么不稳定、WGAN 如何用距离替换散度、GigaGAN 如何把 GAN 重新推到十亿参数，最后讨论“对抗”这份比 GAN 本身更长久的遗产。

## 极小极大博弈

设生成器 $G$ 把噪声 $\mathbf{z}\sim p_z$ 映射成样本，判别器 $D$ 输出“样本为真”的概率。目标函数是

$$
\min_G\max_D\;
\mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}\bigl[\log D(\mathbf{x})\bigr]
+\mathbb{E}_{\mathbf{z}\sim p_z}\bigl[\log\bigl(1-D(G(\mathbf{z}))\bigr)\bigr].
\tag{5.1}
$$

直观上，$D$ 想让真样本的分数高、假样本的分数低；$G$ 想让假样本骗过 $D$。两者交替优化。

### 最优判别器

固定 $G$，把期望写成对分布的积分。记 $p_g$ 为 $G$ 的前推分布，则目标里与 $D$ 有关的部分是

$$
\max_D\;\int p_{\text{data}}(\mathbf{x})\log D(\mathbf{x})\,d\mathbf{x}
+\int p_g(\mathbf{x})\log\bigl(1-D(\mathbf{x})\bigr)\,d\mathbf{x}.
$$

这个积分对每个 $\mathbf{x}$ 是独立的，所以可以逐点最大化。记 $a=p_{\text{data}}(\mathbf{x})$、$b=p_g(\mathbf{x})$，对 $D$ 求导并令零：

$$
\frac{d}{dD}\bigl[a\log D+b\log(1-D)\bigr]
=\frac{a}{D}-\frac{b}{1-D}=0 .
$$

解得

$$
D^\star(\mathbf{x})=\frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x})+p_g(\mathbf{x})}.
\tag{5.2}
$$

它有一个很直观的读法：**判别器输出的其实是“这个样本来自真实数据的后验概率”**。若 $p_g=p_{\text{data}}$，则处处 $D^\star=1/2$——完全分不出来。

### 代回目标：JS 散度

把 $D^\star$ 代回式 (5.1)，记 $m=(p_{\text{data}}+p_g)/2$。先看第一项：

$$
\mathbb{E}_{p_{\text{data}}}\bigl[\log D^\star\bigr]
=\mathbb{E}_{p_{\text{data}}}\Bigl[\log\frac{p_{\text{data}}}{p_{\text{data}}+p_g}\Bigr]
=\mathbb{E}_{p_{\text{data}}}\Bigl[\log\frac{p_{\text{data}}}{2m}\Bigr]
=-\log 2+\operatorname{KL}\bigl(p_{\text{data}}\|m\bigr).
$$

同理第二项：

$$
\mathbb{E}_{p_g}\bigl[\log(1-D^\star)\bigr]
=\mathbb{E}_{p_g}\Bigl[\log\frac{p_g}{2m}\Bigr]
=-\log 2+\operatorname{KL}\bigl(p_g\|m\bigr).
$$

两项相加，用 JS 散度的定义

$$
\operatorname{JSD}(p\|q)=\tfrac12\operatorname{KL}(p\|m)+\tfrac12\operatorname{KL}(q\|m),
\qquad m=\tfrac12(p+q),
$$

得到

$$
\mathcal{L}(G)=-\log 4+2\,\operatorname{JSD}\bigl(p_{\text{data}}\,\|\,p_g\bigr).
\tag{5.3}
$$

于是**训练 GAN 等价于最小化两个分布之间的 JS 散度**——这解释了它为什么能“逼近数据分布”，也埋下了不稳定的种子。

### 为什么不稳定

- 当 $p_g$ 与 $p_{\text{data}}$ 的支撑集几乎不重叠时（高维数据里这几乎是必然），JS 散度恒为 $\log 2$，**梯度为零**：生成器收不到“该往哪走”的信号；
- 最优判别器在训练中被反复逼近，一旦太强，$G$ 的梯度就消失；太弱，$G$ 又学不到东西；
- 两个网络交替更新，本质上是在解一个非凸非凹的博弈，没有梯度下降那种收敛保证。

前两条对应实践中的“训练不收敛/不稳定”：JS 在支撑不重叠时恒为 $\log 2$、梯度为零；$D$ 太强则 $G$ 梯度消失，太弱则 $G$ 学不到东西。第三条说明博弈本身没有收敛保证。模式坍塌则是另一个现象：$G$ 只生成少数几种能骗过 $D$ 的样本，其余模式被丢弃——它常与“$D$ 太强、$G$ 只求局部骗过”同时出现。

## WGAN：用距离替换散度

Wasserstein GAN（Arjovsky 等[[2]](./references.md#ref-2)）的核心观察是：**JS 散度在分布不重叠时没有梯度，而 Wasserstein 距离有**。

两个分布之间的 1-Wasserstein 距离（推土机距离）定义为

$$
W(p,q)=\inf_{\gamma\in\Pi(p,q)}\mathbb{E}_{(x,y)\sim\gamma}\bigl[\|x-y\|\bigr],
\tag{5.4}
$$

其中 $\Pi(p,q)$ 是所有边缘为 $p,q$ 的联合分布。它衡量“把一堆土搬到另一堆的最小代价”，即使支撑集不重叠也能给出有意义的距离。

直接算这个下确界很难，但 Kantorovich–Rubinstein 对偶给出

$$
W(p,q)=\sup_{\|f\|_L\le 1}\;
\mathbb{E}_{x\sim p}[f(x)]-\mathbb{E}_{y\sim q}[f(y)],
\tag{5.5}
$$

其中上确界取遍所有 1-Lipschitz 函数。于是把判别器换成一个**不带 sigmoid 的标量函数** $f$（称为 critic），在 Lipschitz 约束下最大化式 (5.5)，就得到了 Wasserstein 距离的估计：

$$
\min_G\max_{\|f\|_L\le 1}\;
\mathbb{E}_{x\sim p_{\text{data}}}[f(x)]-\mathbb{E}_{\mathbf{z}}[f(G(\mathbf{z}))].
\tag{5.6}
$$

Lipschitz 约束最初用权重裁剪实现，后来被**梯度惩罚**（WGAN-GP，Gulrajani 等[[3]](./references.md#ref-3)）取代：

$$
\lambda\,\mathbb{E}_{\hat{\mathbf{x}}}\Bigl[\bigl(\|\nabla_{\hat{\mathbf{x}}}f(\hat{\mathbf{x}})\|_2-1\bigr)^2\Bigr],
\tag{5.7}
$$

其中 $\hat{\mathbf{x}}$ 在真假样本连线上采样。它把真假样本连线上的梯度范数拉向 1，从而在该采样区域上**近似**满足 1-Lipschitz 约束（并不保证全局），同时避免裁剪那样把网络压死。

WGAN 的贡献不只是“更稳”，更重要的是它把“生成”从**散度最小化**变成了**距离最小化**，让“分布不重叠”这个高维常态有了可优化的目标。

## 把 GAN 推到十亿参数：GigaGAN

GAN 长期被认为“画质不如扩散、规模上不去”。GigaGAN（Kang 等[[4]](./references.md#ref-4)）反驳了这一点：它把 GAN 做到十亿参数，文本到图像生成的质量接近同期扩散模型，而**推理只需要一次前向**——比多步扩散快一到两个数量级。

它的关键设计包括：

- **生成器**基于 StyleGAN 式的多尺度结构（Karras 等[[5]](./references.md#ref-5)），但把每个尺度都换成“文本条件 + 卷积”的模块；
- **判别器**用多尺度、多任务的架构，同时判断真伪、图文对齐、局部细节；
- **文本对齐**：用 CLIP 类模型的特征做辅助损失，弥补 GAN 在“听话”上的短板；
- **采样**：一次前向出图，天然适合实时应用。

GigaGAN 的意义在于提醒我们：**GAN 的瓶颈不是“表达能力”，而是“训练稳定性”**。一旦把训练技巧（多尺度判别、正则、对齐损失）做到位，它仍然是速度最快的高质量生成路线之一。

## 条件 GAN 与图像翻译

给 $G$ 和 $D$ 都加上条件 $c$（类别、文本、另一张图），就得到条件 GAN：

$$
\min_G\max_D\;
\mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}\bigl[\log D(\mathbf{x}\mid c)\bigr]
+\mathbb{E}_{\mathbf{z}}\bigl[\log\bigl(1-D(G(\mathbf{z}\mid c)\mid c)\bigr)\bigr].
\tag{5.8}
$$

pix2pix 用成对数据做“图到图”的翻译（边缘图 → 照片），CycleGAN 用循环一致性损失摆脱成对数据的要求。这些工作把 GAN 从“无条件生成”推向了“可控生成”，也为后来的 ControlNet 式条件控制埋下了思路。

## “对抗”这份遗产

GAN 本身在图像生成的主战场上已经让位给扩散与流匹配，但它留下的东西比模型更长久：

1. **对抗训练**：在损失里加一个“对手”，迫使模型在对手最强的方向上改进。对抗样本、对抗鲁棒性、域对抗（DANN）都是这个思想的变体；
2. **感知损失**：用判别器/预训练网络的特征差代替像素差，让生成结果在“看起来像”而不是“逐像素像”的意义上更优；
3. **隐式分布建模**：不写密度、只学采样，这一思路在扩散的得分匹配里以另一种形式复活；
4. **一次前向的生成范式**：在实时生成、端侧部署上，GAN 类模型仍有不可替代的速度优势。

所以更准确的说法不是“GAN 被淘汰了”，而是：**GAN 作为图像生成的主力退场了，但“对抗”作为一种训练范式，已经扩散到整个机器学习里。**

## 小结

- GAN 的极小极大目标，在最优判别器下等价于最小化 JS 散度；
- JS 散度在分布不重叠时梯度消失，这是训练不稳定与模式坍塌的根源；
- WGAN 用 Wasserstein 距离替换散度，配合梯度惩罚，给出了更平滑的优化目标；
- GigaGAN 证明了 GAN 也能做到十亿参数、文本到图像、单次前向；
- “对抗”是比 GAN 更长久的遗产：对抗训练、感知损失、隐式建模。
