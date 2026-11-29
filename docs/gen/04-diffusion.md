---
title: 扩散模型
description: DDPM 的前向加噪与反向去噪、得分匹配、CFG 与潜空间扩散
---

# 扩散模型

扩散模型的思想可以一句话概括：**先把数据一步步加噪，直到变成纯噪声；再训练一个网络，学会一步步把噪声去干净。** 生成时反过来，从纯噪声出发，逐步去噪，最后得到样本。

它看起来只是“加噪–去噪”的工程技巧，但背后有一整套得分匹配与随机微分方程的理论。这一节先给 DDPM 的推导，再说明它与得分的关系，最后落到 CFG 与潜空间扩散这两个让它真正可用的工程。

## 前向过程：把数据变成噪声

给定数据 $\mathbf{x}_0\sim p_{\text{data}}$，定义 $T$ 步马尔可夫加噪：

$$
q(\mathbf{x}_t\mid\mathbf{x}_{t-1})
=\mathcal{N}\bigl(\mathbf{x}_t;\sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\beta_t\mathbf{I}\bigr),
\tag{5.17}
$$

其中 $\beta_t\in(0,1)$ 是噪声调度。每一步都做一次“缩小 + 加噪”，$T$ 步之后 $\mathbf{x}_T$ 近似为标准高斯。

这个马尔可夫链有一个非常有用的闭式性质：**任意时刻都可以直接从 $\mathbf{x}_0$ 采样**。记 $\alpha_t=1-\beta_t$、$\bar\alpha_t=\prod_{s=1}^t\alpha_s$，则

$$
q(\mathbf{x}_t\mid\mathbf{x}_0)
=\mathcal{N}\bigl(\mathbf{x}_t;\sqrt{\bar\alpha_t}\,\mathbf{x}_0,(1-\bar\alpha_t)\mathbf{I}\bigr),
\tag{5.18}
$$

即

$$
\mathbf{x}_t=\sqrt{\bar\alpha_t}\,\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\,\boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
\tag{5.19}
$$

这是 DDPM 训练高效的根本原因：不需要真的迭代 $t$ 次，随机采一个 $t$ 就能构造训练样本。

## 反向过程：学一个去噪网络

真实的反向分布 $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t)$ 需要知道数据分布，不可得。DDPM 用一个高斯分布去近似：

$$
p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t)
=\mathcal{N}\bigl(\mathbf{x}_{t-1};\boldsymbol{\mu}_\theta(\mathbf{x}_t,t),\boldsymbol{\Sigma}_\theta(\mathbf{x}_t,t)\bigr).
\tag{5.20}
$$

训练目标是最大化数据的对数似然，等价于最小化负 ELBO。经过推导（Ho 等[[10]](./references.md#ref-10)），损失可以化简为

$$
\mathcal{L}_{\text{simple}}
=\mathbb{E}_{t,\mathbf{x}_0,\boldsymbol{\epsilon}}
\Bigl[\bigl\|\boldsymbol{\epsilon}-\boldsymbol{\epsilon}_\theta\bigl(\sqrt{\bar\alpha_t}\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\boldsymbol{\epsilon},\,t\bigr)\bigr\|_2^2\Bigr].
\tag{5.21}
$$

也就是：**给网络看一张加了噪的图和一个时间步，让它预测加进去的噪声**。这是一个极其朴素的回归问题，没有任何对抗、没有 ELBO 的显式积分——这正是扩散模型好训的原因。

反向采样时，用网络预测的噪声反推均值：

$$
\boldsymbol{\mu}_\theta(\mathbf{x}_t,t)
=\frac{1}{\sqrt{\alpha_t}}\Bigl(\mathbf{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)\Bigr),
\tag{5.22}
$$

再按方差加一点噪声，逐步从 $t=T$ 走到 $t=1$。

## 与得分的关系

式 (5.21) 还可以从另一个角度理解。对加噪分布 $q_t(\mathbf{x}_t)$，其得分是 $\nabla_{\mathbf{x}}\log q_t(\mathbf{x})$。可以证明

$$
\nabla_{\mathbf{x}_t}\log q_t(\mathbf{x}_t)
=-\frac{\boldsymbol{\epsilon}}{\sqrt{1-\bar\alpha_t}},
\tag{5.23}
$$

也就是说，**预测噪声等价于预测得分**（差一个已知的缩放）。于是“去噪”与“沿着密度梯度走”是同一件事：

- 得分匹配（Song 等[[11]](./references.md#ref-11)）从 $q_t$ 的得分出发，用 Langevin 动力学采样；
- DDPM 从离散的加噪链出发，用高斯反向转移采样。

两者在连续时间极限下收敛到同一个随机微分方程，只是一个用离散时间、一个用连续时间描述。

## DDIM 与加速采样

DDPM 需要上千步采样，太慢。DDIM（Song 等[[12]](./references.md#ref-12)）观察到：**训练目标只依赖边缘分布 $q(\mathbf{x}_t\mid\mathbf{x}_0)$，而不依赖具体的马尔可夫链**。于是可以构造一个非马尔可夫的、确定性的反向过程，用同样的网络、更少的步数采样。

DDIM 的采样可以写成

$$
\mathbf{x}_{t-1}
=\sqrt{\bar\alpha_{t-1}}\,\hat{\mathbf{x}}_0
+\sqrt{1-\bar\alpha_{t-1}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t),
\tag{5.24}
$$

其中 $\hat{\mathbf{x}}_0$ 是由 $\mathbf{x}_t$ 和预测噪声反推的“干净样本估计”。当步长取大时，采样变成确定性的，几十步就能出图。后来的 DPM-Solver 等把这一步做到 10–20 步，扩散才真正具备实用价值。

## 无分类器引导（CFG）

条件生成需要“文本 → 图像”的控制。CFG（Ho 与 Salimans[[13]](./references.md#ref-13)）的做法很简单：训练时随机把条件丢掉（换成空条件），让同一个网络同时学会“有条件”和“无条件”的去噪；采样时把两者的预测外推：

$$
\tilde{\boldsymbol{\epsilon}}_\theta(\mathbf{x}_t,t,c)
=\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t,\varnothing)
+w\bigl(\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t,c)-\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t,\varnothing)\bigr).
\tag{5.25}
$$

$w>1$ 时，条件方向被放大，生成更“听话”，但多样性与真实感会下降。这个 $w$ 就是 ComfyUI/WebUI 里的 **CFG scale**。它没有任何理论最优值，是一个纯粹的经验旋钮——这也是为什么同一个提示词在不同 $w$ 下差别巨大。

## 潜空间扩散

在像素空间做扩散太贵：512×512×3 的图像，每一步都要过一遍 UNet，上千步就是天文数字。潜空间扩散（Rombach 等[[9]](./references.md#ref-9)）的做法是：

1. 先用一个预训练 VAE 把图像压到潜空间：$512\times512\times3\to64\times64\times4$；
2. 在潜空间上做扩散（加噪、去噪都在 64×64×4 上）；
3. 采样完成后，用 VAE 解码回像素空间。

这样计算量降了一个数量级，而 VAE 的重构误差对感知质量影响很小。Stable Diffusion 系列、Flux 等绝大多数现代系统都采用这个范式。

潜空间扩散也解释了为什么“VAE 是生成系统的一部分”：它不负责生成，只负责**压缩与解压**；真正的生成发生在潜空间里。

## 小结

- 前向是固定加噪链，任意时刻可闭式采样；
- 反向用网络预测噪声，损失就是简单的噪声回归；
- 预测噪声等价于预测得分，扩散与得分匹配在连续极限下统一；
- DDIM 让采样从千步降到几十步，CFG 让文本控制可用；
- 潜空间扩散把计算搬到低维空间，是现代系统的默认架构。
