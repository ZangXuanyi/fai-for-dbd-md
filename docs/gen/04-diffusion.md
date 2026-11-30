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

其中 $\beta_t\in(0,1)$ 是噪声调度。等价地写成采样式：

$$
\mathbf{x}_t=\sqrt{1-\beta_t}\,\mathbf{x}_{t-1}+\sqrt{\beta_t}\,\boldsymbol{\epsilon}_{t-1},
\qquad \boldsymbol{\epsilon}_{t-1}\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
$$

记 $\alpha_t=1-\beta_t$、$\bar\alpha_t=\prod_{s=1}^t\alpha_s$。这个链有一个非常好的性质：**任意时刻都能直接写成 $\mathbf{x}_0$ 加一次噪声**。下面用归纳法证明。

$t=1$ 时显然 $\mathbf{x}_1=\sqrt{\alpha_1}\mathbf{x}_0+\sqrt{1-\alpha_1}\boldsymbol{\epsilon}$。假设

$$
\mathbf{x}_{t-1}=\sqrt{\bar\alpha_{t-1}}\,\mathbf{x}_0+\sqrt{1-\bar\alpha_{t-1}}\,\boldsymbol{\epsilon}',
$$

代入 $\mathbf{x}_t=\sqrt{\alpha_t}\mathbf{x}_{t-1}+\sqrt{\beta_t}\boldsymbol{\epsilon}''$：

$$
\mathbf{x}_t
=\sqrt{\alpha_t\bar\alpha_{t-1}}\,\mathbf{x}_0
+\underbrace{\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\,\boldsymbol{\epsilon}'
+\sqrt{\beta_t}\,\boldsymbol{\epsilon}''}_{\text{两个独立高斯的和}}.
$$

两个独立零均值高斯相加仍是高斯，方差相加：

$$
\alpha_t(1-\bar\alpha_{t-1})+\beta_t
=1-\alpha_t\bar\alpha_{t-1}
=1-\bar\alpha_t .
$$

所以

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

真实的反向分布 $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t)$ 需要知道数据分布，不可得。但**如果额外给定 $\mathbf{x}_0$，后验是高斯且可算的**。由贝叶斯公式，

$$
q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)
\propto q(\mathbf{x}_t\mid\mathbf{x}_{t-1})\,q(\mathbf{x}_{t-1}\mid\mathbf{x}_0),
$$

右边是两个高斯密度的乘积。把指数上的二次型配方（complete the square），得到

$$
q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)
=\mathcal{N}\bigl(\mathbf{x}_{t-1};\tilde{\boldsymbol{\mu}}_t,\tilde\beta_t\mathbf{I}\bigr),
$$

其中

$$
\tilde{\boldsymbol{\mu}}_t
=\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,\mathbf{x}_t
+\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,\mathbf{x}_0,
\qquad
\tilde\beta_t=\frac{\beta_t(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}.
$$

把式 (5.19) 反解出 $\mathbf{x}_0$：

$$
\mathbf{x}_0=\frac{\mathbf{x}_t-\sqrt{1-\bar\alpha_t}\,\boldsymbol{\epsilon}}{\sqrt{\bar\alpha_t}},
$$

代回均值，化简得

$$
\tilde{\boldsymbol{\mu}}_t
=\frac{1}{\sqrt{\alpha_t}}\Bigl(\mathbf{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol{\epsilon}\Bigr).
$$

这一步很关键：**后验均值只依赖 $\mathbf{x}_t$ 和加进去的噪声 $\boldsymbol{\epsilon}$**。于是我们不必让网络直接预测 $\mathbf{x}_0$ 或均值，**让它预测噪声**就够了。

DDPM 用一个高斯分布去近似反向过程：

$$
p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t)
=\mathcal{N}\bigl(\mathbf{x}_{t-1};\boldsymbol{\mu}_\theta(\mathbf{x}_t,t),\boldsymbol{\Sigma}_\theta(\mathbf{x}_t,t)\bigr),
\tag{5.20}
$$

并令均值取与上式相同的形式，只把 $\boldsymbol{\epsilon}$ 换成网络预测 $\boldsymbol{\epsilon}_\theta$：

$$
\boldsymbol{\mu}_\theta(\mathbf{x}_t,t)
=\frac{1}{\sqrt{\alpha_t}}\Bigl(\mathbf{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)\Bigr).
\tag{5.21}
$$

### 训练目标从哪里来

训练目标是最大化对数似然，等价于最小化负 ELBO。把 ELBO 按时间步拆开，可以写成

$$
\mathcal{L}
=\mathbb{E}_q\Bigl[
\underbrace{D_{\mathrm{KL}}\bigl(q(\mathbf{x}_T\mid\mathbf{x}_0)\|p(\mathbf{x}_T)\bigr)}_{L_T}
+\sum_{t=2}^{T}\underbrace{D_{\mathrm{KL}}\bigl(q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)\|p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t)\bigr)}_{L_{t-1}}
-\underbrace{\log p_\theta(\mathbf{x}_0\mid\mathbf{x}_1)}_{L_0}\Bigr].
$$

$L_T$ 与参数无关（前向是固定的），可以忽略。DDPM 取 $\boldsymbol{\Sigma}_\theta=\tilde\beta_t\mathbf{I}$（固定方差，不学习）。于是每个 $L_{t-1}$ 是两个同方差高斯的 KL，只取决于均值之差：

$$
L_{t-1}
=\frac{1}{2\tilde\beta_t}\bigl\|\tilde{\boldsymbol{\mu}}_t-\boldsymbol{\mu}_\theta(\mathbf{x}_t,t)\bigr\|^2
=\frac{\beta_t^2}{2\tilde\beta_t(1-\bar\alpha_t)\alpha_t}
\bigl\|\boldsymbol{\epsilon}-\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)\bigr\|^2 .
$$

最后一步代入了两个均值的表达式——**均值之差正好正比于噪声之差**。Ho 等人[[10]](./references.md#ref-10)发现，把前面的系数丢掉、用等权重的简单损失，训练更稳定、效果更好：

$$
\mathcal{L}_{\text{simple}}
=\mathbb{E}_{t,\mathbf{x}_0,\boldsymbol{\epsilon}}
\Bigl[\bigl\|\boldsymbol{\epsilon}-\boldsymbol{\epsilon}_\theta\bigl(\sqrt{\bar\alpha_t}\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\boldsymbol{\epsilon},\,t\bigr)\bigr\|_2^2\Bigr].
\tag{5.22}
$$

也就是：**给网络看一张加了噪的图和一个时间步，让它预测加进去的噪声**。这是一个极其朴素的回归问题，没有任何对抗、没有 ELBO 的显式积分——这正是扩散模型好训的原因。

采样时，从 $\mathbf{x}_T\sim\mathcal{N}(\mathbf{0},\mathbf{I})$ 出发，对 $t=T,\dots,1$：

$$
\mathbf{x}_{t-1}
=\frac{1}{\sqrt{\alpha_t}}\Bigl(\mathbf{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)\Bigr)
+\sqrt{\tilde\beta_t}\,\mathbf{z},
\qquad
\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I})\ \ (t>1),
$$

最后一步 $t=1$ 不加噪声。

## 与得分的关系

式 (5.22) 还可以从另一个角度理解。对加噪分布 $q_t(\mathbf{x}_t)$，其得分是 $\nabla_{\mathbf{x}}\log q_t(\mathbf{x})$。由式 (5.19)，给定 $\mathbf{x}_0$ 时

$$
q_t(\mathbf{x}_t\mid\mathbf{x}_0)
=\mathcal{N}\bigl(\sqrt{\bar\alpha_t}\mathbf{x}_0,(1-\bar\alpha_t)\mathbf{I}\bigr),
$$

对 $\mathbf{x}_t$ 求对数密度的梯度：

$$
\nabla_{\mathbf{x}_t}\log q_t(\mathbf{x}_t\mid\mathbf{x}_0)
=-\frac{\mathbf{x}_t-\sqrt{\bar\alpha_t}\mathbf{x}_0}{1-\bar\alpha_t}
=-\frac{\boldsymbol{\epsilon}}{\sqrt{1-\bar\alpha_t}}.
\tag{5.23}
$$

对边缘分布，需要用后验加权：$\nabla\log q_t(\mathbf{x}_t)=\mathbb{E}_{p(\mathbf{x}_0\mid\mathbf{x}_t)}[\nabla\log q_t(\mathbf{x}_t\mid\mathbf{x}_0)]$，并把右端的 $\boldsymbol{\epsilon}$ 换成 $\mathbb{E}[\boldsymbol{\epsilon}\mid\mathbf{x}_t]$。也就是说，**预测噪声等价于预测得分**（差一个已知的缩放）。于是“去噪”与“沿着密度梯度走”是同一件事：

- 得分匹配（NCSN，Song & Ermon 2019）从 $q_t$ 的得分出发，用 Langevin 动力学采样；
- DDPM 从离散的加噪链出发，用高斯反向转移采样。

两者都是离散时间方法，在连续时间极限下分别对应 VE-SDE 与 VP-SDE；Song 等[[11]](./references.md#ref-11)把它们统一进同一个 SDE 框架。

## DDIM 与加速采样

DDPM 需要上千步采样，太慢。DDIM（Song 等[[12]](./references.md#ref-12)）观察到：**训练目标只依赖边缘分布 $q(\mathbf{x}_t\mid\mathbf{x}_0)$，而不依赖具体的马尔可夫链**。于是可以构造一个非马尔可夫的、确定性的反向过程，用同样的网络、更少的步数采样。

DDIM 的采样可以写成

$$
\mathbf{x}_{t-1}
=\sqrt{\bar\alpha_{t-1}}\,\hat{\mathbf{x}}_0
+\sqrt{1-\bar\alpha_{t-1}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t),
\tag{5.24}
$$

其中 $\hat{\mathbf{x}}_0$ 是由 $\mathbf{x}_t$ 和预测噪声反推的“干净样本估计”。由于前向过程是非马尔可夫的，可以只在一个子序列上采样，从而把步数降到几十步；取 $\sigma_t=0$（即 $\eta=0$）时反向过程是确定性的，少步时质量最好——随机性由 $\eta$ 控制，与步数无关。后来的 DPM-Solver 等把这一步做到 10–20 步，扩散才真正具备实用价值。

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
