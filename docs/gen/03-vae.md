---
title: 自编码器与 VAE
description: AE 为什么不能生成、ELBO 的完整推导、重参数化与编码器–解码器架构
---

# 自编码器与 VAE

VAE 是“把自编码器改造成生成模型”的答案。这个改造只用了一个想法：**不再把输入映射成一个点，而是映射成一个分布**。但这一个改动，带来了 ELBO、重参数化、KL 正则，以及一整套编码器–解码器范式。

## 自编码器：压缩，但不是生成

自编码器由编码器 $E_\phi$ 和解码器 $D_\theta$ 组成，目标是最小化重构误差：

$$
\mathcal{L}_{\text{AE}}(\theta,\phi)
=\mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}\bigl[\|\mathbf{x}-D_\theta(E_\phi(\mathbf{x}))\|^2\bigr].
\tag{5.9}
$$

它把高维输入压到低维瓶颈 $\mathbf{z}=E_\phi(\mathbf{x})$，再从 $\mathbf{z}$ 重建。训练好之后，$\mathbf{z}$ 可以当特征用（降维、检索、聚类）。

但**自编码器本身不是生成模型**。原因很直接：训练目标只要求“$\mathbf{x}$ 能被重建”，并没有规定 $\mathbf{z}$ 服从什么分布。编码器可能把不同样本映射到潜空间里互不相邻的孤岛，孤岛之间的区域没有定义——从这些区域采样再解码，得到的往往是噪声。

要让它能生成，必须回答两个问题：潜空间应该服从什么分布？如何保证采样点落在“有定义”的区域？VAE 的回答是：**让潜变量服从标准高斯，并让编码器的输出分布向它靠拢**。

## VAE 的概率模型

VAE（Kingma 与 Welling[[6]](./references.md#ref-6)；Rezende 等[[7]](./references.md#ref-7)）假设数据由潜变量生成：

$$
p_\theta(\mathbf{x})=\int p_\theta(\mathbf{x}\mid\mathbf{z})\,p(\mathbf{z})\,d\mathbf{z},
\qquad
p(\mathbf{z})=\mathcal{N}(\mathbf{0},\mathbf{I}).
\tag{5.10}
$$

生成过程是：先从先验采 $\mathbf{z}$，再由解码器 $p_\theta(\mathbf{x}\mid\mathbf{z})$ 生成样本。问题在于，式 (5.10) 的积分在高维下不可解，后验 $p_\theta(\mathbf{z}\mid\mathbf{x})$ 也写不出来。

于是引入一个**近似后验** $q_\phi(\mathbf{z}\mid\mathbf{x})$（编码器），并优化对数似然的下界。

### ELBO 的推导

我们从对数似然出发，一步一步推到 ELBO。先引入一个任意分布 $q_\phi(\mathbf{z}\mid\mathbf{x})$（它就是编码器），并在积分里乘上再除掉它：

$$
\log p_\theta(\mathbf{x})
=\log\int p_\theta(\mathbf{x},\mathbf{z})\,d\mathbf{z}
=\log\int q_\phi(\mathbf{z}\mid\mathbf{x})\,
\frac{p_\theta(\mathbf{x},\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\,d\mathbf{z}.
$$

右边是一个期望：$\log\mathbb{E}_{q_\phi}\bigl[p_\theta(\mathbf{x},\mathbf{z})/q_\phi(\mathbf{z}\mid\mathbf{x})\bigr]$。因为 $\log$ 是凹函数，由 Jensen 不等式 $\log\mathbb{E}[X]\ge\mathbb{E}[\log X]$，得到

$$
\log p_\theta(\mathbf{x})
\ge \mathbb{E}_{q_\phi}\Bigl[\log\frac{p_\theta(\mathbf{x},\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\Bigr].
\tag{5.11}
$$

这一步就是“下界”的来源：**用编码器分布去平均，得到的永远不超过真实对数似然**。

把联合分布拆开 $p_\theta(\mathbf{x},\mathbf{z})=p_\theta(\mathbf{x}\mid\mathbf{z})p(\mathbf{z})$，再把对数里的商拆成和：

$$
\mathbb{E}_{q_\phi}\Bigl[\log\frac{p_\theta(\mathbf{x}\mid\mathbf{z})p(\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\Bigr]
=\underbrace{\mathbb{E}_{q_\phi}\bigl[\log p_\theta(\mathbf{x}\mid\mathbf{z})\bigr]}_{\text{重构项}}
-\underbrace{\mathbb{E}_{q_\phi}\Bigl[\log\frac{q_\phi(\mathbf{z}\mid\mathbf{x})}{p(\mathbf{z})}\Bigr]}_{\text{KL 项}}.
$$

第二个期望正是 KL 散度的定义，于是

$$
\mathcal{L}(\theta,\phi;\mathbf{x})
=\underbrace{\mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}\bigl[\log p_\theta(\mathbf{x}\mid\mathbf{z})\bigr]}_{\text{重构项}}
-\underbrace{D_{\mathrm{KL}}\bigl(q_\phi(\mathbf{z}\mid\mathbf{x})\,\|\,p(\mathbf{z})\bigr)}_{\text{正则项}}.
\tag{5.12}
$$

两项的含义很清晰：

- **重构项**要求潜变量还能还原输入；
- **KL 项**要求编码器输出的分布不要偏离先验太远。

### 下界差了多少

把 $\log p_\theta(\mathbf{x})$ 与 ELBO 相减，可以算出一个精确的表达式：

$$
\log p_\theta(\mathbf{x})-\mathcal{L}
=D_{\mathrm{KL}}\bigl(q_\phi(\mathbf{z}\mid\mathbf{x})\,\|\,p_\theta(\mathbf{z}\mid\mathbf{x})\bigr)
\ge 0 .
$$

也就是说，**ELBO 与真实似然的差距，正好是“近似后验”与“真实后验”的 KL**。当编码器足够好、$q_\phi$ 逼近真实后验时，下界变紧；这也是为什么 VAE 一边优化重构、一边优化 KL：前者让模型拟合数据；ELBO 里的 KL 项则是防止 $q_\phi$ 塌缩、让潜空间可采样，它并不等于“靠近真实后验”——缩小下界差距的是对 $\phi$ 最大化 ELBO 这件事本身。

没有 KL 项，就退化成自编码器，潜空间没有结构；KL 太强，潜变量就退化为先验，重构变差。两者的平衡决定了 VAE 的“生成质量”与“重构质量”之间的取舍。

### 高斯情形与重参数化

通常取

$$
q_\phi(\mathbf{z}\mid\mathbf{x})=\mathcal{N}\bigl(\boldsymbol{\mu}_\phi(\mathbf{x}),\operatorname{diag}(\boldsymbol{\sigma}^2_\phi(\mathbf{x}))\bigr),
\qquad
p(\mathbf{z})=\mathcal{N}(\mathbf{0},\mathbf{I}).
$$

此时 KL 项可以逐维算出来。对一维情形，设 $q=\mathcal{N}(\mu,\sigma^2)$、$p=\mathcal{N}(0,1)$，则

$$
D_{\mathrm{KL}}(q\|p)
=\mathbb{E}_{q}\Bigl[\log\frac{q(z)}{p(z)}\Bigr]
=\mathbb{E}_{q}\Bigl[-\tfrac12\log(2\pi\sigma^2)-\frac{(z-\mu)^2}{2\sigma^2}
+\tfrac12\log(2\pi)+\frac{z^2}{2}\Bigr].
$$

利用 $\mathbb{E}_q[(z-\mu)^2]=\sigma^2$、$\mathbb{E}_q[z^2]=\mu^2+\sigma^2$，化简得

$$
D_{\mathrm{KL}}\bigl(\mathcal{N}(\mu,\sigma^2)\,\|\,\mathcal{N}(0,1)\bigr)
=\frac12\bigl(\mu^2+\sigma^2-\log\sigma^2-1\bigr).
$$

各维独立，求和即得

$$
D_{\mathrm{KL}}\bigl(\mathcal{N}(\boldsymbol{\mu},\boldsymbol{\sigma}^2)\,\|\,\mathcal{N}(\mathbf{0},\mathbf{I})\bigr)
=\frac12\sum_{j}\Bigl(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\Bigr).
\tag{5.13}
$$

它有一个很好的性质：**不需要采样就能算**，因此 KL 项可以直接加进损失。

重构项则需要对 $q_\phi$ 采样，但采样本身不可导。**重参数化**把随机性挪到外部：

$$
\mathbf{z}=\boldsymbol{\mu}_\phi(\mathbf{x})+\boldsymbol{\sigma}_\phi(\mathbf{x})\odot\boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
\tag{5.14}
$$

于是对 $\boldsymbol{\mu}$ 和 $\boldsymbol{\sigma}$ 的梯度可以直接穿过 $\mathbf{z}$：

$$
\frac{\partial\mathcal{L}}{\partial\boldsymbol{\mu}}
=\frac{\partial\mathcal{L}}{\partial\mathbf{z}},\qquad
\frac{\partial\mathcal{L}}{\partial\boldsymbol{\sigma}}
=\frac{\partial\mathcal{L}}{\partial\mathbf{z}}\odot\boldsymbol{\epsilon}.
$$

这样整个模型就可以用普通的随机梯度下降训练了。实现上通常让网络输出 $\log\sigma^2$ 而不是 $\sigma$，避免方差为负、数值更稳定。

## 训练与实现

单样本损失是负 ELBO：

$$
\mathcal{L}_{\text{VAE}}
=-\mathbb{E}_{q_\phi}\bigl[\log p_\theta(\mathbf{x}\mid\mathbf{z})\bigr]
+D_{\mathrm{KL}}\bigl(q_\phi(\mathbf{z}\mid\mathbf{x})\,\|\,p(\mathbf{z})\bigr).
\tag{5.15}
$$

若解码器输出高斯，重构项就是均方误差（乘上方差常数）；若输出伯努利，就是交叉熵。实践中常用“KL 权重” $\beta$ 来调节两项：

$$
\mathcal{L}_\beta
=\mathbb{E}\bigl[\log p_\theta(\mathbf{x}\mid\mathbf{z})\bigr]
-\beta\,D_{\mathrm{KL}}\bigl(q_\phi\,\|\,p\bigr).
\tag{5.16}
$$

$\beta>1$ 会压迫潜空间更接近先验，得到更“解耦”的表示（β-VAE，Higgins 等[[8]](./references.md#ref-8)）；$\beta<1$ 则更重视重构。

## 为什么 VAE 的样本偏模糊

VAE 的似然是逐像素的（高斯或伯努利），它奖励“每个像素的平均正确”，而不是“整体看起来像”。当后验不确定时，解码器倾向于输出所有可能取值的平均——在图像上就是模糊。

这是**似然目标**的性质，不是网络容量的问题。扩散模型同样在优化 $\log p(\mathbf{x})$ 的 ELBO，区别在于 $L_{\text{simple}}$ 对噪声步重新加权（低噪步被相对降权，等价于一种感知加权），并且采样是逐步细化，而不是一次取后验均值。

## 编码器–解码器架构的遗产

VAE 真正被继承下来的，不只是“变分”这套数学，还有**编码器–解码器**这个结构：

- **潜空间压缩**：先把高维数据压到低维潜空间，再在潜空间里做生成。潜空间扩散（Rombach 等[[9]](./references.md#ref-9)）就是这个思路的极致——用一个预训练 VAE 把 512×512×3 的图像压成 64×64×4 的潜变量，扩散在潜空间里跑，计算量降一个数量级；
- **离散潜变量**：VQ-VAE 把连续潜变量换成码本索引，让自回归模型可以在离散 token 上建模（第 5.6 节）；
- **表示学习**：编码器的输出可以直接用于检索、分类、聚类，不一定要走生成；
- **可控生成**：编码器–解码器的分离，让“理解”和“生成”可以各自替换、各自微调。

所以即使 VAE 的样本质量不是最好，它仍然是现代生成系统里最常用的“压缩/解压”组件——Stable Diffusion 的 VAE、Flux 的 VAE，都是它的后代。

## 小结

- AE 只保证重构，不定义潜空间分布，因此不能直接生成；
- VAE 用近似后验 + ELBO 把生成变成可优化的下界；
- ELBO = 重构项 − KL 项，重参数化让梯度穿过采样；
- VAE 的模糊来自逐像素似然，而不是容量；
- 它最重要的遗产是编码器–解码器与潜空间压缩。
