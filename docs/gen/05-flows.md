---
title: 标准化流与流匹配
description: 变量替换、耦合层与 Glow，以及条件流匹配、最优传输路径与直线流
---

# 标准化流与流匹配

上一节的扩散模型是“加噪–去噪”的离散过程。这一节换一个视角：**把生成看成一条连续的变换轨迹**——从噪声出发，沿着一个速度场，走到数据。

这条轨迹如果可逆，就是**标准化流**（normalizing flow），密度可以精确计算；如果只要求把分布推过去、不要求可逆，就是**流匹配**（flow matching）。后者是近两年图像生成最活跃的方向之一。

## 标准化流：可逆变换 + 变量替换

流模型的出发点是：如果前推映射 $f_\theta$ 可逆，那么前推分布的密度可以**精确写出**。

先看一维。设 $x=f(z)$、$f$ 单调可逆，$z\sim p_0$。$x$ 落在区间 $[x,x+dx]$ 的概率，等于 $z$ 落在对应区间 $[z,z+dz]$ 的概率：

$$
p_\theta(x)\,|dx|=p_0(z)\,|dz|.
$$

于是

$$
p_\theta(x)=p_0\bigl(f^{-1}(x)\bigr)\left|\frac{dz}{dx}\right|
=p_0\bigl(f^{-1}(x)\bigr)\left|\frac{df^{-1}}{dx}\right|.
$$

推广到 $n$ 维，一维的导数换成 Jacobian 行列式（它衡量“体积被拉伸/压缩了多少倍”）：

$$
p_\theta(\mathbf{x})
=p_0\bigl(f_\theta^{-1}(\mathbf{x})\bigr)
\left|\det\frac{\partial f_\theta^{-1}}{\partial\mathbf{x}}\right|.
\tag{5.26}
$$

直观上，**概率质量守恒**：$f$ 把一小块体积映到另一小块，密度就要按体积变化的比例反向缩放，行列式正是这个比例。

取对数并写成对 $\mathbf{x}$ 的期望，得到精确的负对数似然：

$$
\mathcal{L}_{\text{NF}}
=-\mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}
\Bigl[\log p_0\bigl(f^{-1}(\mathbf{x})\bigr)
+\log\left|\det\frac{\partial f^{-1}}{\partial\mathbf{x}}\right|\Bigr].
\tag{5.27}
$$

这是**精确的似然**，不是下界——这是流模型相对 VAE 的最大优势。代价是：$f$ 必须可逆，且 Jacobian 行列式必须好算。

### 怎么让 Jacobian 好算

直接用一个任意可逆网络，行列式是 $O(d^3)$，不可行。流模型的做法是把 $f$ 拆成一串**结构受限**的变换，使 Jacobian 是三角阵，行列式等于对角线乘积：

- **耦合层**（coupling layer）：把输入分成两半，一半保持不变，另一半用前一半做仿射变换。Jacobian 是块三角，行列式就是缩放因子之积；
- **1×1 卷积**：在通道维度做可逆线性变换，若特征图有 $h\times w$ 个空间位置，则 $\log|\det J|=hw\log|\det\mathbf{W}|$（Glow，Kingma 与 Dhariwal[[14]](./references.md#ref-14)）；
- **Actnorm**：逐通道的仿射归一化，行列式易算。

把这些层堆叠起来，就得到一个既表达力强、又能精确算密度的可逆网络。Papamakarios 等[[15]](./references.md#ref-15) 的综述系统地总结了这一族方法。

### 流模型的取舍

- **优点**：精确似然、精确的潜变量推断、采样与密度计算都很快；
- **缺点**：可逆性与维度必须一致，网络结构受限；训练时对雅可比的条件数敏感；在高分辨率图像上，表达力与计算成本的平衡很难做。

所以在图像生成的主战场上，流模型没有成为主流。但它的“连续变换”视角，被流匹配继承了下来。

## 从离散到连续：常微分方程视角

把 $f$ 看成连续时间变换 $\mathbf{x}(t)$，满足

$$
\frac{d\mathbf{x}}{dt}=\mathbf{v}_\theta(\mathbf{x}(t),t),
\qquad \mathbf{x}(0)\sim p_0,\;\; \mathbf{x}(1)\sim p_{\text{data}}.
\tag{5.28}
$$

这就是一个**连续标准化流**（Neural ODE）。密度沿轨迹演化，由连续性方程描述；采样就是数值积分这个 ODE。扩散模型的前向/反向过程，在连续时间极限下也可以写成这样的 SDE/ODE——两者的边界正在变得模糊。

## 流匹配：直接学速度场

流匹配（Lipman 等[[16]](./references.md#ref-16)）问了一个更直接的问题：**与其先定义一条 SDE 再推速度场，为什么不直接回归速度场？**

给定一个从 $p_0$ 到 $p_{\text{data}}$ 的**概率路径** $p_t$，它满足连续性方程，对应一个速度场 $\mathbf{u}_t(\mathbf{x})$。流匹配的目标就是让网络 $\mathbf{v}_\theta$ 逼近这个速度场：

$$
\mathcal{L}_{\text{FM}}(\theta)
=\mathbb{E}_{t\sim\mathcal{U}[0,1],\,\mathbf{x}\sim p_t}
\bigl\|\mathbf{v}_\theta(\mathbf{x},t)-\mathbf{u}_t(\mathbf{x})\bigr\|^2.
\tag{5.29}
$$

问题是：$p_t$ 与 $\mathbf{u}_t$ 都不知道。**条件流匹配**（CFM）给出一个可操作的替代：对每个数据点 $\mathbf{x}_1$，构造一条从噪声 $\mathbf{x}_0$ 到它的条件路径 $p_t(\mathbf{x}\mid\mathbf{x}_1)$，并回归条件速度场：

$$
\mathcal{L}_{\text{CFM}}(\theta)
=\mathbb{E}_{t,\mathbf{x}_1,\mathbf{x}_0\sim p_0}
\bigl\|\mathbf{v}_\theta(\mathbf{x}_t,t)-\mathbf{u}_t(\mathbf{x}_t\mid\mathbf{x}_1)\bigr\|^2.
\tag{5.30}
$$

关键定理是：**CFM 的最优解与 FM 的最优解相同**（在期望意义下）。也就是说，只要条件路径选得对，用简单的回归就能学到真正的边缘速度场。

### 高斯路径与直线流

最常用的条件是“噪声到数据”的直线插值：

$$
\mathbf{x}_t=(1-t)\mathbf{x}_0+t\mathbf{x}_1,
\qquad
\mathbf{u}_t(\mathbf{x}_t\mid\mathbf{x}_1)=\mathbf{x}_1-\mathbf{x}_0.
\tag{5.31}
$$

此时**条件**速度场 $\mathbf{u}_t=\mathbf{x}_1-\mathbf{x}_0$ 与 $t$ 无关、条件路径是直线；但网络学的是边缘场 $\mathbf{v}(\mathbf{x},t)=\mathbb{E}[\mathbf{x}_1-\mathbf{x}_0\mid\mathbf{x}_t=\mathbf{x}]$，它的积分曲线一般仍是弯的——这正是需要 reflow 去“拉直”的原因。这就是 **rectified flow / 直线流**（Liu 等[[17]](./references.md#ref-17)）的基础：训练时回归“从噪声指向数据”的向量，采样时从噪声出发，沿这个方向积分。

直线流的好处是**采样步数少**：轨迹越直，数值积分需要的步数越少。实际系统里，几十步甚至几步就能出图，比 DDPM 的上千步快得多。后来的改进（如 reflow、蒸馏）进一步把轨迹拉直，做到一步生成。

### 流匹配与扩散的关系

两者都在学“从噪声到数据”的变换，区别在于参数化：

- 扩散：学噪声/得分，采样是解一个反向 SDE 或概率流 ODE；
- 流匹配：直接学速度场，采样是解一个 ODE；
- 在适当选择路径时，扩散的概率流 ODE 就是一条特定的流匹配路径。

所以流匹配不是“另一个模型”，而是**一个更一般的框架**：扩散可以看作它的一种特殊路径。这也解释了为什么现代图像模型（Flux、SD3 等）越来越多地直接从流匹配目标训练。

## 小结

- 标准化流用可逆变换 + 变量替换给出精确似然，代价是结构受限；
- 连续视角把生成写成 ODE，扩散与流在这个层面统一；
- 流匹配直接回归速度场，条件流匹配让训练变得可操作；
- 直线流把轨迹拉直，采样步数大幅下降，是当代图像生成的主流训练目标之一。
