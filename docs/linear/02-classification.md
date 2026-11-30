---
title: 简单的分类问题
description: 线性分类器、损失函数、梯度下降的收敛性、链式法则与多分类
---

# 简单的分类问题

监督学习中的分类问题是最简单的机器学习问题之一。

分类问题的核心自然是“分类”，即将数据划分为不同的类别，**这些类别之间是没有“顺序”意义的**。

例如，朴素的 MNIST-10 分类问题：

<Box type="remark" title="MNIST-10 分类问题">

给定一组手写数字图片。图片的尺寸都是 $28\times 28$，每个像素点的灰度值在 $[0, 255]$ 之间。我们希望训练一个模型，使其能够根据图片的像素值预测出图片中所表示的数字（0 到 9）。

这里的 0 到 9 是没有顺序意义的，仅表明其类别。

</Box>

初看起来这个问题颇难以下手。

我们再将上述问题简化一下，假设只有两类图片：数字 0 和数字 1。我们希望训练一个模型，使其能够根据图片的像素值预测出图片中所表示的数字是 0 还是 1。

这个做法很多，比如非神经网络做法：通过传统计算机视觉方法，提取图片的特征，找到其根本区别。例如在这个题目中，我们发现 0 的中心是空的，可以将空间分成两份；而 1 不能将空间分成两份。我们可以通过计算图片的连通分量来区分 0 和 1。

当然，这个做法有着巨大的局限性和特殊性：常见的反例是 4 可能将空间分成两份，也可能不将空间分成两份（取决于 4 的右上角是否闭合）。我们迫切需要一个不依赖于样本的普适做法。

## 基本做法：将数据看成向量

我们把这些图片看作是一些 784 维的向量（因为 $28\times 28=784$），每个向量的每个分量对应一个像素点的灰度值。我们如果能够在高维度的空间画出一条合适的“线”（超平面），将这些点分开，那么这样就能将不同类别的图片区分开来。

那么我们划线。设线性函数

$$
f(\mathbf{x}) = \mathbf{W}^\top \mathbf{x} + b,
\qquad
\hat{y} =
\begin{cases}
1, & f(\mathbf{x}) > 0, \\
0, & f(\mathbf{x}) \le 0,
\end{cases}
$$

其中 $\mathbf{W}$ 是权重向量，$b$ 是偏置项，$\hat{y}$ 是模型的预测。我们希望找到合适的 $\mathbf{W}$ 和 $b$，使得对于所有训练样本 $(\mathbf{x}_i, y_i)$ 都有 $\hat{y}_i = y_i$。

另外，我们希望函数 $f$ 还有更深层的性质：这个样本越像 1，$f(\mathbf{x})$ 就越大；越像 0，$f(\mathbf{x})$ 就越小（越负）。这样输出的数值就不只是一个硬标签，还带上了“置信度”的信息。

当然，在更加一般的前提下：这个超平面一定能把数据分开吗？答案显然是否定的。

不过，在这个题目中，我们能说“0 和 1 的图片长得确实不一样，且所有的 0 长得都差不多、所有的 1 长得也差不多”。那么，它们在高维空间中对应的点就应该“聚成两堆”，且“这两堆之间有很大的空隙”。此时，称之为**线性可分**。如果数据是线性可分的，那么我们就可以找到一个超平面将它们分开。

线性可分是**最容易处理的一类情形**，也是很多模型出发点上的假设；但真实数据往往并不满足它，后文会看到如何处理不可分的数据。

## 定义模型的好坏：损失函数

对于人类而言，我们可以看着图找到将两堆点分开的“线”，但计算机不行。这是因为人类划线的过程是依赖于经验与“顿悟”的，计算机不具有“顿悟”学习能力，必须遵循一个不依赖于经验的算法找到这条线。

那么问题就在于：怎样形式化地找到一条线？我们可以“摸着石头过河”，随机生成许多线，取其中最好的一条。

那下一个问题就变成了：怎样评估这条线的好坏？

既然如此，我们完全可以把这个线的好坏用一个“指数”来衡量。我们知道，“好”是无上限的，但“坏”是有下限的，所以我们比起定义“这条线有多好”，更倾向于定义“这条线有多坏”。这个指数就是所谓的损失函数。

<Box type="definition" title="定义 1.2（损失函数）" id="def-1-2">

损失函数是一个有下界的函数，用来衡量模型的预测结果与真实标签的差距。当预测结果和真实情况完全一致时，损失函数的数值一般为 0；预测结果和真实情况差得越大，损失函数的数值也应该越大。

</Box>

于是很容易得到一个初级的损失函数：

$$
\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\bigl(\hat{y}_i \neq y_i\bigr),
$$

其中 $\mathbb{I}$ 是示性函数，$N$ 是样本总数。这里除以 $N$ 是为了让损失与样本数量无关——否则样本越多，“错”的总数就越大，不同规模的数据集之间无法比较。

## 怎样让损失函数的数值最小？

有了损失函数，我们的下一个目标就是让损失函数的数值尽可能小。我们知道损失函数的下确界是 0，所以理论上可以通过求解方程 $\mathcal{L}=0$ 来找到一个完美的决策边界，但实际求解这个方程可能会非常困难，或者不存在解析解，甚至不存在解——数据可能有噪声、异常值。

理论上也可以使用一个搜索算法来试图解决这个问题：在指定的决策空间中，利用爬山、模拟退火、遗传算法等寻找到这样的决策边界。但这些算法都是基于离散的数值来搜索的，难道要在 $\mathbb{R}^{785}$ 里搜索吗？所以搜索也不行。

数学告诉我们，如果一个函数光滑，我们就可以通过计算它的导数（梯度）来找到最小值。而上述损失函数显然不光滑，所以我们要寻找一个更光滑的东西，比如下面这个东西：

$$
\mathcal{L} = \frac{1}{N} \sum_{i=1}^{N} \bigl(f(\mathbf{x}_i)- y_i\bigr)^2 .
$$

这个损失函数叫做“均方误差损失函数”或 MSE，是光滑的。那么我们可以对这个东西求偏导数，然后让梯度等于零就可以找到这样的点：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{W}} = 0, \quad
\frac{\partial \mathcal{L}}{\partial b} = 0 .
$$

但这东西的问题和刚刚是一样的：偏导数等于零，这样的方程求解起来可能非常困难，或者不存在解析解。于是我们只能寄希望于数学家，看看他们有没有什么优化方法。

于是我们惊喜地发现：牛顿已经解决了这个问题！

$$
x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}
$$

这是大名鼎鼎的牛顿法求任意光滑函数的根的迭代公式。我们可以把它用来求解损失函数的最小值。当然，我们这里求的是导数的根，所以我们可以把它改写为：

$$
x_{n+1} = x_n - \frac{f'(x_n)}{f''(x_n)} ,
$$

把刚刚的损失函数带进去：

$$
(\mathbf{W}_{n+1}, b_{n+1}) = (\mathbf{W}_n, b_n) - \bigl[\nabla^2 \mathcal{L}(\mathbf{W}_n, b_n)\bigr]^{-1}\, \nabla \mathcal{L}(\mathbf{W}_n, b_n).
\tag{1.1}
$$

这就是牛顿优化法。注意第二项是 **Hessian 矩阵的逆乘以梯度**，不是逐元素相除：$\nabla^2\mathcal{L}$ 是一个矩阵，矩阵只能求逆（或解线性方程），不能放在分母上。

但是在实际应用中面临的最大问题是：这个 $\nabla \mathcal{L}$ 和 $\nabla^2 \mathcal{L}$ 都是很大的矩阵，而后者这个 Hessian 矩阵需要求逆，这在计算上是非常困难的：对矩阵求逆，其时间复杂度是 $O(n^3)$，这是不可接受的。

再次观察上式，发现 Hessian 矩阵的逆实际上仅用来调整梯度的步长。我们完全可以使用一个固定的步长来调整梯度，于是我们就得到了梯度下降法：

$$
(\mathbf{W}_{n+1}, b_{n+1}) = (\mathbf{W}_n, b_n) - \eta \nabla \mathcal{L}(\mathbf{W}_n, b_n),
\tag{1.2}
$$

其中 $\eta$ 是一个小的正数，称为学习率，控制了每次迭代的步长。容易理解：当 $\eta$ 大时，收敛速度加快，但可能在最小值附近震荡，甚至直接发散；当 $\eta$ 小时，收敛速度减慢但更稳定，不过也更容易长时间停留在平坦区域或较差的局部区域。

一般 $\mathbf{W}$ 和 $b$ 是可以相互独立学习的，因此我们可以把它们分开。不过方便起见，一般设置相同的学习率。

<Box type="remark" title="共轭梯度法及其困境">

在学数值分析的时候，有的同学可能会了解到“共轭梯度法”。

为了定义共轭梯度，首先要定义共轭向量：

<Box type="definition" title="定义 1.3（共轭向量）" id="def-1-3">

设 $A$ 是一个对称正定矩阵，向量 $\mathbf{p}$ 和 $\mathbf{q}$ 是 $A$-共轭的，如果它们满足

$$
\mathbf{p}^\top A \mathbf{q} = 0 .
$$

</Box>

共轭梯度法的本质就是通过不断地寻找与旧向量共轭的向量，然后沿着这个向量的方向进行梯度下降，从而达到更快的收敛速度。具体怎么做？对二次目标 $f(\mathbf{x})=\tfrac12\mathbf{x}^\top A\mathbf{x}-\mathbf{b}^\top\mathbf{x}$（$A$ 对称正定），共轭梯度法从 $\mathbf{x}_0$ 出发，维护残差 $\mathbf{r}_k=\mathbf{b}-A\mathbf{x}_k$ 与一组 $A$-共轭方向 $\mathbf{p}_k$，每一步做

$$
\alpha_k=\frac{\mathbf{r}_k^\top\mathbf{r}_k}{\mathbf{p}_k^\top A\mathbf{p}_k},\quad
\mathbf{x}_{k+1}=\mathbf{x}_k+\alpha_k\mathbf{p}_k,\quad
\mathbf{r}_{k+1}=\mathbf{r}_k-\alpha_k A\mathbf{p}_k,
$$

$$
\beta_k=\frac{\mathbf{r}_{k+1}^\top\mathbf{r}_{k+1}}{\mathbf{r}_k^\top\mathbf{r}_k},\quad
\mathbf{p}_{k+1}=\mathbf{r}_{k+1}+\beta_k\mathbf{p}_k .
$$

理论上，在 $n$ 维空间里最多 $n$ 步就能精确求出二次问题的解（实践中因舍入误差需要重启或加预条件）。它每步只做一次矩阵–向量乘法，不需要像牛顿法那样显式求逆，却又比最速下降法快得多——这正是“共轭”二字的用处：每个新方向都与之前所有方向 $A$-共轭，因此不会“重复走老路”。

但它的前提（$A$ 正定、目标二次、能精确线搜索）在深度学习里几乎都不满足；更致命的是，随机梯度带来噪声，精心构造的共轭方向很快就被破坏，所以实践中很少直接使用共轭梯度法。这个方法在数值分析中非常有效，因为它期望上比我们朴素的梯度下降法（也叫最速下降法）要快得多。

但是，共轭梯度法严格要求 $A$ 是对称正定矩阵，在二次型优化里就要求 Hessian 正定，也就是要求损失函数是**严格凸的**。但损失函数不是凸的情况太多了，所以共轭梯度法在机器学习中并不常用。

</Box>

## 梯度下降为什么“基本上”是对的

观察式 (1.1) 和式 (1.2)，牛顿法用 Hessian 的逆来缩放梯度，而梯度下降只是把这个逆换成了一个常数 $\eta$：

$$
\eta \;\approx\; \bigl(\nabla^2 \mathcal{L}(\mathbf{W}_n, b_n)\bigr)^{-1}.
$$

一个自然的问题是：这个粗糙的替换凭什么还能工作？

一种常见的说法是“Hessian 正定，所以梯度下降一定下降”。这个说法并不准确：Hessian 正定（等价于函数凸）只是**牛顿方向**是下降方向的一个充分条件，并不是梯度下降下降的必要条件；而且要求损失函数全局凸，对神经网络来说几乎从不成立。事实上，只要函数足够光滑、步长足够小，梯度下降就**一定**能让函数值下降——这不需要任何凸性。

我们可以把这件事严格化。以下定理给出梯度下降下降性的一个充分条件。

<Box type="theorem" title="定理 1.1（梯度下降的下降性与收敛性）" id="thm-1-1">

设 $f:\mathbb{R}^d\to\mathbb{R}$ 的梯度是 $L$-Lipschitz 连续的（即 $f$ 是 $L$-光滑的），步长满足 $0<\eta<\dfrac{2}{L}$。记 $\boldsymbol\theta_{n+1}=\boldsymbol\theta_n-\eta\nabla f(\boldsymbol\theta_n)$，则每一步都满足

$$
f(\boldsymbol\theta_{n+1}) \le f(\boldsymbol\theta_n) - \eta\left(1-\frac{\eta L}{2}\right)\bigl\|\nabla f(\boldsymbol\theta_n)\bigr\|^2 .
$$

特别地，若 $f$ 还有下界，则 $f(\boldsymbol\theta_n)$ 收敛，且 $\|\nabla f(\boldsymbol\theta_n)\|\to 0$——迭代收敛到**稳定点**（梯度为零的点）。

</Box>

这个定理是整个一阶优化方法的地基。接下来给出完整的证明流程。数学基础薄弱的同学可以暂时跳过这个证明，不会影响后续理解——只需记住结论：步长小于 $2/L$ 时，每一步都在下降；有下界时，梯度趋于零。

<Box type="proof" title="证明">

Lipschitz 条件的定义是：存在常数 $L>0$，使得对任意 $x_1,x_2$ 都有 $\|f(x_1)-f(x_2)\|\le L\|x_1-x_2\|$。我们关心的是**梯度的** Lipschitz 性，把它写成

$$
\bigl\|\nabla f(\boldsymbol\theta+\Delta\boldsymbol\theta) - \nabla f(\boldsymbol\theta)\bigr\| \le L \|\Delta\boldsymbol\theta\| ,
\tag{1.3}
$$

这里取的范数是 L2 范数。

先证明一个引理：

<Box type="lemma" title="引理 1.1（L-光滑函数的二次上界）" id="lem-1-1">

若 $f$ 的梯度是 $L$-Lipschitz 连续的，则对任意 $\boldsymbol\theta,\Delta\boldsymbol\theta$ 有

$$
f(\boldsymbol\theta+\Delta\boldsymbol\theta)- f(\boldsymbol\theta) \le  \bigl\langle\nabla f(\boldsymbol\theta), \Delta\boldsymbol\theta \bigr\rangle + \frac{L}{2}\|\Delta\boldsymbol\theta\|^2 ,
$$

其中 $\langle\cdot,\cdot\rangle$ 表示内积。

</Box>

<Box type="proof" title="引理的证明">

定义辅助函数 $g(t) = f(\boldsymbol\theta + t\Delta\boldsymbol\theta)$，则根据微积分基本定理 $g(1) - g(0) = \int_0^1 g'(t)\,dt$，我们有

$$
f(\boldsymbol\theta+\Delta\boldsymbol\theta) - f(\boldsymbol\theta) = \int_0^1 \frac{\partial g}{\partial t}\,dt .
$$

现在使用链式法则：$g(t) = f(h(t))$，其中 $h(t) = \boldsymbol\theta + t\Delta\boldsymbol\theta$ 是向量值函数，于是 $g'(t) = \bigl\langle \nabla f(\boldsymbol\theta + t\Delta\boldsymbol\theta), \Delta\boldsymbol\theta \bigr\rangle$。

另一方面，由于 $\nabla f$ 是 $L$-Lipschitz 连续的，

$$
\|\nabla f(\boldsymbol\theta + t\Delta\boldsymbol\theta) - \nabla f(\boldsymbol\theta)\| \le L \|t\Delta\boldsymbol\theta\| = Lt \|\Delta\boldsymbol\theta\| .
$$

把这两条信息带回去：

$$
\begin{aligned}
f(\boldsymbol\theta+\Delta\boldsymbol\theta) - f(\boldsymbol\theta)
&= \int_0^1 \bigl\langle\nabla f(\boldsymbol\theta + t\Delta\boldsymbol\theta), \Delta\boldsymbol\theta \bigr\rangle\,dt \\
&= \int_0^1 \bigl\langle\nabla f(\boldsymbol\theta) + (\nabla f(\boldsymbol\theta + t\Delta\boldsymbol\theta) - \nabla f(\boldsymbol\theta)), \Delta\boldsymbol\theta \bigr\rangle\,dt \\
&= \bigl\langle\nabla f(\boldsymbol\theta), \Delta\boldsymbol\theta \bigr\rangle + \int_0^1 \bigl\langle\nabla f(\boldsymbol\theta + t\Delta\boldsymbol\theta) - \nabla f(\boldsymbol\theta), \Delta\boldsymbol\theta \bigr\rangle\,dt \\
&\le \bigl\langle\nabla f(\boldsymbol\theta), \Delta\boldsymbol\theta \bigr\rangle + \int_0^1 \bigl\|\nabla f(\boldsymbol\theta + t\Delta\boldsymbol\theta) - \nabla f(\boldsymbol\theta)\bigr\| \cdot \|\Delta\boldsymbol\theta\|\,dt \\
&\le \bigl\langle\nabla f(\boldsymbol\theta), \Delta\boldsymbol\theta \bigr\rangle + \int_0^1 Lt \|\Delta\boldsymbol\theta\|^2\,dt \\
&= \bigl\langle\nabla f(\boldsymbol\theta), \Delta\boldsymbol\theta \bigr\rangle + \frac{L}{2}\|\Delta\boldsymbol\theta\|^2 .
\end{aligned}
$$

上面倒数第三步把内积拆成两项，倒数第二步用了 Cauchy–Schwarz 不等式，最后一步用了 $\int_0^1 t\,dt=\tfrac12$。引理证毕。

</Box>

因为 $f$ 是损失函数，目标是最小化它，所以每一步都希望下降，即 $f(\boldsymbol\theta+\Delta\boldsymbol\theta)- f(\boldsymbol\theta) < 0$。由引理，只要

$$
\bigl\langle\nabla f(\boldsymbol\theta), \Delta\boldsymbol\theta \bigr\rangle + \frac{L}{2}\|\Delta\boldsymbol\theta\|^2 < 0
$$

即可。要保证整体小于零，必须有 $\bigl\langle\nabla f(\boldsymbol\theta), \Delta\boldsymbol\theta \bigr\rangle<0$，一个自然的选择是

$$
\Delta\boldsymbol\theta = -\eta \nabla f(\boldsymbol\theta),
$$

这不就是梯度下降吗？把它代入引理，

$$
f(\boldsymbol\theta_{n+1}) - f(\boldsymbol\theta_n)
\le -\eta\|\nabla f(\boldsymbol\theta_n)\|^2 + \frac{L\eta^2}{2}\|\nabla f(\boldsymbol\theta_n)\|^2
= -\eta\left(1-\frac{L\eta}{2}\right)\|\nabla f(\boldsymbol\theta_n)\|^2 .
$$

只要 $0<\eta<2/L$，系数 $\eta(1-L\eta/2)$ 就是正的，于是每一步都严格下降（除非梯度已经为零）。

将上式从 $n=0$ 累加到 $n=N-1$，得到

$$
\eta\left(1-\frac{L\eta}{2}\right)\sum_{n=0}^{N-1}\|\nabla f(\boldsymbol\theta_n)\|^2
\le f(\boldsymbol\theta_0) - f(\boldsymbol\theta_N) \le f(\boldsymbol\theta_0) - \inf f < \infty .
$$

左边是有限个非负项之和，且关于 $N$ 一致有界，所以级数收敛，进而 $\|\nabla f(\boldsymbol\theta_n)\|\to 0$，即迭代收敛到稳定点。

</Box>

上述推导比上节基于牛顿法的推导要严格得多：牛顿法那里是“凭感觉知道 Hessian 的逆应当是正的”，所以直接把它换成了一个常数；而这次是从 Lipschitz 约束出发，严格地推出了这个常数可行的上界。

特别要强调：定理 1.1 保证的是收敛到**稳定点**，而不是局部最小值。稳定点可能是局部最小、鞍点，也可能是平坦的高原。要排除鞍点，还需要下面的讨论。

这个定理证明完成之后，我们的问题就变成：损失函数到底是不是具有 Lipschitz 连续梯度的光滑函数？实际上，这个假设通常都是不成立的；但在实际情况中，能真正训练成功的模型，大多都能保证损失函数的梯度整体上是很稳定的。[[1]](./references.md#ref-1)

有的读者可能会考虑为什么我们不在这里考虑“收敛到鞍点”的问题。实际上，若定义严格鞍点：

<Box type="definition" title="定义 1.4（严格鞍点）" id="def-1-4">

若 $f$ 是一个光滑函数，$\boldsymbol\theta^*$ 是 $f$ 的一个临界点（即 $\nabla f(\boldsymbol\theta^*) = 0$），且 Hessian 矩阵 $\nabla^2 f(\boldsymbol\theta^*)$ 至少有一个负特征值，则称 $\boldsymbol\theta^*$ 是 $f$ 的一个严格鞍点。

</Box>

和严格鞍点性质：

<Box type="definition" title="定义 1.5（严格鞍点性质）" id="def-1-5">

如果一个函数的所有临界点要么是局部最小值，要么是严格鞍点，则称 $f$ 具有严格鞍点性质。机器学习中的损失函数大多具有该性质。

</Box>

则下列定理成立：

<Box type="theorem" title="定理 1.2（中心稳定流形定理）" id="thm-1-2">

若 $f$ 是一个光滑函数，$\boldsymbol\theta^*$ 是 $f$ 的一个严格鞍点，则存在一个局部坐标系，使得在该坐标系下，$\boldsymbol\theta^*$ 附近的点可以分为三类：

1. 收敛到 $\boldsymbol\theta^*$ 的点；
2. 离开 $\boldsymbol\theta^*$ 的点；
3. 在 $\boldsymbol\theta^*$ 附近徘徊的点。

其中，收敛到 $\boldsymbol\theta^*$ 的点形成一个流形，其维数等于 Hessian 矩阵正特征值的个数；离开 $\boldsymbol\theta^*$ 的点形成一个流形，其维数等于负特征值的个数；在 $\boldsymbol\theta^*$ 附近徘徊的点形成一个流形，其维数等于零特征值的个数。

</Box>

直观地说，临界点附近的动力学可以按 Hessian 的特征值分成三类方向：正特征值方向像一个“碗壁”，把附近的点推回临界点，这些点构成稳定流形；负特征值方向像一道“山脊”，把点推离临界点，构成不稳定流形；零特征值方向既不推回也不推离，构成中心流形。三个流形的维数，正好对应正、负、零特征值的个数。

梯度下降从一个随机初始点出发，恰好落在稳定流形上的概率为零，所以它会离开严格鞍点——这就是下面两个推论的内容。

该定理有两个重要的推论：

<Box type="corollary" title="推论 1.1" id="cor-1-1">

从随机初始点出发，梯度下降几乎必然不会收敛到严格鞍点。[[2]](./references.md#ref-2)

</Box>

<Box type="corollary" title="推论 1.2" id="cor-1-2">

那些会导致算法收敛到严格鞍点的初始点，其集合的 Lebesgue 测度为零（直观上就是“体积为零”，在高维空间里可以忽略不计）。[[3]](./references.md#ref-3)

</Box>

证明这两个推论的论文名称很有意思，前面那一篇叫做《Gradient Descent Converges to Minimizers》，另一篇叫做《Gradient Descent Only Converges to Minimizers》。这两个推论保证了一件事：我们不需要担心“收敛到鞍点”的问题，可以放心地使用梯度下降法。

唯一的问题是，在高维空间中，鞍点比局部最小值更常见，而在鞍点附近，朴素的梯度下降可能会需要指数长的时间才能逃离，这会极大拖慢训练速度。[[4]](./references.md#ref-4)换句话说，这些推论只能保证长期上梯度下降成立，却不能保证效率。

<Box type="example" title="例 1.1（梯度下降在平坦临界点附近的行为）" id="ex-1-1">

设损失函数 $f(x) = x^3$，则 $f'(x) = 3x^2$，$f''(x) = 6x$。在 $x=0$ 处有 $f'(0) = 0$、$f''(0) = 0$。

注意：$x=0$ 并不是鞍点（一维单调函数没有鞍点，严格鞍点要求存在负特征值），而是一个**退化的临界点**：梯度为零，但二阶导数也退化为零，函数在这里极其平坦。

我们可以用梯度下降法来观察它的行为，看看收敛有多慢。取学习率 $\eta = 0.1$、初始点 $x_0 = 0.01$，则

$$
x_{n+1} = x_n - \eta f'(x_n) = x_n - 0.1 \cdot 3x_n^2 = x_n(1 - 0.3x_n).
\tag{1.4}
$$

迭代值如下表。

| $n$ | 0 | 1 | 5 | 10 | 50 | 100 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|
| $x_n$ | $0.01$ | $9.97\times10^{-3}$ | $9.85\times10^{-3}$ | $9.71\times10^{-3}$ | $8.69\times10^{-3}$ | $7.69\times10^{-3}$ | $4.00\times10^{-3}$ | $2.50\times10^{-3}$ |

迭代确实在向 $0$ 收敛，但一千步之后离 $0$ 还有 $2.5\times10^{-3}$ —— 因为在 $x$ 很小时梯度是 $O(x^2)$，每步只能把 $x$ 缩小一点点，收敛速度退化为 $O(1/n)$。

而利用牛顿法，迭代公式为

$$
x_{n+1} = x_n - \frac{f'(x_n)}{f''(x_n)} = x_n - \frac{3x_n^2}{6x_n} = \frac{x_n}{2},
\tag{1.5}
$$

收敛速度是线性的（每步减半），从 $0.01$ 出发两步就到 $2.5\times10^{-3}$，等于梯度下降走一千步的效果。

</Box>

为了加速逃离平坦区域和鞍点附近，优化器就派上了用场，见[优化器与学习率调度器](./05-training.md#sec-optimizer)。

## 利用链式法则简化梯度计算流程

回看式 (1.2)，我们发现梯度下降法的核心是计算梯度 $\nabla \mathcal{L}(\mathbf{W}_n, b_n)$。那么如何计算这个梯度呢？

直接计算似有困难，但我们可以利用链式法则来计算梯度。链式法则告诉我们，如果一个函数是由多个函数复合而成的，那么它的导数可以通过这些函数的导数相乘来计算。这个结论在张量映射中同样成立。我们将以一个实例说明。

<Box type="example" title="例 1.2（链式法则的应用）" id="ex-1-2">

假设损失函数 $\mathcal{L} = (\hat{y} - y)^2$，神经网络为单层二维线性分类器 $f(\mathbf{x}) = \mathbf{W}^\top \mathbf{x} + b$ 叠加一个 sigmoid 输出层 $\hat{y} = \sigma(f(\mathbf{x}))$，其中 $\sigma(z) = 1/(1 + e^{-z})$。这里叠加一个 sigmoid 输出层的主要原因是：将输出数值保序地映射到 0 和 1 之间，使得输出数值可以被解释为概率。

具体数值：$\mathbf{x}_{\text{in}} = [2, 3]^\top$，$y = 1$，$\mathbf{W} = [1, 2]^\top$，$b = 3$。学习率 $\eta = 0.1$。

希望算出 $\hat{y}$、$\mathcal{L}$、经过一次迭代后的 $\mathbf{W}$ 和 $b$ 的值。

为此，先进行一次前向传播：

$$
f(\mathbf{x}_{\text{in}}) = \mathbf{W}^\top \mathbf{x}_{\text{in}} + b = [1, 2] \cdot [2, 3]^\top + 3 = 1 \cdot 2 + 2 \cdot 3 + 3 = 11,
$$

$$
\hat{y} = \sigma(f(\mathbf{x}_{\text{in}})) = \sigma(11) \approx 0.999983 .
$$

然后求导数：

$$
\frac{\partial \mathcal{L}}{\partial \hat{y}} = 2(\hat{y} - y) = 2(0.999983 - 1) \approx -3.34\times10^{-5},
$$

$$
\frac{\partial \hat{y}}{\partial f} = \sigma'(f) = \sigma(f)\bigl(1 - \sigma(f)\bigr) = 0.999983 \cdot (1 - 0.999983) \approx 1.67\times10^{-5},
$$

$$
\frac{\partial f}{\partial \mathbf{W}} = \mathbf{x}_{\text{in}} = [2, 3]^\top,
\qquad
\frac{\partial f}{\partial b} = 1 .
$$

最后利用链式法则进行反向传播：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{W}}
= \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial f} \cdot \frac{\partial f}{\partial \mathbf{W}}
\approx (-3.34\times10^{-5}) \times (1.67\times10^{-5}) \times [2, 3]^\top
\approx [-1.12\times10^{-9},\, -1.67\times10^{-9}]^\top,
$$

$$
\frac{\partial \mathcal{L}}{\partial b}
= \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial f} \cdot \frac{\partial f}{\partial b}
\approx -5.58\times10^{-10}.
$$

于是更新后的参数为

$$
\mathbf{W}_{\text{new}} = \mathbf{W} - \eta \frac{\partial \mathcal{L}}{\partial \mathbf{W}}
\approx [1.000000000112,\ 2.000000000167]^\top,
$$

$$
b_{\text{new}} = b - \eta \frac{\partial \mathcal{L}}{\partial b}
\approx 3.000000000056 .
$$

这里梯度小得惊人：sigmoid 在 $f=11$ 处已经饱和，导数只有 $1.67\times10^{-5}$，再乘上同样很小的损失梯度，参数几乎不动。这正是“梯度消失”的一个具体例子。

</Box>

## 多分类问题

我们刚刚解决了上述二分类问题，现在可以试试解决 MNIST-10 这个更难的问题了。

同理，我们直接进行一个向量化，把这 7 万张图片表示为一个 784 维空间中的 7 万个点。然后，我们试图找一个超平面把这些点分开。但是问题来了：**我们现在有 10 个类别，而一个超平面只能把空间分成两部分**。这显然是不够的。

或许有的人会思考：直接弄一大堆超平面不就行了？比如说，用 10 个超平面，每个超平面负责把一个类别和其他类别分开（“一对其余”）。这样就能把 10 个类别分开了。理论上这是可行的，但是问题是：**这些超平面之间是相互独立的**，它们并没有协同工作来优化整体的分类效果。这样一来，整体的分类效果可能并不好，我们需要新的思路。

一个容易想到的思路是把独立求解的多个方程合并成一个方程组，也就是：

$$
\begin{cases}
\mathbf{W}_0^\top \mathbf{x} + b_0 = 0, \\
\mathbf{W}_1^\top \mathbf{x} + b_1 = 0, \\
\quad\vdots \\
\mathbf{W}_9^\top \mathbf{x} + b_9 = 0 .
\end{cases}
$$

这个还是太难看了，我们利用一些线性代数的知识，把它写成矩阵形式：

$$
\mathbf{W}^\top \mathbf{x} + \mathbf{b} = \mathbf{0}.
$$

上述 $\mathbf{b}$ 和 $\mathbf{0}$ 是两个 10 维向量，而 $\mathbf{W}$ 是一个 $784 \times 10$ 的矩阵。这个方程的意义是：对于每一个类别 $i$，我们都有一个对应的线性函数

$$
f_i(\mathbf{x}) = \mathbf{W}_i^\top \mathbf{x} + b_i,
$$

其中 $\mathbf{W}_i$ 是矩阵 $\mathbf{W}$ 的第 $i$ 列，$b_i$ 是向量 $\mathbf{b}$ 的第 $i$ 个元素；$\mathbf{x}$ 越像某一个类别，$f_i(\mathbf{x})$ 的值就越大。这个东西的输出是一个十维的向量，每个元素对应一个类别的得分。

观察二分类问题与这个问题的异同：在二分类问题中，我们有一个权重向量 $\mathbf{W}$ 和一个偏置标量 $b$，而在这个多分类问题中，我们有一个权重矩阵 $\mathbf{W}$ 和一个偏置向量 $\mathbf{b}$。这里的权重矩阵 $\mathbf{W}$ 的每一列对应一个类别的权重向量，而偏置向量 $\mathbf{b}$ 的每个元素对应一个类别的偏置。换句话说，这玩意实际上是把 10 个二分类器“拼”成了一个多分类器，但这个方法和上述“分成很多个独立超平面”的方法不同：这里的权重矩阵和偏置向量是一起优化的，从而实现协同工作。

那剩下的问题直接进行一个路径依赖：定义损失函数，寻找损失函数最小值；在这个过程中使用梯度下降来优化权重矩阵和偏置向量。这里的损失函数可以使用交叉熵损失函数：

$$
L(y, \hat{y}) = -\sum_{i=1}^{C} y_i \log(\hat{y}_i),
$$

其中 $C$ 是类别数，$y_i$ 是真实类别的独热编码（one-hot encoding），$\hat{y}_i$ 是预测类别的概率。通过最小化这个损失函数，我们可以优化模型的分类性能。

<Box type="remark" title="信息熵与交叉熵">

所谓“信息熵”，是指一个随机变量的不确定性。

为了衡量一件事所含的信息量，可以从概率的角度来考虑：如果这件事的发生概率很高，那么“这件事发生”所含的信息量就很少；反之，如果概率很低，那么“这件事发生”的信息量就很多。另外，如果把两件独立的事拼在一起，那么它们所含的信息量应该是各自信息量之和。满足这些要求的一个自然选择是对数：

$$
I(x_0) = -\log P(x_0),
$$

其中 $x_0$ 是一件事，$P(x_0)$ 是这件事发生的概率。

而在物理学中，熵指的是一个系统的无序程度。信息熵的定义和物理学中的熵有着类似的含义：信息熵越大，系统的不确定性就越大；反之，信息熵越小，系统的不确定性就越小。

对于一个离散的随机变量 $X$，其概率分布为 $P(X)$，信息熵定义为

$$
H(X) = -\sum_{x \in X} P(x) \log P(x).
$$

交叉熵则是衡量两个概率分布之间的差异。对于两个概率分布 $P$ 和 $Q$，交叉熵定义为

$$
H(P, Q) = -\sum_{x \in X} P(x) \log Q(x).
$$

在机器学习中，交叉熵常用于分类问题的损失函数，衡量模型预测的概率分布与真实标签的差异。

</Box>

接踵而至的是两个值得深思的问题。

第一个问题是：怎样将这个十维的向量映射到一个概率分布上？也就是说，如何将每个类别的得分转换为一个概率值，使得所有类别的概率和为 1？

这可以通过 Softmax 函数来实现：

$$
\operatorname{Softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}} .
$$

Softmax 函数将每个类别的得分 $z_i$ 转换为一个概率值 $\hat{y}_i$，并且保证所有类别的概率和为 1。这样，我们就可以将模型的输出解释为每个类别的预测概率，从而进行多分类任务。

第二个问题是：为什么在多分类问题中，我们就不得不使用高维度向量来表示每个类别的得分，而不是像二分类问题中那样使用一个标量？

首先，多分类问题的本质是一个“分类问题”，这里的 0 到 9 虽然是数字，但仅代表类别，不具有顺序意义，所以我们需要为不同的类分配不同的维度；仅用一个标量去拟合，那是把分类问题做成了回归问题，丢失了类别之间的独立性和互斥性。其次，在二分类问题中使用一个标量是单纯的省事：对于标量 $x$，实际唯一对应了向量 $[x, 1-x]$，没有丢失任何信息；但在多分类问题中，使用一个标量 $x$ 什么都对应不了。

## 小结：机器学习的核心过程

有了这个，我们就发现了一个非常好的算法。

1. 随机划线，得到一个初始的决策边界；
2. 计算损失函数的梯度；
3. 沿着梯度下降的方向，更新决策边界；
4. 重复步骤 2 和 3，直到损失函数足够小，或其他指标足够好；
5. 最终得到一个决策边界，可以用这个决策边界来预测新的数据。

这样的算法就是机器学习的核心过程，包括这几个部分：

**前向传播**：从输入到预测数值的过程。

**反向传播**：从预测值、损失函数的梯度到更新参数的过程。

**训练过程**：通过前向传播和反向传播不断更新参数的过程。

**预测过程（评估过程）**：利用训练好的模型来预测新的数据的过程，此时只进行前向传播、不进行反向传播；同时，也不会更新参数。
