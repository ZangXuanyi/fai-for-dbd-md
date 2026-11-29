---
title: 简单的回归问题
description: 最小二乘的解析解、岭回归与套索回归
---

# 简单的回归问题

所谓回归问题，同样是给定一些 $\{x_i\}$ 和 $\{y_i\}$，希望找到一个函数 $f$，使得 $f(x_i) \approx y_i$；且对于新的输入 $x_{\text{new}}$，$f(x_{\text{new}})$ 能给出合理的预测，这和分类问题是相似的。但不同的是，回归问题的目标变量 $y_i$ 是**有顺序意义**的数值，而不是离散的类别。

## 线性回归

最简单的回归问题就是线性回归问题：有很多向量 $\mathbf{x}_i$ 落在一个高维空间中，我们希望找到一个超平面，把这些点尽量拟合在这个超平面上。这个超平面可以用一个线性函数来表示：

$$
f(\mathbf{x}) = \mathbf{W}^\top \mathbf{x} + b,
$$

其中 $\mathbf{W}$ 是权重向量，$b$ 是偏置标量。我们希望通过调整 $\mathbf{W}$ 和 $b$，使得 $f(\mathbf{x}_i)$ 尽量接近 $y_i$，从而实现对数据的拟合。在回归问题中，我们通常将 $\mathbf{x}$ 的维度数 $d$ 叫做输入的“特征数”。

我们发现，这个方程就是刚刚在分类问题中提到的“线性分类器”！这给了我们启发：能不能以相似的方式来“找到最好的超平面”呢？

那么问题依然是定义“超平面有多好（多坏）”。我们在高中的时候就学习过二维空间中的最小二乘法，它的思想是：我们希望找到一个超平面，使得所有观测值和模型预测值之间的残差平方和最小，即最小化以下损失函数：

$$
\mathcal{L} = \sum_{i=1}^{N} \bigl(f(\mathbf{x}_i) - y_i\bigr)^2 ,
$$

其中 $N$ 是样本数量。这就是我们刚刚提到的“均方误差”损失函数！

在高中的时候，我们曾经求过二维空间内的最小二乘法解析解（$\hat{y} = a x + b$）：

$$
a = \frac{N\sum x_i y_i - \sum x_i \sum y_i}{N\sum x_i^2 - (\sum x_i)^2},
\qquad
b = \frac{\sum y_i - a \sum x_i}{N}.
$$

现在我们面对的是高维空间的最小二乘法问题，也就是要求一下损失函数的最小值：

$$
\mathcal{L} = \sum_{i=1}^{N} \bigl(\mathbf{W}^\top \mathbf{x}_i + b - y_i\bigr)^2 .
$$

若对 $\mathbf{W}$ 求偏导数：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{W}} = 2 \sum_{i=1}^{N} \bigl(\mathbf{W}^\top \mathbf{x}_i + b - y_i\bigr) \mathbf{x}_i .
$$

令这个偏导数等于零向量，并同理对 $b$ 求导，可以得到下面的解析解。这里要特别小心截距：直接把 $\mathbf{X}^\top\mathbf{X}$ 求逆的写法只在**没有截距**（或 $\mathbf{X}$ 已含常数列）时成立。含截距的正确做法是先对数据做中心化。

<Box type="theorem" title="定理 1.3（线性回归的解析解）" id="thm-1-3">

记 $\bar{\mathbf{x}} = \frac1N\sum_i \mathbf{x}_i$、$\bar{y} = \frac1N\sum_i y_i$ 为样本均值，$\mathbf{X}_c$ 的每一行是 $\mathbf{x}_i^\top - \bar{\mathbf{x}}^\top$，$\mathbf{y}_c$ 的每个元素是 $y_i - \bar{y}$。则最小二乘解为

$$
\mathbf{W} = (\mathbf{X}_c^\top \mathbf{X}_c)^{-1} \mathbf{X}_c^\top \mathbf{y}_c,
\qquad
b = \bar{y} - \mathbf{W}^\top \bar{\mathbf{x}} .
$$

其中 $\mathbf{X}_c$ 是一个 $N \times d$ 的矩阵，$\mathbf{y}_c$ 是一个 $N \times 1$ 的向量，$d$ 是特征的维度。

</Box>

这个解析解在实际应用中并不常用，它要求 $\mathbf{X}_c^\top \mathbf{X}_c$ 可逆。要注意 $\mathbf{X}_c^\top \mathbf{X}_c$ 是中心化数据的 **Gram 矩阵**（散布矩阵），它等于 $N$ 倍的样本协方差矩阵；当特征之间存在线性相关（共线）时，它不是满秩的，不可逆。不满秩的时候解不唯一，可以使用伪逆 $(\mathbf{X}_c^\top \mathbf{X}_c)^+$ 来求解，对应的几何意义是：在所有能让损失函数 $\mathcal{L}$ 达到最小值的许多个 $\mathbf{W}$ 中模长（范数）最小的那一个；但伪逆需要做奇异值分解，计算复杂度为 $O(d^3)$，当特征维度 $d$ 很大时，计算量会非常大。另外，最小范数解会把权重均匀地分摊到所有相关的特征上，这容易导致过拟合。

所以我们还得搬出梯度下降法来求解这个问题。我们可以使用梯度下降法来迭代更新权重向量 $\mathbf{W}$ 和偏置标量 $b$，直到损失函数收敛到一个较小的值。具体的操作方法，和我们在分类问题中使用梯度下降法的操作方法是类似的：计算损失函数的梯度，然后沿着梯度下降的方向更新参数。通过不断迭代，我们可以找到一个较优的超平面，使得模型对数据的拟合效果较好。

也因此，有人将二分类问题叫做“逻辑回归问题”，因为它的处理方法和回归问题类似，只不过它希望不同类别的点落在超平面的两侧，而回归问题希望所有点尽量落在超平面上。

## 岭回归和套索回归

我们能不能从之前分类器的经验中借鉴一些方法来解决这个问题呢？比如把损失函数变为这样（仍假设数据已中心化，下同）：

$$
\mathcal{L} = \sum_{i=1}^{N} \bigl(\mathbf{W}^\top \mathbf{x}_i - y_i\bigr)^2 + \lambda \|\mathbf{W}\|_2^2 .
$$

这不就是在损失函数的基础上加了一个权重向量的 L2 范数吗？我们现在来解一下这个东西。对 $\mathbf{W}$ 求偏导数：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{W}} = 2 \sum_{i=1}^{N} \bigl(\mathbf{W}^\top \mathbf{x}_i - y_i\bigr) \mathbf{x}_i + 2\lambda \mathbf{W} .
$$

令这个偏导数等于零向量，我们可以求出结果：

<Box type="theorem" title="定理 1.4（岭回归的解析解）" id="thm-1-4">

$$
\mathbf{W} = (\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^\top \mathbf{y},
$$

其中 $\mathbf{I}$ 是一个单位矩阵，$\mathbf{X}$ 为（中心化后的）设计矩阵。

</Box>

现在，只要下面这个命题成立，那么我们就可以保证岭回归的解析解是存在的。

<Box type="proposition" title="命题 1.1（岭回归解的存在性）" id="prop-1-1">

对任意 $N\times d$ 的实矩阵 $\mathbf{X}$ 和任意 $\lambda > 0$，矩阵 $\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I}_d$ 必然可逆。

</Box>

<Box type="proof" title="证明">

考虑正定性。对于任意非零向量 $\mathbf{v} \in \mathbb{R}^d$，我们有

$$
\mathbf{v}^\top (\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I}_d) \mathbf{v}
= \mathbf{v}^\top \mathbf{X}^\top \mathbf{X} \mathbf{v} + \lambda \mathbf{v}^\top \mathbf{I}_d \mathbf{v}
= \|\mathbf{X} \mathbf{v}\|^2 + \lambda \|\mathbf{v}\|^2 .
$$

由于 $\lambda > 0$ 且 $\mathbf{v}\ne\mathbf{0}$，有 $\lambda \|\mathbf{v}\|^2 > 0$，因此

$$
\mathbf{v}^\top (\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I}_d) \mathbf{v} \ge \lambda \|\mathbf{v}\|^2 > 0 .
$$

这表明 $\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I}_d$ 是正定的。

正定矩阵的所有特征值都是正的，且任何矩阵的行列式都等于其特征值的乘积，所以矩阵的行列式是正的，所以矩阵满秩，进而可逆。

</Box>

因此我们发现，加上一个正则化项以后，新的矩阵必然可逆！这解决了伪逆的问题，也降低了模型的复杂度，从而减少了过拟合的风险。这种方法被称为**岭回归**（Ridge Regression）。之所以被叫做“岭回归”，是因为对角矩阵 $\lambda \mathbf{I}$ 把原来的矩阵 $\mathbf{X}^\top \mathbf{X}$ 的特征值整体“抬高”了一个“岭”，从而使得矩阵变得可逆。

类似的，我们也可以使用 L1 范数来进行正则化：

$$
\mathcal{L} = \sum_{i=1}^{N} \bigl(\mathbf{W}^\top \mathbf{x}_i - y_i\bigr)^2 + \lambda \|\mathbf{W}\|_1 .
$$

这种方法被称为**套索回归**（Lasso Regression）。

我们用类似的手段分析一下，对 $\mathbf{W}$ 求次梯度：

$$
\partial_{\mathbf{W}} \mathcal{L} = 2 \sum_{i=1}^{N} \bigl(\mathbf{W}^\top \mathbf{x}_i - y_i\bigr) \mathbf{x}_i + \lambda \, \operatorname{sign}(\mathbf{W}),
$$

其中 $\operatorname{sign}(\mathbf{W})$ 是一个向量，其每个元素是 $\mathbf{W}$ 对应元素的符号：正为 $1$，负为 $-1$，零处取 $[-1,1]$ 中的某个值。这里是人为规定了 $f(x) = |x|$ 时 $f'(0) = 0$，但 $f(x)=|x|$ 在 $x=0$ 处不光滑！这使得套索回归的解析解变得更加复杂，这是一个复杂的凸优化问题。

分析表明，套索回归没有像岭回归一样给出一个完美的闭式解（即仍然可能存在多个解）；所以我们依然习惯使用近端梯度法（如 ISTA/FISTA）或坐标下降来求解套索回归问题。以 ISTA 为例，它把每一步拆成“沿梯度走一小步”和“做一次软阈值”两件事：软阈值把绝对值小于 $\lambda\eta$ 的分量直接压到 0，把其余分量整体向 0 收缩——稀疏解就是这样被“逼”出来的。但套索回归也有自己的好处：由于 L1 范数对小数值的惩罚比 L2 范数更大，所以套索回归倾向于产生稀疏的解，即许多权重会被压缩为零，从而实现特征选择。这样一来，套索回归就同时完成了两件事：防止过拟合、自动筛选重要特征。最终的模型只保留少数关键特征，不仅预测快，而且解释性更强——可以直接说“最终结果主要和这几个因素有关”。

## 非线性回归问题

有时候，我们需要进行非线性的回归问题。非线性回归问题是指目标变量 $y_i$ 与输入变量 $\mathbf{x}_i$ 之间的关系不是线性的，而是通过一个非线性函数来描述。常见的非线性回归模型包括多项式回归、指数回归、对数回归等。

对于这种情形，我们一般对原变量或目标变量进行预处理，例如对目标变量进行对数变换、将原变量变换成类似 $[x, x^2, x^3, \ldots]$ 的多项式特征等，以便将非线性关系转化为线性关系，从而使用线性回归模型进行拟合。
