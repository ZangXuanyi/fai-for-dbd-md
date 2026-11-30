---
title: 门控循环网络：LSTM 与 GRU
description: 细胞状态的高速通路、遗忘门作为可学习时间常数，以及 GRU 的取舍
---

# 门控循环网络：LSTM 与 GRU

上一节看到，朴素 RNN 的梯度要穿过一长串 Jacobian 连乘，指数衰减几乎无法避免。既然问题出在“所有信息都必须经过同一个 $\tanh$ 挤压”，一个自然的想法是：**给网络一个可以按需保留、按需丢弃的通道**。

这就是门控（gating）。LSTM 由 Hochreiter 与 Schmidhuber[[4]](./references.md#ref-4) 提出，在 RNN 上增加了输入门、遗忘门、输出门，并引入一条贯穿时间的**细胞状态**（cell state）。GRU 则是它的简化版。本节把两者的公式与梯度流动都算清楚。

## 从“挤压”到“选择”

朴素 RNN 的更新可以写成

$$
h_t = \tanh(Wx_t + Uh_{t-1} + b),
$$

历史信息每一次都要经过 $\tanh$ 的压缩。门控的思路是引入一组取值在 $(0,1)$ 的系数，让网络自己决定“保留多少、写入多少、输出多少”：

$$
\text{新状态} = \text{保留系数}\odot\text{旧状态} + \text{写入系数}\odot\text{候选状态}.
$$

如果保留系数接近 1，旧状态几乎原样传下去——这就是一条“高速公路”；如果接近 0，旧状态被清空。关键不在于这个式子本身，而在于**这些系数是由网络学出来的**：任务需要长记忆时，网络可以把保留系数学到接近 1。

## LSTM 的结构

LSTM 的全部计算可以写成六行：

$$
\begin{aligned}
f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f),\\
i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i),\\
o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o),\\
\tilde{c}_t &= \tanh(W_c x_t + U_c h_{t-1} + b_c),\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t,\\
h_t &= o_t \odot \tanh(c_t).
\end{aligned}
\tag{3.11}
$$

其中：

- $f_t$ 是**遗忘门**，决定 $c_{t-1}$ 中哪些分量保留；
- $i_t$ 是**输入门**，决定候选状态 $\tilde{c}_t$ 中哪些分量写入；
- $o_t$ 是**输出门**，决定 $c_t$ 的哪些分量暴露给隐藏状态 $h_t$；
- $c_t$ 是**细胞状态**，可以看作长期记忆；$h_t$ 是短期记忆，也是对外输出。

门控用 Sigmoid，取值在 $(0,1)$，可以理解为“软开关”；候选状态用 $\tanh$，取值在 $(-1,1)$。

这三门一状态是不是都必要？Greff 等人[[5]](./references.md#ref-5) 做过系统的消融：遗忘门与输入门最关键，输出门次之，而把门换成别的非线性、或加入 peephole 连接，收益都不稳定。这也是后来 GRU 敢把三门砍成两门的经验依据。

<figure class="fai-fig">
  <img src="../assets/figures/rnn/rnn-lstm.jpg" alt="LSTM 结构示意图" width="720">
  <figcaption>图 3.4　LSTM 的结构示意图</figcaption>
</figure>

直观上，LSTM 像一个人应付连续考试：考前把知识写进记忆（输入门），考试时挑相关的回忆（输出门），考完一门忘掉无关的（遗忘门）。这个类比很形象，但真正解释“为什么它能缓解梯度消失”的，还是数学。

## 细胞状态为什么是“高速公路”

关注 $c_t$ 这一条路径。由式 (3.11)，

$$
\frac{\partial c_t}{\partial c_{t-1}}
= f_t
+ \frac{\partial f_t}{\partial c_{t-1}}\,c_{t-1}
+ \frac{\partial i_t}{\partial c_{t-1}}\,\tilde{c}_t
+ i_t\,\frac{\partial \tilde{c}_t}{\partial c_{t-1}} .
\tag{3.12}
$$

第一项 $f_t$ 是“直通项”：它不需要经过任何非线性函数，直接把梯度按比例传回去——这条路径常被称为“常量误差输送带”（constant error carousel）[[6]](./references.md#ref-6)；后面三项则是经过门控和 $\tanh$ 的“旁路项”。先估计旁路项的量级。

由 $h_{t-1}=o_{t-1}\odot\tanh(c_{t-1})$ 与 $f_t=\sigma(\cdot)$，

$$
\frac{\partial f_t}{\partial c_{t-1}}
= f_t(1-f_t)\,U_f\odot o_{t-1}\odot\bigl(1-\tanh^2(c_{t-1})\bigr).
$$

利用两个标准上界

$$
f_t(1-f_t)\le \tfrac14,
\qquad
\bigl|\,(1-\tanh^2 c)\,c\,\bigr| < 0.45 ,
$$

可得

$$
\left|\frac{\partial f_t}{\partial c_{t-1}}c_{t-1}\right|
\le \tfrac14 \cdot 0.45\cdot |U_f| \cdot o_{t-1}
\le 0.1125\,|U_f| .
\tag{3.13}
$$

同理，第三、四项也各被一个小于 1 的因子乘上对应的权重压住。换句话说，**旁路项都被“门 + 饱和”双重压缩，量级很小**；式 (3.12) 的主项就是 $f_t$。

于是梯度沿细胞状态的传播近似为

$$
\frac{\partial c_t}{\partial c_{t-1}} \approx f_t,
\qquad
\frac{\partial c_t}{\partial c_{t-k}} \approx \prod_{j=t-k+1}^{t} f_j .
\tag{3.14}
$$

这就把“梯度能不能传远”转化成了一个非常干净的问题：**遗忘门 $f_t$ 有多接近 1**。

- 若 $f_t\approx 0.99$，每步只损失 1%，$k$ 步后仍保留 $0.99^k$；
- 若 $f_t\approx 0.5$，几步就衰减一半，与朴素 RNN 无异。

而 $f_t$ 是**可学习的**：任务依赖长历史时，梯度下降会把 $f_t$ 推向 1；任务不需要长记忆时，$f_t$ 变小也无所谓。这正是 LSTM 相对朴素 RNN 的本质改进——它把“记忆长度”从一个固定的超参数（$U$ 的谱）变成了一个**由数据决定的、逐维度的量**。

<Box type="remark" title="遗忘门 = 可学习的时间常数">

把式 (3.11) 的细胞状态更新写成标量、忽略输入项：

$$
c_t = f\,c_{t-1} + i\,\tilde{c}_t .
$$

这是一个一阶线性递归（离散时间的低通滤波器），它的冲激响应按 $f^k$ 衰减。定义**记忆半衰期**

$$
\tau_{1/2} = \frac{\ln(1/2)}{\ln f},
$$

则 $f=0.9$ 时约 $6.6$ 步，$f=0.99$ 时约 $69$ 步，$f=0.999$ 时约 $693$ 步。LSTM 的每一维都可以学到一个不同的 $f$，相当于给每个记忆通道配了一个**可学习的时间常数**：有的通道记几分钟，有的通道记几个月。

连续时间下这就更清楚了：$\dot{c} = -c/\tau + \text{输入}$ 的离散化正是 $c_t=(1-\Delta t/\tau)c_{t-1}+\cdots$，与 $f_t$ 一一对应。现代状态空间模型（第 3.5 节）把这件事推到了极致——直接用一个对角矩阵 $A$ 来参数化所有时间常数。

</Box>

当然，这些结论都是“量级上”的：硬构造一个会梯度消失的 LSTM 并不困难；而且即使 $f_t$ 学得很好，固定维度的细胞状态也装不下无限长的历史。LSTM 缓解的是**梯度传播**的问题，不是**容量**的问题——后者要靠第 3.5 节的更大状态或外部记忆。

<figure class="fai-fig">
  <img src="../assets/figures/rnn/lstm-computation-graph.svg" alt="LSTM 计算图与梯度高速公路" width="720">
  <figcaption>图 3.5　LSTM 的计算过程示意（省略 x_t 与 h_{t-1} 的输入）。红色路径是细胞状态的直通路径：梯度只被 f_t 缩放，不经过 tanh 或 Sigmoid 的导数。</figcaption>
</figure>

## GRU：少一个门，够不够用

GRU（Chung 等人[[7]](./references.md#ref-7)，原始形式见 Cho 等人[[19]](./references.md#ref-19)）把 LSTM 的三门简化为两门，并去掉了独立的细胞状态：

$$
\begin{aligned}
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z),\\
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r),\\
\tilde{h}_t &= \tanh\!\bigl(W_h x_t + U_h (r_t\odot h_{t-1}) + b_h\bigr),\\
h_t &= (1-z_t)\odot h_{t-1} + z_t\odot \tilde{h}_t .
\end{aligned}
\tag{3.15}
$$

- $z_t$ 是**更新门**：$z_t$ 越大，越倾向用新候选 $\tilde{h}_t$ 替换旧状态；
- $r_t$ 是**重置门**：控制候选状态在计算时能看到多少旧状态；
- 直通项是 $(1-z_t)$，与 LSTM 的 $f_t$ 扮演同样的角色。

对 $h_{t-1}$ 求导：

$$
\frac{\partial h_t}{\partial h_{t-1}}
= (1-z_t) + \text{（经由 } z_t,\tilde{h}_t\text{ 的旁路项）}.
\tag{3.16}
$$

主导项同样是“直通”，只是系数从 $f_t$ 换成了 $1-z_t$。由于少了输出门的二次缩放，GRU 的直通项通常比 LSTM 更“通透”，梯度不容易消失，但也更容易不稳定；实际效果两者互有胜负，更多取决于任务与初始化。

还有一个更极端的简化版本 MGU（Zhou 等人[[8]](./references.md#ref-8)），把更新门和重置门合并成一个门：

$$
\begin{aligned}
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z),\\
\tilde{h}_t &= \tanh\!\bigl(W_h x_t + U_h (z_t\odot h_{t-1}) + b_h\bigr),\\
h_t &= (1-z_t)\odot h_{t-1} + z_t\odot \tilde{h}_t .
\end{aligned}
\tag{3.17}
$$

读者可以仿照图 3.5 画出 GRU/MGU 的计算图，比较它们与 LSTM 的梯度路径差异——这是一个很好的练习。

### 参数量对比

设输入维度 $d_x$、隐藏维度 $d_h$，单层参数量为：

$$
\begin{aligned}
\text{LSTM}:&\quad 4\bigl(d_x d_h + d_h^2 + d_h\bigr),\\
\text{GRU}:&\quad 3\bigl(d_x d_h + d_h^2 + d_h\bigr),\\
\text{MGU}:&\quad 2\bigl(d_x d_h + d_h^2 + d_h\bigr).
\end{aligned}
\tag{3.18}
$$

LSTM 比 GRU 多约 $1/3$ 的参数，主要花在输出门上。当 $d_h\gg d_x$ 时，参数量近似按 $4d_h^2:3d_h^2:2d_h^2$ 缩放——这也是三者计算量的大致比例。

<Box type="remark" title="门控到底解决了什么、没解决什么">

**解决了**：梯度沿细胞状态的直通路径传播，衰减速度由可学习的 $f_t$ 控制，而不是由固定的 $\|U\|$ 决定；$\tanh$ 被移出了主路径。

**没解决**：

1. **容量**。细胞状态仍是 $d_h$ 维，历史长了照样装不下；实测 LSTM 在 100 步以上的依赖上就开始明显吃力。
2. **并行**。时间步之间仍然是串行依赖，这一点门控无能为力。
3. **长程精确记忆**。门控是“软”的，$f_t$ 略小于 1 就会指数衰减；要精确记住某个 token，需要 $f_t$ 极接近 1，训练上并不容易。

第 3.4 节会看到，第 2 点（并行）才是 RNN 在 2017 年之后被 Transformer 全面压制的直接原因；第 3.5 节则会看到，现代线性递归如何同时对付第 1、2 点。

</Box>

## 一个补充：双向与多层

实际使用中，LSTM/GRU 还常有两种扩展：

**双向 RNN**：用两个方向相反的 RNN 分别扫描序列，把两个隐藏状态拼接起来。这样每个位置都能同时看到左右上下文，适合标注类任务（词性标注、命名实体识别）。代价是不能用于自回归生成——生成时未来还不存在。

**多层堆叠**：把第 $\ell$ 层的输出序列作为第 $\ell+1$ 层的输入，得到更深的表示。层数增加带来的梯度问题与普通深层网络类似，通常配合残差连接与归一化使用。

这些扩展不改变下一节（3.4）的复杂度结论：每层仍是 $O(Td^2)$ 的时间、$O(Td)$ 的激活显存。

关于 LSTM/GRU 的梯度推导与实现细节，可参考[[9]](./references.md#ref-9)。
