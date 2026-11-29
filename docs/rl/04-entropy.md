---
title: 基于熵的方法
description: 最大熵目标、soft 贝尔曼方程与 SAC
---

# 基于熵的方法

值方法把探索交给 $\epsilon$-贪心，策略方法把探索交给随机策略的初始方差——探索都是“外加的”。最大熵 RL 换了个思路：**把“策略要多随机”直接写进目标函数**。

这个改动看起来只是加了一项，却同时带来了更好的探索、更强的鲁棒性，以及一个更干净的数学结构（soft 贝尔曼方程）。

## 熵与最大熵目标

策略在状态 $s$ 下的熵是

$$
\mathcal{H}\bigl(\pi(\cdot\mid s)\bigr)
=-\sum_a\pi(a\mid s)\log\pi(a\mid s)
\tag{6.21}
$$

（连续动作时换成微分熵）。熵越大，策略越“分散”、越愿意尝试不同的动作。

最大熵 RL 的目标是在回报之外再加一项熵：

$$
J(\pi)=\mathbb{E}_{\pi}\Bigl[\sum_t\gamma^t\bigl(r_t+\alpha\,\mathcal{H}(\pi(\cdot\mid s_t))\bigr)\Bigr],
\tag{6.22}
$$

其中 $\alpha>0$ 是温度，控制“探索”相对于“回报”的权重。$\alpha\to0$ 退化为普通 RL，$\alpha\to\infty$ 退化为“尽量随机”。

为什么这样做有好处？

- **探索**：熵项奖励“不要把概率全压在同一个动作上”，自然避免过早收敛到局部最优；
- **鲁棒**：随机策略对环境扰动、模型误差更不敏感，在连续控制里尤其重要；
- **多模态**：当多个动作同样好时，最大熵策略会把概率分散到它们上面，而不是随便挑一个。

## Soft 贝尔曼方程

把熵并入奖励后，值函数的定义也跟着变。定义 soft 值函数：

$$
V^\pi(s)=\mathbb{E}_{a\sim\pi}\Bigl[Q^\pi(s,a)-\alpha\log\pi(a\mid s)\Bigr],
\tag{6.23}
$$

$$
Q^\pi(s,a)=r(s,a)+\gamma\,\mathbb{E}_{s'}\bigl[V^\pi(s')\bigr].
\tag{6.24}
$$

注意 $-\alpha\log\pi$ 的期望就是 $\alpha\mathcal{H}(\pi)$：**策略越分散，熵越大，这一项越大**。它被加进目标，正是为了奖励探索。把两式合并，得到 **soft 贝尔曼方程**：

$$
Q^\pi(s,a)=r(s,a)+\gamma\,\mathbb{E}_{s'}\Bigl[\mathbb{E}_{a'\sim\pi}\bigl(Q^\pi(s',a')-\alpha\log\pi(a'\mid s')\bigr)\Bigr].
\tag{6.25}
$$

与普通贝尔曼方程相比，多的就是 $-\alpha\log\pi$ 这一项。它在数学上对应一个“熵正则化”的 MDP，可以用类似的动态规划/采样方法求解。

### 最优策略的形式

对式 (6.23) 在“$\sum_a\pi=1$”约束下求极值，用拉格朗日乘子，对**给定的** $Q$ 可得 $\pi(a\mid s)\propto\exp(Q(s,a)/\alpha)$。要得到下面这个“最优策略”的形式，还需要利用 soft 贝尔曼最优算子的不动点 $V^\star(s)=\alpha\log\sum_a\exp(Q^\star(s,a)/\alpha)$：该不动点同时给出 softmax 策略。

$$
\pi^\star(a\mid s)
=\frac{\exp\bigl(Q^\star(s,a)/\alpha\bigr)}{Z(s)},
\qquad
Z(s)=\sum_{a'}\exp\bigl(Q^\star(s,a')/\alpha\bigr).
\tag{6.26}
$$

也就是说，**最大熵意义下的最优策略是 Q 值的 Boltzmann 分布**：Q 越大，概率越高，但所有动作都保留一定概率。$\alpha$ 越小，分布越尖锐（接近贪心）；$\alpha$ 越大，越平坦。这和第 5 章里 softmax 的温度是同一个东西。

## Soft Actor-Critic

SAC（Haarnoja 等[[6]](./references.md#ref-6)）把上面的理论落成离策略的 actor-critic：

- ** critic **：学 soft Q，目标用式 (6.25) 的自举（目标网络稳定）；
- ** actor **：不直接对 Q 求 max，而是把策略参数化为高斯，最小化与 Boltzmann 分布的 KL：

$$
\mathcal{L}_\pi(\theta)
=\mathbb{E}_{s}\Bigl[\mathbb{E}_{a\sim\pi_\theta}\bigl(\alpha\log\pi_\theta(a\mid s)-Q_\phi(s,a)\bigr)\Bigr].
\tag{6.27}
$$

用重参数化采样 $a=\tanh(\mu_\theta(s)+\sigma_\theta(s)\odot\epsilon)$，梯度可以穿过采样回传——这正是 VAE 的重参数化技巧在 RL 里的再次出现。

- **温度**：可以固定，也可以自动调节。自动版本把 $\alpha$ 当作参数，最小化

$$
\mathcal{L}(\alpha)
=\mathbb{E}_{a\sim\pi}\bigl[-\alpha\bigl(\log\pi(a\mid s)+\bar{\mathcal{H}}\bigr)\bigr],
\tag{6.28}
$$

其中 $\bar{\mathcal{H}}$ 是目标熵（例如动作维度的负数）。当策略熵低于目标时，$\alpha$ 增大；高于目标时减小。这让“探索强度”自动适配任务。

SAC 在连续控制里长期是强 baseline：样本效率高（离策略 + 回放）、稳定（soft 目标 + 双 Q 取小）、不需要手工调探索。

## 三种方法的对照

| | 值方法 | 策略方法 | 熵方法 |
|---|---|---|---|
| 学什么 | $Q(s,a)$ | $\pi_\theta(a\mid s)$ | $Q$ + $\pi$ + $\alpha$ |
| 策略来源 | 由 Q 贪心导出 | 直接参数化 | Boltzmann 分布 |
| 探索 | $\epsilon$-贪心 | 策略随机性 | 熵项显式鼓励 |
| 动作空间 | 离散 | 连续/离散 | 连续为主 |
| 代表 | DQN | PPO | SAC |

三者的边界并不绝对：PPO 里也有熵奖励（式 6.20），SAC 里也有值函数。分类的意义在于“**主要靠什么机制来改进策略**”：值、策略梯度，还是熵正则。

## 小结

- 最大熵 RL 把“探索”写进目标，用温度 $\alpha$ 控制探索强度；
- soft 贝尔曼方程只是在普通贝尔曼方程里多了一项 $-\alpha\log\pi$；
- 最优策略是 Q 的 Boltzmann 分布；
- SAC 用离策略 actor-critic 实现这套理论，配合重参数化与自动温度，是连续控制的强 baseline。
