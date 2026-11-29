---
title: 基于策略的方法
description: 策略梯度定理、Actor-Critic、GAE 与 PPO
---

# 基于策略的方法

值方法先学 Q、再贪心地选动作。策略方法反过来：**直接参数化策略 $\pi_\theta(a\mid s)$，沿着“让回报变大”的方向调参数**。它能处理连续动作、能学随机策略，但梯度的方差很大——这一节的重点就是“怎么把方差压下来”。

## 目标函数

把策略的期望回报写成目标：

$$
J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\Bigl[\sum_{t=0}^{T}\gamma^t r_t\Bigr],
\tag{6.13}
$$

其中 $\tau=(s_0,a_0,s_1,\dots)$ 是按 $\pi_\theta$ 采样出的轨迹。我们要算 $\nabla_\theta J$。

难点在于：**采样分布本身依赖 $\theta$**。轨迹的概率是

$$
p_\theta(\tau)=\rho(s_0)\prod_{t}\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t),
$$

对 $\theta$ 求导时，$\rho$ 与 $P$ 都与 $\theta$ 无关，只有 $\pi_\theta$ 那一项会贡献梯度：

$$
\nabla_\theta p_\theta(\tau)
=p_\theta(\tau)\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t).
$$

于是

$$
\nabla_\theta J
=\mathbb{E}_{\tau}\Bigl[\Bigl(\sum_t\gamma^t r_t\Bigr)\Bigl(\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Bigr)\Bigr].
$$

这就是**似然比技巧**（log-derivative trick）：把“对分布求导”换成“对对数概率求导再乘回报”。

### 策略梯度定理

上面的式子还可以化简。用因果性（$a_t$ 不会影响 $t$ 之前的奖励，故 $\sum_{t'<t}\gamma^{t'}r_{t'}$ 在期望中消掉）与基线技巧，可以得到

$$
\nabla_\theta J(\theta)
=\mathbb{E}_{\pi_\theta}\Bigl[\sum_{t}\gamma^t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\;
\bigl(Q^{\pi_\theta}(s_t,a_t)-b(s_t)\bigr)\Bigr],
\tag{6.14}
$$

其中 $b(s_t)$ 是任意只依赖状态的**基线**。减去基线不改变期望（因为 $\mathbb{E}_{a\sim\pi}[\nabla\log\pi(a\mid s)b(s)]=0$），却能显著降低方差。最常用的基线是 $V^\pi(s)$，此时 $Q-V$ 就是**优势函数** $A^\pi(s,a)$：它衡量“这个动作比平均水平好多少”。

## REINFORCE 与 Actor-Critic

最朴素的实现是 REINFORCE：用 Monte Carlo 回报 $G_t$ 估计 $Q$，用 $V$ 或滑动平均做基线：

$$
\nabla_\theta J
\approx\frac{1}{N}\sum_{i}\sum_t\gamma^t\,\nabla_\theta\log\pi_\theta(a_t^{(i)}\mid s_t^{(i)})
\bigl(G_t^{(i)}-b(s_t^{(i)})\bigr).
\tag{6.15}
$$

它无偏，但方差大、样本效率低——必须跑完整条轨迹才能更新。

**Actor-Critic** 用另一个网络 $V_\phi(s)$ 估计值函数，把 $G_t$ 换成自举的优势估计：

$$
\hat{A}_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t),
\tag{6.16}
$$

然后同时更新策略（actor）与值函数（critic）：

$$
\theta\leftarrow\theta+\alpha_\theta\gamma^t\hat{A}_t\nabla_\theta\log\pi_\theta(a_t\mid s_t),
\qquad
y_t=r_t+\gamma V_{\bar\phi}(s_{t+1}),\quad
\phi\leftarrow\phi-\alpha_\phi\nabla_\phi\bigl(V_\phi(s_t)-y_t\bigr)^2 .
\tag{6.17}
$$

值网络相当于一个“可学习的基线”，偏差换来了方差的大幅下降。

**GAE**（Schulman 等[[4]](./references.md#ref-4)）把一步与 Monte Carlo 之间做成连续插值：用 $\lambda$ 控制“自举多还是回报多”，

$$
\hat{A}^{\text{GAE}}_t=\sum_{k=0}^{\infty}(\gamma\lambda)^k\delta_{t+k},
\qquad
\delta_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t).
\tag{6.18}
$$

$\lambda=0$ 退化为一步 TD（偏差大、方差小），$\lambda=1$ 退化为 Monte Carlo（无偏、方差大）。实践中 $\lambda\approx0.95$ 是一个好用的折中。

## PPO：把更新限制在信任域内

策略梯度的步长很难调：步长太大，策略崩掉；太小，学得慢。TRPO 用 KL 约束构造信任域，但实现复杂。PPO（Schulman 等[[5]](./references.md#ref-5)）用一个更简单的裁剪目标达到类似效果。

记概率比

$$
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}.
$$

PPO 的目标是

$$
\mathcal{L}^{\text{CLIP}}(\theta)
=\mathbb{E}_t\Bigl[\min\bigl(\rho_t\hat{A}_t,\;
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat{A}_t\bigr)\Bigr].
\tag{6.19}
$$

直观上：当优势为正时，增大 $\rho_t$ 有益，但超过 $1+\epsilon$ 就不再奖励；当优势为负时，减小 $\rho_t$ 有益，但低于 $1-\epsilon$ 也不再奖励。**裁剪把“一次更新能改变多少”限制住了**，避免策略一步走太远。

PPO 的完整损失通常还包括值函数损失与熵奖励：

$$
\mathcal{L}=\mathbb{E}_t\Bigl[-\mathcal{L}^{\text{CLIP}}_t
+c_1\bigl(V_\phi(s_t)-V^{\text{target}}_t\bigr)^2
-c_2\,\mathcal{H}\bigl(\pi_\theta(\cdot\mid s_t)\bigr)\Bigr].
\tag{6.20}
$$

熵奖励鼓励探索，$c_2$ 控制强度。这个“裁剪 + 熵 + 值损失”的组合，是 PPO 成为默认 baseline 的原因：实现简单、调参不敏感、在连续与离散动作上都能用。

## 策略方法的取舍

- **优点**：能处理连续/高维动作，能学随机策略；REINFORCE 型估计（用真实回报或 $Q$）是无偏的；
- **缺点**：方差大、样本效率低（on-policy，数据用完就丢）、对超参数与基线敏感。

这也是为什么后来的大模型后训练几乎都用 PPO 的变体：它足够稳，且能直接优化“序列级”的奖励。

## 小结

- 策略梯度 = 似然比技巧 + 回报/优势加权；
- 基线不改变期望、只降方差；优势函数是最常用的“相对好坏”；
- Actor-Critic 用值网络做基线，GAE 在偏差与方差之间插值；
- PPO 用概率比裁剪把更新限制在信任域内，是通用的默认算法。
