---
title: 强化学习
description: MDP、值函数、策略梯度、最大熵，以及现代大模型的后训练
---

# 强化学习

<Box type="intro" title="本章导读">

- 把“决策”写成数学：马尔可夫决策过程、回报、值函数与贝尔曼方程；
- 三条主线：**基于值**（Q-learning、DQN）、**基于策略**（策略梯度、PPO）、**基于熵**（最大熵、SAC）；
- 大模型的后训练：SFT、奖励模型、RLHF 与 DPO，以及 GRPO、RLOO、DAPO、RLVR 等现代强化微调；
- 从“对齐人类偏好”到“训练可验证的推理能力”。

</Box>

前面几章的数据都是“给定输入、预测输出”。强化学习面对的是另一种问题：**没有标准答案，只有延迟的奖励**。智能体要在一串决策中摸索出“怎么做才能让长期回报最大”。

这和 supervised learning 的差别有三点：

1. **没有标签**：没人告诉你每一步该做什么，只有一个最终的分数；
2. **延迟与信用分配**：奖励可能在一百步之后才出现，哪一步的贡献大？
3. **分布会变**：你的策略决定了你看到的数据，策略一改，数据分布就跟着变。

强化学习的全部方法，都是在回答“怎么在这样一个反馈回路里做优化”。

## 马尔可夫决策过程

把问题形式化，得到马尔可夫决策过程（MDP）：$(\mathcal{S},\mathcal{A},P,r,\gamma)$，初始状态 $s_0\sim\rho_0$。

- $\mathcal{S}$：状态空间；$\mathcal{A}$：动作空间；
- $P(s'\mid s,a)$：转移概率；
- $r(s,a)$：即时奖励；
- $\gamma\in[0,1)$：折扣因子。

策略 $\pi(a\mid s)$ 给出在状态 $s$ 下选动作 $a$ 的概率。从 $s_0$ 出发，一条轨迹的**回报**是折扣累积奖励：

$$
G_t=\sum_{k=0}^{\infty}\gamma^{k}r(s_{t+k},a_{t+k}).
\tag{6.1}
$$

折扣的作用是让远处的奖励权重变小，保证求和收敛，也隐含了“早拿到奖励更好”的偏好。

### 值函数

给定策略 $\pi$，定义状态值函数与动作值函数：

$$
V^\pi(s)=\mathbb{E}_\pi\bigl[G_t\mid s_t=s\bigr],
\qquad
Q^\pi(s,a)=\mathbb{E}_\pi\bigl[G_t\mid s_t=s,a_t=a\bigr].
\tag{6.2}
$$

它们满足贝尔曼方程：

$$
V^\pi(s)=\sum_a\pi(a\mid s)\Bigl[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\Bigr],
\tag{6.3}
$$

$$
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\sum_{a'}\pi(a'\mid s')Q^\pi(s',a').
\tag{6.4}
$$

这两个方程是“自洽”的：当前的值等于“即时奖励 + 折扣后的未来值”。几乎所有 RL 算法都在利用这种递归结构。

### 最优策略

最优值函数定义为对所有策略取最大：

$$
V^\star(s)=\max_\pi V^\pi(s),
\qquad
Q^\star(s,a)=\max_\pi Q^\pi(s,a).
\tag{6.5}
$$

它们满足贝尔曼最优方程：

$$
Q^\star(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}Q^\star(s',a').
\tag{6.6}
$$

最优策略可以取成“对每个状态选 $Q^\star$ 最大的动作”：

$$
a^\star(s)=\arg\max_a Q^\star(s,a),
\qquad
\pi^\star(a\mid s)=\mathbb{1}\bigl[a=a^\star(s)\bigr].
\tag{6.7}
$$

注意这是一个**确定性的、贪心的**策略——在完全已知的 MDP 里，随机策略没有优势。随机性只在“探索”与“部分可观测”时才变得必要。

## 三条主线

围绕“怎么得到 $\pi^\star$”，强化学习分成三大家族：

**基于值（value-based）**：先学 $Q(s,a)$，再由 $Q$ 导出策略。代表是 Q-learning、DQN。它的样本效率高、离策略，但只适合离散动作，且对值函数的近似误差敏感。

**基于策略（policy-based）**：直接参数化 $\pi_\theta(a\mid s)$，用策略梯度更新。代表是 REINFORCE、Actor-Critic、TRPO、PPO。它能处理连续动作与随机策略，但方差大、样本效率低。

**基于熵（entropy-based）**：在目标里显式加上策略熵，鼓励探索、提升鲁棒性。代表是最大熵 RL 与 SAC。它把“探索”写进了优化目标，而不是靠 $\epsilon$-贪心之类的技巧。

三者不是互斥的：PPO 用价值网络做基线（值 + 策略），SAC 同时学 Q、策略与温度（值 + 策略 + 熵）。本章按这三条线讲，最后落到大模型的后训练——那里的“动作”是 token，“奖励”来自人类偏好或可验证的答案。

## 本章目录

6.2 [基于值的方法](./02-value.md) —— Q-learning、DQN、Double/Dueling DQN
6.3 [基于策略的方法](./03-policy.md) —— 策略梯度定理、Actor-Critic、GAE、PPO
6.4 [基于熵的方法](./04-entropy.md) —— 最大熵目标、soft 贝尔曼、SAC
6.5 [大模型的后训练](./05-post-training.md) —— SFT、奖励模型、RLHF、DPO、GRPO、RLVR 与 R1
[参考文献](./references.md)
