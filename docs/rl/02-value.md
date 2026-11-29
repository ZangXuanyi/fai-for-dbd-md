---
title: 基于值的方法
description: 时序差分、Q-learning、DQN 及其改进
---

# 基于值的方法

基于值的方法先学“每个状态–动作有多好”，再由值函数导出策略。它的核心工具是**时序差分**（TD）：不需要等整条轨迹结束，用“下一步的估计”来更新“这一步的估计”。

## 时序差分

由贝尔曼方程，$Q^\pi(s,a)=r+\gamma\mathbb{E}[Q^\pi(s',a')]$。如果我们已经有 $Q$ 的估计，就可以用采样到的一步转移构造**TD 目标**：

$$
y_t=r_t+\gamma\,Q(s_{t+1},a_{t+1}),
\qquad
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha\bigl(y_t-Q(s_t,a_t)\bigr).
\tag{6.8}
$$

其中 $\alpha$ 是学习率。$y_t-Q$ 称为 TD 误差。它把“蒙特卡洛的整条回报”换成了“一步奖励 + 自举估计”，方差更小、可以在线更新；代价是引入了偏差（因为 $Q$ 本身还不准）。

## Q-learning

Q-learning 是最经典的值方法。它不管当前策略怎么选动作，直接用**最优**的下一位值来构造目标：

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha\Bigl[r_t+\gamma\max_{a'}Q(s_{t+1},a')-Q(s_t,a_t)\Bigr].
\tag{6.9}
$$

这个更新是**离策略**（off-policy）的：行为策略可以是 $\epsilon$-贪心（带探索），目标策略却是贪心的最优策略。只要每个状态–动作对被无限次访问、学习率满足 Robbins–Monro 条件，$Q$ 就收敛到 $Q^\star$。

$\epsilon$-贪心是配套的探索手段：以 $1-\epsilon$ 选当前最优，以 $\epsilon$ 随机选一个。$\epsilon$ 通常随训练衰减。

## DQN：用神经网络近似 Q

状态是图像时，表格存不下。DQN（Mnih 等[[1]](./references.md#ref-1)）用卷积网络 $Q_\theta(s,a)$ 近似 Q 函数，并引入两个关键技巧让训练稳定：

**（1）经验回放**：把转移 $(s,a,r,s')$ 存进缓冲区，训练时随机采样。它打破了样本的时间相关性，也让同一批数据能被多次使用。

**（2）目标网络**：另存一份参数 $\theta^-$，每隔若干步从 $\theta$ 同步。损失是

$$
\mathcal{L}(\theta)
=\mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}
\Bigl[\bigl(r+\gamma\max_{a'}Q_{\theta^-}(s',a')-Q_\theta(s,a)\bigr)^2\Bigr].
\tag{6.10}
$$

如果目标里也用 $\theta$ 自己，更新会追着一个移动的目标跑，容易发散；目标网络把目标“冻住”一段时间，相当于给自举加了一个稳定的锚点。

## Double DQN 与 Dueling DQN

**Double DQN**（van Hasselt 等[[2]](./references.md#ref-2)）解决“过估计”问题。式 (6.10) 里的 $\max_{a'}$ 会系统性地高估：噪声大的动作更容易被选中。Double DQN 把“选动作”和“评估动作”分开：

$$
y_t=r_t+\gamma\,Q_{\theta^-}\Bigl(s',\arg\max_{a'}Q_\theta(s',a')\Bigr).
\tag{6.11}
$$

用在线网络选动作、用目标网络评估，过估计显著减轻。

**Dueling DQN**（Wang 等[[3]](./references.md#ref-3)）改的是网络结构：把 Q 拆成“状态价值 + 优势”：

$$
Q(s,a)=V(s)+A(s,a)-\frac{1}{|\mathcal{A}|}\sum_{a'}A(s,a').
\tag{6.12}
$$

减去均值是为了让 $V$ 与 $A$ 可辨识（否则可以同时给 $V$ 加常数、给 $A$ 减常数而不改变 $Q$）。很多状态下“选哪个动作都差不多”，这时 $A\approx 0$，网络只要学好 $V$ 就够了——这让学习更高效。

## 值方法的边界

- 只适合**离散、低维**动作空间：$\max_{a'}$ 要对动作求最大，连续动作下不可行；
- 对**值函数近似误差**敏感：Q 的一点点偏差会改变贪心策略；
- 难以表达**随机策略**：最优策略在 MDP 里可以是确定性的，但在部分可观测、对抗、多模态任务里，随机性往往是必要的。

这些限制正是下一节“直接学策略”的动机。

## 小结

- TD 用“一步奖励 + 自举”替代整条回报，方差小、可在线；
- Q-learning 用 $\max$ 构造目标，是离策略的；
- DQN 用经验回放 + 目标网络把 Q-learning 搬到深度网络；
- Double 解决过估计，Dueling 分解状态价值与优势；
- 值方法适合离散动作，但难以表达随机策略、对近似误差敏感。
