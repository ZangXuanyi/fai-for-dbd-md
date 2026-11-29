---
title: 大模型的后训练
description: SFT、奖励模型、RLHF、DPO，以及 GRPO/RLOO/DAPO/RLVR 等现代强化微调
---

# 大模型的后训练

预训练教模型“预测下一个 token”，后训练教它“按人的要求做事”。后者不是一个算法，而是一条流水线：**监督微调 → 奖励建模 → 强化学习**，再加上近两年兴起的“可验证奖励的强化学习”。

这一节先给经典 RLHF 的数学，再推 DPO，最后讲 GRPO 一代的现代方法。原文把这些统称为“RLHF”，实际上它们属于不同层次：RLHF 是“用人类偏好训练奖励模型再 RL”，DPO 是“跳过奖励模型的直接偏好优化”，GRPO 是“不要 critic 的 PPO 变体”，RLVR 是“用可验证答案代替人类偏好”。

## 为什么需要后训练

预训练模型是一个“续写器”：它学的是互联网文本的分布，而不是“有用的回答”。直接问它问题，它可能续写出更多问题。后训练要解决三件事：

1. **指令跟随**：把“续写”变成“回答”；
2. **偏好对齐**：有用、无害、诚实；
3. **能力激发**：把预训练里已有的推理能力“逼”出来（R1 的核心发现）。

## 第一步：监督微调（SFT）

最简单也最有效的一步：用人工写的（或强模型生成的）指令–回答对，做标准的下一 token 预测：

$$
\mathcal{L}_{\text{SFT}}(\theta)
=-\mathbb{E}_{(x,y)\sim\mathcal{D}}\sum_{t=1}^{|y|}
\log\pi_\theta\bigl(y_t\mid x,y_{<t}\bigr).
\tag{6.29}
$$

它把模型从“通用续写”拉进“对话/指令”的格式。SFT 决定了下限，但它的天花板受数据质量限制：模型只会模仿示范，不会超过示范。

## 第二步：奖励模型

要优化“人类喜欢什么”，先把它学成一个标量函数。收集偏好对 $(x,y_w,y_l)$（$y_w$ 更好），用 Bradley–Terry 模型假设

$$
P(y_w\succ y_l\mid x)
=\sigma\bigl(r_\phi(x,y_w)-r_\phi(x,y_l)\bigr),
\tag{6.30}
$$

其中 $\sigma$ 是 sigmoid。训练奖励模型就是最小化负对数似然：

$$
\mathcal{L}_{\text{RM}}(\phi)
=-\mathbb{E}_{(x,y_w,y_l)}
\log\sigma\bigl(r_\phi(x,y_w)-r_\phi(x,y_l)\bigr).
\tag{6.31}
$$

奖励模型是 RLHF 的“人类偏好代理”。它的偏差会直接变成策略的偏差——这就是后面要讲的 reward hacking 的根源。

## 第三步：RLHF（PPO）

有了奖励模型，就可以用 RL 优化策略。但直接最大化 $r_\phi$ 会让模型钻空子（生成奖励模型喜欢、人类不喜欢的文本），所以要在目标里加一个**KL 惩罚**，把策略拴在参考模型（通常是 SFT 模型）附近：

$$
\max_\pi\;\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi}\Bigl[r_\phi(x,y)
-\beta\,D_{\mathrm{KL}}\bigl(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\bigr)\Bigr].
\tag{6.32}
$$

InstructGPT（Ouyang 等[[7]](./references.md#ref-7)）的流程就是：SFT → 奖励模型 → PPO。Christiano 等[[8]](./references.md#ref-8) 更早提出了“从人类偏好学奖励”的框架，RLHF 这个名称由此而来。

工程上，PPO 在这里被当成“序列级”的策略梯度：每个 token 是一个动作，整条回答的奖励在最后给出，GAE 把序列级奖励分摊到 token 上。价值网络（critic）通常与策略同规模，显存开销很大——这是后来 GRPO 要去掉 critic 的直接动机。

## DPO：跳过奖励模型

DPO（Rafailov 等[[9]](./references.md#ref-9)）观察到一个漂亮的事实：式 (6.32) 的最优解有闭式形式，可以反解出奖励，从而把“先训奖励模型再 RL”合并成一个监督损失。

### 从 KL 正则目标到闭式解

式 (6.32) 对每个 $x$ 是一个带 KL 约束的优化问题。它的最优解是

$$
\pi^\star(y\mid x)
=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,
\exp\!\Bigl(\frac{r(x,y)}{\beta}\Bigr),
\qquad
Z(x)=\sum_y\pi_{\text{ref}}(y\mid x)\exp\!\Bigl(\frac{r(x,y)}{\beta}\Bigr).
\tag{6.33}
$$

（把目标写成 $\sum_y\pi(y)\bigl[r-\beta\log(\pi/\pi_{\text{ref}})\bigr]$，对 $\pi$ 求导并加归一化约束即可得到。）

反过来解出奖励：

$$
r(x,y)=\beta\log\frac{\pi^\star(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
+\beta\log Z(x).
\tag{6.34}
$$

把它代回 Bradley–Terry：

$$
P(y_w\succ y_l\mid x)
=\sigma\Bigl(\beta\log\frac{\pi^\star(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
-\beta\log\frac{\pi^\star(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Bigr).
\tag{6.35}
$$

$Z(x)$ 在相减时消掉了——**我们根本不需要知道配分函数**。于是可以直接用偏好对训练策略：

$$
\mathcal{L}_{\text{DPO}}(\theta)
=-\mathbb{E}_{(x,y_w,y_l)}
\log\sigma\Bigl(\beta\Bigl[\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Bigr]\Bigr).
\tag{6.36}
$$

它只需要前向、不需要采样，也不需要奖励模型与 PPO。训练稳定、成本低，这是 DPO 迅速普及的原因。

但 DPO 也有代价：它是**离策略**的，偏好数据固定，模型无法探索自己的输出；当偏好数据覆盖不到模型的真实分布时，效果会打折扣。这也是后来“在线 DPO / 迭代 DPO”出现的原因。

## DPO 的变体

- **IPO**（Azar 等[[10]](./references.md#ref-10)）：把 log-sigmoid 换成平方损失，避免 DPO 在偏好确定时过拟合；
- **KTO**（Ethayarajh 等[[11]](./references.md#ref-11)）：只需要“好/坏”的二元反馈，不需要成对比较，借用前景理论给非对称的效用；
- **ORPO**（Hong 等[[12]](./references.md#ref-12)）：把 SFT 与偏好优化合并成一个损失，用 odds ratio 代替参考模型，省掉 ref model 的显存。

这些变体的共同目标是：**在更少的数据/显存下，做更稳的偏好优化**。它们仍然属于“离线偏好优化”这一族。

## 在线 RL：从偏好到可验证奖励

2024–2025 年，后训练的重心从“对齐人类偏好”转向“训练可验证的推理能力”。代表是 RLVR（Reinforcement Learning with Verifiable Rewards）：奖励不再是奖励模型，而是**规则**——数学题答案对不对、代码能不能过测试、格式是否合规。

这套设定下，奖励是稀疏、二元、可自动判定的。它带来两个变化：

1. 不再需要奖励模型，也就没有 reward hacking 的“代理偏差”；
2. 可以大规模生成数据、大规模采样，RL 的样本量不再受人工标注限制。

### GRPO：不要 critic 的 PPO

GRPO（Shao 等[[13]](./references.md#ref-13)）针对“critic 太贵”这一点：既然同一道题可以采样多个答案，那就用**组内相对好坏**做基线，不需要价值网络。

对每个问题 $q$，采样 $G$ 个回答 $\{o_i\}$，得到奖励 $\{r_i\}$。组内归一化得到优势：

$$
\hat{A}_i=\frac{r_i-\operatorname{mean}(\{r_j\})}{\operatorname{std}(\{r_j\})}.
\tag{6.37}
$$

目标函数沿用 PPO 的裁剪形式，但优势换成组内相对值，并加 KL 正则：

$$
\mathcal{J}_{\text{GRPO}}(\theta)
=\mathbb{E}_{q,\{o_i\}}\Bigl[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}
\min\bigl(\rho_{i,t}\hat{A}_i,\;
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat{A}_i\bigr)
-\beta\,D_{\mathrm{KL}}(\pi_\theta\|\pi_{\text{ref}})\Bigr],
\tag{6.38}
$$

其中 $\rho_{i,t}=\pi_\theta(o_{i,t}\mid q,o_{i,<t})/\pi_{\theta_{\text{old}}}(o_{i,t}\mid q,o_{i,<t})$ 是 token 级比值，除以 $|o_i|$ 做长度归一化。

组内均值就是一个“免费的基线”：同一道题内，比平均好的回答被强化，比平均差的被抑制。这样既省掉了 critic 的显存，又保留了 PPO 的稳定性。

### RLOO、REINFORCE++ 与 DAPO

- **RLOO**（Ahmadian 等[[14]](./references.md#ref-14)）：用“留一法”基线——对第 $i$ 个样本，用其余 $G-1$ 个样本的均值做基线，避免自己给自己当基线带来的偏差；
- **REINFORCE++**（Hu 等[[15]](./references.md#ref-15)）：去掉 PPO 的裁剪，改用全局优势归一化 + token 级归一化，实现更简单、在大模型上更稳；
- **DAPO**（Yu 等[[16]](./references.md#ref-16)）：在 GRPO 上做四项工程改进——**clip-higher**（上界比下界宽，鼓励探索）、**动态采样**（丢掉全对/全错的组，保证每组都有梯度）、**token 级损失**（长回答不被稀释）、**超长惩罚**（对超长输出做软惩罚，控制长度膨胀）。

这些方法的核心分歧不在“目标函数长什么样”，而在**优势怎么估、样本怎么选、长度怎么控**。它们共同说明：在大模型 RL 里，工程细节（采样、归一化、长度）往往比算法名字更重要。

### R1：把 RL 用在推理上

DeepSeek-R1（DeepSeek-AI[[17]](./references.md#ref-17)）给出了一条可复现的路线：

1. **R1-Zero**：从基座模型直接做 RL（GRPO + 规则奖励：答案正确 + 格式合规），不做 SFT。结果模型自发出现了长链推理、自我检查等行为——说明推理能力可以从 RL 中“长出来”；
2. **R1**：先用少量冷启动数据做 SFT，再 RL，解决 R1-Zero 的可读性与语言混杂问题；
3. **拒绝采样 + 再 SFT**：用 RL 后的模型生成大量高质量轨迹，筛出正确的，重训 V3-Base 做第二轮 SFT；
4. **全场景 RL**：用覆盖数学、代码、写作、通用对话的 prompt 再做一轮 RL，兼顾推理与通用对齐；
5. **蒸馏**：把大模型的推理轨迹蒸馏到小模型，让小模型也获得推理能力。

R1 的意义不只是“效果好”，而是把后训练的配方公开了：**规则奖励 + 组相对优势 + 冷启动 + 蒸馏**。之后的大量工作（DAPO、RLOO、各种 “Zero” 复现）都是在这套配方上做改进。

## 后训练的工程问题

- **奖励黑客**：奖励模型有偏差，策略会专攻偏差。缓解手段：KL 惩罚、奖励集成、定期用人类评估校准；
- **长度偏置**：奖励模型/规则往往偏好长回答，导致输出越来越长。DAPO 的超长惩罚、长度归一化都是针对这一点；
- **熵坍塌**：RL 后期策略熵下降，输出趋同、探索消失。clip-higher、熵奖励、温度调节都是缓解手段；
- **数据质量**：SFT 数据的多样性、难度分布，直接决定 RL 的天花板；
- **可验证性**：RLVR 只适用于答案可判定的任务（数学、代码、格式），开放域对话仍需要奖励模型。

## 智能体 RL：下一步

当模型开始调用工具、多轮交互，“动作”就不再是单个 token，而是“一次工具调用 + 一段推理”。这带来新的问题：稀疏奖励、长程信用分配、环境不确定性、工具调用的合法性。常见的做法是把多轮轨迹当成一条序列，用 GRPO/PPO 做序列级优化，奖励来自任务完成度、工具返回、单元测试等。

这条线目前仍在快速演化，但骨架没有变：**策略、奖励、KL、采样、优势估计**——只是“环境”从游戏变成了真实世界。

## 小结

- 后训练 = SFT + 偏好/奖励 + RL，目标是把“续写器”变成“助手”；
- RLHF 用奖励模型 + PPO + KL 惩罚；奖励模型是代理，会带来 reward hacking；
- DPO 用闭式解把“奖励 + RL”合并成一个监督损失，省掉奖励模型与采样；
- GRPO 用组内相对优势去掉 critic，是当前推理 RL 的主流；
- RLOO/REINFORCE++/DAPO 在优势估计、采样、长度控制上做工程改进；
- R1 证明了“规则奖励 + RL”可以激发推理能力，并把配方公开。
