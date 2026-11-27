# SuperMimic 的梯度是怎么传播的（GenCoord 版）

> **适用版本**：本仓库当前工作树（schema v2：68 维 GenCoord 状态、7 维 root aux、35 维加速度级动力学输出、解析软终止、actor 640 维 / world-model 与 critic 670 维目标）。旧版（71 维状态、70 维预测、学习式终止头）的数值与本文不兼容，相关文档只保留在 git 历史里。
>
> **配套**：方法论层面的 PPO vs BPTT 对比见 [ppo_vs_bptt.md](ppo_vs_bptt.md)；论文精读见 [paper_reading_zh.md](paper_reading_zh.md)。本文只回答一个问题——**在这份实现里，梯度从损失出发，经过哪些算子、在哪里被切断、最后落到谁身上**。
>
> **代码**：[trainer.py](../src/supermimic/algo/trainer.py)（三次反向传播）、[networks.py](../src/supermimic/algo/networks.py)（世界模型 / actor / critic）、[representation.py](../src/supermimic/algo/representation.py)（GenCoord 表示与积分）、[reward.py](../src/supermimic/algo/reward.py)（可微奖励 + 解析终止）、[kinematics.py](../src/supermimic/algo/kinematics.py)（可微 FK）、[features.py](../src/supermimic/mdp/features.py)（观测 / 目标 / 状态布局）、[state.py](../src/supermimic/algo/state.py)（状态与 context 抽取）。
>
> **实测**：[`scratch/grad_probe.py`](../scratch/grad_probe.py) 用一条 3 刚体 2 关节的玩具机器人复刻同一段想象循环（CPU 约一分钟），数字见 §6；[`scratch/wm_gain_probe.py`](../scratch/wm_gain_probe.py) 在真实 checkpoint 上量动作雅可比与状态雅可比（§6.5）。

---

## 0. 一句话版本

一次 training round 里跑**三次彼此独立的反向传播**，参数集合互不重叠：

| 阶段         | 损失                                                                | 梯度落在                         | 计算图里都经过什么                                                                  | 代码                   |
| ------------ | ------------------------------------------------------------------- | -------------------------------- | ----------------------------------------------------------------------------------- | ---------------------- |
| 世界模型拟合 | $\mathcal L_\text{wm}$（$k-1=7$ 步自回归状态 MSE，Bryson 加权） | `world_model.net`              | 只有 $f_\omega$ 自己，7 步自回归                                                  | `trainer.py:611-671` |
| 策略改进     | $-\hat J$（想象回报）                                             | `actor_critic.encoder/decoder` | **冻结的** $f_\omega$、可微 FK、跟踪奖励、解析终止、**冻结的** critic | `trainer.py:763-891` |
| Critic 拟合  | GAE($\lambda$) 回归                                               | `actor_critic.critic`          | 只有 $V_\phi$；目标在 `no_grad` 下算好                                          | `trainer.py:910-963` |

策略那一路是全部复杂度所在：**它不是 REINFORCE，而是 pathwise derivative**。回报是参数 $\theta$ 的确定性函数（给定起点、参考动作、context 与噪声采样），梯度沿 32 步想象轨迹按链式法则回传，中途穿过一个"参数冻结但依然可微"的世界模型、一个可微 FK、一个平滑奖励和一个**解析的**终止概率。这就是 SHAC 那一类做法，也是本文 §2 的主题。

与旧版最大的三处结构变化：

1. 动力学在 **GenCoord 空间**里预测加速度级增量，再由积分层半隐式累加，不再是"直接预测下一状态"；
2. 终止不再是学习出来的 BCE 头，而是**状态和参考帧的解析 sigmoid**，因此它的梯度只在阈值附近的过渡带里非零（§2.4、§6.4）；
3. actor 默认吃 **93 维 proprio 传感器的 10 帧历史**，goal 是 640 维（critic 用 670 维），而不是单帧 68 维状态。

---

## 1. 全景：三条梯度线

```text
                     ┌────────────── 回放缓冲区（全部 detach）──────────────┐
                     │  (aux0, rep0), a_{-1}, 过去 10 帧观测, ξ, done, 参考帧 │
                     └───────────────────────┬─────────────────────────────┘
                                             │
   for t = 0 … H-1                            ▼
   ┌───────────────────────────────────────────────────────────────────────┐
   │  o_t = φ(x_t, a_{t-1}) ── 93 维 proprio（加均匀噪声，噪声本身 detach） │
   │  a_t = π_θ(o_{t-9:t}, g_t)                                            │
   │                                                                       │
   │  x_t ──f_ω(norm, ξ)──▶ Δ_t ──积分──▶ x_{t+1} ──reconstruct──▶ s_{t+1}  │
   │   │                                  │                                │
   │   │                                  ├──▶ FK ──▶ ρ(·) ──▶ r_t         │
   │   │                                  ├──▶ 解析终止 ──▶ d_t             │
   │   │                                  └──▶ 重锚定 ──▶ g_{t+1}          │
   │   └──────────────── A_t = ∂x_{t+1}/∂x_t ◀──────────┘                   │
   └───────────────────────────────────────────────────────────────────────┘
                                             │
                         bootstrap: V_φ(x_H, g_H, ξ)   （参数冻结，输入可微）
                                             ▼
                     objective ──▶ backward（按 chunk）──▶ 两级裁剪 ──▶ Muon/Adam
```

三条线的**唯一耦合点是数据**：世界模型用真实转移拟合，actor 用世界模型的想象轨迹改进，critic 在想象轨迹上做 GAE。三者的参数梯度从不混在一起——想区分"策略退化了"还是"模型变差了"，这是关键的设计事实。唯一的例外是 **normalizer 统计量**：它们是 buffer，在采集阶段持续更新，在想象阶段被当作固定的仿射映射（§2.5）。

---

## 2. 策略更新：梯度如何穿过世界模型

### 2.1 目标函数

`trainer.py:829-841` 逐行对应下面这个式子（$S_t$ 是到第 $t$ 步为止仍存活的概率）：

$$
\hat J(\theta)=\frac1B\sum_{b=1}^{B}\Big[\sum_{t=0}^{H-1}\gamma^{t}S_t\,\hat r_t+\gamma^{H}S_H\,V_\phi(x_H,g_H,\xi)\Big],
\qquad
S_0=1,\quad S_{t+1}=S_t\bigl(1-\hat d_t\bigr)
$$

其中 $\hat r_t$ 由 $(\hat s_{t+1},a_t,a_{t-1})$ 算出（真实代码里 `chunk_rewards[t]` 就是这个量），$\hat d_t\in(0,1)$ 是**解析**软终止概率：

$$
\hat d_t=\sigma\!\left(\frac{\max\!\bigl(\lvert\Delta z_t\rvert/0.25,\ \lvert\Delta g_{z,t}\rvert/0.8\bigr)-1}{0.05}\right)
$$

$\Delta z_t$ 是参考 anchor 高度减根高度，$\Delta g_{z,t}$ 是参考与机器人 body-frame 重力 $z$ 分量之差；对单位四元数 $(w,x,y,z)$ 该分量是 $2(x^2+y^2)-1$（`reward.py:63-91`）。G1 上 anchor 就是 `pelvis`，也是 free joint 的根体，所以这个式子与环境侧 `bad_anchor_pos_z_only` / `bad_anchor_ori` 的阈值是对齐的。

三个"额外"的结构值得注意，它们都不是标准 PPO 有的：

1. **软终止是解析的、无参数的**：$\hat d_t$ 是 $\hat s_{t+1}$ 的可微函数，所以 $\partial\hat J/\partial\theta$ 里天然带一项"别让轨迹终止"的梯度——但只在阈值附近的过渡带里有效，饱和后梯度为 0（§6.5）；
2. **horizon 末端自举**：$\gamma^H S_H V_\phi(x_H,g_H,\xi)$，梯度会穿过**冻结的** critic 回到 actor，且 bootstrap 用的是 `value()`（在 $v_\max$ 处截断），不是 `value_raw()`；
3. **目标函数的每一项都可微**：奖励、FK、终止、critic、目标重锚定全部是 $\theta$ 的复合函数；只有噪声、参考帧、buffer 起点和 normalizer 统计量是常数。

默认 `policy_mode="actor-critic"`，$\gamma=0.99$ 且带 bootstrap。另一个官方模式 `policy_mode="bptt"`（`config.py:82-93`）把 $\gamma$ 换成 `bptt_gamma=1.0`、**去掉 bootstrap 和 critic**，目标就是 $H$ 步截断的未折扣回报；代码里 `trainer.py:837-839` 的 `bootstrap = zeros` 就是这一支。

### 2.2 单步的计算图

记 $\mathrm{aux}_t=(p_t,q_t)\in\mathbb{R}^{7}$ 是根位姿，$x_t\in\mathbb{R}^{68}$ 是 GenCoord 状态：

$$
x_t=\bigl[z_t,\ g_{b,t},\ v_{b,t},\ \omega_{b,t},\ q_{j,t},\ \dot q_{j,t}\bigr]
=\bigl[p_{z,t},\ R(q_t)^{\top}g_w,\ R(q_t)^{\top}v_{w,t},\ R(q_t)^{\top}\omega_{w,t},\ q_{j,t},\ \dot q_{j,t}\bigr]
$$

其中 $z$ 是根高度，$g_w=(0,0,-1)^{\top}$。世界模型：

$$
\Delta_t=f_\omega\bigl(\mathrm{norm}(x_t),\ \mathrm{norm}(\mathrm{proc}(a_t)),\ \xi\bigr)\in\mathbb{R}^{35},
\qquad
\mathrm{proc}(a)=a\odot s+q_\text{default}
$$

$\Delta_t=[\Delta v_b,\Delta\omega_b,\Delta\dot q_j]$ 是**加速度级增量**；$s$ 是每个关节的 action scale（`trainer.py:194-213`），$q_\text{default}$ 是默认关节角（mjlab 的 `JointPositionAction` 默认 `use_default_offset=True`）。积分层 `representation.py:168-217`：

$$
\begin{aligned}
v_b^{+}&=R(q^{+})^{\top}R(q)\,(v_b+\Delta v_b),\\
\omega_b^{+}&=R(q^{+})^{\top}R(q)\,(\omega_b+\Delta\omega_b),\\
g_b^{+}&=R(q^{+})^{\top}g_w,\\
q_j^{+}&=q_j+(\dot q_j+c\,\Delta\dot q_j)\,\Delta t,
\qquad
\dot q_j^{+}=\dot q_j+\Delta\dot q_j,\\
p^{+}&=p+R(q)\,(v_b+c\,\Delta v_b)\,\Delta t,\\
\delta_\omega&=\delta\bigl(R(q)(\omega_b+c\,\Delta\omega_b)\,\Delta t\bigr),
\qquad
q^{+}=\frac{\delta_\omega\otimes q}{\lVert\delta_\omega\otimes q\rVert},
\end{aligned}
$$

其中 $c=(d+1)/(2d)=5/8$（`decimation=4`，$\Delta t=0.02$）。$z^{+}=p^{+}_z$；$g_b^{+}$ 与 $v_b^{+},\omega_b^{+}$ 都是**导出量**，不是网络的直接输出——这一点在量雅可比时会制造近零奇异值（§6.5）。

单步的完整计算图：

$$
\begin{aligned}
o_t&=\phi\bigl(x_t,a_{t-1}\bigr) &&\text{proprio: } [g_b,\omega_b,q_j-q_\text{default},\dot q_j,a_{t-1}]\\
a_t&=\pi_\theta\bigl(o_{t-h+1:t},g_t\bigr) &&h=\texttt{history\_length}\\
\Delta_t&=f_\omega\bigl(\mathrm{norm}(x_t),\mathrm{norm}(\mathrm{proc}(a_t)),\xi\bigr)\\
(p_{t+1},q_{t+1},x_{t+1})&=\mathrm{Integrate}\bigl(p_t,q_t,x_t,\Delta_t\bigr) &&\text{GenCoord 半隐式积分}\\
s_{t+1}&=\mathrm{Reconstruct}\bigl(p_{t+1},q_{t+1},x_{t+1}\bigr) &&\text{拼回 }[p,q,q_j,v_w,\omega_w,\dot q_j]\\
\hat r_t&=\rho\bigl(\mathrm{FK}(s_{t+1}),a_t,a_{t-1};\bar s_t\bigr) &&\text{8 项跟踪奖励}\\
\hat d_t&=\sigma\bigl(\cdots(x_{t+1},\bar s_t)\bigr) &&\text{解析终止}\\
g_{t+1}&=\psi\bigl(\bar s_{t+1:t+1+(N-1)\cdot5},\,p_{t+1},q_{t+1}\bigr) &&N=10,\ \text{stride}=5
\end{aligned}
$$

`trainer.py:800-827` 是内层循环的逐行实现；`_imagine_step`（`trainer.py:703-750`）把 `动力学 → reconstruct → FK → 奖励 → 终止` 包成一个纯函数，便于 `torch.compile`。观测里的 `last_action` 列意味着 $o_{t+1}$ 是 $(x_{t+1},a_t)$ 的函数——这是一条**独立于** $\partial a_{t+1}/\partial x_{t+1}$ 的直连边，§2.3 会单独列出来。

### 2.3 反向递推（核心）

记 $z_t=(\mathrm{aux}_t,x_t)$ 是完整 latent 状态（$7+68=75$ 维），

$$
A_t=\frac{\partial z_{t+1}}{\partial z_t}\in\mathbb{R}^{75\times75},
\qquad
B_t=\frac{\partial z_{t+1}}{\partial a_t}\in\mathbb{R}^{75\times29}
$$

记 $\delta_t$ 为**从第 $t$ 步往后的回报**对 $z_t$ 的伴随，$\alpha_t=\partial\hat J/\partial a_t$ 为动作的总伴随。反向递推是：

$$
\delta_t=A_t^{\top}\delta_{t+1}+\Bigl(\frac{\partial a_t}{\partial z_t}\Bigr)^{\!\top}\alpha_t
$$

$$
\alpha_t=\frac{\partial \hat r_t}{\partial a_t}+\frac{\partial \hat r_{t+1}}{\partial a_t}+B_t^{\top}\delta_{t+1}+\Bigl(\frac{\partial a_{t+1}}{\partial a_t}\Bigr)^{\!\top}\alpha_{t+1}
$$

四项动作边分别是：**本步奖励的当前动作** $\partial\hat r_t/\partial a_t$、**下一步奖励把 $a_t$ 当 prev_action** $\partial\hat r_{t+1}/\partial a_t$、**动力学** $B_t^{\top}\delta_{t+1}$、**下一步观测的 last_action 列** $(\partial a_{t+1}/\partial a_t)^{\top}\alpha_{t+1}$。对 $t=H-1$ 取 $\hat r_H=0,\ \alpha_H=0$。

> 严格说，完整目标对 $z_t$ 的偏导还要加上第 $t-1$ 阶段奖励 $\hat r_{t-1}$ 和进入 $S_t$ 的 $\hat d_{t-1}$ 这两项"上一阶段直接项"；它们只影响状态伴随，不改变 $d\hat J/d\theta$（参数梯度只经 $\alpha_t$），autograd 会自动处理。这里不写出来，是为了让主通道更清楚。

参数梯度是每一步"动作通量"的累加：

$$
\frac{d\hat J}{d\theta}
=\sum_{t=0}^{H-1}\alpha_t^{\top}\frac{\partial a_t}{\partial\theta}
$$

**关键点**：$\delta_{t+1}$ 是总伴随，所以奖励 $\hat r_t$、终止 $\hat d_t$、下一步目标 $g_{t+1}$ 对 $z_{t+1}$ 的依赖都已经包含在 $\delta_{t+1}$ 里，而不是像旧版那样再单独加三项。旧版的终止头吃的是**当前**状态 $s_t$，所以那一项出现在 $\delta_t$；现在的解析终止吃 $\hat s_{t+1}$，它自然落在 $A_t^{\top}\delta_{t+1}$ 这条路径上。四个机制仍然可以分开看，但它们是**同一递推里不同位置的边**：

| 机制               | 在递推里的位置                                                                                                                   | 直觉                                                                    | 什么时候为零                           |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | -------------------------------------- |
| (1) 动力学         | $A_t^{\top}\delta_{t+1}$                                                                                                       | 这一步的状态偏移，会改变后面所有奖励、终止和目标                        | `detach` $f_\omega$ 输出时         |
| (2) actor 重新观测 | $(\partial a_t/\partial z_t)^{\top}\alpha_t$                                                                                   | 下一步的策略输入由这一步的状态合成                                      | 状态或观测从图上断开时                 |
| (3) 存活           | $\partial\hat d_t/\partial z_{t+1}$ 藏在 $\delta_{t+1}$ 里                                                                   | 失败概率打折未来回报                                                    | $\hat d$ 饱和（远低于/远高于阈值）时 |
| (4) 目标重锚定     | $\partial g_{t+1}/\partial z_{t+1}$ 藏在 $\delta_{t+1}$ 里                                                                   | 目标锚在新根位姿上，状态一变目标也变                                    | 冻结目标 / 目标不从状态算时            |
| (5) 动作直连       | $\partial\hat r_t/\partial a_t$、$\partial\hat r_{t+1}/\partial a_t$、$(\partial a_{t+1}/\partial a_t)^{\top}\alpha_{t+1}$ | 当前动作同时出现在本步奖励、下步奖励的 prev_action 和下步观测的最后一列 | 观测帧 detach / 奖励不看动作时         |

**(1) 是唯一让信用跨越一步以上的项**，它就是把 BPTT 和"单步 TD 反传"区分开的东西：$A_t$ 连乘 $H$ 次，等价于穿过一个 $H$ 层的、带四元数归一化和半隐式积分的残差 RNN。§6.4 的 `cut state`（切断 $f_\omega$ 输出）与 `one step`（切断 $f_\omega$ 的状态输入）两行就是量它。

### 2.4 各算子的雅可比长什么样

| 算子                  | 代码                          | 可微成分                                                            | 备注                                                                                                                                                   |
| --------------------- | ----------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 世界模型 $f_\omega$ | `networks.py:93-104`        | 对 $x_t$ 和 $a_t$ 都可微                                        | 输入 `LayerNorm → GELU`；输出 35 维增量；增量由积分层残差式累加                                                                                     |
| GenCoord 积分         | `representation.py:168-217` | 对 root pose / $v_b$ / $\omega_b$ / $q_j$ / $\dot q_j$ 可微 | 四元数左乘 + 归一化；$z,g_b$ 是导出量                                                                                                                |
| 可微 FK               | `kinematics.py:199-217`     | 对 root pose、joint pos/vel 可微                                    | 纯 `torch`，逐 level 批量前向；可选 `torch.compile`                                                                                                |
| 奖励 $\rho$         | `reward.py:158-251`         | 8 项全部可微                                                        | $\exp(-\lVert e\rVert^2/\sigma^2)$；四元数误差用 $\arccos$ 且 `clamp` 到 $1-10^{-7}$；`joint_limit` 是 hinge，在限位内梯度**恰好为 0** |
| 解析终止 $\hat d$   | `reward.py:63-91`           | sigmoid，可微                                                       | 过渡带内导数可达 $\sim 5$（每单位归一化误差）；带外饱和到 0/1                                                                                        |
| actor $\pi_\theta$  | `networks.py:186-192`       | `obs_norm`/`goal_norm` 是**仿射**，统计量本身是 buffer    | goal encoder 过 `tanh` 得到 latent；decoder 吃 latent + 历史帧                                                                                       |
| critic $V_\phi$     | `networks.py:194-209`       | 参数冻结，输入可微                                                  | `value_raw` 不截断；`value` 在 $v_\max$ 处截断，只有 bootstrap 用它                                                                              |
| normalizer            | `empirical_norm.py:43-64`   | 前向是仿射 $(x-\mu)/(\sigma+\epsilon)$                            | $\epsilon=10^{-2}$ 在根号外；`train()` 时才更新统计量                                                                                              |

奖励里两个细节值得单独说。

**相对 body 项是"yaw + 高度"对齐的。** 取 $\Delta q=\mathrm{yaw}(q_\text{anchor}\otimes q_\text{ref,anchor}^{-1})$、$\Delta p=[p^x_\text{anchor},p^y_\text{anchor},p^{\text{ref},z}_\text{anchor}]$，则

$$
\tilde p_i^\text{ref}=\Delta p+R(\Delta q)\bigl(p_i^\text{ref}-p_\text{anchor}^\text{ref}\bigr),
\qquad
\tilde q_i^\text{ref}=\Delta q\otimes q_i^\text{ref}
$$

再做 $\exp(-\lVert\tilde p_i^\text{ref}-p_i\rVert^2/\sigma^2)$ 和 $\exp(-\theta_i^2/\sigma^2)$，对 tracked bodies 取平均。梯度同时穿过 anchor 的位姿和每个 body 的 FK，两条路都不可省。

**`root_pos` / `root_ori` 用的是 anchor 而不是 root。** G1 上 anchor=`pelvis` 恰好是根体，所以这两个名字和实现一致；换机器人时如果 anchor 不是根体，它们就不是"根"奖励了（`reward.py:178-189`）。

### 2.5 梯度在哪里被切断

| 切断点                         | 机制                                                                                    | 后果                                                                                                          |
| ------------------------------ | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| 世界模型参数                   | `_set_requires_grad(self.world_model.parameters(), False)`（`trainer.py:771`）      | 参数张量 `.grad` 恒为 `None`（探针里 10 个，G1 上 14 个）；但**计算图仍然建立**，梯度仍穿过函数本身 |
| critic 参数                    | `trainer.py:772`                                                                      | 只有 bootstrap 用到它，参数不更新但输入可微                                                                   |
| 起点、context、prev_action     | 来自 `buffer`，`_policy_inputs` 在 captured update 外采样（`trainer.py:676-691`） | 整条轨迹的起点是常数                                                                                          |
| 初始历史帧                     | `_history_from_buffer`（`trainer.py:374-415`）                                      | 从 buffer 合成，含均匀噪声，但整体 detach                                                                     |
| 参考帧                         | `library.gather(...)` 返回 buffer                                                     | $\bar s_t$ 是常数，$\partial\bar s/\partial\theta=0$                                                      |
| 归一化统计量                   | `EmpiricalNorm` 用 `register_buffer`                                                | 均值/方差无梯度；它们在 `_collect` 里持续更新，等价于"梯度是对一个缓慢变化的函数求的"                       |
| 观测噪声                       | `add_proprio_noise`（`representation.py:239-250`）                                  | 均匀噪声用 `rand_like` 采样，并且**显式 `.detach()`**；只给输入点加扰动，不贡献梯度                 |
| chunk 边界                     | `policy_chunk_size` 把 batch 切成多块，逐块 `backward()` 累加                       | 每个 chunk 是**不同**的起始状态，本来就该互相独立；默认 4096 = batch，只有一块                          |
| `time_steps`                 | 整数加法（`trainer.py:812`）                                                          | 不可微，目标窗口的索引是常数                                                                                  |
| CUDA graph / `torch.compile` | `capture.py`、`trainer.py:271-296`                                                  | 不改变梯度语义；只影响显存和是否能 capture（固定形状、无 host sync）                                          |

**冻结 ≠ 断开**：`requires_grad_(False)` 只是不更新参数，图照样建、显存照样吃、梯度照样穿过。想真正省显存要 `detach` 状态——那就变成单步方法了，见 §6.2。

### 2.6 梯度落地：裁剪与步长

```python
torch.nn.utils.clip_grad_norm_(self.actor_params, cfg.grad_clip)      # 1.0
for p in self.actor_params:
    if p.grad is not None:
        p.grad.clamp_(-cfg.grad_clip_elementwise, cfg.grad_clip_elementwise)  # 0.1
for optimizer in self.actor_optimizers:
    optimizer.step()
```

（`trainer.py:854-859`）

两次裁剪是**串联**的，而且逐元素那个比全局范数那个激进得多：全局范数裁到 1 之后，单个分量的绝对值仍可达 1，再被 `clamp` 到 0.1。对形状"少数几个坐标特别大"的梯度，这一步会把更新方向掰向近似 $\mathrm{sign}(g)$。不过最终更新并不一定是纯 sign：

- 中间隐藏层 `Linear` 权重（每个 `nn.Sequential` 的首尾 `Linear` 除外）走 **Muon**（`build_optimizers`，`trainer.py:61-94`），它先做 Newton–Schulz 正交化再乘步长，裁剪后的梯度只影响方向，幅度会被重新归一；
- 其余参数（LayerNorm、首尾 `Linear`，含输出层）走 **Adam**，自带二阶矩归一，所以"被 clamp 量化过"这件事会部分被 Adam 抹平，但方向仍然被改写。

`bad_grads` 的语义与旧版不同：`trainer.py:896-907` 在**优化器 step 之后**统计非有限梯度的个数，只写日志（`policy/bad_grads`），**不会丢弃这次更新**。如果出现 NaN，参数已经被污染了——日志里的 `Bad gradients` 是事后报警，不是"这一步白跑"的保护。这一点和旧版"NaN 即弃"的行为相反，调试时要看 loss/objective 是否同步变成 NaN。

默认学习率是常数（`lr_decay_iters=0`，`config.py:116-119`），三个优化器都是 $2\times10^{-4}$；`_set_lr`（`trainer.py:1236-1257`）只在显式设置衰减时用 cosine。actor 的 Adam 用 betas $(0.9,0.95)$，world model / critic 用 $(0.9,0.999)$（`trainer.py:256-267`）。

---

## 3. 世界模型的梯度

`trainer.py:589-621`：

$$
\mathcal L_\text{wm}
=\frac1{k}\sum_{j=0}^{k-1}\ell\bigl(f_\omega(\hat x_j,\hat a_j,\xi),\,x_{j+1}\bigr),
\qquad
k=\texttt{wm\_window}-1=7,
\quad
\hat x_0=x_0,\ \ \hat x_{j+1}=f_\omega(\hat x_j,\hat a_j,\xi)
$$

注意 **7 步而不是 8 步**：一个 8 状态窗口只有 7 个转移，最后那个状态是标签。$\ell$ 是 Bryson 加权：

$$
\ell=\frac{\sum_g n_g\,\lambda_g\,\mathrm{MSE}_g}{\sum_g n_g},
\qquad
\lambda_g=\frac{1}{\sigma_g^2}
$$

| 分组          | $n_g$ | $\sigma_g$（nominal） | $\lambda_g$         | 占总系数的比例 |
| ------------- | ------- | ----------------------- | --------------------- | -------------- |
| `root_pos`  | 3       | 0.01 m                  | $10^4$              | 54.1%          |
| `root_ori`  | 9       | 0.02 rad                | $2.5\times10^3$     | 40.6%          |
| `joint_pos` | 29      | 0.1 rad                 | $10^2$              | 5.2%           |
| `joint_vel` | 29      | 3.14 rad/s              | $1.01\times10^{-1}$ | 0.005%         |

（G1，$\sum_g n_g=70$；比例是 $\lambda_g n_g/\sum_g n_g$。）

四个细节决定了它的梯度形态：

1. **自回归**：第 $j$ 步的输入是**上一步的预测**而不是真值（只有标签是真值），所以梯度沿 7 步回传 7 次，和策略那一路是同一类 BPTT，只是短得多。
2. **loss 的绝大部分预算在根位姿上**。`root_pos + root_ori` 合计约 95% 的系数；`joint_vel` 的 nominal 是 3.14 rad/s，归一化后的系数只有约 $4.2\times10^{-2}$（占四项总系数的 0.005%）。这不是笔误，是官方 Bryson 配置的直接结果——它意味着关节速度的拟合误差几乎不被惩罚，而奖励里的 `body_lin_vel`/`body_ang_vel` 和动作通道都依赖它。调试"速度跟踪差"时不要只看总 loss。
3. **姿态项用旋转矩阵而不是四元数差**：`loss_blocks` 把 $R$ 乘 $\sqrt{1/2}$ 再 MSE，于是该组的平方误差约等于 $\theta^2$（$\theta$ 是测地角），nominal 0.02 可以直接读成 0.02 rad；$q$ 与 $-q$ 自动同损、同梯度，不需要旧版那个 $\mathrm{sign}(q_1\cdot q_2)$ 技巧。
4. **没有 reward / observation / termination 头**。旧版的世界模型同时预测奖励、观测和终止；现在只预测状态增量。奖励是可微的代码、观测由 `reconstruct` 合成、终止是解析式，所以这三项不会给 $f_\omega$ 贡献任何梯度。

训练细节：`_wm_loss_fn` 默认 `torch.compile`（`config.py:139-140`），整个 update（zero_grad → backward → clip 1.0 → 两个优化器 step）默认被 `CapturedUpdate` 包成一张 CUDA graph（`capture.py`）。normalizer 的统计量**不在这一步更新**——它们在 `_collect` 里每个模拟步调用 `world_model.update_normalizers(rep, noisy_action)`（`trainer.py:476-478`），`EmpiricalNorm.update` 在 `eval()` 下是 no-op。

---

## 4. Critic 的梯度

`trainer.py:910-963`。目标在 `torch.no_grad()` 里算：

$$
G_t=\hat r_t+\gamma\bigl(1-\hat d_t\bigr)\Bigl[(1-\lambda)V_\phi^{\text{raw}}(x_{t+1},g_{t+1},\xi)+\lambda G_{t+1}\Bigr],
\qquad
G_H=V_\phi^{\text{raw}}(x_H,g_H,\xi)
$$

然后最小化 $\bigl(V_\phi^{\text{raw}}(\hat x_t,g_t,\xi)-G_t\bigr)^2$，其中 $G_t$ 最后统一 `clamp(max=v_max)`（$v_\max=r_\max/(1-\gamma)=0.1/0.01=10$）：

$$
G_t\leftarrow\min\bigl(G_t,v_\max\bigr)
$$

三个容易看错的点：

1. **递归里用的是 raw value，只有目标被 clamp**。代码 `trainer.py:924-936` 先算未截断的 `value_raw`，沿 $t=H-1\ldots0$ 递推，最后才 `targets = [target.clamp(max=v_max)]`。actor 的 bootstrap 却用 `value()`（截断版）——这是官方实现的不对称，不要"顺手统一"。
2. **回归也是 raw value**。critic 的 loss 没有 clamp，截断只作用于 target；所以 $V$ 可以短暂超过 $v_\max$，target 不会。
3. **critic 的输入不归一化**。`value_raw` 直接 `cat([rep_state, wm_goal, context])`（`networks.py:203-204`），68+670+33=771 维；actor 的 `obs_norm`/`goal_norm` 不作用于 critic。

所以 critic 的梯度**只从 value 头自己流回来**：$\hat r_t,\hat d_t,G_t$ 全是 detach 过的常数。回归在 $\hat x_t$ 上做 5 个 epoch × 4 个 minibatch（`critic_epochs=5`, `critic_minibatches=4`），每个 minibatch 单独 `backward` + `clip_grad_norm_(1.0)` + step（`trainer.py:947-962`）；想象状态在 actor 更新后逐个 `.detach()` 存下来（`trainer.py:848-852`），复用同一批状态做 critic 回归，但不能把策略的图带过来（否则显存翻倍且梯度串味）。

---

## 5. 数据采集阶段没有梯度

`_collect` 整个函数挂着 `@torch.no_grad()`（`trainer.py:451-557`）：动作、奖励都只写进 buffer 和日志。**注意现在是"两份奖励代码"而不是"一份代码两种身份"**：

- 采集时奖励来自 `env.step()` 的 mjlab `RewardManager`（`trainer.py:484`），按 mjlab 的 tracking 奖励函数计算；
- 想象时奖励来自 `TrackingReward`（`reward.py`），是可微的纯 torch 实现。

两者按设计逐项对齐（`env_cfgs.py:174-213` 与 `reward.py:42-60`）：

| 项               | 环境侧（mjlab）                                   | 可微侧（`reward.py`） | 备注                                                                       |
| ---------------- | ------------------------------------------------- | ----------------------- | -------------------------------------------------------------------------- |
| `root_pos`     | `motion_global_anchor_position_error_exp`       | `root_pos_term`       | anchor=`pelvis`=根体；环境用世界坐标，可微侧用 env-local，差一个常数原点 |
| `root_ori`     | `motion_global_anchor_orientation_error_exp`    | `root_ori_term`       | 都是 $\theta^2$，`acos` 的输入 `clamp` 到 $1-10^{-7}$              |
| `body_pos`     | `motion_relative_body_position_error_exp`       | `body_pos_term`       | 都是 "yaw + 参考高度" 对齐的相对坐标                                       |
| `body_ori`     | `motion_relative_body_orientation_error_exp`    | `body_ori_term`       | 同上                                                                       |
| `body_lin_vel` | `motion_global_body_linear_velocity_error_exp`  | `body_lin_vel_term`   | FK 输出的世界系 body 速度                                                  |
| `body_ang_vel` | `motion_global_body_angular_velocity_error_exp` | `body_ang_vel_term`   | 同上                                                                       |
| `action_rate`  | `action_rate_l2`                                | `action_rate`         | 都是 $\sum_j(a_j-a_{j-1})^2$，作用在 raw action 上                       |
| `joint_limit`  | `joint_pos_limits`                              | `joint_limit`         | 都是软限位外的 hinge 和                                                    |

两边都由 `dt` 缩放：mjlab `RewardManager` 默认 `scale_by_dt=True`，`reward.py` 显式乘 `cfg.dt`。权重和 std 在 `env_cfgs.py` 与 `TrackingRewardCfg` 里各写一遍——**改一边必须改另一边**，否则采集奖励和想象奖励会静默错位。这是这套"两份实现"设计最大的维护风险。

采集阶段同时更新四组统计量（都在 `no_grad` 下）：

- actor 的 `obs_norm` / `goal_norm`（`trainer.py:467`，用最新一帧观测和当前 goal）；
- world model 的 `rep_norm` / `action_norm`（`trainer.py:476-478`，用 rep 和**实际执行的带噪动作**）。

动作噪声是各向同性的高斯 $\epsilon\sim\mathcal N(0,0.1^2)$，加在 raw action 上（`trainer.py:469-472`），写进 buffer 的是带噪动作；它没有重参数化，也不参与任何梯度。

环境侧 proprio 观测组的 `enable_corruption=False`、`history_length=1`（`env_cfgs.py:123-130`），历史环由 trainer 自己维护：采集时每一帧用 `add_proprio_noise` 加均匀噪声，想象时用 `_sensor_from_rep` 从 rep 合成再加同样的噪声。两处噪声都是 `rand_like` + `detach`，只改变输入点。

> **一个容易忽略的不一致**：环境侧的 `joint_pos` 观测用 `joint_pos_rel(..., biased=True)`，即**带编码器偏置**的关节角；想象里的 `_sensor_from_rep` 用 rep 的 `q_j - q_default`，**不带偏置**。偏置本身在 $\xi$ 的 `encoder_bias` 列里（量级 ±0.01 rad），所以世界模型原则上可以补偿，但 actor 看到的输入在采集和想象之间确实差了一个 ±0.01 rad 的系统偏移。如果要严格一致，需要在 `_sensor_from_rep` 里加上 `context_encoder_bias(ξ)`（`state.py:231-233`）。这只影响观测构造，不影响本文讨论的梯度路径（偏置对状态是常数）。

---

## 6. 实测：梯度到底走了哪条路

### 6.1 探针怎么做的

[`scratch/grad_probe.py`](../scratch/grad_probe.py) 用 `mjlab` 之外的纯 `torch` + `mujoco` 拼一条 3 刚体 2 关节的链（`torso → thigh → shin`），然后**逐行复刻** `trainer.py:763-891` 的内层循环：同样的 `GenCoordRepresentation` / `WorldModel` / `ActorCritic` / `TrackingReward` / `soft_termination_prob` / `GoalFeatures`，同样的 8 项奖励权重、同样的存活加权和 bootstrap。规模：$B=64$、$H=16$、$\gamma=0.99$、`history=10`、`goal=10×5`、动作 scale $0.4$。

两个为了可读性做的控制：

1. **关掉观测噪声**。训练里 `add_proprio_noise` 每步都开；探针关掉它，才能逐路径做可复现的消融。噪声本身不贡献梯度（§2.5），只改变输入点。
2. **把三个网络的输出层都乘 0.1**（`--model-scale/--actor-scale/--critic-scale`）。随机初始化的 $f_\omega$ 每步预测的增量可能很大，16 步内就把状态推出终止带，后半段梯度会被存活权重压成 0；随机 critic 的输入雅可比也会压过奖励项。缩输出层相当于"接近恒等、接近收敛"的初始化，才能让各条路径同时活着。**这只改变量级，不改变图的连通性**；下面的比例用于看结构，不是训练后期的真实权重。

然后做反事实消融：改一处、重新建图、只算 $\lVert\nabla_\theta L\rVert$ 和它与基线的余弦相似度。

> **重要前提**：世界模型的参数是**随机初始化**的（没训练），actor 也是。所以下面这些数字说明的是"路径存在性与相对权重"，**不是** G1 训练到后期的真实比例；随着 $f_\omega$ 变准、$\pi_\theta$ 变尖锐，比例会移动。§6.5 用真实 checkpoint 单独量了动作雅可比。

### 6.2 结果（两个随机种子）

奖励侧消融的基线是"完整奖励、无 bootstrap"（范数为种子 0 / 种子 1）：

| 变体                                                 | $\lVert\nabla\rVert$ / 奖励基线 | 余弦（种子 0 / 1） | 读法                                                                 |
| ---------------------------------------------------- | --------------------------------- | ------------------ | -------------------------------------------------------------------- |
| 完整奖励（无 bootstrap）                             | 100% / 100%                       | 1.000 / 1.000      | 基线（$\lVert g\rVert=4.84\times10^{-2}$ / $1.53\times10^{-1}$） |
| 切断状态路径（`detach` $f_\omega$ 输出）         | **3.9% / 0.9%**             | −0.320 / +0.983   | 只剩 action_rate + last_action 反馈（量级很小）                      |
| 只保留一步动力学（`detach` $f_\omega$ 状态输入） | **13.8% / 9.6%**            | −0.822 / +0.994   | 去掉多步递归                                                         |
| 切断观测反馈（`history` 帧 detach）                | 100.2% / 100.4%                   | +1.000 / +1.000    | 反馈路径很弱                                                         |
| 去掉存活权重（$S_t\equiv1$）                       | 99.8% / 100.0%                    | +1.000 / +1.000    | 标称起点 $\hat d\approx3\times10^{-5}$                             |
| 目标不重锚定（固定在 $t=0$）                       | 99.3% / 99.9%                     | +0.995 / +0.996    | 近恒等模型几乎不动                                                   |
| 去掉 action_rate 项                                  | 101.3% / 99.2%                    | +0.999 / +1.000    | 影响很小                                                             |
| 只剩 action_rate 项                                  | 3.9% / 0.9%                       | −0.320 / +0.983   | 与状态路径几乎不重叠                                                 |
| 只剩 body_pos 项                                     | 95.0% / 5.1%                      | +0.961 / −0.913   | **单项奖励不能代表总方向**                                     |
| 只剩 body_lin_vel 项                                 | 55.9% / 142.1%                    | +0.496 / +0.982    | 同上，种子间摆动大                                                   |

单项奖励的完整表（相对奖励基线；种子 0 / 种子 1）：

| 奖励项           | 种子 0 | 种子 1 | 余弦 0 / 1        |
| ---------------- | ------ | ------ | ----------------- |
| `root_pos`     | 16.7%  | 21.4%  | −0.218 / +0.982  |
| `root_ori`     | 57.5%  | 1.1%   | −0.545 / −0.532 |
| `body_pos`     | 95.0%  | 5.1%   | +0.961 / −0.913  |
| `body_ori`     | 50.7%  | 41.0%  | +0.775 / −0.878  |
| `body_lin_vel` | 55.9%  | 142.1% | +0.496 / +0.982   |
| `body_ang_vel` | 44.8%  | 24.4%  | −0.493 / −0.828 |
| `action_rate`  | 3.9%   | 0.9%   | −0.320 / +0.983  |
| `joint_limit`  | 0%     | 0%     | —                |

`joint_limit` 恰好 0 不是 bug：随机策略没有把关节推出软限位，hinge 在限位内梯度严格为零（§2.4）。

**两个种子下最稳的两条结论**：

- **约 96%–99% 的奖励梯度范数经由状态路径**（切断 $f_\omega$ 输出后只剩 0.9%–3.9%，且方向几乎不相关/甚至反向）——BPTT 不是锦上添花，它就是主信号；
- **多步递归贡献约 86%–90%**（只留一步动力学只剩 9.6%–13.8%，方向也显著改变，余弦 −0.82 / +0.99）——"把世界模型当单步转移用"会丢掉绝大部分信用分配。

其余几条要带着种子差异读：

- **观测反馈很弱**：`cut obs` 在两个种子里都约 100%。结构上那条边存在（`last_action` 列），但随机 actor 还没有学会利用历史；训练后期它会变重，不能用这个比例外推。
- **目标重锚定在"近恒等"rollout 里可忽略**（99.3%–99.9%）。它的大小取决于状态一步移动多少、以及 actor 多依赖 goal；真实训练里状态移动大，这一项会显著变大。
- **单项奖励不能代表总方向**：`body_pos` 单独在一个种子里是 95%、另一个只有 5.1%，余弦甚至变号；`root_ori` 单独只有 1%–58%、余弦为负。用单项奖励做调试代理要小心——它能对上量级，但对不上方向。

### 6.3 梯度沿轨迹怎么衰减

![gradient probe](assets/gradient_flow_probe.png)

左图是 $\lVert\partial L/\partial z_t\rVert$ 沿想象轨迹的分布（种子 0）：起点 $0.125$ → 第 1 步峰值 $0.246$ → 第 16 步 $0.025$，**每步约 $\times0.86$**。

把它拆开看：

- 折扣 $\gamma=0.99$ 只给出 $\times0.99$ 的名义衰减；标称起点的 $\hat d\approx3\times10^{-5}$，存活权重几乎不衰减；
- 剩下的 $\times0.87$ 来自**伴随方向上的收缩**与"越靠近起点、剩余的未来奖励越少"的叠加。注意 $\sigma_{\max}(J_\text{rep})\approx1.07$ 大于 1，但最大奇异方向不是伴随所在的方向；单看 $\sigma_{\max}$ 会误判"梯度在放大"。
- 起点（$t=0$）比第 1 步小，是因为 $\delta_0$ 没有"上一步奖励"的直接注入，峰值落在 $t=1$；讨论衰减要从峰值之后看，不要从 $t=0$ 开始算。

中图是"只有第 $t$ 步奖励进目标"时的 $\lVert\nabla_\theta\gamma^t r_t\rVert$（绝对范数；按"占逐步梯度范数之和的份额"看，种子 0 从 $t=0$ 的 3.7% 升到 $t=15$ 的 14.4%）。这**不是**说越远的奖励越重要，而是说：越往后，想象状态离参考越远、$r_t$ 的斜率越大，单步奖励对参数的局部灵敏度越高；同时折扣和存活权重在往回乘。两类量不能直接相乘或相加——一个量的是"目标对状态的伴随"，一个量的是"单步奖励对参数的梯度"。

一句话：这条 BPTT 链在"接近恒等"的世界模型上衰减得很慢（$\times0.86$/步），真实训练中 $A_t$ 会偏离恒等，可能放大也可能收缩——这正是需要梯度裁剪的原因。

### 6.4 存活权重与 bootstrap：只在需要时出现

标称起点下 $\hat d$ 是 $3\times10^{-5}$ 量级，解析终止基本饱和在 0，`no survival` 与完整奖励的差在测量噪声内（99.8% / 100.0%）。这不是"存活项没用"，而是**它只在失败带附近才打开**。把起点根高度压低 0.2375 m（阈值的 95%，正好在过渡带里），同一个探针换个起点：

| 变体                                 | 种子 0：$\lVert\nabla\rVert$ / 完整 | 种子 1：$\lVert\nabla\rVert$ / 完整 | 余弦 0 / 1      |
| ------------------------------------ | ------------------------------------- | ------------------------------------- | --------------- |
| 完整目标                             | 100%                                  | 100%                                  | 1.000 / 1.000   |
| 去掉存活权重（$S_t\equiv1$）       | **50.5%**                       | **651.5%**                      | +0.968 / +0.677 |
| 去掉 bootstrap                       | 94.0%                                 | 100.0%                                | +1.000 / +1.000 |
| 只要即时奖励（无存活、无 bootstrap） | 39.4%                                 | 538.7%                                | +0.969 / +0.714 |

$\hat d_t$ 沿轨迹的走向本身就很说明问题：种子 0 从 0.26 **衰减到 0**（世界模型把状态拉回参考附近），种子 1 从 0.27 **涨到 0.89**（越走越远）。同一个阈值、同一个起点偏移，两个种子的存活轨迹方向相反，所以存活权重对梯度范数的影响也从 $0.5\times$ 摆到 $6.5\times$。**这不是"存活权重是一个温和的尺度旋钮"**——解析 sigmoid 在过渡带里的导数很大，它更像一个开关：状态在带外时它什么也不做，进带之后它会强烈地重新加权整条轨迹。

bootstrap 的独立梯度（标称起点，`full - reward_only`）同样不能外推：种子 0 的范数约 $4.9\times10^{-2}$，与奖励梯度近乎反向（余弦 $-0.9$ 量级）；种子 1 约 $4.1\times10^{-2}$，与奖励梯度同向。随机 critic 的 value 头把梯度方向带偏是预期内的——这正是 critic 要单独拟合的原因。真实训练里 critic 每轮都在变，这个比例没有稳定值；想知道你自己的 checkpoint 上 bootstrap 占多少，用 `wm_gain_probe.py` 或直接对 `value()` 做一次前向/反向。

### 6.5 真实 checkpoint 上，这座"桥"有多宽

上面是玩具机器人 + 随机初始化的模型。用真实 checkpoint 再量一次（`scratch/wm_gain_probe.py`，`logs/g1_lafan_align/2026-11-12_09-55-52/`，G1 的 68 维 rep / 29 维动作，iteration 1508，约 6.2M env steps）：

- 冻结后**参数梯度严格为 0**：14 个参数张量全部 `requires_grad=False`；
- 可通的通道只有动作雅可比与状态雅可比：

$$
J_a=\frac{\partial x_{t+1}}{\partial a_t}\in\mathbb{R}^{68\times29},
\qquad
J_s=\frac{\partial x_{t+1}}{\partial x_t}\in\mathbb{R}^{68\times68}
$$

把 rep 的每一维按 checkpoint 里的 `rep_norm` std 归一化、动作按 `action_norm` std（处理后的关节目标）归一化，奇异值就是"一个标准差的输入能引起多少个标准差的状态变化"：

| 量（归一化）                                    | 值                           |
| ----------------------------------------------- | ---------------------------- |
| $\lVert J_a\rVert_F$                          | 7.47                         |
| $\sigma_{\max}(J_a)$（最坏方向）              | 5.91                         |
| $\sigma_{\text{median}}(J_a)$（典型方向）     | 0.375                        |
| $\sigma_{\min}(J_a)$（最好方向）              | 0.018                        |
| $\lVert J_s\rVert_F$                          | 20.12                        |
| $\sigma_{\max}(J_s)$ / $\sigma_{\min}(J_s)$ | 11.88 / $1.0\times10^{-4}$ |
| $\lVert J_s-I\rVert_F$（raw）                 | 79.41                        |

分块看（$J_a$ 的行块 RMS，归一化）：

| 状态块 | $z$ | $g_b$ | $v_b$ | $\omega_b$    | $q_j$ | $\dot q_j$    |
| ------ | ----- | ------- | ------- | --------------- | ------- | --------------- |
| RMS    | 0.005 | 0.016   | 0.250   | **2.655** | 0.045   | **1.089** |

多步连乘（同一个样本，$\partial x_t/\partial a_0$ 的 $\sigma_{\max}$ / RMS，归一化）：

| $t$             | 1    | 2    | 3    | 4    | 5    | 6    |
| ----------------- | ---- | ---- | ---- | ---- | ---- | ---- |
| $\sigma_{\max}$ | 8.43 | 3.71 | 3.00 | 2.62 | 2.17 | 1.70 |
| RMS（典型方向）   | 2.03 | 1.22 | 0.86 | 0.73 | 0.63 | 0.50 |

四个可以直接读出来的结论：

1. **桥不是 1，也不是 0，而是一个各向异性的矩阵**。典型方向 $0.375\times$，最坏方向 $5.9\times$，最好方向 $0.018\times$——梯度穿过它时按方向被放大或压扁，这也解释了为什么单看"梯度范数"会不稳定。
2. **灵敏度几乎全在角速度和关节速度上**（$\omega_b$ 2.66、$\dot q_j$ 1.09），根位置/重力方向几乎不动（0.005/0.016）。物理上正确：动作是关节目标角，一步之内先变的是 $\dot q$，位置要积分很多步才动——实测 $\partial q_j'/\partial a$ 的对角均值是 $0.0057$ /步，$\partial\dot q_j'/\partial a$ 是 $0.459$。
3. **$J_s$ 有近零奇异值**（$1.0\times10^{-4}$）。这不是数值问题：$z$ 和 $g_b$ 是积分后重新导出的量，`apply_prediction` 不把它们当输入，它们只通过网络的预测间接影响下一步。所以 $J_s$ 天然不满秩，不要用它的条件数做"梯度爆炸"的判据。
4. **多步连乘先放大、后收缩**：$\sigma_{\max}$ 从 8.4 掉到 1.7，RMS 从 2.0 掉到 0.50。和 §6.3 的伴随衰减不是一回事：这里量的是纯传输矩阵的连乘，没有每步注入的新奖励；两者不可相乘。

> **说明**：这是早期 checkpoint（1.5k iterations，约 6.2M env steps），不是收敛模型；数值只说明"这座桥已经各向异性，且角速度/关节速度是主通道"，不代表 1M iteration 的最终比例。`--compare` 可以传第二个 run 目录做对比；状态样本是按 checkpoint 的 `rep_norm` **逐维独立**采的（没有维间相关性），所以是"典型尺度"的近似，不是真实 on-policy 状态分布。

### 6.6 怎么读这些数

1. **主轴是状态，不是动作**。把状态路径切断，奖励梯度立刻掉到 1%–4%，并且常常反向。
2. **必须多步**。只保留一步动力学只剩 10%–14% 的范数，方向也明显改变（余弦 −0.82 / +0.99）。
3. **存活权重是开关，不是旋钮**。标称状态下它完全不动；进入失败带后，$\hat d$ 的导数很大，去掉它会让梯度范数变化 $0.5\times$–$6.5\times$，方向也改变。
4. **bootstrap 的方向由 critic 质量决定**。随机 critic 下它可以从同向变成近乎反向；不要用一次随机初始化的测量去推断训练后期。
5. **单项奖励不代表总方向**。`body_pos` 单独在两个种子里是 95% vs 5%，余弦 +0.96 vs −0.91；`root_ori` 的余弦一直为负。用单项奖励做调试代理要小心。
6. **真实模型上通道是各向异性的**。$\omega_b$ 和 $\dot q_j$ 最敏感，根位姿几乎不动；$J_s$ 天然不满秩，别拿它的条件数吓自己。

---

## 7. 几个容易踩的坑

1. **冻结 ≠ 断开**。`requires_grad_(False)` 只是不更新参数，图照样建、显存照样吃、梯度照样穿过。想真正省显存要 `detach` 状态（那就变成单步方法了，见 §6.2）。
2. **裁剪顺序**：`clip_grad_norm_` 之后还有逐元素 `clamp(±0.1)`，后者更激进；调 `grad_clip` 时别只看全局范数。两个裁剪都只作用于**非 None** 的梯度。
3. **NaN 不再被丢弃**。旧版在 `bad_grads != 0` 时丢弃整次更新；现在 `policy/bad_grads` 是 step 之后的事后统计（`trainer.py:896-907`）。真出现 NaN 时参数已经被污染，看 objective/loss 是否同步 NaN，不要只看这个计数。
4. **`chunk` 不是时间截断**：`policy_chunk_size` 切的是 batch，不是 horizon；BPTT 的深度始终是 `cfg.horizon=32`，chunk 只是显存手段。
5. **解析终止不是"软惩罚"**。它在阈值外饱和到 0/1，梯度为 0；只有在过渡带里才有梯度，而且导数很大（§6.4）。想调它，调的是阈值和 `termination_softness`，不是"给它一个权重"。
6. **观测噪声是 detach 的**。`add_proprio_noise` 的噪声没有重参数化，只改变输入点；不要指望通过它学噪声尺度。
7. **normalizer 统计量在更新阶段是冻结的，但在采集阶段一直在动**。同一份 batch 的目标函数实际上是对"统计量缓慢漂移的函数"求的梯度；训练早期统计量变化快时，梯度的解释力会下降。
8. **环境奖励和可微奖励是两份代码**。权重、std、`dt` 缩放、anchor 语义必须逐项对齐（§5）；改一边忘另一边，训练不会报错，只会静默优化错的目标。
9. **编码器偏置的观测不一致**：采集用 `joint_pos_rel(biased=True)`，想象用 `_sensor_from_rep`（无偏置）。量级 ±0.01 rad，但系统存在；要严格一致就在 `_sensor_from_rep` 里加 `context_encoder_bias(ξ)`。
10. **`policy_mode="bptt"` 会改三件事**：$\gamma\to1.0$、去掉 bootstrap、不训练 critic（`trainer.py:834-839`、`config.py:82-93`）。不要在 bptt 模式下期待 critic 的日志有意义。
11. **`rep_state` actor 是单帧的**（`history_length=1`），而且不可导出 ONNX；默认的 `proprio` 才是可部署的 10 帧历史。
12. **CUDA graph 要求固定形状、无 host sync**（`capture.py` 的 docstring）。在 captured update 里加 `.item()`、`if tensor.any():` 或动态 shape 会直接 capture 失败；`capture.py` 在 warmup 之后 capture 一次，之后每次调用 replay 同一张图；参数/buffer 地址不能移动。
13. **`compile=True` 才会预热 FK**（`_precompile_kinematics`，`trainer.py:968-996`）；`compile=False` 时 FK 是 eager，梯度一样，只是显存/速度不同。

---

## 8. 复现

```bash
conda activate tfbot_rl
cd /home/zy0028/mjlab_project/supermimic-mjlab

# 1) 玩具机器人上的路径消融（CPU，约 1 分钟）
PYTHONPATH=src python scratch/grad_probe.py \
    --batch 64 --horizon 16 --plot docs/assets/gradient_flow_probe.png

# 2) 第二个种子
PYTHONPATH=src python scratch/grad_probe.py \
    --seed 1 --json-out scratch/grad_probe_seed1.json

# 3) 真实 checkpoint 上的动作/状态雅可比（CPU，约 1 分钟）
PYTHONPATH=src python scratch/wm_gain_probe.py \
    --ckpt logs/g1_lafan_align/2026-11-12_09-55-52
```

输出：控制台报告 + `scratch/grad_probe.json` / `scratch/grad_probe_seed1.json` / `scratch/wm_gain_probe.json` + 上图。

> `scratch/` 在 `.gitignore` 里；这两个脚本是本地复现工具，不随仓库分发。要长期保留，可以把它们移到 `docs/probes/` 或 `scripts/`。checkpoint 路径同理，`logs/` 也是本地目录。

`grad_probe.py` 的关键开关（都有默认值，直接跑即可）：

| 开关                            | 默认      | 作用                                                                 |
| ------------------------------- | --------- | -------------------------------------------------------------------- |
| `--model-scale`               | 0.1       | $f_\omega$ 输出层缩放；1.0 = 原始随机初始化（16 步内会漂出终止带） |
| `--actor-scale`               | 0.1       | actor 输出层缩放；让 action_rate 不压过奖励                          |
| `--critic-scale`              | 0.1       | critic 输出层缩放；让 bootstrap 与奖励量级可比                       |
| `--ref-speed` / `--ref-amp` | 0.5 / 0.5 | 参考轨迹的根速度（m/s）与关节幅度（rad）                             |
| `--failure-offset`            | 0.2375    | 近失败起点的根高度偏移（m），0.95×0.25                              |
| `--history-len`               | 10        | actor 历史帧数（与 `config.history_length` 一致）                  |

`wm_gain_probe.py` 的 `--dt/--decimation` 用于重建 `GenCoordRepresentation` 的积分（checkpoint 的 `cfg` 里没有这两个字段），默认 0.02 / 4；换机器人或改控制频率时要一起改。

---

## 附录 A：状态 / 上下文布局与两个易错点

### A.1 列顺序

- 完整模拟状态（`state.py:255-269`、`features.py:90-102`）：
  $$
  s=[p(3),q(4),q_j(J),v_w(3),\omega_w(3),\dot q_j(J)]\in\mathbb{R}^{13+2J}
  $$

  G1 是 71 维。
- GenCoord rep（`representation.py:156-163`）：
  $$
  x=[z(1),g_b(3),v_b(3),\omega_b(3),q_j(J),\dot q_j(J)]\in\mathbb{R}^{10+2J}
  $$

  G1 是 68 维；aux 是 $[p(3),q(4)]$。
- 预测（`representation.py:105-113`、`apply_prediction`）：$[\Delta v_b(3),\Delta\omega_b(3),\Delta\dot q_j(J)]$，G1 是 35 维。
- context $\xi$（`state.py:131-166`）：$[\text{foot\_friction}(1),\text{torso\_com}(3),\text{encoder\_bias}(J)]$，按 DR 范围归一化；G1 是 33 维。
- proprio 观测（`features.py:20-23`、`trainer.py:335-348`）：$[g_b(3),\omega_b(3),q_j-q_\text{default}(J),\dot q_j(J),a_{t-1}(J)]$，G1 是 93 维。
- 目标（`features.py:44-87`）：10 帧 × stride 5，每帧 67 个数（绝对 $q_j$、$\dot q_j$、root-relative anchor 位置、6D anchor 朝向）；actor 640 维（不含位置），world model / critic 670 维。

### A.2 旧的 context 切片错位已修复

旧版文档附录里提到的 `context[:, 2 : 2 + J]` 已经不存在了：context 布局改成官方的 `[friction, com, bias]` 后，取 bias 的唯一入口是 `context_encoder_bias`（`state.py:231-233`）：

```python
def context_encoder_bias(context, num_joints):
    return context[..., 4 : 4 + num_joints]
```

`trainer.py`、`play.py`、`evaluate.py`、`export/rollout_mjlab.py` 里都不再手写切片。如果你在旧分支上看到 `2 : 2 + J`，那是 schema v1 的布局，不能和当前 checkpoint 混用。

### A.3 还剩下的一个观测不一致

见 §5 末尾：采集时 actor 看到**带编码器偏置**的关节角，想象时 `_sensor_from_rep` **不带**。偏置也在 $\xi$ 里，所以世界模型能补偿；但 actor 的输入分布确实差了一个 ±0.01 rad 的系统偏移。要严格一致，在 `_sensor_from_rep` 里加上 `context_encoder_bias(ξ)` 即可。这只影响观测构造，不影响本文讨论的梯度路径。
