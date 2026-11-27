# PPO vs. BPTT：两种策略梯度估计的完整对比

> **配套**：与 [paper_reading_zh.md](paper_reading_zh.md) 配套阅读——那篇是论文精读，这篇只谈「梯度是怎么来的」；实现层面的逐算子拆解见 [gradient_flow_zh.md](gradient_flow_zh.md)。
>
> **范围**：本文对比「**常规 model-free PPO**」与「**在学到的可微世界模型上做 BPTT**」这两种策略改进方式，以 SuperMimic（arXiv:2610.28480）和 SHAC / Dreamer / PPO-WM 为参照。**本仓库只实现 BPTT/actor-critic 一侧**（`policy_mode="actor-critic"` 或 `"bptt"`），没有 PPO baseline；文中的 PPO 代码与数字用于对照，不是本仓库的实测。
>
> **当前实现的默认值**（GenCoord / schema v2）：$H=32$、$\gamma=0.99$、GAE $\lambda=0.95$、world model 窗口 $k=8$（评 7 个转移）、actor 观测是 93 维 proprio 的 10 帧历史、目标 640/670 维、解析软终止、Muon + Adam、常数学习率 $2\times10^{-4}$。完整清单见 §8.4。
>
> **数学约定**：行内 `$...$`、行间 `$$...$$`，符号与 SuperMimic 论文一致（$\hat{s}_t$ / $\hat{r}_t$ 表示世界模型或想象里的量）。带 💡 的是我的分析或工程经验，不是论文原文。

---

## 0. 一句话

|          | PPO                                        | BPTT                                                   |
| -------- | ------------------------------------------ | ------------------------------------------------------ |
| 本质     | 用**采样到的动作**的似然比给回报加权 | 用**回报对动作的解析导数**穿过动力学反传         |
| 一句话   | 「这个动作比平均好多少？那就让它更常出现」 | 「如果当时这个动作大一点，之后每一步的回报会怎么变？」 |
| 梯度来源 | score function（REINFORCE 家族）           | pathwise derivative（重参数化家族）                    |
| 需要     | 环境可采样                                 | 动力学可微（或可学一个 surrogate）                     |
| 本仓库   | 未实现                                     | 已实现（actor-critic 默认，bptt 可选）                 |

两者估计的是**同一个东西**——期望回报对参数的梯度——但走的是数学上两条根本不同的路。

---

## 1. 两种梯度到底在算什么

### 1.1 目标

$$
J(\theta)=\mathbb{E}_{\tau\sim p_\theta(\tau)}\Big[\sum_{t\ge 0}\gamma^{t}r_{t+1}\Big],
\qquad
p_\theta(\tau)=\rho_0(s_0)\prod_{t}\pi_\theta(a_t\mid s_t)\,p(s_{t+1}\mid s_t,a_t)
$$

难点在于：**期望的分布本身依赖 $\theta$**。$p_\theta(\tau)$ 里既有 $\pi_\theta$（可微），也有 $p(s'\mid s,a)$（PPO 假设不可微）。

### 1.2 PPO：对「概率」求导（score function）

关键恒等式是 $\nabla_\theta p_\theta=\;p_\theta\,\nabla_\theta\log p_\theta$，于是

$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim p_\theta}\Big[\Big(\sum_t\gamma^{t}r_{t+1}\Big)\nabla_\theta\log p_\theta(\tau)\Big]
$$

而 $\log p_\theta(\tau)$ 里只有策略项依赖 $\theta$（动力学项 $\log p(s'\mid s,a)$ 被消掉了），所以

$$
\nabla_\theta J=\mathbb{E}\Big[\sum_t \gamma^{t}\,A_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big]
$$

PPO 在此基础上做了三件事（都是工程上的方差/稳定性处理）：

$$
\mathcal{L}_{\text{PPO}}(\theta)=\mathbb{E}\Big[\min\big(\rho_tA_t,\ \operatorname{clip}(\rho_t,\,1-\epsilon,\,1+\epsilon)\,A_t\big)\Big],
\qquad
\rho_t=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}
$$

1. 用 **critic + GAE** 把 $A_t$ 的方差压下来；
2. 用 **clip** 把策略更新限制在信赖域内；
3. 用**多个 epoch 的小 batch** 复用同一批数据（但仍然近似 on-policy）。

**结构性的东西**：梯度只通过 $\log\pi_\theta$ 进入，**动力学被完全当作黑盒**。这就是「model-free」的含义——它连一步 $s_{t+1}$ 都不需要求导。

### 1.3 BPTT：对「路径」求导（pathwise derivative）

把动力学换成一个可微模型 $\hat{s}_{t+1}=f_\omega(\hat{s}_t,a_t,\xi)$，动作由一个确定性策略产生 $a_t=\pi_\theta(o_t,g_t)$，整条想象轨迹就是 $\theta$ 的一个**确定性函数**。于是可以直接用链式法则：

$$
\hat{J}(\theta)=\mathbb{E}_{s_0}\Big[\sum_{t=0}^{H-1}\gamma^{t}\hat{r}_{t+1}\Big],
\qquad
\nabla_\theta\hat{J}=\mathbb{E}_{s_0}\Big[\sum_{t=0}^{H-1}\gamma^{t}\frac{\partial \hat{r}_{t+1}}{\partial \theta}\Big]
$$

把 $\partial\hat{r}_{t+1}/\partial\theta$ 展开，就得到两项：**本步动作的直接影响** + **通过未来状态传播的间接影响**：

$$
\nabla_\theta\hat{J}
=\mathbb{E}\sum_{t=0}^{H-1}\gamma^{t}\Big[
\underbrace{\frac{\partial \hat{r}_{t+1}}{\partial a_t}}_{\text{direct}}
+\underbrace{\sum_{t'=t+1}^{H-1}\gamma^{t'-t}\frac{\partial \hat{r}_{t'+1}}{\partial \hat{s}_{t'+1}}\frac{\partial \hat{s}_{t'+1}}{\partial a_t}}_{\text{via }H\text{ future steps}}
\Big]\frac{\partial a_t}{\partial\theta}
$$

其中后一项的核是**雅可比沿轨迹的连乘**：

$$
\frac{\partial \hat{s}_{t'+1}}{\partial a_t}
=\Big(\prod_{k=t+1}^{t'}A_k\Big)B_t,
\qquad
A_k=\frac{\partial f_\omega}{\partial \hat{s}_k},\quad
B_t=\frac{\partial f_\omega}{\partial a_t}
$$

当前实现里 $\hat{s}_t$ 具体是 68 维 GenCoord 状态，$f_\omega$ 输出 35 维加速度级增量，再由积分层半隐式累加；因此 $A_t$ **不是**恒等阵，它包含"网络增量 + 积分器"两部分（见 [gradient_flow_zh.md](gradient_flow_zh.md) §2.2）。这只会影响雅可比的形状，不改变 BPTT 的数学性质。

**💡 这就是两种方法最本质的差别**：PPO 只能给「**已经发生过**的动作」重新加权；BPTT 能回答「**假如**当时动作改成另一个值，后面 $H$ 步会怎样」——后者是**反事实**信息，前者只是**重加权**。

SuperMimic 还多了一层：它的终止概率 $\hat d_t$ 是状态的可微函数，回报按 $S_t=\prod_{k<t}(1-\hat d_k)$ 加权。于是 BPTT 不仅反事实地改变奖励，还能反事实地改变"这条轨迹会不会提前结束"。这是纯 PPO 的 advantage 里没有的结构（PPO 只能把 done 当 mask）。

### 1.4 一个积分的两种求法（直觉）

想估计 $\nabla_\theta\,\mathbb{E}_{a\sim\pi_\theta}[R(a)]$：

- **score function**：把梯度搬到概率上，$\mathbb{E}[R\,\nabla\log\pi]$。需要对 $R$ **采样**，方差大，但 $R$ 可以是任意黑盒（不可微、离散、稀疏）。
- **pathwise derivative**：写 $a=\mu_\theta+\sigma\epsilon$，$\epsilon\sim\mathcal{N}(0,I)$，把随机性挪到与 $\theta$ 无关的 $\epsilon$ 上，于是 $\nabla_\theta\mathbb{E}[R(a)]=\mathbb{E}[\nabla_aR\cdot\nabla_\theta\mu_\theta]$。需要 $R$ **对 $a$ 可微**，但方差小得多。

BPTT 就是 pathwise derivative 在**时间维度上的递归版**：不仅 $R$ 对 $a$ 可微，连"下一个状态"也对 $a$ 可微。

### 1.5 显式的 credit assignment 对比

|                                   | PPO                                | BPTT                                                   |
| --------------------------------- | ---------------------------------- | ------------------------------------------------------ |
| 第 $t$ 步的动作                 | 只有采样到的那个 $a_t$           | $a_t$ 是一个连续函数 $\pi_\theta(o_t,g_t)$         |
| 第 $t'+1$ 步奖励对 $a_t$ 的依赖 | 通过学习出来的 $A_t$ 隐式体现    | 显式的雅可比连乘 $\partial\hat{s}_{t'+1}/\partial a_t$ |
| 长时信用分配                      | 靠 critic 的 bootstrap（可能不准） | 靠链式法则（准确，但会被模型误差污染）                 |
| 视界外                            | 折扣 + GAE 自然衰减                | 硬截断到 $H$，必须 critic 自举                       |
| 提前终止                          | done mask（不可微）                | 可微的存活概率 $S_t$（解析 sigmoid）                |

---

## 2. 偏差与方差

这是选择两者的**唯一实质理由**，值得单独拆开。

### 2.1 PPO 的方差从哪来

$$
\operatorname{Var}\big[\hat{g}_{\text{PPO}}\big]\approx\frac{1}{N}\operatorname{Var}\big[A_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big]
$$

三个放大因子：

1. **动作采样**：单条轨迹只看到一个动作，$\nabla\log\pi$ 的符号和幅度随采样剧烈跳动；
2. **$A_t$ 本身是估计量**：$A_t=\sum_{k}\gamma^{k}r-V(s_t)$，回报的和越长，方差越大（$\propto H$）；
3. **策略越接近确定性，$\nabla\log\pi$ 越尖**（$\pi\to\delta$ 时似然比退化）——这也是为什么 PPO 必须保持一个"足够随机"的策略，而随机性又直接推高方差。

**数量级直觉**：要让梯度估计的标准差降到 $1/10$，样本要 ×100。这就是 PPO 在长视界、高维动作上"怎么加 batch 都不够"的原因。

### 2.2 PPO 的偏差从哪来（它并不是无偏的）

很多人以为 PPO 无偏。实际上：

- **clip** 引入偏差（超出信赖域的部分梯度被截断）；
- **GAE($\lambda<1$)** 用 $V$ 自举，偏差 $\propto(1-\lambda)$；
- **函数逼近**（critic 不完美）把误差注入 $A_t$；
- **多 epoch 复用**使数据不再 on-policy，重要性采样比偏离 1。

所以准确说法是：**PPO 的偏差不来自动力学建模**（它不建模），而来自值函数、裁剪和 off-policy 复用。这个区别很重要——它意味着 PPO 的偏差**不会随动作库变大而变差**。

### 2.3 BPTT 的偏差从哪来

$$
\mathbb{E}\big[\hat{g}_{\text{BPTT}}\big]-\nabla_\theta J
=\underbrace{O\big(\lVert f_\omega-f\rVert\big)}_{\text{model error}}
+\underbrace{O\big(\gamma^{H}\big)}_{\text{truncation}}
+\underbrace{O\big(\lVert \hat{r}-r\rVert\big)}_{\text{reward-head error}}
$$

一阶 Taylor 展开更能看清机制：模型误差 $\delta f=f_\omega-f$ 会通过**二阶项**污染梯度，

$$
\nabla_\theta\hat{J}-\nabla_\theta J
\approx\mathbb{E}\Big[\sum_t\frac{\partial^{2}J}{\partial f_t\,\partial\theta}\,\delta f_t\Big]
$$

**两个致命推论**：

1. 模型在**平均 MSE** 上很准，不代表梯度准——误差要落在「雅可比大的方向」上才致命（比如脚接触瞬间）；
2. 误差会随 $H$ **累积**（最坏情况指数放大），所以 BPTT 天然偏好短视界 + critic 自举。

SuperMimic 的应对（当前实现的具体取值）：

- **8 状态窗口、7 个被评分的转移**（`wm_window=8`），自回归让模型学会纠正自身漂移；论文实测 8 步预测误差在数据量 $264\times$ 增长下稳定在 $0.007$–$0.011$；
- **$H=32$ 短视界** + **critic bootstrap**（$\gamma=0.99$，GAE $\lambda=0.95$，5 epochs × 4 minibatches）；
- **梯度裁剪**：全局范数 1.0，再逐元素 `clamp(±0.1)`；optimizer 是 Muon（隐藏 Linear）+ Adam；
- **Bryson 加权**的世界模型 loss：`root_pos 0.01 / root_ori 0.02 / joint_pos 0.1 / joint_vel 3.14`（见 [gradient_flow_zh.md](gradient_flow_zh.md) §3）。

> **💡 一个额外的偏差来源**：世界模型 loss 的 95% 预算在根位姿上（`root_pos + root_ori`），`joint_vel` 几乎不被惩罚。这会让模型在"平均 MSE 好看"的同时，对角速度的雅可比不够准——而 [gradient_flow_zh.md](gradient_flow_zh.md) §6.5 的真实 checkpoint 测量显示 $\omega_b$ 和 $\dot q_j$ 恰恰是动作通道最敏感的方向。这不是方差，是系统性的偏差，BPTT 会高效地把它放大。
>
> 另一个来源是**解析终止的近似**：想象里的 $\hat d_t$ 只看根高度和根倾斜（阈值 0.25 m / 0.8），而真实环境的终止只检查 anchor 的高度和倾斜；二者在 G1 上对齐（anchor=pelvis=根体），但换机器人或换终止项后就不再等价。

### 2.4 偏差–方差定位

```text
方差
 ▲
 │  REINFORCE（无偏，方差极大）
 │        ●
 │              ● PPO + GAE（有偏，方差中）
 │                    ● PPO-WM（同一个 PPO，但在模型上跑）
 │                          ● BPTT H=8（有偏小，方差小）
 │                                ● BPTT H=32（有偏中，方差很小）
 │                                      ● BPTT H=128（偏差↑，方差仍小）
 └──────────────────────────────────────────────▶ 偏差（模型误差）
```

**💡 结论**：BPTT 不是"更好的 PPO"，而是**在偏差–方差曲线上换了一个位置**。它把方差换成了对模型精度的依赖。模型准的时候它碾压；模型不准的时候它会**非常高效地优化错误的目标**。

---

## 3. 计算与工程成本

### 3.1 显存

|      | 存什么                                                           | 量级                                   |
| ---- | ---------------------------------------------------------------- | -------------------------------------- |
| PPO  | 观测、动作、$\log\pi$、$V$、奖励、终止（$B\times T$ 个数） | 与 $H$ 无关，几 GB 以内              |
| BPTT | 每一想象步的**全部中间激活**（反向要用）                   | $O(H\cdot B\cdot n_{\text{hidden}})$ |

**当前的图里到底有什么**。冻结 $f_\omega$ **不等于**把它的激活扔掉：梯度要穿过它回到动作，所以 world model、可微 FK、奖励、终止、目标重锚定的中间量全部留在图里。以官方 G1 配置（$H=32$、$B=4096$、fp32）粗算：

| 组件 | hidden 宽度 | 等价 2048 宽层数 |
| --- | --- | --- |
| world model MLP | 2048, 2048, 2048 | 3 |
| goal encoder | 2048, 1024, 512, 256 | 1.875 |
| policy decoder | 2048, 1024, 512, 256 | 1.875 |
| 合计 | | **6.75** |

每个 2048 宽 hidden 层、每样本每步存一个 2048 向量：

$$
32\times4096\times2048\times4\ \text{B}\approx1.07\ \text{GB}
$$

所以仅 MLP 激活约 $6.75\times1.07\approx7.2\ \text{GB}$，再加上 FK、奖励、四元数、LayerNorm 的中间量和参数梯度，量级在 **7–12 GB（eager）**。`torch.compile` 会融合/重算掉一部分：`trainer.py:245-254` 的注释记录 eager 比 compiled 多约 **3.7 GiB**，在 24 GB 卡上这就是"能不能同时放下仿真器"的差别。$H=128$ 时按线性外推约 $28$–$48\ \text{GB}$——这解释了论文说"$H=128$ 是 H100 上能放下的最长视界"：**不是算不动，是存不下**。

> 注意 goal encoder 每一步都要重算，因为 goal 每一步都按新的根位姿重锚定；如果 goal 固定，encoder 可以缓存，能省掉约 1.9 层。当前实现没有做这个缓存。

### 3.2 计算

|      | 每次更新                                                          |
| ---- | ----------------------------------------------------------------- |
| PPO  | 采样 $B\times T$ 步（贵，因为跑仿真）+ 前向若干 epoch           |
| BPTT | $H$ 步 MLP 前向 + **1 次反向**（贵，但 MLP 比仿真快得多） |

关键数字（SuperMimic 图 5a，H100）：世界模型在 16k 并行环境下 $6.71\times10^{6}$ steps/s，MuJoCo Warp $2.61\times10^{5}$ steps/s —— **26×**。所以"在模型上跑 PPO"（PPO-WM）也不慢，但仍然比 BPTT 差 64× 的样本效率（见 §5）。

当前训练循环的调度也值得知道：每个 iteration 只收集**一个**向量化模拟步，然后以概率

$$
\frac{N}{n_b\cdot B\cdot H}\cdot r
=\frac{4096}{10\cdot2048\cdot8}\cdot16=0.4
$$

触发一次 collect → fit → imagine 的 training round（`trainer.py:1012-1020`）。所以 `num_iterations` 计的是模拟步数，不是更新轮数；约 40% 的 iteration 真正做一次更新。

### 3.3 并行扩展性

- **PPO**：吞吐受**仿真器**限制。MuJoCo Warp 在 64k 环境时已经平坦（$3.22\times10^{5}$ steps/s），加卡也只能线性扩。
- **BPTT**：吞吐受 **GPU FLOPs** 限制，且可以用大 batch 吃满 tensor core；世界模型在 64k 时还能到 $2.00\times10^{7}$ steps/s（62×）。

**💡 这条差异常被忽略**：PPO 的瓶颈是"产生数据"，BPTT 的瓶颈是"消费数据"。前者靠堆机器，后者靠堆算力密度。

---

## 4. 二十维大表

| #  | 维度         | PPO（model-free）                        | BPTT（through learned model）                |
| -- | ------------ | ---------------------------------------- | -------------------------------------------- |
| 1  | 需要的环境   | 任意黑盒，能采样即可                     | 可微动力学，或能学一个 surrogate             |
| 2  | 数据来源     | 当前策略在真实/仿真环境采样（on-policy） | 学到的模型想象（起点 off-policy）            |
| 3  | 梯度信号     | 采样动作的似然比 $\times$ 优势         | 回报对动作的解析导数                         |
| 4  | 策略类型     | 必须随机                                 | 确定性（外加动作噪声）                       |
| 5  | 动作空间     | 离散 / 连续都行                          | 连续（离散需 Gumbel / 重参数化）             |
| 6  | 奖励要求     | 任意（稀疏、不可微、事件型都行）         | 需可微或至少平滑（SuperMimic 的 8 项都是平滑 exp，joint_limit 是 hinge） |
| 7  | 方差         | 高（动作采样 + $A$ 估计）              | 低（给定 $x_0$ 时接近 0；仍有观测噪声和起点采样） |
| 8  | 偏差         | 裁剪、GAE、函数逼近                      | 模型误差 + 截断（随 $H$ 累积）+ 奖励/终止实现差异 |
| 9  | 样本效率     | 低                                       | 高（论文实测 64×）                           |
| 10 | 显存         | $O(B\cdot T)$，无计算图                | $O(H\cdot B\cdot n_{\text{hidden}})$，有图 |
| 11 | 更新算力     | 采样贵、反传便宜                         | 采样便宜、反传贵                             |
| 12 | 扩展瓶颈     | 仿真器吞吐                               | GPU FLOPs / 显存                             |
| 13 | 视界         | GAE + 折扣，天然长视界                   | 硬截断 $H$，必须 critic 自举               |
| 14 | 稳定性机制   | clip 提供信赖域                          | 无内建信赖域，靠梯度裁剪（1.0 + 0.1）+ 小 lr |
| 15 | 超参敏感度   | 中（clip、lr、GAE $\lambda$）          | 高（$H$、lr、模型精度、噪声尺度）          |
| 16 | 探索         | 策略熵（内生）                           | 外部动作噪声 $\epsilon$（外置，$\sigma=0.1$） |
| 17 | 接触/不连续  | 无影响（黑盒）                           | 靠学到的光滑模型绕开；可微仿真会炸           |
| 18 | 典型失败模式 | 样本低效、方差大、调参难                 | 高效优化错误目标、梯度爆炸/NaN、长视界发散 |
| 19 | 代表工作     | PPO、SONIC、BeyondMimic、RWM             | SHAC、SuperMimic、SuperTrack、ControlVAE     |
| 20 | 调试难度     | 低（工具链成熟）                         | 高（要同时看模型、梯度、策略）               |

---

## 5. 实测数字（论文的三个对照）

> **注意**：以下数字来自论文，不是本仓库的实测；本仓库复现了训练循环，但没有跑 PPO baseline，也没有重跑 64× 的对照实验。它们的作用是给出"两种方法的差距大概在哪个量级"。

### 5.1 同一世界模型上，BPTT vs PPO-WM

固定世界模型、固定数据、固定网络，只换策略改进方式（图 5b，LAFAN1 的 walk/run/sprint）：

| 方法                                               | 达到最好训练回报所需的 imagined steps |
| -------------------------------------------------- | ------------------------------------- |
| PPO-WM（4k×32、8k×24、8k×32、16k×32 四种配置） | $5.96\times10^{10}$                 |
| **SuperMimic（BPTT + critic）**              | $9.32\times10^{8}$                  |

$$
\frac{5.96\times10^{10}}{9.32\times10^{8}}\approx 64
$$

**这是最干净的对比**：同一个模型、同一批数据，只有梯度估计方式不同，差 $64\times$。所以收益**不只是"rollout 快"**，而是一阶梯度本身带来了更高的样本效率。

### 5.2 端到端：BPTT vs PPO-Sim（真仿真器）

|                             | 设置            | 到达归一化回报 $0.82$ 的时间 | 18 h 后的最终回报 |
| --------------------------- | --------------- | ------------------------------ | ----------------- |
| PPO-Sim, 1 GPU              | LAFAN1 40 clips | 未达到                         | $0.60$          |
| PPO-Sim, 4 GPU              | 同上            | 未达到                         | $0.70$          |
| PPO-Sim, 8 GPU              | 同上            | 未达到                         | $0.72$          |
| **SuperMimic, 1 GPU** | 同上            | **1.2 h**                | —                |

**⚠️ 归因警告**：这个对比里混了三个因素——(a) 在模型上想象而不是在仿真里采样；(b) 解析梯度；(c) 更快的 rollout。5.1 那个消融才是把 (b) 单独拎出来的。

### 5.3 规模端到端

|                        | SONIC（PPO, 128×L40, 7 天） | SuperMimic（BPTT, 1×H100, 3 h） |
| ---------------------- | ---------------------------- | -------------------------------- |
| GPU·h                 | $\approx 21{,}000$         | $3$                            |
| 129,514 条动作的失败数 | 179                          | 25                               |
| 归一化回报             | 0.90                         | 0.936                            |

---

## 6. 什么时候用哪个

### 6.1 决策树

```text
动力学对动作可微吗（或能学一个准的可微模型）？
├─ 不能 / 状态有随机跳变（碰撞、被推、物体掉落）
│     └─ PPO
└─ 能
      ├─ 奖励可微 / 平滑（dense shaping）
      │     ├─ 动作连续 → BPTT（短视界 + critic）
      │     └─ 动作离散 → PPO（或 Gumbel-softmax 版 BPTT，实验性）
      └─ 奖励稀疏 / 事件型（成功=1，失败=0）
            └─ PPO（或先做 reward shaping 再考虑 BPTT）

额外判据：
- 仿真很便宜、真机数据很贵 → 学模型 + BPTT（把真机数据用在模型上）
- 仿真已经很便宜、模型难学 → PPO
- 需要绝对稳、可复现的 baseline → PPO
- 动作库巨大、要压 GPU·h → BPTT
```

### 6.2 场景表

| 场景                                       | 推荐                    | 理由                                |
| ------------------------------------------ | ----------------------- | ----------------------------------- |
| 人形动作跟踪（dense 指数核奖励、连续动作） | **BPTT**          | SuperMimic 的场景，正是 BPTT 的主场 |
| 灵巧手操作 + 稀疏成功信号                  | PPO                     | 奖励不可微，BPTT 无从下手           |
| 离散动作（Atari、棋盘）                    | PPO                     | BPTT 需要重参数化，收益不确定       |
| 真机在线学习（不敢乱试）                   | 学模型 + BPTT / Dreamer | 模型里试错便宜                      |
| 接触丰富、可微仿真会炸                     | 学 surrogate + BPTT     | 这正是 SuperMimic 的动机            |
| 需要可解释的稳定收敛曲线                   | PPO                     | 成熟、方差大但可控                  |
| 要测 scaling law                           | BPTT                    | 成本随数据量增长慢，能跑很多点      |

---

## 7. 混合与中间地带

| 方法                                  | 模型                             | 梯度                                        | 特点                                                 |
| ------------------------------------- | -------------------------------- | ------------------------------------------- | ---------------------------------------------------- |
| **PPO-WM**                      | 学到的世界模型                   | 似然比（在想象上）                          | 对模型误差更鲁棒，但样本效率低（本文 $-64\times$） |
| **BPTT + critic**（SuperMimic） | 学到的世界模型                   | pathwise + bootstrap + 解析存活权重         | 当前性价比最高                                       |
| **SHAC**                        | **可微仿真器**（不学模型） | pathwise + critic                           | 无模型偏差，但接触不可微就崩                         |
| **Dreamer(V3)**                 | latent 动力学                    | pathwise（在 latent 里）                    | 高维观测友好，但 latent 误差难诊断                   |
| **TD-MPC**                      | 学到的模型                       | 以**规划**（MPC）为主，策略先验是辅助 | 短视界很强，长视界靠 value                           |
| **SVG(0)**                      | 学到的模型                       | 重参数化 + value gradient                   | PPO 与 BPTT 的中间态                                 |
| **PPO + 模型辅助值估计**        | 学到的模型                       | 似然比 + 模型 rollout 做 target             | 只借模型的"预测"，不借"梯度"                         |

**💡 一个实用折中**：先用 PPO 冷启动（模型还没训好时 BPTT 的梯度不可信），等模型 8 步误差稳定后再切到 BPTT。SuperMimic 没这么做（它一开始就交替训练），因为它的模型从第一步就在学，且奖励 dense。

---

## 8. 实现细节

### 8.1 PPO 骨架

> 本仓库没有 PPO baseline；下面是外部参照的伪代码。

```python
for it in range(iters):
    # 1) 采样：on-policy，跑仿真
    batch = collect(env, policy, n_steps=T, n_envs=B)
    #    -> obs, act, logp_old, rew, done, val
    # 2) 算 GAE
    adv, ret = gae(batch.rew, batch.val, batch.done, gamma, lam)
    # 3) 多 epoch 更新
    for epoch in range(K):
        for mb in minibatches(batch):
            ratio = exp(policy.logp(mb.obs, mb.act) - mb.logp_old)
            loss = -min(ratio * mb.adv,
                        clip(ratio, 1-eps, 1+eps) * mb.adv).mean()
            loss += vf_coef * mse(value(mb.obs), mb.ret)
            loss -= ent_coef * policy.entropy(mb.obs)
            loss.backward()
            opt.step()
            opt.zero_grad()
```

要点：**不需要动力学可微、不需要存计算图、不需要 $H$ 这个超参**。

### 8.2 BPTT 骨架（对应本仓库的当前实现）

```python
for it in range(iters):
    # 1) 采集一个向量化模拟步（带高斯动作噪声，no_grad）
    state, context = extractor.state(), extractor.context()
    history = push_history(history, observation(state, noisy=True))
    wm_goal, actor_goal = command.goal()
    action = actor.act(history, actor_goal)
    noisy_action = action + 0.1 * randn_like(action)
    world_model.update_normalizers(represent(state), noisy_action)
    next_obs, reward, terminated, truncated, _ = env.step(noisy_action)
    buffer.add(state, noisy_action, reward, terminated | truncated, context, ...)
    history = push_history(history, add_proprio_noise(next_obs["proprio"]))

    if not due(it):
        continue

    # 2) 拟合世界模型：8 状态窗口 -> 7 个转移，Bryson 加权
    for _ in range(10):
        states, actions, context = sample_windows(8)
        rep, aux = represent(states), extract_aux(states)
        pred_aux, pred_rep, loss = aux[:, 0], rep[:, 0], 0
        for j in range(7):                       # 自回归：喂回自己的输出
            pred_aux, pred_rep = f_wm(pred_aux, pred_rep, actions[:, j], context)
            loss += bryson_mse(pred_aux, pred_rep, aux[:, j+1], rep[:, j+1])
        loss.backward(); clip_grad_norm_(1.0); wm_optimizer.step()

    # 3) 冻结 f_wm 与 critic，在想象里反传 H 步
    freeze(f_wm); freeze(critic)
    for chunk in chunks(batch=4096):
        aux, rep = sample_start()
        survival, reward_sum = 1, 0
        for t in range(32):
            wm_goal, actor_goal = goal_features(ref[t], aux)  # 每步重锚定
            obs = sensor_from_rep(rep, prev_action)   # + 均匀噪声（detach）
            obs_history = push(obs_history, obs)
            action = actor(obs_history, actor_goal)
            delta = f_wm(norm(rep), norm(proc(action)), xi)
            aux, rep = integrate(aux, rep, delta)     # 不 detach：要梯度
            state = reconstruct(aux, rep)
            r = tracking_reward(state, action, prev_action, ref[t])
            d = soft_termination(state, ref[t])       # 解析，无参数
            reward_sum += gamma**t * survival * r
            survival *= (1 - d)
            prev_action = action
        J = reward_sum + gamma**32 * survival * critic.value(rep, wm_goal, context)
        (-J.mean()).backward()
    clip_grad_norm_(1.0); clamp_elementwise(0.1); actor_optimizer.step()
    unfreeze(f_wm); unfreeze(critic)

    # 4) critic 用同一条 rollout 的 GAE 目标回归（5 epochs × 4 minibatches）
    targets = gae(detached_rewards, detached_term_probs, value_raw, gamma=0.99, lam=0.95)
    for epoch in range(5):
        for mb in minibatches(targets, detached_states):  # rollout 里 detach 存下的 rep/goal
            loss = mse(value_raw(mb.rep, mb.wm_goal, context), mb.target)
            loss.backward(); clip_grad_norm_(1.0); critic_optimizer.step()
```

要点（和旧版/教科书实现的区别）：

- **`f_wm` 不 detach（要梯度），但模型参数必须 stop-gradient**。当前实现用 `requires_grad_(False)`，图仍然建立；`detach` 状态会把 BPTT 变成单步，见 [gradient_flow_zh.md](gradient_flow_zh.md) §6.2。
- **奖励不是学出来的头**：`tracking_reward` 是 8 项平滑 exp 的纯 torch 代码；**终止也不是学出来的**：`soft_termination` 是解析 sigmoid。
- **目标每步重锚定**：`goal_features(ref[t], aux)` 把参考窗口变换到当前根位姿，所以 $g_t$ 对状态可微，梯度会穿过 goal 回到 actor。
- **bootstrap 用截断的 `value()`**，critic 回归用未截断的 `value_raw()`；这是官方实现的不对称，不要顺手统一。
- **动作是 `proc(action)=action*scale+default_joint_pos`**；世界模型和环境的 action scale 必须一致。

### 8.3 两者共同的坑 / BPTT 特有的坑

| 坑                          | PPO                     | BPTT                                                   |
| --------------------------- | ----------------------- | ------------------------------------------------------ |
| 忘记 stop-gradient 模型参数 | 不适用                  | **致命**：模型会学着让策略好看，而不是预测准；`requires_grad_(False)` 只冻结参数，不切断图 |
| 长视界梯度爆炸/NaN          | 不适用                  | 用短 $H$ + 两级梯度裁剪（全局 1.0 + 逐元素 0.1）；注意 `bad_grads` 只是事后日志，NaN 不会被丢弃 |
| 动作尺度不一致              | 归一化                  | `proc(a)` 的 scale/offset 必须和仿真器一致；G1 是 $0.25\cdot\text{effort}/\text{stiffness}$ |
| 终止处理                    | mask 掉 bootstrap       | 环境侧硬终止、想象侧解析软终止；阈值（0.25 m / 0.8）和 softness（0.05）必须对齐 |
| 观察噪声                    | 可选                    | **必须**在模型外重加，且 detach；当前是每项不同半宽的均匀噪声，不是高斯 |
| 混合精度                    | 可用                    | 慎用 fp16（BPTT 对精度敏感），TF32 可以                |
| batch 太大                  | 收益递减                | 显存爆炸（$O(H\cdot B)$）；默认 4096，chunk 只是切 batch |
| 学习率                      | $3\times10^{-4}$ 量级 | 当前是 $2\times10^{-4}$ **常数**（`lr_decay_iters=0`），不是 cosine |
| 归一化统计量                | 可选                    | 采集阶段持续更新、更新阶段冻结；`EmpiricalNorm` 的 $\epsilon=10^{-2}$ 在根号外 |
| CUDA graph                  | 不需要                  | 默认 capture 整个 update；要求固定形状、无 host sync、参数地址不动 |

### 8.4 当前实现的默认配置（速查）

| 字段 | 默认值 | 备注 |
| --- | --- | --- |
| `horizon` | 32 | 想象步数 $H$ |
| `gamma` | 0.99 | actor-critic 模式；`bptt` 模式用 `bptt_gamma=1.0` |
| `lam` | 0.95 | GAE $\lambda$ |
| `wm_window` | 8 | 8 个状态、7 个被评分的转移 |
| `wm_batch_size` / `wm_updates_per_iter` | 2048 / 10 | 每个 round 10 次 WM 更新 |
| `policy_batch_size` / `policy_chunk_size` | 4096 / 4096 | chunk 是显存手段，不是时间截断 |
| `actor_obs_mode` / `history_length` | `proprio` / 10 | 93 维 × 10 帧；`rep_state` 是 68 维 × 1 帧（不可导出） |
| `goal_frames` / `goal_stride` | 10 / 5 | actor 640 维，world model/critic 670 维 |
| `action_noise` | 0.1 | 采集时的高斯动作噪声 |
| `grad_clip` / `grad_clip_elementwise` | 1.0 / 0.1 | actor；WM 和 critic 只用全局 1.0 |
| `actor_lr` / `critic_lr` / `wm_lr` | 2e-4 | 常数（`lr_decay_iters=0`） |
| `critic_epochs` / `critic_minibatches` | 5 / 4 | 每个 round 20 个 critic step |
| `termination_pos_threshold` / `termination_ori_threshold` / `termination_softness` | 0.25 / 0.8 / 0.05 | 从 env 的 termination 配置读 |
| 优化器 | Muon（隐藏 Linear）+ Adam | actor Adam betas (0.9,0.95)；WM/critic (0.9,0.999) |
| `use_cuda_graph` / `compile` / `compile_world_model` | True / True / True | G1 配置；CPU 下自动退回 eager |
| `num_iterations` | 1,000,000 | 计的是模拟步数，约 40% 触发更新 |

---

## 9. 六个常见误解

1. **「BPTT 一定更省样本」**
   只在**模型准**的时候成立。模型不准时，BPTT 会用极少的样本高效地优化一个错误目标——这比 PPO 慢更糟，因为你看不出它在错。
2. **「PPO 是无偏的」**
   错。clip、GAE 自举、函数逼近、多 epoch 复用都引入偏差。准确说法是：PPO 的偏差**不来自动力学建模**。
3. **「BPTT 不需要 critic」**
   错，至少在短视界上。截断在 $H$ 就丢掉了视界外的回报，必须 bootstrap。SuperMimic 的消融显示：无 critic 时 $H\le16$ 直接训不出来；有 critic 时 $H=16$ 能追平无 critic 的 $H=32$；抗推能力也完全不同。当前代码保留了 `policy_mode="bptt"`（无 critic、$\gamma=1$）作为官方消融入口，但默认是 actor-critic。
4. **「BPTT 能全面替代 PPO」**
   不能。离散动作、稀疏奖励、不可微动力学、随机状态跳变（被推、物体掉落）这四类场景，BPTT 要么做不了，要么要先做大量改造。
5. **「BPTT 的梯度方差是 0」**
   给定起点 $s_0$ 且模型/策略都确定性时，条件方差确实是 0；但 $s_0$ 是采样的、当前实现还给每步观测注入均匀噪声 $\eta_t$（detach，不重参数化），所以边缘方差非零。只是它**远小于** PPO 里"动作采样 + 优势估计"带来的方差。
6. **「BPTT 不需要可微奖励」**
   错。奖励必须是状态的平滑函数；当前实现把跟踪奖励写成 8 项 exp，并把 self-collision 惩罚去掉，就是为了让梯度处处存在。`joint_limit` 是 hinge，限位内梯度为 0——这是设计上的"局部不可微"，不是 bug。

---

## 10. 速查

$$
\begin{aligned}
&\text{PPO:}\quad \nabla_\theta J=\mathbb{E}\Big[\sum_t\gamma^{t}A_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big]\\[2pt]
&\text{BPTT:}\quad \nabla_\theta\hat{J}=\mathbb{E}\sum_t\gamma^{t}\Big[\frac{\partial\hat{r}_{t+1}}{\partial a_t}+\sum_{t'>t}\gamma^{t'-t}\frac{\partial\hat{r}_{t'+1}}{\partial\hat{s}_{t'+1}}\frac{\partial\hat{s}_{t'+1}}{\partial a_t}\Big]\frac{\partial a_t}{\partial\theta}\\[2pt]
&\text{Jacobian chain:}\quad \frac{\partial\hat{s}_{t'+1}}{\partial a_t}=\Big(\prod_{k=t+1}^{t'}\frac{\partial f_\omega}{\partial\hat{s}_k}\Big)\frac{\partial f_\omega}{\partial a_t}\\[2pt]
&\text{cost:}\quad \text{PPO}=O(B\cdot T)\ \text{(storage)};\quad \text{BPTT}=O(H\cdot B\cdot n_h)\ \text{(activations)}
\end{aligned}
$$

|          | PPO                   | BPTT                                           |
| -------- | --------------------- | ---------------------------------------------- |
| 一句话   | 重加权已发生的动作    | 反事实地求导                                   |
| 赢在     | 通用、稳、无模型假设  | 样本效率、rollout 速度、梯度质量               |
| 输在     | 样本效率、方差        | 模型误差、显存、离散/稀疏奖励                  |
| 关键超参 | clip、$\lambda$、lr | $H$、lr、模型精度                              |
| 典型数字 | SONIC: 21k GPU·h     | SuperMimic: 3 GPU·h、64× 更少 imagined steps |

**当前实现的一句话**：$H=32$ 的 BPTT + 一个每轮单独拟合的 GAE critic，梯度穿过冻结的 68 维 GenCoord 世界模型、可微 FK、8 项跟踪奖励和解析软终止；actor 用 Muon + Adam，两次裁剪（1.0 → 0.1），常数学习率 $2\times10^{-4}$。
