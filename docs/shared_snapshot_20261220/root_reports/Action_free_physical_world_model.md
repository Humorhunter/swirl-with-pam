# 基于历史图像序列的物理一致未来帧预测

> **Physics-Constrained Future Frame Prediction from Image Sequences**  
> 输入历史图像序列，生成指定未来时刻的少量预测图像；面向自由落体、抛体、碰撞与 Dominoes 等无显式动作标注的场景

## 当前项目目标（2026-09-18 确认）

**2026-09-28 进展与计划更新：** 当前目标为历史图像序列条件下的物理一致未来帧预测。已完成自然语言、历史潜变量、PAM 与条件生成的小规模验证，但尚无可靠运动增益或物理一致性证据。详见 [阶段结果、架构与下一步门禁](docs/WORLD_MODEL_PROGRESS_AND_PLAN_20260928.md)；其中新实验尚未启动，不能将下列历史记录视为当前运行状态。

**2026-09-22 最新决策：先放弃位移表征，使用自然语言转移 IDM。** 当前入口为“两图 → 可见状态转移文本”，不再推进视觉点位移 JSON 或有限三档描述。先验证自然语言 IDM，再构建仅历史条件的转移提议与 PAM 一致性约束；后验看到真实未来帧不等于模型能预测未来。GRPO 保持暂停。[当前实施协议](docs/NATURAL_LANGUAGE_TRANSITION_IDM.md)优先于下面历史阶段中的执行安排。

2026-09-22 执行更新：按用户要求暂停正在运行的 GRPO，优先实现可复用、带证据和不确定性的视觉状态转移 IDM。已建立通用接口、CPU 视觉点轨迹提取与独立 IDM 学习 pilot；当前仍缺可靠的对象身份/姿态及独立物理准确率，不能称为已完成物理一致性表征。目标与下一步门禁见 [实现记录](docs/TRANSFERABLE_TRANSITION_IDM.md)。

2026-09-19 执行更新：按用户授权回到 Dominoes，从当前 B1 开展 B-SEQ / G-BASE / G-DYN 配对 continued-SFT 和自动评估，见 [运行方案](docs/DOMINO_GATED_PILOT.md)。旧连续前缀已替换为可严格关闭的门控残差接入；本轮先验证 RGB 视觉潜动力学，不使用尚未对齐的 3D 物理标签，不把视觉一致性辅助目标称作已验证的物理规律。

**从有限历史 RGB 图像序列估计潜在状态与场景条件，学习受适用物理约束的状态演化，生成未来几个指定时刻的预测图像，并使这些图像忠实呈现对应状态。**

- 任务接口为 K 张历史图像及其时间信息 → H 张未来预测图像及其目标时间；K、H 和时间间隔由实验配置指定。输出可以是相邻未来帧，也可以是指定间隔的未来帧。
- 项目以条件未来帧预测为主任务，不要求连续视频合成、补帧、视频编码或长片段生成。数据可以取自视频，但训练和推理样本以图像序列组织。
- 物理属性预测是可选辅助监督；质量、摩擦等参数的预测准确率不作为项目主要成功标准。
- 主要证据来自预测图像中的位置、姿态、物体持续存在、可观测的交互关系及跨帧运动一致性，并同时检查图像质量和不同预测时间跨度的误差。潜状态自身满足约束不足以证明预测图像满足约束。
- 输出稀疏帧时，只评价该采样率能够支持的运动与事件结论；不能用两张端点图像证明中间没有穿透或精确定位碰撞时刻。潜状态中间轨迹与实际输出图像的证据分别报告。
- 主任务推理仅使用截止时刻之前的 RGB。真实状态、参数、mask 等在训练中的使用必须披露；推理时使用这些信息的模型单独作为特权信息参考。
- 状态随时间变化，场景物理条件在适用时间段内保持稳定，动力学转移规则跨时间复用。无法由观测辨识的条件应保留不确定性，不要求强行恢复唯一真实参数。
- 首阶段聚焦单一被动演化场景。下文的 IDM、PAM、外生干预发现、反事实控制及跨场景路线保留为后续技术储备，不是当前 MVP 的必要模块；约束需考虑接触、摩擦、耗散与外力的适用条件。
- SWIRL-with-PAM 是现有工程基础，不是唯一允许的模型骨架。后续三组图像分支统一从当前 B1 选中的 checkpoint-128 继续 SFT，重置优化器；不从外部 SFT 压缩包初始化。

同步验证协议见 [baseline 与物理方法配对 pilot](docs/FUTURE_FRAME_PAIRED_PILOT.md)。2026-09-18 已新增 MOVi-A 的 3→2 帧接口及 B-SEQ/P-BASE/P-PHYS 实现，启动独立后台冒烟流程；具体配置、测试、运行状态和限制见 [实现与训练记录](docs/FUTURE_FRAME_IMPLEMENTATION.md)。当前仅为 8 条训练轨迹、2 条验证轨迹、每组 8 steps 的工程验证，不代表正式 pilot 或物理一致性改善已经完成。P-FULL 的状态—生成图像一致性机制尚待实现。

生成审查发现 P-BASE/P-PHYS 的场景物体丢失；同一验证场景的前缀交叉对照将问题定位到共享状态前缀接入。当前方法内容门禁失败，先修正条件接入与对象表征，再开展正式效果比较；不能把潜状态 loss 或训练完成视为生成物理一致性的证据。

## 摘要

本文以物理一致的未来帧预测为当前主任务：从历史图像序列构建对象级状态，学习动力学，并约束指定未来时刻的预测状态与生成图像的一致性。潜状态可在内部逐步演化，但图像解码只需发生在目标时刻；联合输出多帧或自回归输出是实现选择，不要求以生成图像反馈作为唯一预测方式。静态物理上下文、系统内部交互和稀疏外生干预的区分用于明确变量语义；通过 IDM、PAM 与 FDM 进行干预发现和反事实生成属于后续扩展。

核心建模对象不是宽泛的“任何导致运动的因素”，而是严格定义的三类变量：

\[
\underbrace{c^{\mathrm{phys}}}_{\text{静态或慢变物理上下文}},\qquad
\underbrace{G_t^{\mathrm{int}}}_{\text{由状态决定的内生交互}},\qquad
\underbrace{z_t^{\mathrm{ext}}}_{\text{稀疏外生潜在干预}}.
\]

对应动力学为：

\[
S_{t+1}=F_\theta\!\left(S_t,G_t^{\mathrm{int}},c^{\mathrm{phys}},u_t^{\mathrm{ext}}\right),
\qquad
u_t^{\mathrm{ext}}=P_\eta\!\left(z_t^{\mathrm{ext}},S_t\right).
\]

其中，重力、摩擦系数、恢复系数和几何结构不是 action；Domino 之间的碰撞传播也不是 action。只有释放、推、抛、外力、外部冲量或边界条件改变等外生干预，才被建模为 latent action/intervention。该区分避免把环境参数或未来运动结果错误地包装成“动作”。

---

## 1. 问题定义

### 1.1 数据条件

训练集包含带时间信息的图像序列及可选的仿真元数据，图像可以由视频抽取：

\[
\mathcal D=\left\{\left(o_{1:T}^{(n)},m^{(n)}\right)\right\}_{n=1}^{N},
\]

其中：

- \(o_{1:T}\) 是图像序列；
- \(m\) 是可选的物体 mask、轨迹、质量、重力、摩擦、恢复系数、几何尺寸等元数据；
- 数据中没有逐时刻真实动作标签 \(a_{1:T-1}\)。

设历史窗口包含 K 张图像，预测 H 个未来时刻，目标分布为：

\[
p(o_{t+\tau_1},\ldots,o_{t+\tau_H}\mid o_{t-K+1:t},\tau_{1:H},\Delta t_{\mathrm{history}}),
\]

其中 \(0<\tau_1<\cdots<\tau_H\) 为相对于观测截止点的目标时间偏移，\(\Delta t_{\mathrm{history}}\) 表示历史帧的实际采样间隔。帧索引与物理时间必须明确映射；等间隔、预测连续未来帧时可简写为 \(p(o_{t+1:t+H}\mid o_{t-K+1:t})\)。所有目标时刻均位于历史观测之后，不能向模型提供预测区间内的真实图像。

核心路径为：历史图像序列 → 状态与上下文估计 → 受约束的未来状态预测 → 在指定目标时刻解码图像。图像生成器可复用已有 FDM；不因多帧输出而强制引入通用视频扩散模型。原有长程 rollout 和反事实建模作为后续扩展，不改变当前少量未来帧的任务接口。

后续扩展研究在给定或编辑外生干预后生成反事实未来：

\[
p(o_{t+1:t+H}\mid o_{1:t},\operatorname{do}(z_{t:t+H-1}^{\mathrm{ext}})).
\]

### 1.2 三类变量的严格区分

| 变量 | 含义 | 示例 | 是否是 action |
|---|---|---|---|
| \(c^{\mathrm{phys}}\) | 静态或慢变动力学上下文 | \(g,\mu,e,m_i\)、尺寸、间距、斜面角度 | 否 |
| \(G_t^{\mathrm{int}}\) | 由当前状态与上下文产生的内生交互 | 接触图、碰撞边、支撑关系、冲量传播 | 否 |
| \(z_t^{\mathrm{ext}}\) | 系统之外施加的稀疏干预 | release、push、throw、外力、外部冲量 | 是 |
| \(u_t^{\mathrm{ext}}\) | 潜在干预的物理执行量 | 力、力矩、冲量、目标物体、作用点 | 是 action 的物理解码 |

### 1.3 场景实例

自由落体可写为：

\[
s_{t+1}=F(s_t,g,u_t^{\mathrm{ext}}).
\]

释放后通常有 \(u_t^{\mathrm{ext}}=0\)，重力 \(g\) 始终属于上下文。若视频从物体已经下落时开始，模型可能只能估计初始状态，不能凭空声称识别了“释放动作”。

Dominoes 可写为：

\[
S_{t+1}=F(S_t,G_t^{\mathrm{contact}},c^{\mathrm{phys}},u_t^{\mathrm{ext}}).
\]

第一块被推时存在外生干预；之后各 Domino 的碰撞属于内生传播。把每次碰撞都称为新 action 会破坏因果语义。

---

## 2. 理论边界：为什么 latent action 不能仅靠重建得到

若仅训练

\[
z_t=I_\phi(S_t,S_{t+1}),\qquad
\hat S_{t+1}=F_\theta(S_t,z_t),
\]

并最小化 \(\|S_{t+1}-\hat S_{t+1}\|\)，则存在大量等价解。任意可逆变换 \(h\) 都可产生：

\[
z'_t=h(z_t),\qquad
F'_\theta(S_t,z'_t)=F_\theta(S_t,h^{-1}(z'_t)).
\]

更坏的情况是，IDM 直接把未来状态压入 \(z_t\)。此时 \(z_t\) 只是 future code，并不表示动作。因此，无动作观察数据一般不能无条件识别真实外生干预。

本文采用以下**结构性假设**缩小等价解空间：

1. **稀疏性**：外生干预只发生在少数时间点和少数对象上；大多数被动演化时刻 \(z_t^{\mathrm{ext}}\approx 0\)。
2. **机制不变性**：在不同场景和干预下，FDM 所描述的物理转移机制保持共享；变化由上下文或干预解释。
3. **低容量瓶颈**：\(z_t^{\mathrm{ext}}\) 为低维、量化或结构化变量，不能携带完整未来帧。
4. **状态充分性**：对象状态 \(S_t\) 尽可能包含位置、姿态、速度和角速度，减少模型把遗漏状态塞进 action。
5. **因素独立性**：上下文、内生交互和外生干预使用不同推断路径，并通过监督、增广或独立性约束解耦。
6. **可交换性**：把样本 A 的干预移植到物理兼容的样本 B，应只改变受干预部分的未来，而不复制 A 的外观或完整轨迹。
7. **跨环境变化**：训练数据需要对初始状态、物理参数和干预分别产生足够变化；若它们始终共变，则无法可靠解耦。

因此，论文中更稳妥的主张是：

> 在给定结构假设和数据变化条件下，学习对预测、控制与反事实有用的潜在外生干预表示；不主张仅凭被动视频唯一恢复真实物理动作。

---

## 3. 跨场景 object-centric 状态表示

### 3.1 可变基数状态集合

令场景在时刻 \(t\) 的对象状态为：

\[
S_t=\{s_t^i\}_{i=1}^{N_t},
\qquad
s_t^i=[q_t^i,R_t^i,v_t^i,\omega_t^i,h_t^i].
\]

其中 \(q,R,v,\omega\) 分别是位置、姿态、线速度和角速度，\(h_t^i\) 是外观或类别特征。不同场景只改变对象数量：

- 自由落体：\(N_t=1\)；
- 双球碰撞：\(N_t=2\)；
- Dominoes：\(N_t=N\)。

编码器与动力学网络需满足置换等变性：

\[
F_\theta(\pi S_t,\pi G_t,\pi U_t)=\pi F_\theta(S_t,G_t,U_t),
\]

其中 \(\pi\) 是对象排列。实现上可采用带 tracking 的实例编码器、slot 表示或由真实 mask/仿真状态初始化的对象 token。

### 3.2 内生交互图

由状态和物理上下文产生动态图：

\[
G_t^{\mathrm{int}}=g_\chi(S_t,c^{\mathrm{phys}}),
\]

其节点为对象，边表示邻近、潜在接触、实际接触或碰撞。消息传递形式可写为：

\[
m_{ij,t}=\phi_e(s_t^i,s_t^j,c^{\mathrm{phys}},e_{ij,t}),
\]

\[
\tilde s_t^i=\phi_v\!\left(s_t^i,\sum_{j\neq i}m_{ij,t},u_t^i,c^{\mathrm{phys}}\right).
\]

这使同一 FDM 可以处理单体、双体和多体接触系统，而无需固定长度 action 向量。

### 3.3 结构化潜在干预

一个干预表示为：

\[
z_t^{\mathrm{ext}}=(z_t^{\mathrm{type}},z_t^{\mathrm{target}},z_t^{\mathrm{param}}),
\]

其中：

- \(z^{\mathrm{type}}\)：释放、推、抛、持续力等干预类型；
- \(z^{\mathrm{target}}\)：全局或一个/多个对象的 soft target mask；
- \(z^{\mathrm{param}}\)：方向、强度、作用点、持续时间等低维参数。

后续扩展中的干预解码器（InterventionDecoder）将其变成对象级物理输入集合；它不是仓库现有 PAM：

\[
U_t^{\mathrm{ext}}=\{u_t^i\}_{i=1}^{N_t}
=P_\eta(z_t^{\mathrm{ext}},S_t),
\]

因此 action 表示的维度不随对象总数线性固定增长，只由稀疏 target 分配到可变数量对象。

---

## 4. FDM、IDM 与 PAM 的角色重定义

### 4.1 仓库现状与当前无动作实现路线

本仓库前向预测模块通常称 FDM/FWM。当前 Stage 1 的 `src/domino_action_free/data.py` 实际构造的是一张源图像、固定 `PASSIVE` 指令与一张目标图像，B1/M1 配置的 `history=1, horizon=1` 与此一致。该数据集重写了父类取样逻辑，不会因只修改 YAML 就自动支持多帧；需要改造窗口构造、时间条件、长度检查及生成/评估接口。`src/domino/data.py` 已有按真实 transition 链拼接窗口的逻辑，可以复用，但其旧条件字段不能未经审计直接带入 RGB-only 主任务。

**语义更正：`src/grpo/pam_module.py` 的 PAM 是 Predict Action Model，属于纯文本动作先验/评分模块；并不是将动作转换成力或冲量的执行器。** 原草案对 PAM 的解释与现有代码不一致。下文干预扩展中的力/冲量映射统一称 InterventionDecoder，公式中的 \(P_\eta\) 仅表示该候选解码器。

动作标签缺失与预测区间内没有新外部干预是两个不同条件。只有在已确认的被动片段才可设 \(u^{\mathrm{ext}}=0\)；这不意味着重力、摩擦和接触力为零。历史开始前的推动可以通过当前速度与姿态体现，无需反推出一个虚构动作；若预测期存在未观测外部作用，应保留不确定性或另行定义任务。

对当前被动预测主任务，首选路线是不设置动作变量：

\[
(S_t,c)=E(X),\qquad
\widehat S_{t+\tau_j}=F_{\mathrm{phys}}(S_t,c,\tau_j),\qquad
\widehat I_{t+\tau_j}=D_\theta(X,\widehat S_{t+\tau_j},\tau_j).
\]

其中 \(X\) 是历史图像序列，\(F_{\mathrm{phys}}\) 表示共享的受约束动力学，\(D_\theta\) 可复用现有前向图像模型。状态、物理上下文与内生交互直接进入模型；物理规律体现为共享转移机制与适用约束，不必逐帧生成一个“规律动作”。固定被动提示仅表达任务设定，不保证物理一致。

如果需要保留 SWIRL 的后验—先验学习思想，可另设以下**待实现的可选方案**，不沿用原动作语义：

| 原模块 | 候选新角色 | 可见信息 |
|---|---|---|
| FDM/FWM | 未来帧条件生成器 \(p_\theta(Y\mid X,r)\) | 历史图像与预测的结构化状态/交互表征 |
| IDM | 训练期转移后验 \(q_\phi(r\mid X,Y)\) | 历史与真实未来；只作教师或监督来源 |
| PAM 的先验角色 | 历史条件动力学先验 \(p_\psi(r\mid X,\tau_{1:H})\) | 历史图像/历史状态与目标时间；测试可用 |

这里 \(r\) 表示结构化的状态演化与内生交互，而非外生控制动作，也不等于物理规律本身。可由对象轨迹、姿态与接触关系构成受约束瓶颈；模型共享权重与残差约束承载规律。历史先验必须获得状态证据，不能直接复用仅以过去动作文本为输入的 PAM。模块可以共享视觉编码器或使用小头，不要求加载三个完整大模型。

训练时可使用条件潜变量目标：

\[
\mathcal L_{\mathrm{latent}}
=-\mathbb E_{q_\phi(r\mid X,Y)}\log p_\theta(Y\mid X,r)
+\beta D_{\mathrm{KL}}\!\left(q_\phi(r\mid X,Y)\|p_\psi(r\mid X,\tau_{1:H})\right),
\]

再加入状态监督、先验 rollout 的物理残差及状态—图像一致性。若使用确定性状态头，则改用相应回归/蒸馏目标，不能直接声称存在分布 KL。真实未来只进入教师与监督；必须训练和验证历史先验驱动的生成路径，避免生成器仅在后验条件下表现良好。现有 `PhysicsIDMDataset` 的 physics 接口显式读取 `next_image` 与仿真上下文，因此不能直接把它作为在线历史先验。

推理路径固定为 \(X\rightarrow p_\psi(r\mid X,\tau)\rightarrow D_\theta\rightarrow\widehat Y\)，不调用读取真实未来的后验。完整图像或高容量未来编码不能冒充低维动力学表征；纯自然语言如“继续滑动”“发生碰撞”最多是机制辅助描述，不能替代位置、速度、几何和约束。

原动作似然奖励与互信息训练不能直接迁移：若所有动作都设成同一个 passive/null 标签，则 \(I(A;Y\mid X)=0\)，动作可辨识性目标不再提供所需区分。若将自由文本动作改称物理描述，后验与生成器的相互一致也不等于物理正确。当前先以 SFT、状态预测和可检验物理约束验证方法，不启动 GRPO 或三模型轮换训练。

### 4.2 后续外生干预扩展的模块定义

| 模块 | 角色 | 外生干预扩展中的定义 |
|---|---|---|
| IDM | 从 \((S_t,S_{t+1})\) 恢复已标注动作 | 训练期后验 \(q_\phi(z_t^{\mathrm{ext}}\mid S_t,S_{t+1},c)\)，发现候选外生干预 |
| InterventionDecoder | 候选新增物理执行解码器 | 把结构化 latent intervention 映射为对象级力、力矩、冲量或边界变化 |
| FDM | 给定真实动作预测下一状态 | 给定状态、物理上下文、内生交互图及外生物理输入预测下一状态 |
| Action prior | 根据策略或历史预测动作 | 测试期从过去预测 \(p_\psi(z_t^{\mathrm{ext}}\mid S_{\le t},c)\)，不能读取未来 |

这里的 IDM 只在训练或离线分析时读取 \(S_{t+1}\)。真正预测未来时，必须使用仅依赖历史的 prior，或使用用户显式指定的干预；否则构成未来信息泄漏。

---

## 5. 概率生成模型

### 5.1 生成过程

对一段对象状态轨迹，以下将 \(z_t^{\mathrm{ext}}\) 简写为 \(z_t\)。联合生成分布定义为：

\[
p(S_{1:T},z_{1:T-1},G_{1:T-1},c)
=p(c)p(S_1\mid c)
\prod_{t=1}^{T-1}
p_\psi(z_t\mid S_{\le t},c)
p_\chi(G_t\mid S_t,c)
p_\theta(S_{t+1}\mid S_t,G_t,c,P_\eta(z_t,S_t)).
\]

若直接从像素训练，再加入观测模型：

\[
p_\rho(o_{1:T}\mid S_{1:T})=\prod_{t=1}^{T}p_\rho(o_t\mid S_t).
\]

实际实现中，\(G_t\) 可以由几何规则或可微图构造器确定，此时无需对其显式采样。

需要强调的是，真正外生且未来才发生的干预原则上不能由历史确定性预测。历史 prior 只能表达“无干预”的高概率、数据中干预事件的统计分布，或利用视频中已经出现的施力者线索进行条件预测。若任务要求指定一个未来动作，应由用户、规划器或控制器提供 \(z_t\) 或 \(u_t\)，而不是声称模型从过去准确预知不可观测的外部选择。

### 5.2 训练期后验

近似后验分解为：

\[
q(S_{1:T},c,z_{1:T-1}\mid o_{1:T},m)
=q_\xi(S_{1:T}\mid o_{1:T},m)
q_\lambda(c\mid S_{1:K},m)
\prod_{t=1}^{T-1}q_\phi(z_t\mid S_t,S_{t+1},c).
\]

其中 \(q_\phi\) 是重定义后的 IDM。若元数据给出 \(c\)，可直接条件化而不学习 \(q_\lambda\)。

### 5.3 变分目标

忽略常数后，序列 ELBO 可写为：

\[
\begin{aligned}
\mathcal L_{\mathrm{ELBO}}
=&\ \mathbb E_q\!\left[
\sum_{t=1}^{T}\log p_\rho(o_t\mid S_t)
+\sum_{t=1}^{T-1}\log p_\theta(S_{t+1}\mid S_t,G_t,c,P_\eta(z_t,S_t))
\right]\\
&-\beta_z\sum_{t=1}^{T-1}
D_{\mathrm{KL}}\!\left[
q_\phi(z_t\mid S_t,S_{t+1},c)
\|p_\psi(z_t\mid S_{\le t},c)
\right]\\
&-\beta_cD_{\mathrm{KL}}[q_\lambda(c\mid S_{1:K},m)\|p(c)].
\end{aligned}
\]

KL 项同时完成 posterior-prior 对齐：训练期 IDM 可以看未来，推理期 prior 只能看历史。

### 5.4 事件级扩展

对 release 或一次 push 这类短事件，逐帧独立 \(z_t\) 容易把运动连续变化错误地编码为持续 action。更稳妥的做法是使用事件变量：

\[
z_k^{\mathrm{event}}=(\tau_k,d_k,\text{type}_k,\text{target}_k,\text{param}_k),
\]

分别表示起始时间、持续时间、类型、目标和参数，再由 InterventionDecoder 展开为逐时刻 \(U_{1:T}^{\mathrm{ext}}\)。仅在后续数据支持外生干预识别时比较事件级与逐帧建模。

---

## 6. 物理动力学与约束

### 6.1 一般离散动力学

以刚体为例，可将 FDM 解释为学习或修正下列更新：

\[
M(q_t)(v_{t+1}-v_t)
=\Delta t\,[f_{\mathrm{cons}}(S_t,c)+f_{\mathrm{diss}}(S_t,c)]
+J_t^\top\lambda_t+B(S_t)u_t^{\mathrm{ext}},
\]

\[
q_{t+1}=q_t+\Delta t\,v_{t+1}.
\]

其中 \(J_t^\top\lambda_t\) 表示接触约束或碰撞冲量，\(B u_t^{\mathrm{ext}}\) 表示外生干预。神经 FDM 可直接预测状态增量，也可学习解析积分器的残差：

\[
\hat S_{t+1}=F_{\mathrm{analytic}}(S_t,G_t,c,U_t)+R_\theta(S_t,G_t,c,U_t).
\]

后者通常更有利于样本效率与跨场景泛化。

### 6.2 场景掩码化的物理残差

不存在一个对所有场景都正确的“能量守恒损失”。摩擦和非弹性碰撞本来就耗散能量。因此应依据规律标签或可学习路由器激活约束：

\[
\mathcal L_{\mathrm{phys}}
=\sum_{r\in\mathcal R}w_r(c,\text{scene})\,\|R_r(\hat S_{1:T},c,U_{1:T})\|_1.
\]

可用残差包括：

- 自由落体：\(R_g=\hat q_{t+1}-q_t-v_t\Delta t-\tfrac12g\Delta t^2\)；
- 抛体：水平匀速和竖直恒加速度残差；
- 弹性碰撞：线动量与动能平衡；
- 非弹性碰撞：线动量平衡与恢复系数约束，而非动能守恒；
- Dominoes：非穿透、接触互补、角动量/冲量传播及倒塌时序约束；
- 含外力系统：能量变化需满足 \(E_{t+1}-E_t\approx W_t^{\mathrm{ext}}-D_t\)。

---

## 7. 总损失函数

建议训练目标为：

\[
\begin{aligned}
\mathcal J=&\
\lambda_{\mathrm{obs}}\mathcal L_{\mathrm{obs}}
+\lambda_{\mathrm{state}}\mathcal L_{\mathrm{state}}
+\lambda_{\mathrm{dyn}}\mathcal L_{\mathrm{dyn}}
+\beta\mathcal L_{\mathrm{KL}}\\
&+\lambda_{\mathrm{sparse}}\mathcal L_{\mathrm{sparse}}
+\lambda_{\mathrm{target}}\mathcal L_{\mathrm{target}}
+\lambda_{\mathrm{phys}}\mathcal L_{\mathrm{phys}}
+\lambda_{\mathrm{roll}}\mathcal L_{\mathrm{roll}}\\
&+\lambda_{\mathrm{swap}}\mathcal L_{\mathrm{swap}}
+\lambda_{\mathrm{inv}}\mathcal L_{\mathrm{invariance}}
+\lambda_{\mathrm{graph}}\mathcal L_{\mathrm{graph}}.
\end{aligned}
\]

各项含义如下：

1. **观测重建**

   \[
   \mathcal L_{\mathrm{obs}}=-\sum_t\log p_\rho(o_t\mid S_t).
   \]

2. **状态监督或自监督一致性**

   \[
   \mathcal L_{\mathrm{state}}=\sum_{t,i}\|s_t^i-\hat s_t^i\|_{\Sigma}^{2}.
   \]

3. **单步动力学负对数似然**

   \[
   \mathcal L_{\mathrm{dyn}}=-\sum_t\log p_\theta(S_{t+1}\mid S_t,G_t,c,U_t).
   \]

4. **后验-prior 对齐**

   \[
   \mathcal L_{\mathrm{KL}}=\sum_tD_{\mathrm{KL}}(q_\phi(z_t\mid S_t,S_{t+1},c)\|p_\psi(z_t\mid S_{\le t},c)).
   \]

5. **时间与对象稀疏性**

   \[
   \mathcal L_{\mathrm{sparse}}=\sum_t\|z_t^{\mathrm{gate}}\|_1,
   \qquad
   \mathcal L_{\mathrm{target}}=\sum_t\|z_t^{\mathrm{target}}\|_1.
   \]

6. **长程 rollout**

   \[
   \mathcal L_{\mathrm{roll}}=\sum_{h=1}^{H}\gamma^{h-1}d(\hat S_{t+h},S_{t+h}).
   \]

7. **action swap / 反事实约束**

   对动力学上下文兼容的样本 A、B，交换 \(z^A,z^B\)。若有成对仿真真值，则直接监督反事实轨迹；否则使用循环一致性、受影响区域局部性和机制不变性作为弱监督。

8. **解耦与机制不变性**

   限制 \(z^{\mathrm{ext}}\) 预测场景外观或固定物理参数的能力，并要求跨场景共享 FDM。可采用 total correlation、对抗分类或条件互信息上界，但这些只是归纳偏置，不等同于严格因果识别证明。

实践中应采用 curriculum：先优化状态与单步动力学，再逐步提高 KL、稀疏、长程和反事实项权重，以减少 posterior collapse 或 FDM 忽略 action。

---

## 8. 算法模型框架图

```mermaid
flowchart LR
    subgraph Input["输入与对象化"]
        O["无动作视频 o(1:T)"] --> ENC["对象编码与跟踪"]
        META["可选仿真元数据"] --> CTX["物理上下文编码器"]
        ENC --> ST["对象状态集合 S(t)"]
        CTX --> C["c_phys: g, mu, e, mass, geometry"]
    end

    subgraph Inference["因素推断"]
        ST --> GRAPH["交互图构造器"]
        C --> GRAPH
        GRAPH --> G["G_int(t): contact / collision edges"]
        ST --> IDM["IDM 后验 q(z_ext | S(t), S(t+1), c)"]
        C --> IDM
        ST --> PRIOR["历史 prior p(z_ext | S(<=t), c)"]
        C --> PRIOR
        IDM --> Z["结构化稀疏干预 z_ext"]
        PRIOR -. "推理期" .-> Z
    end

    subgraph Dynamics["物理解码与动力学"]
        Z --> IDEC["InterventionDecoder: type + target + param"]
        ST --> IDEC
        IDEC --> U["对象级外力 / 力矩 / 冲量 U_ext"]
        ST --> FDM["Object-centric FDM"]
        G --> FDM
        C --> FDM
        U --> FDM
        FDM --> NEXT["预测状态 S_hat(t+1:t+H)"]
        NEXT --> DEC["观测解码器"]
        DEC --> FUT["未来视频 o_hat(t+1:t+H)"]
    end

    subgraph Constraints["训练约束"]
        PHY["规律路由物理残差"] -.-> FDM
        ROLL["长程 rollout"] -.-> NEXT
        SWAP["干预交换与反事实"] -.-> Z
        KL["posterior-prior KL"] -.-> IDM
        SP["时间 / 对象稀疏瓶颈"] -.-> Z
    end
```

图中实线表示生成路径，虚线表示训练约束。IDM 的未来状态输入仅在训练期存在；推理期只能走 prior 路径或接受用户指定干预。

### 8.1 训练与推理路径

```mermaid
flowchart TB
    A["训练视频"] --> B["提取 S(1:T) 与 c_phys"]
    B --> C["IDM 使用相邻状态推断 posterior z_ext"]
    C --> D["InterventionDecoder 解码对象级物理输入"]
    D --> E["FDM 单步与多步 rollout"]
    E --> F["重建 + KL + 稀疏 + 物理 + 反事实损失"]
    F --> G["更新编码器 / IDM / prior / InterventionDecoder / FDM"]

    H["测试历史视频"] --> I["提取历史状态与上下文"]
    I --> J{"预测模式"}
    J -->|"被动预测"| K["prior 采样；通常偏向 z=0"]
    J -->|"反事实控制"| L["用户指定或编辑 z_ext / U_ext"]
    K --> M["InterventionDecoder + FDM 长程 rollout"]
    L --> M
    M --> N["未来状态与视频"]
```

---

## 9. 训练算法伪代码

```text
Algorithm: Action-Free Physics-Grounded Latent Intervention Learning

Input:
    video batch O[1:T]
    optional masks, tracks, physical metadata M
    rollout horizon H

for each training step:
    # 1. Object-centric perception
    S[1:T] <- StateEncoderAndTracker(O[1:T], M)
    c_phys <- ContextEncoder(S[1:K], M)

    # 2. Endogenous interaction, not action
    for t = 1 ... T-1:
        G_int[t] <- InteractionGraph(S[t], c_phys)

    # 3. Training-only posterior (redefined IDM)
    z_post[1:T-1] <- IDM(S[1:T-1], S[2:T], c_phys)
    z_post <- StructuredBottleneck(z_post)  # event, target, parameter, sparse gate

    # 4. History-only prior for test-time availability
    z_prior_dist <- ActionPrior(S[1:T-1], c_phys)

    # 5. Physical action decoding and forward dynamics
    U_ext[t] <- InterventionDecoder(z_post[t], S[t])
    S_hat[t+1] <- FDM(S[t], G_int[t], c_phys, U_ext[t])

    # 6. Closed-loop rollout: feed predictions back to FDM
    S_roll[t+1:t+H] <- RolloutFDM(S[t], c_phys, z_post/prior, H)
    O_hat <- ObservationDecoder(S_hat, S_roll)

    # 7. Losses
    L <- observation_reconstruction(O_hat, O)
       + state_and_dynamics_loss(S_hat, S)
       + beta * KL(z_post || z_prior_dist)
       + sparse_event_and_target_loss(z_post)
       + routed_physics_residual(S_roll, c_phys, U_ext)
       + long_horizon_rollout_loss(S_roll, S)
       + interaction_graph_loss(G_int, M)

    if compatible paired or simulated counterfactuals are available:
        L <- L + intervention_swap_counterfactual_loss(...)
    else:
        L <- L + weak_swap_locality_and_cycle_loss(...)

    update all trainable modules using gradient of L

Inference(history O[1:t], optional intervention z_user):
    S[1:t], c_phys, G_int <- encode history
    if z_user is given:
        z[t:t+H-1] <- z_user
    else:
        z[t:t+H-1] <- sample ActionPrior(S[1:t], c_phys)
    return ObservationDecoder(RolloutFDM(S[t], G_int, c_phys, InterventionDecoder(z, S[t]), H))
```

---

## 10. 推荐实现路径

### 阶段 0：数据审计与可识别性检查

先回答四个问题，再决定是否把变量称为 latent intervention：

1. 视频是否包含外部推、抛、释放发生的可见时间段？
2. 是否有相同或相似 \(S_t,c^{\mathrm{phys}}\) 下不同干预导致不同未来的样本？
3. 初始状态、物理参数和干预是否独立变化，还是始终绑定？
4. 是否可从模拟器生成少量成对反事实轨迹作为评测集？

若第 1、2 项均为否，主任务应定位为 passive dynamics world model，而非 action discovery；此时 latent intervention prior 应退化为零，研究重点转向物理上下文识别与长程预测。

### 阶段 1：建立 state-space 强基线

- 优先使用仿真真值、实例 mask、轨迹和对象 ID，先验证动力学方法；
- 统一状态字段与坐标系，估计 \(q,R,v,\omega\)；
- 建立无 action 的 object-centric GNN/FDM 基线；
- 分开报告单步误差与闭环长程误差。

这一步避免同时被视觉感知误差和动作不可识别问题拖累。

### 阶段 2：物理上下文与交互图

- 已知元数据版本：直接使用 \(g,\mu,e,m,\text{geometry}\)；
- 未知元数据版本：从前 \(K\) 帧估计 context posterior；
- 接触图先使用几何规则或模拟器标签，再替换为学习图；
- 使用场景路由的物理损失，不对耗散系统强加能量守恒。

### 阶段 3：事件级 IDM 与干预解码器（后续扩展）

- IDM 输出 event gate、target mask 和连续参数；
- 使用低维或 VQ bottleneck，先约束一次事件只作用于少数对象；
- InterventionDecoder 先使用可解释的力/冲量头，再与黑盒 latent-to-state 头比较；
- 加入大量无外部干预片段，使 \(z=0\) 成为可学习的明确基准。

### 阶段 4：训练历史 prior

- 用 posterior 作为教师，训练仅看历史的 action prior；
- 采用 KL annealing/free bits，防止 prior 或 posterior collapse；
- 推理评测绝不向 IDM 提供未来帧；
- 分别测试 posterior reconstruction、prior forecast、user intervention 三种模式。

### 阶段 5：长程与反事实训练

- 逐渐增加 rollout horizon；
- 在模拟器中生成 matched pairs：相同场景与上下文，只改变推力、方向、作用对象或释放时刻；
- 做 intervention swap、composition、strength interpolation 与 target transfer；
- 将像素质量和物理正确性分开报告。

### 阶段 6：像素级端到端扩展

在 state-space 方案稳定后，再接入视频 tokenizer/decoder。推荐保留显式对象状态辅助头，避免 latent video representation 隐藏物理错误。最终可采用状态轨迹与视频 latent 的双通道预测。

---

## 11. 数据接口建议

每个序列建议统一为：

```yaml
sequence_id: string
frames: [T, H, W, C]
dt: float
objects:
  ids: [N]
  masks: [T, N, H, W]          # optional
  state: [T, N, D_state]       # optional ground truth
context:
  gravity: [3]
  friction: [N]                # or material pairs
  restitution: [N, N]
  mass: [N]
  geometry: [N, D_geometry]
interaction:
  contact_edges: [T, E, 2]     # optional labels
intervention:
  event_time: [K]              # only for held-out evaluation if available
  target_id: [K]
  type: [K]
  physical_parameter: [K, D_u]
split_tags:
  scene_family: string
  object_count: int
  law_family: string
```

即使训练时隐藏 intervention 字段，也应尽可能在合成评测集保留它，用来判断 latent 是否真的对应外生因素。

---

## 12. 实验与消融设计

### 12.1 三层指标

**预测质量**：在每个目标时刻报告 global/motion-region PSNR、SSIM、LPIPS，以及物体位置/姿态误差、有效图像率、空白/损坏率和源帧复制情况。  
**物理正确性**：跨预测帧的运动方向、位移、物体身份与存在性，以及采样率和标注支持的接触关系、规律残差；守恒或平衡条件须计入外力、接触与耗散。稀疏图像中的差分速度不能直接等同于碰撞瞬间速度。  
**状态与图像一致性**：从预测图像序列独立提取的可观测状态是否与目标时刻的预测状态投影相符，并报告提取器的误差及有效覆盖率。仅有 2D 观测时不能把投影重叠直接视为 3D 穿透。

指标按目标时间偏移报告，并按原始轨迹汇总，不能把同一轨迹的多张预测图像当成相互独立的样本。复制源帧、冻结运动可能获得较好的图像指标，必须同时检查运动进展与可见事件结果。FVD 不作为当前少量未来帧任务的必需指标；精确碰撞时序、全过程非穿透等仅在有足够时间分辨率和可靠状态证据时报告，干预有效性留给后续扩展。

### 12.2 当前基线、候选外部模型与必要消融

现有 B0/B1/M1 是同一模型体系的 Stage 1 对照，不构成三种独立世界模型。其结果见 [Stage 1 报告](STAGE1_EXPERIMENT_REPORT.md)：B1 在本轮主要图像指标上优于 M1，但只完成 64-run overfit、单训练 seed 的试验，不能据此认定长期物理一致性。

| 对照 | 当前状态与作用 | 输入和监督边界 |
|---|---|---|
| B0：既有 SWIRL FDM checkpoint | 已有结果；任务适配前的起点 | 不称为从零训练或无预训练模型 |
| B1：Global CE continued-SFT | 已有结果；当前工程主基线 | 换数据或历史长度后需要重新适配，旧分数不可直接横比 |
| M1：Global + Motion-aware CE | 已有结果；运动区域重加权对照 | 不称为物理约束模型 |
| 历史图像序列条件的 RGB-only 未来帧预测 | 待实现或适配；与新方法历史窗口一致的主对照，可沿用 B1 骨架 | 同一数据、历史、目标时刻、输出帧数和训练预算；不输入真实未来状态 |
| SlotFormer | 候选独立外部基线；对象潜表示上的自回归视频预测 | 感知编码器和解码器的训练成本、所用监督单独披露 |
| 对象状态 GNN/FDM | 候选机制对照；检测改进是否仅来自对象表示和交互建模 | 若使用同一视觉前端可比较动力学；若输入真实状态则单独报告 |
| 真实状态/参数条件的动力学与渲染模型 | 待实现的特权信息参考，定位感知与动力学瓶颈 | 不是 RGB-only 公平对手，也不是数学意义上的性能上界 |

外部方法依据：[SlotFormer 官方项目](https://slotformer.github.io/)；[GNS 原论文](https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html)。GNS 原方法使用粒子状态和消息传递；对象级 GNN 是据此类思路设计的对照，不冒充未经修改的 GNS，也不直接等同于 RGB 视频生成器。

最低限度的机制消融应在**同一架构、相同训练标签和预算**下，比较完整方法、移除物理约束、移除状态—图像一致性约束；必要时增加两者均移除的版本。标签数量增加带来的效果与约束机制的效果分别报告。容量或成本不能匹配时明确披露，不将跨模型差异全部归因于物理约束。

先完成图像序列条件的未来帧主基线与同架构消融，再选择一个独立外部基线。各方法保持相同历史截止点、预测时刻、输出帧数、轨迹划分和评估指标；共享解码器的方法统一解码协议，跨自回归/其他生成架构则披露各自协议、采样次数与预算。视频模型只有在支持相同历史条件和目标时刻时才作为适配候选，不要求将本项目扩展为连续视频生成。新增候选目前均未在本仓库验证，不把文献结果计为本项目实测结果。

### 12.3 泛化划分

- 未见过的对象数量；
- 未见过的质量、摩擦、恢复系数组合；
- 单体/双体训练到多体测试；
- 新几何排列和 Domino 间距；
- 新干预强度、方向、对象和时间；
- Sim-to-real，且单独报告感知误差与动力学误差。

“球 + 碰撞训练，零样本泛化到 Dominoes”可作为高难度探索，但不应成为唯一成功标准；更可信的是共享模块迁移、少样本适配和组合泛化。

---

## 13. 关键失败模式与诊断

| 失败模式 | 表现 | 诊断 | 修复方向 |
|---|---|---|---|
| latent 携带未来答案 | posterior 重建好，prior 预测差 | 打乱或交换 latent 后复制原轨迹 | 更窄瓶颈、事件级变量、swap 约束 |
| FDM 忽略 latent | 不同 action 得到相同未来 | intervention sensitivity 接近零 | 增加 matched pairs、干预解码头、平衡 KL |
| 把上下文当 action | latent 可预测 \(g,\mu,e\) | context-action probe | 条件化 IDM、独立性约束、独立变化数据 |
| 把碰撞传播当新 action | Domino 全程 dense action | event gate 不稀疏 | 强化内生交互图和零 action 先验 |
| 未来泄露 | 测试依赖 \(S_{t+1}\) | posterior 指标远高于 prior | 明确区分三种推理模式 |
| 错误物理约束 | 非弹性碰撞被迫守恒动能 | 视觉预测反而异常 | 使用规律路由和能量平衡而非统一守恒 |
| slot 身份切换 | 多物体轨迹跳变 | object ID consistency 下降 | tracking、匹配损失、等变状态更新 |

---

## 14. 最小可行版本与论文级版本

### 最小可行版本（MVP）

1. 选择一个具有可靠图像—状态及时间对齐的被动演化场景，先完成小规模数据与指标验证；
2. 固定历史图像窗口、未来目标时刻与输出帧数，建立相同输入输出的 RGB-only 未来帧预测主基线；
3. 从历史估计对象状态与场景上下文，使用共享动力学预测各目标时刻的状态；
4. 加入适用物理约束，仅在目标时刻解码图像并约束其忠实呈现预测状态；
5. 完成物理约束、状态—图像一致性的同架构消融；
6. 从预测图像序列测量位置、可观测交互、物体保持和图像质量，真实状态输入的结果单独报告。

MVP 的目标是验证：在相同历史图像序列、未来目标时刻和明确的监督预算下，受物理约束的潜状态演化是否改善未来几张预测图像的准确性与跨帧物理一致性，且未以冻结运动或破坏场景完整性换取较低违规率。物理属性回归准确率不替代这一证据。

### 后续干预与反事实扩展（技术储备）

仅在当前主任务得到支持且数据满足干预可识别性条件后，考虑以下证据链：

- 明确的 action-free latent intervention 学习问题；
- 可变对象数的等变表示与事件级结构化 action；
- 对不可识别性的理论陈述及相应结构假设；
- posterior、prior、InterventionDecoder、FDM 一致的概率模型；
- matched counterfactual benchmark 或严谨评测协议；
- 跨对象数、跨物理参数、跨场景的系统泛化；
- 证明 latent 可编辑、可交换、可组合，而不仅能重建；
- 与 SWIRL、无 action FDM、oracle 模型的完整比较和消融。

---

## 15. 推荐论文表述

### 核心研究问题

> 如何仅从历史图像序列建立潜在状态，在状态演化中施加适用物理约束，并生成符合预测运动与交互关系的未来几帧图像？

### 方法贡献候选

1. 历史 RGB 条件下的对象潜状态与共享多步动力学；
2. 考虑接触、耗散与外力适用条件的物理约束；
3. 连接目标时刻潜状态与预测图像的状态—图像一致性机制；
4. 区分外观质量、运动进展和物理违规的评估协议；
5. 使用同架构消融与独立外部模型检验机制有效性。

这些是待验证的研究方向；是否构成新贡献需要进一步文献对照和实验支持。

### 推荐标题

**Physics-Constrained Future Frame Prediction from Image Sequences**

---

## 16. 后续扩展中的模块语义

当前主任务不要求完整保留 FDM-IDM-PAM 骨架。若后续研究干预发现和反事实控制，则采用以下定义：

\[
\text{IDM}=\text{训练期潜在干预后验},
\]

\[
\text{InterventionDecoder}=\text{潜在干预到物理输入的结构化解码器},
\]

\[
\text{FDM}=\text{上下文、内生交互与外生干预条件下的对象级动力学模型}.
\]

干预扩展除满足当前物理一致性目标外，还需要证明：

1. 无外部作用时 latent 正确趋近于零；
2. 物理上下文与内生接触不会被错误编码为 action；
3. 编辑、交换或组合 latent 会产生局部、可预测且符合物理规律的反事实变化；
4. 测试期不读取未来状态，仍能进行被动预测或接受用户干预；
5. 同一模型能够以置换等变的对象表示处理不同对象数量与交互拓扑。

这一扩展研究从被动观察中发现可操作的外生因素；当前项目首先验证受物理约束的状态演化及其在指定未来时刻预测图像中的忠实呈现。
