# SWIRL 三体互推框架 — 设计文档

## 现状：SWIRL 的双体互推

原始 SWIRL 的两个模型互为 reward 模型：

```
FDM:  (O_t, A_t)           →  O_{t+1}       ← IDM 评估这个预测
IDM:  (O_t, O_{t+1})       →  A_t            ← FDM 评估这个预测

GRPO 循环:
  训练 FDM:  策略=FDM,  奖励=冻结IDM
  训练 IDM:  策略=IDM,  奖励=冻结FDM
```

---

## 提案：三体互推（FDM + IDM + PAM）

### 定义

| 模型 | 输入 | 输出 | 物理含义 |
|---|---|---|---|
| **FDM** (Forward Dynamics) | O_{t-k...t} + A_{t-k...t} | O_{t+1...t+n} | 给定近因历史，预测未来观测 |
| **IDM** (Inverse Dynamics) | O_{t-k...t} + O_{t+1...t+n} | A_{t+1...t+n} | 给定相邻观测，推断期间动作 |
| **PAM** (Predict Action Model) | A_{t-k...t} | A_{t+1...t+n} | 给定动作历史，预测未来动作 |

### 三者的拓扑关系

```
            ┌─────────────────────────────────────┐
            │   PAM（动作先验）                    │
            │   A_{t-k...t} → A_{t+1...t+n}      │
            └──────────┬──────────────────────────┘
                       │ 生成的 A
                       ↓
O_{t-k...t} ──→ ┌──────────────────────┐
                 │       FDM           │──→ O_{t+1...t+n}
O_{t-k...t} ──→ │  (正向动力学)        │
                 └──────────────────────┘
                       │
                       ↓
O_{t-k...t} ──→ ┌──────────────────────┐
                 │       IDM           │──→ A_{t+1...t+n}
O_{t+1...t+n}─→ │  (逆动力学)          │
                 └──────────────────────┘
```

**闭环约束关系：**

```
A_past → PAM → A_pred → FDM(with O_past) → O_pred → IDM → A'_pred
                                                               ↓
                                                 A_pred ≈ A'_pred ?（cycle consistency）
```

---

### GRPO 训练循环

三个模型**轮流训练**，每次训练一个，另外两个冻结做 reward：

#### Iteration 1: 训练 FDM

```
策略 (FDM):  给定 O_{t-k...t} + A_{t-k...t}  → 生成 O_{t+1...t+n}
                                       ↓
奖励 1 (IDM):  P(A_{t+1...t+n}  |  O_{t-k...t}, O_{t+1...t+n}_pred)
              ↑ 生成图能否还原出真实动作？
              
奖励 2 (PAM):  P(A_{t+1...t+n}_true  |  A_{t-k...t})
              ↑ 在生成的观测下，真实动作是否符合动作先验？
              
联合奖励 = α·Reward_IDM + β·Reward_PAM
```

#### Iteration 2: 训练 IDM

```
策略 (IDM):  给定 O_{t-k...t} + O_{t+1...t+n}  → 生成 A_{t+1...t+n}
                                       ↓
奖励 1 (FDM):  P(O_{t+1...t+n}  |  O_{t-k...t}, A_{t+1...t+n}_pred)
              ↑ 预测动作能否还原出真实观测？
              
奖励 2 (PAM):  P(A_{t+1...t+n}_pred  |  A_{t-k...t})
              ↑ 预测动作是否符合动作先验？

联合奖励 = α·Reward_FDM + β·Reward_PAM
```

#### Iteration 3: 训练 PAM

```
策略 (PAM):  给定 A_{t-k...t}  → 生成 A_{t+1...t+n}
                                       ↓
奖励 1 (FDM):  P(O_{t+1...t+n}  |  O_{t-k...t}, A_{t+1...t+n}_pred)
              ↑ PAM预测的动作能否通过FDM生成合理的观测？
              
奖励 2 (IDM):  P(A_{t+1...t+n}_pred  |  O_{t-k...t}, O_pred)
              ↑ cycle consistency: A → FDM → O → IDM → A'，A' ≈ A？

联合奖励 = α·Reward_FDM + β·Reward_IDM
```

---

### Loss 计算细节

每个模型训练时的 loss 由两部分组成：

#### 1. GRPO Policy Loss（标准）

```python
# 以 FDM 为例：
advantages = (rewards - mean(rewards)) / std(rewards)
policy_loss = -mean(advantages * log_prob(generated_tokens))
kl_loss = kl_divergence(policy, ref_policy)
total_loss = policy_loss + beta * kl_loss
```

#### 2. Reward 计算（FDM 训练时）

```python
reward = alpha * idm_score + beta * pam_score

# IDM score:
#   冻结的 IDM 看 (O_past, O_generated) → 预测 A
#   reward_idm = -CE(A_true, A_pred)  (越能还原真动作越好)

# PAM score:
#   冻结的 PAM 看 (A_past) → 预测 A
#   注意：这里评估的是真实 A_true 在 PAM 下的概率
#   reward_pam = log P(A_true | A_past)
```

#### 3. 关键区别

| 模型 | 策略生成的内容 | 奖励信号的来源 | 奖励衡量什么 |
|---|---|---|---|
| FDM | O_{t+1...t+n}（图像） | IDM: 从生成图推断动作的准确度 | 图像质量 |
| | | PAM: 真实动作在动作先验下的概率 | 观测与动作的一致性 |
| IDM | A_{t+1...t+n}（文本） | FDM: 从预测动作还原观测的准确度 | 动作质量 |
| | | PAM: 预测动作在动作先验下的概率 | 动作合理性 |
| PAM | A_{t+1...t+n}（文本） | FDM: PAM动作能否生成合理观测 | 动作的物理合理性 |
| | | IDM: cycle consistency | 动作->观测->动作闭环 |

---

## 分析：这个思路合理吗？

### ✅ 合理的地方

**1. PAM 提供了动作先验（Action Prior）**
PAM 不依赖观测，纯粹从动作序列中学习模式。在真实世界中，动作往往有内在的结构（如"跑步"时腿交替摆动），PAM 可以捕捉这种结构。

**2. 闭环约束防止模式坍塌**
两体互推中，FDM 可能学到"生成模糊图像→IDM 给出中等奖励→停滞"。三体互推中 PAM 提供了额外的约束维度。

**3. Cycle consistency 是已被验证的方法**
CycleGAN、Vid2Vid 等都用过双向一致性。这里是 FDM↔IDM 之间的 cycle，外加 PAM 作为先验。

### ⚠️ 需要注意的问题

**1. PAM 的适用性取决于动作数据的性质**

```
如果 A = "person running forward"（连续自然语言描述）
  → PAM 很难学到有意义的动作先验（文本跳跃大）
  
如果 A = [x, y, z, roll, pitch, yaw]（连续控制信号）
  → PAM 能学到平滑、加速度约束等物理先验
```

SWIRL 的 ByteMorph 数据中动作是 Describe-it / Non-fixation instruction 等自然语言文本（[gen_images_bytemorph.py:99](src/evaluation/bytemorph/gen_images_bytemorph.py#L99)），可能不利于 PAM。

**2. PAM 的训练数据从哪里来**

目前视频数据集中每个 JSONL 行只有一对 `(input, output, action)`。PAM 需要**连续的动作序列**——需要先确保数据中有时序连贯的动作标注。

**3. 序列化输出是最大工程难点**

三体互推假设所有模型都输出**序列**（n 帧图像或 n 条动作），这比单步输出难得多：

```python
# 当前 GRPO 生成逻辑（固定 1024 token，强制图像词表）
gen_kwargs = {
    "max_new_tokens": 1024,
    "min_new_tokens": 1024,
    "logits_processor": image_logits_processor,  # 只允许图像词表
}

# 如果要序列生成（交替图像+文本），需要：
# 1. 动态切换 logits_processor
# 2. 变长生成控制
# 3. 对每个 step 分别计算 reward
```

**4. 训练成本**

每个 iteration 需要：
- 加载 3 个模型（FDM + IDM + PAM，每个都是 7B）
- 轮流训练，每个都需要 GPU 推理其他两个

需要仔细设计显存管理（CPU offloading 等）。

---

## 与原始 SWIRL 的关系

```
原始 SWIRL:    FDM ←→ IDM    (两体，单步)
              ↓
扩展 1:    FDM_seq ←→ IDM_seq    (两体，序列)
              ↓
扩展 2:    FDM_seq ←→ IDM_seq    (三体，序列)
                     ↕
                   PAM_seq
```

当前已经实现了扩展 1（序列输入+单步输出）。三体互推是在此基础上：
- 把输出也改为序列
- 加入 PAM
- 三个模型轮流训练

---

## 下一步建议

1. **先确认 PAM 在数据上的可行性** — 你的动作数据是自然语言还是结构化控制信号？序列中的动作是否有可预测的模式？

2. **先跑通"序列输出"** — 在三体互推之前，先把单模型从"固定 1024 tok 输出一张图"改为"变长输出图+动作序列"。这是最大的工程依赖。

3. **PAM 是否也应该看观测？** 如果 PAM 改为 `(O_{t-k...t}, A_{t-k...t}) → A_{t+1...t+n}`，就变成了"条件动作预测"（给定观测+动作历史，预测未来动作），这样 PAM 和 FDM 形成完整的双向映射。但这与 IDM 的区别是什么——IDM 是"从观测中提取动作"，PAM 是"从历史推断未来动作"，两个角色不同。
