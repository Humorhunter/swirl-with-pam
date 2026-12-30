# PAM 论文项目状态总览（E / H / G）

> 快照时间：`2026-12-30T03:32Z`（含 2026-12-30 执行修订）
> 当前状态：G4 三体 GRPO 训练已完成（9/9），validation-only 评测队列运行中（3/39 完成）；已按用户确认执行 **21-required 先行 + 暂停 18 个额外 FDM controls + 21-input interim gate** 的 staging amendment（见 `G4_VALIDATION_STAGING_AMENDMENT.md`）。Validation gate/interim gate 均 **pending**；尚无任何 validation 正面结论。
> 口径：本文件只记录事实、协议与当前进度；任何实验数字进入论文前仍须先写入 `EVIDENCE_LEDGER.md`。

## 0. 一眼看懂现在到哪了

```text
已完成  theory/架构推导 | 241 tests | 数据审计 | 9 个 role-SFT | G2 v3 PASS
        G4 训练 9/9（4050/4050 steps） | validation plan_ranking 3/3 阶段
进行中  validation 队列：1 个 action_eval 正在跑；8 GPU 满载
待完成  剩余 35 个阶段：先跑 17 个 gate-required（5 action_eval + 12 FDM）
        第 21 个 gate-required 成功后暂停；先出 21-input interim gate；18 个额外 FDM controls 暂缓
        locked test | H4 物理标签 | C/N 敏感性训练
不能写  任何“PAM/三体提升”正面结论、H1-H4 通过、G3 已通过、物理有效性结论
```

核心判断：**目前完成的是“方法 + 工程 + 预注册训练 + 部分评测采集”，不是“实证假设已验证”。** `plan_ranking` 3 个阶段成功只是产物采集完成，不等同于 H1 通过；必须等 gate report。按 staging amendment，先在第 21 个 gate-required 输入完成后暂停并产出 `validation_stage21` interim gate；这不是完整 39 阶段协议。

---

## 1. E / H / G 分别是什么

三者是**论文的证据与判定体系**，不是模型架构模块；真正架构是 **PAM / FDM / IDM**。

| 符号 | 全称 | 回答的问题 | 在论文中的角色 |
|---|---|---|---|
| **E** | Evidence（证据记录） | 我们实际观察/审计到了什么？ | 事实层。`EVIDENCE_LEDGER.md` 的编号 `E1`–`E27`；每个数字或结论都必须能追溯到一个 E 条目 |
| **H** | Hypothesis（研究假设） | 论文想验证什么科学命题？ | 主张层。`H1`–`H4` 四个可证伪假设，各有预注册主指标、对照与 guardrail |
| **G** | Gate（闸门） | 达到什么标准才允许这样写？ | 判定层。`G0`–`G4`；预先规定 pass/fail 标准，未过 gate 不得写成正面结论 |

关系可以记成：

```text
架构与实验（PAM / FDM / IDM）产生观察
                ↓
        E：证据账本（实际发生了什么）
                ↓
        G：预注册闸门（证据是否达标）
                ↓
        H：论文可以或不可以声称的假设结论
```

- **E 不是实验臂**：例如 `E23` 是“G2 v3 通过”，`E24` 是 G4 协议冻结，`E27` 是“九项训练完成、validation 刚启动”。失败的旧审计（E11/E14/E21/E22）也保留在 E 中，不能删除或改写。
- **H 不是 gate 名称**：`H1`–`H4` 是论文要检验的假设；`G0`–`G4` 是判定这些假设及其他前提是否允许声称的闸门。
- 论文写作纪律：**先有 E，后有 G 判定，再有 H 结论**；不能从训练完成、单个 eval artifact、或训练期 telemetry 直接跳到 H 成立。

---

## 2. 核心架构与论文主线

一个 transition 写作 `T_i = (O_i, A_i, O_{i+1})`；窗口包含历史 `H`、未来观测 `Y`、未来动作计划 `Z`。三体联合建模为：

```text
p(H, Y, Z) = p(H) · p_ψ(Z | H) · p_θ(Y | H, Z)
                     PAM             FDM
```

| 角色 | 数学对象 | 直觉解释 | 在论文/评测中的用途 |
|---|---|---|---|
| **PAM**（Predictive Action Model） | `p_ψ(Z \| H)` | 只看历史，预测接下来应该采取的动作计划（latent action prior） | 为未定的未来动作提供先验；在 H1 评测排序能力，在 H3 中生成 plan 给 FDM 做闭环 rollout |
| **FDM**（Forward Dynamics Model） | `p_θ(Y \| H, Z)` | 给定历史和动作计划，预测未来观测/视频帧 | 世界模型与渲染器；在 H2/G2 中作为冻结打分器，在 H3 中生成未来帧 |
| **IDM**（Inverse Dynamics Model） | `q_φ(Z \| H, Y)` | 看历史和未来观测，反推动作计划 | 训练时提供后验/逆向推理；在 H2 中以动作计划 NLL/准确率评测 |

论文主线：

1. **PAM 作为 latent action prior**：通过 ELBO、后验重加权恒等式与条件互信息下界，把 PAM 的先验与 FDM 的似然、IDM 的后验/逆向推断耦合起来。关键边界：PAM 只能按历史规律重加权已有支持的动作；不能凭空补出 FDM 似然或数据支持里不存在的物理信息。
2. **三体互奖励 GRPO**：用冻结的异构角色作为 scorer/reference，通过 FDM/IDM/PAM 之间的互奖励训练；所有 reward weights、seeds、checkpoint 初始化均已冻结。
3. **反伪影/反坍缩评测**：不能只看 teacher-forced loss 或 token fit；必须看 copy controls、闭环 motion LPIPS、背景/有效帧/覆盖率等 guardrails。

### 2.1 三个训练臂的含义

| 训练臂 | PAM 是否作为策略训练 | PAM 是否给 FDM/IDM 提供奖励 | 科学作用 |
|---|---|---|---|
| `two_body` | 否 | 否 | 无 PAM 的两体基线；检验加入 PAM 是否真的有价值 |
| `no_pam_reward` | 是 | 否 | PAM 自己训练，但不进入 FDM/IDM 的奖励；区分“训练了 PAM”与“PAM 作为循环先验奖励” |
| `full` | 是 | 是 | 完整三体：PAM 既被训练，也作为 FDM/IDM 的循环先验奖励 |

注意：`two_body`、`no_pam_reward`、`full` 是**训练臂**；`plan_ranking`、`action_eval`、`fdm_rollout` 是**评测模式**。一个训练臂会对应多个评测模式，不要混在一起理解。

---

## 3. H1–H4：论文假设与当前进度

| 假设 | 论文问题 | 预注册主评测 | 当前状态 | Gate 状态 |
|---|---|---|---|---|
| **H1 prior accuracy** | PAM 是否真的更偏向真实未来 plan，而不是 copy/shuffled/length-matched 等对照？ | `plan_ranking`：PAM 对 true 与 length-matched 的 per-token plan NLL 对比 + ranking accuracy（辅以 copy/noop/shuffled） | G4 full 臂 3 个 seed 的 `plan_ranking` 阶段均已完成产物采集（3/3）；尚未做 gate 判定 | **pending** |
| **H2 variance reduction** | 加入 PAM 奖励是否改善 IDM 的 plan NLL/accuracy，同时不损害生成多样性/格式？ | `action_eval`（IDM）：`full` vs `no_pam_reward`；含多样性/非法率 guardrails | 6 个 gate 必需 `action_eval` 阶段：1 个运行中、5 个 pending | **pending** |
| **H3 closed-loop motion** | PAM 生成的 plan 经 FDM 闭环生成的未来视频，是否比匹配对照有更好的 motion LPIPS？ | `fdm_rollout`：主对比 `full PAM→FDM` vs `full copy`，以及 vs `no_pam_reward PAM→FDM`；支持对比 `two_body copy`；带背景/有效帧/copy/coverage/collapse guardrails | 12 个 gate 必需 FDM 阶段全部 pending（30 个 FDM 阶段均未开始） | **pending** |
| **H4 persistence & physical validity** | 结果是否跨 seed 方向一致 + locked test 复现 + 物理状态/接触是否真实？ | 方向持久性依赖 H3 三 seed 结果；locked test 后做第四个 primary test；物理部分需独立验证标签 | persistence 等待 H3；**物理有效性 BLOCKED**（无 verified physical labels） | **pending / blocked** |

补充：

- `E15` 是早期的 **supervised PAM plan-ranking diagnostic**（监督角色排序诊断），不是 G4 full-arm 的正式 H1 gate 判定；两者相关但不能混写。
- H3 的 guardrails 包括：背景 LPIPS 非劣（tolerance `+0.02`）、有效帧率、blank/corrupt rate、source copy rate、motion metric coverage、collapse-screen failure rate 等；任一关键 guardrail 失败都影响通行。
- H4 物理有效性**不能**靠当前 30 个 FDM 阶段解决；缺独立物理标签就是 blocked，不能用动作摘要或临时偏移替代。

---

## 4. G0–G4：闸门状态

| Gate | 检验内容 | 当前状态 | 关键证据/说明 |
|---|---|---|---|
| **G0** 工程与可复现 | 测试、数据/协议/配置/拆分隔离/评测管线完整性 | **PASS** | 241 passed, 3 warnings；主数据与敏感性网格审计通过；`id_test`/`ood_test` 未用于选择 |
| **G1** loss-vs-rollout 诊断 | teacher-forced fit 是否能掩盖 copy collapse | **正面表述 FAIL（保留诊断）** | Dominoes pilot 的 `NO_CLEAR_MOTION_GAIN`；仅作为 scoped diagnostic，不是正面结果 |
| **G2** FDM reward validity | 冻结 FDM reward 是否能把 true plan 排在 copy/noop/shuffled/length-matched 及扰动映射之前 | **v3 PASS；初版/v1/v2 FAIL** | E11/E14/E21/E22 失败保留；E23：v3 在 3/3 seeds 通过 common + nested checks（256/256 nested-order wins/seed）；不得把 v1/v2 说成通过 |
| **G3** 独立 closed-loop gate | PAM→FDM 闭环是否可用 | **未单独执行** | 旧计划中的独立 G3 没有单独跑；其闭环问题已并入当前 G4 rev2 validation gate（H3 的 PAM→FDM 对比）。在 gate report 生成前不能称 G3 通过 |
| **G4** 三体 vs 匹配消融 | 9 项训练（3 arms × 3 seeds）+ 39 阶段 validation 评测 + 21 输入 gate | **训练完成；validation 进行中；gate pending** | 训练：450/450 steps × 9 = 4,050 steps，返回码均 0，无 OOM/error；评测：3/39 完成，1 运行中，35 待跑；无 validation 结果，无 gate report |

**门禁纪律**：G2 通过的是冻结的 **v3** reward protocol；G4 仍是预注册实验，训练完成 ≠ 假设通过。H1–H3 必须等 `gate_val` 报告；H4 物理仍 blocked。

---

## 5. 已完成 vs 未完成清单

### 5.1 已完成

- **理论与论文骨架**：PAM/FDM/IDM 的联合 ELBO、后验重加权、条件互信息下界、冻结互奖励与 GRPO 推导；主稿 `main.tex`/`main.pdf` 与 workshop 版本已更新并编译。
- **工程与复现（G0）**：本地 241 tests passed；数据构建/审计、tokenizer/VQ 配置、prompt 与 `<eoi>` 细节、split guard、reward/reference 分离、评测与 merge-shard 校验已实现并有测试。
- **数据阶段**：主 `(C,N)=(3,2)` 与敏感性网格 `(1,2)/(2,2)/(3,3)` 的审计完成（E12/E16）；无 split overlap / invalid sample 问题。
- **角色 SFT**：3 roles × 3 seeds 的 9 个 role checkpoints 已训练并锁定。
- **G2 恢复审计**：v1/v2 失败并保留；v3 CE-anchored ordinal triplet 协议通过全部 common/nested checks（E23）。
- **诊断结果**：PAM supervised plan ranking 诊断（E15）；旧 IDM cap-128 诊断（E17/E19，明确标记截断限制，不能当主 H2 结果）。
- **G4 三体训练**：`two_body` / `no_pam_reward` / `full` × seeds 42–44，共 9/9 作业完成；每项 450 optimizer steps，总计 4,050/4,050，2026-12-30T02:15:10Z 全部结束，return code 0，无 OOM/error（E27）。
- **Validation 队列已启动**：39 阶段全部通过预检；3 个 `plan_ranking` 阶段成功完成（分别约 370.8s / 430.8s / 360.8s，共约 19.4 分钟）。

### 5.2 正在进行

- **Validation-only 评测队列**（运行中；最近进度见远端 `g4_v3_eval_queue.log`）：
  - 启动快照（`2026-12-30T03:23Z`）：**3/39 success，1/39 running，35/39 pending**；`eval_h2_full_s42`（`action_eval`, IDM）自 02:34:53Z 开始，约 03:30Z 时多数 shard 为 `220/396`（仍有 1 个 shard 从 `200/396` 追平）。
  - 剩余：先跑 5 个 `action_eval` + 12 个 gate-required FDM；随后按 **staging amendment** 暂停，18 个额外 FDM controls 暂缓，先产出 21-input interim gate。
  - 8 张 GPU 均满载（单阶段内 8 shard 并行，一卡一进程）；队列保持阶段串行，未追加并行 stage。
  - **Watcher 已部署并运行**：远程 PID `1821268`，启动于 `2026-12-30T03:30:59Z`；脚本 `/data/swirl-with-pam/tmp/pause_g4_validation_after_gate_inputs.py`（本地源 `scripts/pause_g4_validation_after_gate_inputs.py`）。当 21 个 gate-required job 全部 `success` 时，它会 `SIGSTOP` 队列 supervisor、终止并清理可能已启动的 optional 阶段、把 optional `running`/`failed` job 重置为 `pending`、写 `status="paused_after_gate_required"`，随后自动运行 21-input interim gate 到 `gates/validation_stage21/`。
  - 正式 validation gate 尚未生成；由于首次运行在第 21 阶段被暂停，`gates/validation/` 不会自动产生，只有明确恢复 18 个 controls 并完成 39 阶段后才会运行。

### 5.3 未完成 / 尚未开始

- 剩余 **35 个 validation 阶段**（5 action_eval + 30 fdm_rollout）；按 2026-12-30 执行修订，先完成其中 17 个 gate-required 后暂停，剩余 **18 个额外 FDM controls** 待 interim gate 结果后再决定是否恢复。
- **Interim gate report**（21 个 gate-required 输入，`gates/validation_stage21/`）及 H1–H3 阶段性判定；正式 **validation gate report**（39 阶段完整协议，`gates/validation/`）仅在恢复并完成 18 个额外 controls 后产生。两者都须按预注册口径记录到 `EVIDENCE_LEDGER.md`，且不得混淆。
- **Locked test**：`id_test` / `ood_test` 仍锁定；须等全部 validation 完成并写出 final freeze manifest 后，仅用 `--allow-test` 评一次。
- **H4 物理有效性**：缺独立验证的物理状态/接触标签，保持 blocked；当前队列和额外 FDM controls 都不会改变这一点。
- **C/N 敏感性训练**：只有数据审计，训练尚未开始；不能声称 C/N robustness。
- **其他未跑模型对照**（按执行计划记录）：FDM-only / IDM-only / copy-shuffled-plan model controls 等，不在当前主 gate 的 39 阶段内。
- **最终计算账目与论文结果节**：需等 gate report 后据实填写；当前不得填正面三体/PAM 结果。

---

## 6. 30 个 `fdm_rollout` 阶段是否都必要？

先说结论：

- **对正式 H3 gate 数学判定：只有 12 个 FDM 阶段必需；18 个额外 controls 不是 gate 计算所必需。**
- **对当前冻结的 39 阶段完整协议与论文防御性报告：30 个都被预注册，且原队列会在全部 39 阶段结束后才自动产出 gate；因此按原协议它们实际上都会挡住 gate 结果。**
- **不能静默删减**：validation 已经开始，post-freeze 规则禁止改 evaluation seeds、metrics、max_new_tokens 或协议；如需缩成 21 输入，必须明确、留痕并披露范围。**2026-12-30 用户已确认采用这一执行修订**：先完成 21 个 gate-required、暂停 18 个额外 controls、先出 21-input interim gate；见 `G4_VALIDATION_STAGING_AMENDMENT.md`。若最终不恢复 18 个 controls，论文只能报告修订后的 21/39 范围，不能声称完成完整 39 阶段协议。

### 6.1 数量分解

| 类别 | 阶段数 | 每个 seed 的组成 | Gate 必需？ | 作用 |
|---|---|---|---|---|
| `plan_ranking` | 3 | full PAM × 1 | 是 | H1 |
| `action_eval` | 6 | full IDM ×1 + no_pam_reward IDM ×1 | 是 | H2 |
| **Gate-required FDM** | **12** | `full_fdm_pam`、`full_fdm_copy`、`no_pam_reward_fdm_pam`、`two_body_fdm_copy`（各 seed） | **是** | H3 两个主对比 + 支持对比 |
| **额外 FDM controls** | **18** | full 臂另有 `noop`、`no_plan`、`shuffled`、`length_matched`、`perturb_1`、`perturb_2`（×3 seeds） | **否**（不进 gate 的 21 个 artifact） | 额外稳健性/混杂控制/审稿防御 |
| **FDM 合计** | **30** | 每 seed 10 个 FDM（full 8 + no_pam_reward 1 + two_body 1 中的 FDM 部分） | 12 必需 + 18 额外 | — |
| **总队列** | **39** | 3 + 6 + 30 | Gate 只读取 21 个 | — |

H3 的 12 个必需 FDM 阶段分别回答：

1. `full_fdm_pam` vs `full_fdm_copy`：同一 `full` FDM checkpoint，只换 plan 来源（PAM 生成 vs 重复最后动作），隔离“plan 质量”，控制模型/格式；
2. `full_fdm_pam` vs `no_pam_reward_fdm_pam`：隔离 PAM 作为奖励训练路径的作用；
3. `two_body_fdm_copy` 作为支持对比：与 `full` PAM→FDM 方向一致。
4. 配套 guardrails（背景 LPIPS、有效帧率、copy rate、coverage、collapse 等）也在 H3 gate 中判定。

额外 18 个 controls 的作用：

- `no_plan`：FDM 完全不看 plan，检验模型是否真的使用 plan；
- `noop`：退化 plan 对照；
- `shuffled`：其他窗口的 plan，控制“任意非空 plan”效应；
- `length_matched`：控制 plan 长度/格式混杂；
- `perturb_1` / `perturb_2`：有序扰动/敏感性检查。
- 这些对论文的完整 copy/control 报告和审稿防御有价值，但**不参与形式 gate 的 21 个输入计算**；它们也**不能**解决 H4 物理标签缺失问题。

### 6.2 队列顺序与影响

队列排序是：**plan_ranking → action_eval → gate-required FDM（12）→ 额外 FDM（18）→ validation gate**。

- Gate 判定代码只需要 21 个 artifact，但原自动队列脚本在全部 **39** 个阶段跑完后才调用 gate；所以额外 18 个 FDM 不只是“以后补”，而是会**挡在 gate 报告前面**。
- 成本上，18 个额外 FDM 约占全部 FDM 时间的 60%（见下节），粗估多等约 **10 天**；若只按 21 输入跑，gate 最早可在大约 **7–8 天后**出现，但这就不是当前冻结的 39 阶段协议结果，必须显式修订并披露。
- **当前执行决定（2026-12-30）**：采用有记录的执行修订，先跑 21 个 gate-required，然后暂停队列、先产出 `validation_stage21` interim gate；18 个额外 controls 仅在 H1–H3 有支持性结果且负责人确认后恢复。无论是否恢复，都不改动 gate 数学判定，并在论文/ledger 如实披露实际完成范围；绝不能在论文里声称跑完了未被执行的 39 阶段协议。

---

## 7. 时间预计：当前估算与修正

### 7.1 已有实测

| 阶段类型 | 实测/历史数据 | 折算 |
|---|---|---|
| `plan_ranking` | 3 阶段已完成：370.8s / 430.8s / 360.8s | 合计约 19.4 分钟（约 0.1h/stage） |
| `action_eval`（当前 cap=256） | `eval_h2_full_s42` 自 02:34:53Z 起跑；02:50:53Z 时每 shard 60/396；16 分钟约 60 条，折算全阶段约 1.5–1.9h | 6 个 action 阶段合计约 **9–11h** |
| 旧 `action_eval`（历史 cap=128） | 单体约 56.8min；两阶段并发约 120min | **不能直接套用**到当前 cap=256；新阶段约慢 2 倍，与 cap 翻倍一致 |
| 旧 FDM `copy`（历史） | 4 generation seeds；2 个阶段并发共享 8 GPU：22.6h 后各 shard 到 `320/396` | 两阶段并发外推约 `22.6 × 396/320 ≈ 28.0h`；折算单阶段独立约 13–14h（参考旧 IDM 单体比两阶段并发总计快约 5%） |
| FDM `pam` 阶段 | 额外每 sample × 4 generation seeds 运行 PAM 生成 plan（cap=256） | 尚无实测；相对 `copy` 估计增加约 10–20%，约 **14.5–16h/stage**；首个 PAM FDM 阶段后校准 |

### 7.2 总计估算（按 2026-12-30 执行修订）

- 30 个 FDM 阶段：24 个非 PAM 阶段 × 13–14h + 6 个 PAM 阶段 × 14.5–16h ≈ **400–432h ≈ 16.7–18.0 天**。
- 剩余 action_eval：约 **9–11h ≈ 0.4–0.5 天**；plan_ranking 已完成；合并/模型加载等开销很小。
- 其中：
  - 12 个 gate-required FDM（6 非 PAM + 6 PAM）≈ **6.9–7.5 天**；
  - 18 个额外 FDM controls ≈ **9.8–10.5 天**。
- **按 staging amendment 的 21-input interim gate ETA**：从 2026-12-30T03:30Z 起约 **7.4–8.0 天**，大致在 **2027-01-06 至 2027-01-07**；实际以首个 FDM 阶段耗时为校准。
- **若 interim gate 后决定恢复 18 个额外 controls 并完成 39 阶段正式 gate**：在 interim 时间上再加约 **9.8–10.5 天**，总 ETA 约 **17–19 天（约 2.5 周；保守上界 3 周）**，大致落在 **2027-01-16 至 2027-01-18**。

### 7.3 与之前估计的差异

- 之前粗估“2.5–3 周”**方向正确**，可作为保守区间；当前细化中心值约 **17–19 天（约 2.5 周）**。
- 之前把 `action_eval` 按旧 57min/stage 估 6 阶段约 6h，**偏低**；新 cap=256 实测折算约 1.5–1.9h/stage，6 阶段约 9–11h。由于 FDM 占比大，对总 ETA 影响约半天，不改变 2.5 周量级。
- 最大不确定性来自**第一个实际 FDM 阶段**（尤其首个 PAM→FDM 阶段）以及多进程/单进程吞吐差异；首个 FDM 阶段结束后应立即用真实 `duration_sec` 重新校准，不能把当前估算当承诺。

---

## 8. 冻结规则（当前必须遵守）

1. **不得修改** validation seeds、generation seeds `42,43,44,45`、`max_new_tokens=256`、metrics、guardrails、reward weights、训练 seeds `42,43,44`、模型初始化、数据或 checkpoint 选择规则。
2. 失败阶段只能以**完全相同配置/seed/初始化**重试并记录；不得趁重试改参数。
3. 最终评测只用最后迭代（iter2）checkpoint，不做 validation-based early stopping / 选优。
4. `id_test` 和 `ood_test` 保持锁定；等全部 validation 完成并写 final freeze manifest 后，才可只用 `--allow-test` 评一次。
5. Gate 结果未出前，禁止写：三体 GRPO 提升、PAM→FDM 闭环提升、H1–H3 通过、G3 通过、C/N 稳健、物理状态/接触准确等正面结论；H4 物理仍 blocked。
6. 新数字必须先写入 `EVIDENCE_LEDGER.md`，再进入论文。保留负结果与旧失败 gate 记录。
7. 共享只读资产不可修改；不在共享节点抢跑额外 GPU 任务；当前队列已占满 8 GPU，保持阶段串行。
8. 2026-12-30 的 staging amendment 只改执行顺序/暂停点，不改冻结数值或 gate 数学；其范围与披露要求见 `G4_VALIDATION_STAGING_AMENDMENT.md`。

---

## 9. 关键文件与下一步

- 证据与假设：`docs/PAPER/EVIDENCE_LEDGER.md`、`docs/PAPER/EXECUTION_PLAN.md`、`docs/PAPER/IMPLEMENTATION_PLAN.md`
- 冻结协议：`docs/PAPER/G4_THREE_BODY_V3_PROTOCOL.md`、`docs/PAPER/G4_THREE_BODY_V3_PROTOCOL.json`
- 执行修订：`docs/PAPER/G4_VALIDATION_STAGING_AMENDMENT.md`
- 论文稿：`docs/PAPER/main.tex` / `main.pdf`、`docs/PAPER/PAPER_DRAFT.md`、`docs/PAPER/PAPER_OUTLINE.md`
- 远端运行状态：`/data/swirl-with-pam/repo/outputs/paper_pam/g4_v3/eval_queue_status.json`
- 远端队列日志：`/data/swirl-with-pam/logs/g4_v3_eval_queue.log`
- Watcher 日志：`/data/swirl-with-pam/logs/g4_v3_pause_after_gate_inputs.log`；interim gate 日志：`/data/swirl-with-pam/logs/g4_v3_gate_val_stage21.log`
- Interim gate 输出目录（21 输入）：`/data/swirl-with-pam/repo/outputs/paper_pam/g4_v3/gates/validation_stage21/`
- 正式 Gate 输出目录（39 阶段）：`/data/swirl-with-pam/repo/outputs/paper_pam/g4_v3/gates/validation/`

接下来的顺序：

1. 等 `eval_h2_full_s42` 完成，记录其实际 `duration_sec`，校准 256-cap action_eval 预估；继续确认后续 5 个 action_eval。
2. 第一个 FDM 阶段开始后，用实际 8-GPU 单阶段耗时校准非 PAM / PAM FDM 估算。
3. Watcher 在第 21 个 gate-required 成功后自动暂停队列并运行 `validation_stage21` interim gate；检查 `interim_gate` 字段与 `gate_report.json/.md/.csv`，分别报告 H1–H3，并注意 H4/`claim_eligible` 预期因 locked test/physical labels 为 false。按规则先更新 `EVIDENCE_LEDGER.md`。
4. 仅在 H1–H3 有支持性结果且负责人确认后，恢复原队列运行 18 个额外 controls 并产出正式 39 阶段 gate；若决定不恢复，在论文/ledger 披露实际只完成 21/39 个阶段。
5. Gate 完成且 final freeze manifest 写出后，才考虑 locked test（一次性 `--allow-test`）；H4 物理标签和 C/N 敏感性训练另行安排，不能用当前队列替代。
