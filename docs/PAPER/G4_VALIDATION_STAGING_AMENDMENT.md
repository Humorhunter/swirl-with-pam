# G4 Validation Staging Amendment（2026-12-30）

> 状态：执行顺序修订（active execution amendment），**不修改冻结协议的任何数值、指标、阈值、seeds 或 checkpoint 规则**。  
> 记录时间：`2026-12-30T03:32Z`；用户于本次会话确认按“先 21 个 gate-required、暂停 18 个额外 FDM controls、先看 interim gate”的方向执行。

## 1. 修改内容

原冻结队列顺序为：3 个 `plan_ranking` + 6 个 `action_eval` + 30 个 `fdm_rollout` = 39 阶段，自动队列在 39/39 完成后才运行 validation gate。

本次执行修订为：

1. 队列继续运行前 **21 个 gate-required artifacts**：
   - `plan_ranking` × 3；
   - `action_eval` × 6（`full` 与 `no_pam_reward`）；
   - gate-required `fdm_rollout` × 12：`full_fdm_pam`、`full_fdm_copy`、`no_pam_reward_fdm_pam`、`two_body_fdm_copy`（seeds 42/43/44）。
2. 在第 21 个 gate-required 阶段成功后，watcher 立即暂停队列，**不自动进入 18 个额外 full-arm FDM controls**：
   - `noop`、`no_plan`、`shuffled`、`length_matched`、`perturb_1`、`perturb_2` × seeds 42/43/44。
3. 先用同一冻结 gate 规则对这 21 个 artifact 运行 **interim gate**，输出到独立目录：
   - `/data/swirl-with-pam/repo/outputs/paper_pam/g4_v3/gates/validation_stage21/`
   - 日志：`/data/swirl-with-pam/logs/g4_v3_gate_val_stage21.log`
   - 参数：`--bootstrap_samples 2000 --seed 42 --alpha 0.05 --expected_split val --require_training_seeds 42,43,44 --allow_failure`，并显式传入 21 个 arms。
4. `gates/validation/` 正式 gate 目录在额外 18 个 controls 完成前不产生；若后续恢复，重新运行原队列脚本，已有成功 artifact 会被校验后跳过，再完成 18 个 controls 与正式 gate。

## 2. 保持不变的内容

- 冻结文件 `G4_THREE_BODY_V3_PROTOCOL.md` / `.json`、`compare_arms.py` 等协议 hash 不修改。
- H1–H4 假设、主指标、guardrails、Holm 校正、阈值、bootstrap 设置、training/validation/generation seeds、checkpoint 选择规则、`max_new_tokens=256` 均保持不变。
- 21 个 gate 输入与 18 个额外 controls 的划分本来就由 gate 计算范围决定；本次只改**执行顺序与是否先暂停**，不改 gate 数学判定。
- 18 个额外 controls 不参与 H1–H3 gate 计算；它们也不能解决 H4 的 locked test / physical labels 缺失。

## 3. 运行记录

- Watcher 脚本（本地仓库）：`scripts/pause_g4_validation_after_gate_inputs.py`
- Watcher 远程副本：`/data/swirl-with-pam/tmp/pause_g4_validation_after_gate_inputs.py`
- Watcher 启动：`2026-12-30T03:30:59Z`，远程 PID `1821268`
- 暂停状态写入 `eval_queue_status.json`：`status="paused_after_gate_required"`，`paused_at`/`pause_reason` 留痕；可能被提前启动的 optional 阶段若为 `running`/`failed` 会重置为 `pending`。
- Interim gate 状态追加在 `eval_queue_status.json` 的 `interim_gate` 字段，包含 `output_dir`、`report_path`、`claim_eligible`、`gates` 摘要与返回码。

## 4. 解读与报告纪律

- Interim gate 报告必须标记：**21/39 gate-required 输入、validation-only、18 个额外 controls 暂缓、locked test 未运行**。
- 由于 H4 需要的 locked test 与 `physical_labels_verified=true` 尚不存在，interim gate 中 `gates.H4.passed=false`、`claim_eligible=false` 是预期现象；阶段性判读应分别查看 `gates.H1`、`gates.H2`、`gates.H3`。
- 若 H1–H3 显示支持性结果，再由项目负责人决定是否恢复 18 个额外 controls 做稳健性报告；若 H1–H3 不通过或接近零效应，额外 controls 不能挽救主 gate。
- 若最终省略 18 个额外 controls，论文和 `EVIDENCE_LEDGER.md` 必须如实披露“39 阶段协议中仅完成 21 个 gate-required 阶段，18 个额外 FDM controls 未运行”，不得声称完成完整 39 阶段冻结协议。
- Interim gate 数字进入论文或 ledger 前仍须按既有规则记录到 `EVIDENCE_LEDGER.md`，并保留负结果/未完成范围说明。
