# SWIRL 序列世界模型：长期修复与论文计划

本文件是跨会话的单一事实来源（single source of truth）。每次完成一个阶段，更新“进度日志”和“当前阶段”，不要只依赖聊天上下文。

## 0. 基本约束

- 最新仓库：`/villa/huangyt24-srt/swirl-with-pam`。
- 只访问该仓库与当前工作空间；不要主动读取 `/DATA/...` 或其它用户仓库。
- 数据、模型权重、VQ tokenizer 不在 git 中；所有实验必须可复现地由脚本生成。
- 当前没有可用训练数据/权重，因此先做静态正确性修复、单元测试和可复现脚本；真实训练另起实验分支/记录。
- 每个阶段一个 commit；必要时 push 到 `origin/main`。不要提交数据、权重、日志。

## 1. 统一时间约定（必须遵守）

transition 定义为：

```
T_i = (O_i, A_i, O_{i+1})
```

即 `A_i` 是从 `O_i` 到 `O_{i+1}` 的动作，`frame_from = O_i`，`frame_to = O_{i+1}`。

窗口参数：

- `C`：past transitions 数。
- `N`：future transitions 数。
- 窗口使用连续 transitions `T_s ... T_{s+C+N-1}`。
- 观测帧：`O_s ... O_{s+C+N}`，共 `C+N+1` 帧。
- 动作：`A_s ... A_{s+C+N-1}`，共 `C+N` 条。
- past observations：`O_s ... O_{s+C}`（`C+1` 帧）。
- past actions：`A_s ... A_{s+C-1}`（`C` 条）。
- future observations：`O_{s+C+1} ... O_{s+C+N}`（`N` 帧）。
- future actions：`A_{s+C} ... A_{s+C+N-1}`（`N` 条）。

三个任务：

```
FDM: (O_s..O_{s+C}, A_s..A_{s+C-1}, A_{s+C}..A_{s+C+N-1})
     -> O_{s+C+1}..O_{s+C+N}

IDM: (O_s..O_{s+C+N})
     -> A_{s+C}..A_{s+C+N-1}

PAM: (A_s..A_{s+C-1})
     -> A_{s+C}..A_{s+C+N-1}
```

FDM 的未来动作是 action plan，训练时 teacher-forcing，推理时可来自 PAM。若没有 future action plan，FDM 多帧预测是不可辨识的，不得静默省略。

一致性要求：

- `A_{s+C}` 必须连接 `O_{s+C}` 与 `O_{s+C+1}`。
- 任何 IDM target 动作都必须由窗口内相邻观测对支撑。
- FDM target 的第一帧必须是 `O_{s+C+1}`，不能是已被当作上下文的 `O_{s+C}`。
- 所有任务共享同一 `transition_id`、`run_id`、`split`。
- 不允许跨 split 构造窗口。

## 2. 规范数据 schema

每条样本至少包含：

公共字段：

- `transition_id`: `{run_id}__s{s}`
- `run_id`
- `window_start`
- `split`
- `past_actions`: `List[str]`
- `future_actions`: `List[str]`
- `past_action_ids`
- `future_action_ids`
- `action_ids`（兼容字段，等于 `future_action_ids`）
- `raw_action`
- `source_image_ids` / `target_image_ids`（兼容单步 reward，后续改为逐帧）
- `frame_image_ids`: 窗口内全部 `C+N+1` 帧的 VQ token 列表
- `future_image_ids`: future frames 的 token（每帧后接 `<eoi>`，用于 SFT）
- `num_past_frames`
- `num_future_frames`

任务专属 prompt：

- FDM：`fdp_prompt_ids`
- IDM：`idp_prompt_ids`
- PAM：`pam_prompt_ids`

FDM prompt 结构：

```
<boi>O_s<eoi>  Action: A_s
...
<boi>O_{s+C-1}<eoi>  Action: A_{s+C-1}
<boi>O_{s+C}<eoi>
Future action plan: A_{s+C} ... A_{s+C+N-1}
Predict the next observations:<boi>
```

IDM prompt 结构：

```
<boi>O_s<eoi><boi>O_{s+1}<eoi>...<boi>O_{s+C+N}<eoi>
Infer the actions:<eos>
```

PAM prompt 结构：

```
Action history: A_s  A_{s+1} ... A_{s+C-1}
Predict the next actions:<eos>
```

SFT labels：

- FDM：prompt 部分 `-100`，future image tokens（含 `<eoi>`）参与 loss，末尾补 `<eos>`。
- IDM/PAM：prompt 部分 `-100`，future action tokens 参与 loss，末尾补 `<eos>`。
- 不得把 `action_ids` 当作 FDM labels。

## 3. 数据与评测不变式

- `trajectory_fdm/idm/pam/train` 只能来自官方 `split=train`。
- `val` 只能来自官方 `split=val`。
- `id_test/ood_test` 只能用于最终评测，不能进入 SFT 或 GRPO train。
- SFT 验证集不得随机切分；必须使用官方 `val`。
- 所有统计/日志记录 `context_len`、`gen_len`、窗口数、skip 原因。
- 任何窗口若 split 不一致、帧不连续、动作缺失，必须 skip 并计数，不能静默错位。

## 4. 分阶段任务

### Stage 0：审计与计划

- [x] 完成代码审计，记录 P0/P1/P2。
- [x] 建立本文件。
- [x] 建立测试目录与最小 CI 命令。

### Stage 1：规范化窗口与数据构建

- [x] 新增 `src/data/trajectory_windows.py`，提供纯函数窗口构建与校验。
- [x] 为窗口对齐写单元测试（无模型、无真实数据）。
- [x] 重构 `scripts/build_trajectory_data.py` 使用统一窗口。
- [x] 输出 FDM 的 `future_image_ids`、IDM 的逐帧图像字段、PAM 的奖励上下文。
- [x] 保持 FDM/IDM/PAM 的 split、transition_id 一致。
- [x] 用 fake transitions 做构建 smoke test。

### Stage 2：SFT 数据与训练入口

- [x] `build_sft_data.py` 只读 train/val，不读测试集。
- [x] FDM SFT labels 使用未来图像 token。
- [x] IDM/PAM SFT labels 使用正确动作序列。
- [x] 输出 `trajectory_sft/train` 与 `trajectory_sft/val`，不再随机切分。
- [x] `sft_trajectory.py` 优先加载官方 train/val；无 val 时明确警告。
- [x] 新增 `ensure_token_embeddings`：只在 tokenizer 长于模型词表时扩容，避免把 264192 的 VQ 图像词表缩到 256000。
- [x] 加 SFT 数据格式单元测试。

### Stage 3：IDM / FDM trainer 正确性

- [x] `grpo_idp/train_grpo.py` 增加 `eval_dataset_path` 并真正使用 eval。
- [x] IDM collate 与规范数据字段一致（使用 `idp_prompt_ids` 与首对图像）。
- [x] FDM/IDM 的 `resize_token_embeddings` 改为 tokenizer 长度。
- [x] 修 batch>1 的 chunk/prompt 顺序。
- [x] 加 collate / 顺序单元测试。

### Stage 4：三体调度

- [x] `ThreeBodyConfig` 增加 `gradient_checkpointing` 等缺失字段。
- [x] 按 phase 选择 FDM 图像 trainer / IDM/PAM 文本 trainer。
- [x] phase-specific collate：FDM、IDM、PAM 字段不同。
- [x] 修正 phase reward 集合，并明确 KL reference（FDM=IDP+PAM，IDM=FDP+PAM，PAM=FDMActionReward+IDP；无 FDM checkpoint 时回退 IDP/PAM）。
- [x] 非 rank0 不再访问未定义 `final_dir`。
- [x] 每个 phase 结束保存/清理，支持中断恢复。
- [x] 加 phase 选择/配置单元测试。

### Stage 5：奖励与 PAM 语义

- [x] 支持多 reward 加权，而不是只用 `reward_funcs[0]`。
- [x] KL reference 与 reward 分离，显式配置。
- [x] `PAMRewardModule` 区分：
  - `score_true_prior(A_true | A_past)`：不包含生成动作。
  - `score_generated(A_generated | A_past)`：对生成动作打分。
- [x] 修 `-per_token_loss.clamp(min=-10)` 的 no-op。
- [x] FDP reward 支持逐帧/逐动作序列；数据构建输出 `future_action_segments`，reward 优先使用显式分段，失败回退单步。
- [x] 加 reward 形状与有限性测试。
- [x] 加 reward 单调性测试。

### Stage 6：评测与论文实验

- [x] 固定 id/ood 评测脚本；训练入口已用 `split_guard` 禁止加载测试集。
- [x] 指标：动作 token accuracy、图像 token 指标、闭环 PAM->FDM 评测已接入；可选 VQ 解码 PSNR/SSIM 接口已加。真实图像重建/VQ、reward/KL 仍需真实模型。
- [ ] 消融：FDM only、IDM only、双体、三体、无 PAM、不同 C/N。
- [ ] 多 seed，报告均值与置信区间。（`SEED` 已参数化；尚未运行）
- [ ] 超参和失败案例记录。
- [x] 论文表格只引用由脚本生成的 JSON/CSV。

## 5. 测试与检查命令

```bash
cd /villa/huangyt24-srt/swirl-with-pam
source /villa/huangyt24-srt/miniconda3/etc/profile.d/conda.sh
conda activate swirl
python -m py_compile src/grpo/*.py src/grpo_idp/*.py scripts/*.py
python -m pytest tests/ -q
```

如果环境没有 pytest，先确认是否需要安装；不要用真实数据/权重做单元测试。

## 6. 进度日志

按时间追加，最新在上。

### 2026-12-21

- 完成论文第二轮重写并重建 `docs/PAPER/main.pdf`（Tectonic 0.17.0，13 页）：新标题明确 PAM 全称；摘要改写为“先验重加权而非创造物理信息”的边界表述；相关工作按世界模型/可辨识性/逆动力学互惠/数据有效性四条共识重写，并补充 Ha & Schmidhuber、Dreamer、Genie、V-JEPA 2 真实文献；方法新增架构图、为何需要独立 history prior、假设 A1--A4；实验协议新增统计分析（轨迹级配对、cluster bootstrap、Holm 校正）和 gate 图；证据节加入诊断图并更新测试数。
- 新增 `docs/PAPER/make_paper_figures.py` 与三张图：`figures/pam_architecture.pdf`、`figures/gate_pipeline.pdf`、`figures/diagnostic_gap.pdf`；诊断图数值仅来自可读 E1 诊断，不冒充 PAM 结果。
- 新增 `src/experiment_pipeline/preflight.py` 与 `scripts/run_experiment.py --preflight`/`--preflight-json`/`--skip-path-checks`：非破坏性检查阶段类型、重复名、前向/未知 checkpoint 依赖、aggregate 输入、held-out test 阻止、代码路径、Python 可执行文件、输出父目录可写性及数据/模型/奖励路径；模板配置仅依赖检查通过，完整路径检查按预期报告缺失的外部数据/模型（exit code 2）。
- 新增 `tests/test_preflight_pipeline.py`（5 个测试）；全量 `pytest -q` 为 **207 passed, 3 warnings in 37.55s**（仅工程/契约测试；无真实训练，不宣称新科学结果）。文档 `docs/EXPERIMENT_PIPELINE.md` 已补充 preflight 用法与语义。

### 2026-12-20

- 完成解耦的可复用实验流水线：`src/experiment_pipeline/`（通用 I/O/锁/指纹/StageRunner、轨迹与奖励审计、本地+可降级 SwanLab 跟踪、cluster bootstrap 统计）、`scripts/audit_data.py`、`scripts/audit_reward.py`、`scripts/run_experiment.py` 与模板 `configs/experiments/paper_pam.json`；文档见 `docs/EXPERIMENT_PIPELINE.md`。
- 独立 PAM GRPO 入口 `src/grpo_pam/train_grpo.py` 显式校验 reward/ref/policy checkpoint 角色分离，支持冻结 FDM action reward + 可选 IDP 奖励、左 padding prompt/reward prompt；FDM/IDM/PAM trainer 增加分奖励、组内方差、advantage、完成长度指标；SFT 延迟加载 deepspeed、单独 val split 与全局 rank0 跟踪。
- 补齐训练/评测可追踪性与稳健性：`scripts/sft_trajectory.py`、三个独立 GRPO/三体入口接入本地 JSONL + SwanLab 回调；`evaluate_trajectory.py` 增加 transition/run/split 元数据、VQ/action copy 基线及差值、空 plan 标记；`aggregate_eval.py` 增加按 transition/run 聚类的 bootstrap CI 并保持原有 `flatten` 兼容。
- 非主 rank 跟踪器改为 no-op，避免本地日志竞争；`run_meta.json` 记录 sanitized config；实验模板 dry-run 与全部新 CLI `--help` 通过；全量 `pytest -q` 为 **202 passed, 3 warnings**（仅工程/契约测试，未运行真实训练或宣称新科学结果）。
- 将 `docs/PAPER/main.tex` 迁移到官方 NeurIPS 2026 style（`neurips_2026.sty`，`eandd,preprint`）；`preprint` 模式明确支持 arXiv 预印本，避免声称已被接收。已审阅 ICLR 2027 style，选择当前论文目标更匹配的 NeurIPS 2026 preprint 模式，样式文件已 vendored 留档。
- 修复 LaTeX 初稿中嵌套在段落内的 figure 环境（会阻断编译），并收窄两个超宽表格的列间距；当前由 Tectonic 0.17.0 编译为 9 页 `docs/PAPER/main.pdf`，无 undefined reference/citation、无 overfull hbox，仅剩少量 underfull hbox 排版警告。
- 下一步仍是把论文正文与图/表逐项对照证据台账，并补充可公开复现实验；不改写或推断无权限的 10/11 月结果。

### 2026-12-19

- 完成现有可读实验证据盘点：可读共享报告覆盖 2026-07-24 至 2026-09-28、可读输出覆盖至 2026-09-26；2026-10/11 的部分共享目录（`dynamic_latent_v2_*`、`final_summary_20261103_zh`、`domino_motion_showcase_20261103`）及部分报告无读取权限，未将其内容写入论文或推断结果。
- 建立论文工作区 `docs/PAPER/`：`RESEARCH_NOTES.md`（顶会结构、相关 latent-action 工作、auto-research 流程）、`EVIDENCE_LEDGER.md`（所有可引用数字与来源，含 PENDING 实验）、`PAPER_OUTLINE.md`（诊断/框架论文提纲与 claim-to-evidence 映射）、`EXECUTION_PLAN.md`（G0-G4 证据门禁与 7 次 wake 计划）、`PAPER_DRAFT.md` 与 `main.tex`/`refs.bib` 初稿。
- 论文定位调整为诊断/框架论文：可读实验中 teacher-forced loss 下降但自由生成接近复制、历史加密/门控潜动力学无明确 motion 增益、小样本过拟合与格式准确率不带来物理能力；三体框架仅有 54 tests 与真实 smoke，明确不声称已训练 PAM 或三体增益。
- 完成代码框架审计：确认 canonical window/prompt、`<eoi>`、split guard、reward/ref 分离、PAM->FDM rollout、VQ embedding 只扩容修复均对应论文工程贡献；后续需要真实 PAM/三体训练、消融、多 seed 后才可升级为方法论文。

### 2026-12-18

- 真实资源 smoke：只读访问 `/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes` 与 `/DATA/DATANAS1/wangh/swirl-with-pam/models`，用 `Liquid_V1_7B` tokenizer 对 2 个 run 构建 8 个窗口，`future_image_ids` 为 `2 * 1025`，FDM SFT label 含每帧 `<eoi>`（token id 8）。
- 真实 FDM 生成 smoke 成功：`evaluate_trajectory.py --task fdm --mode teacher_forced` 在 `Liquid_V1_7B` 上生成 2 帧，`mean_predicted_len=2048`（2 帧 image tokens，`<eoi>` 已剥离）。
- 发现并修复真实 bug：`Liquid_V1_7B` 的 `vocab_size=264192`，tokenizer 长度仅 256000；旧代码 `resize_token_embeddings(len(tokenizer))` 会缩掉 VQ 图像 embedding，导致 CUDA `srcIndex < srcSelectDimSize`。新增 `ensure_token_embeddings`，所有 SFT/GRPO/reward/ref/eval/rollout 入口改为只扩容不缩容。
- `pam_rollout` 真实 smoke 跑通；未训练的 PAM 模型立即输出 EOS，动作 plan 为空，因此动作指标为 0，这是模型行为而非脚本崩溃。
- 新增 `tests/test_token_embeddings.py`；当前 `pytest tests/ -q` 为 54 passed。
- 仍需真实 PAM checkpoint、完整训练与消融；当前 `/DATA` 只有基础/IDM/FDM 权重，没有已训练的三体 PAM checkpoint。

### 2026-12-17

- 新增 `src/data/trajectory_prompts.py`，统一 FDM/IDM/PAM prompt 与 future frame `<eoi>` 构造；`build_trajectory_data.py` 与旧 timeline tokenizer 统一到该契约，旧 `tokenize_grpo_dataset.py --trajectory` 路径显式拒绝以避免格式漂移。
- FDM GRPO/eval 改为一帧 `1024 image tokens + <eoi>`，新增 stateful `FrameEoiLogitsProcessor`，generation 长度 `N * 1025`；IDP reward 按 `<eoi>` 切分多帧。
- 新增 `FDMActionRewardModule`：用冻结 FDM 对 PAM 生成的 action plan + 真实 future frames 做 plan-level scoring；PAM phase reward 路由接入 FDM reward，并保留 IDP 辅助奖励。
- 新增 `src/inference/trajectory_rollout.py` 与 `scripts/rollout_trajectory.py`，支持 PAM plan -> FDM frames 闭环推理与 teacher-forced 模式。
- 独立 `train_grpo.py` / `train_grpo_idp` 增加 `reward_model_path`、`ref_model_path`、`allow_self_reward`，禁止静默自奖励；`train_trajectory.sh` 增加对应路径参数。
- `scripts/evaluate_trajectory.py` 支持 `--mode pam_rollout`、可选 VQ 解码后的 PSNR/SSIM 指标；新增 `vision_metrics.py`。
- 数据构建输出 `future_action_segments`，FDP reward 优先使用显式 action 分段；更新 collate、text trainer、standalone IDM collate。
- 新增单元测试覆盖 canonical prompt、eoi logits、FDM action reward、rollout、standalone checkpoint、vision metrics 与显式分段 fallback。
- 当前 `pytest tests/ -q` 为 52 passed（12-18 更新为 54）；`py_compile`、`bash -n scripts/train_trajectory.sh`、`rollout_trajectory.py --help`、`evaluate_trajectory.py --help` 通过。
- 仍需真实模型/数据/权重执行真实 smoke、闭环指标、reward/KL、消融和多 seed，见第 7 节。

### 2026-12-14

- 完成最新仓库审计：发现 SFT FDM label 错误、SFT 测试集泄漏、IDM 窗口错位/缺字段、IDM eval 参数崩溃、三体 trainer/config/collate 问题、reward 只用第一个、PAM 语义与 clamp 问题。
- 建立本长期计划与统一时间约定。
- Stage 0/1 完成；Stage 2 数据/SFT 入口完成；Stage 3 的 eval/resize 完成。
- 已新增 canonical window builder 及测试；`build_trajectory_data.py`、`build_sft_data.py` 已重写；SFT 只读官方 train/val。
- 已修 `PAMRewardModule` 的 clamp 与两种打分模式；三体已按 phase 选择 trainer、配置与 collate；reward 已改为多函数加权。
- 已新增 fake-data builder roundtrip 测试和 three-body collate 测试；当前 `pytest tests/ -q` 为 18 passed，所有修改文件 `py_compile` 通过。
- 已新增 `src/grpo/rollout_order.py`，修复 GRPO chunked generation 的 prompt/generation 顺序，并加单元测试。
- 已将 IDP/FDP/PAM reward 的 clamp 统一为 `(-per_token_loss).clamp(min=-10.0)`，reward 模型 resize 改为 `len(tokenizer)`（12-18 修正为 `ensure_token_embeddings`，避免缩掉图像词表）；IDM phase 奖励增加 frozen FDP。
- 已新增 `src/grpo/ref_model.py`，将 KL reference 从 reward model 分离，三个入口与三体训练均显式加载 phase checkpoint。
- PAM 样本新增 `reward_prompt_ids`（观测帧 IDM prompt），PAM phase 使用冻结 IDP reward；collate 与 text trainer 支持独立 reward prompt。
- FDP reward 增加多步模式：按生成 action plan 切分并匹配观测帧对，无法切分时回退单步；IDM collate 传入 `frame_image_ids` 与 `num_future_frames`。
- 当前 `pytest tests/ -q` 为 21 passed；新增 FDP frame-pair/action-segment 单元测试。
- `train_trajectory.sh` 移除旧的 “每个 run 只有 8 条 transition” 硬限制，窗口数交给数据构建器决定；`bash -n` 通过。
- 三体训练增加 `resume_from_checkpoint`（按 phase output dir 恢复），phase 结束释放 trainer/model/reward 并清 CUDA cache。
- 修复 `tokenize_grpo_dataset.py` trajectory 分支重复调用 `process_dataset` 的问题。
- 新增 PAM/FDP fake-model reward shape/finite/monotonicity 测试；新增 `src/data/split_guard.py`，训练入口拒绝 `id_test/ood_test` 路径。
- 新增 `scripts/evaluate_trajectory.py` 与 `src/evaluation/trajectory/metrics.py`，输出 id/ood 的 token accuracy、exact match、image token accuracy/MSE 到 JSON；当前 `pytest tests/ -q` 为 33 passed。
- 清理剩余硬编码 vocab resize（`src/train/sft.py`）与陈旧 8-transition 注释。
- `train_trajectory.sh` 支持 `SEED` 并写入 run/output 名；新增 `scripts/aggregate_eval.py`，把 eval JSON 汇总为 CSV。
- 当前代码级测试：`pytest tests/ -q` 为 35 passed；所有修改文件 `py_compile` 通过；工作区干净。
- 剩余仅为需要真实模型/数据/权重的实验执行，见第 7 节。
- 已提交并推送：`a784e98` (`main`)。本次提交包含：`scripts/build_trajectory_data.py`、`scripts/build_sft_data.py`、`scripts/sft_trajectory.py/.sh`、`src/data/trajectory_windows.py`、`src/grpo/*`、`src/grpo_idp/*`、`tests/*`、本文件。
- 仍未完成：三体 reward 集合（IDM/PAM 相位）、FDM/IDM 多帧 reward 接口、KL reference 与 reward 分离、FDM 图像 token `<eoi>` 对齐、真实数据/权重 smoke。
- 未访问外部数据；所有测试均为 fake/synthetic。

## 7. 当前阻塞（需要外部资源）

以下事项属于实验执行，不是代码修复。`/DATA` 中已有基础模型、VQ tokenizer、数据与部分 FDM/IDM checkpoint，但缺少训练好的 PAM/三体 checkpoint；仍无法生成可信的完整实验结果：

- Stage 6 的闭环 consistency、reward/KL 指标需要真实模型与数据。
- 消融实验（FDM only、IDM only、双体、三体、无 PAM、不同 C/N）。
- 多 seed 均值/置信区间（脚本已参数化，但未运行）。
- 超参搜索、失败案例记录、论文最终表格。

在这些资源可用前，不应伪造或手工填写任何实验结果。

## 8. 恢复上下文时的检查清单

1. 读本文件第 1、2、4、6 节；若只关心状态，先看第 6、7 节。
2. `git status --short`，确认是否有未提交改动。
3. 读当前阶段相关文件，不要重新从零审计。
4. 先跑 `python -m py_compile` 与 `pytest`。
5. 更新本文件进度日志后再 commit/push。
