# Domino Physics schema v1：CPU 数据门禁

当前任务仅构造和核验数据。旧 `DOMINO_SFT_RUNBOOK.md` 的训练入口不适用于本轮；禁止以此前格式 exact match 或低 token loss 代替物理机制验收。

## 启动与 SSH 断开恢复

```bash
source .env.domino.local  # PYTHON_BIN 指向 swirl 环境，DATA_ROOT 指向现有数据
bash scripts/run_domino_physics_detached.sh
```

默认输出为 `outputs/domino_physics_schema_v1_2/`。该入口使用独立 tmux 会话、8 个 CPU 工作进程、禁用 CUDA，终端退出不结束任务。没有模型加载或训练。日志 `pipeline.log`、进度 `status.json`、成功标记 `COMPLETE.json` 均位于输出目录。

```bash
tail -f outputs/domino_physics_schema_v1_2/pipeline.log
cat outputs/domino_physics_schema_v1_2/status.json
tmux list-sessions
```

同一命令可重入：已运行则返回会话名；已完成则保留产物；中途终止则校验已有 run 的输入哈希、schema 后续跑。文件锁阻止同目录并发写入。每个 run 原子落盘，`.partial` 不作为完成结果。代码/输入/配置改变后必须指定新版本目录：

```bash
PHYSICS_OUTPUT_DIR=outputs/domino_physics_schema_v1_next bash scripts/run_domino_physics_detached.sh
```

本轮早期 `domino_physics_schema_v1/` 和 `v1_1/` 仅保留停止的索引构建记录；最终产物以 `v1_2/COMPLETE.json` 为准。

## 数据与证据

`configs/domino_physics/schema_v1.json` 定义完整样本；`thresholds_v1.json` 集中列出规则、阈值、单位、理由。`runs/{run}.json` 保存原始 tar 成员 SHA256、身份 manifest、坐标核验及完整样本。颜色连接是直接身份依据；地面匹配单独标注 inferred。源 USD 与物理首帧不一致的轨迹保守降级，不能通过放宽阈值提高 known 覆盖率。

`datasets/baseline_*.jsonl` 为帧对 → 简洁文本。`datasets/physics_*.jsonl` 为最多三帧历史 + 下一帧 + 静态特权上下文 → 结构化文本/JSON。两者的 `sample_file` 相对 JSONL 所在目录，`sample_index` 定位完整上下文与 availability。

可用 `domino.physics_dataset.PhysicsIDMDataset` 加载两种接口；复用旧 `DominoDataset.frame` 的 VQ 范围检查以及 `domino.data.collate`，仅 completion（包括 EOS）计入监督，禁止静默截断。该加载器不启动训练。默认 purpose=training 会检查门禁和 RGB/物理对齐；本轮仅允许显式 purpose=inspection 的 CPU 数据审计。

保留原生 train/val/id_test/ood_test run 划分。`unlabeled_or_uncertain_pool` 仍带原 split，可能与 test 集重叠；不能把整个池混入训练。所有事件、未来统计和特权物理字段都不进入 history-only FDM 条件。目前仅允许静态 domino_count。需要输入 posterior action 的实验必须显式标为 `posterior-conditioned`。

初速度属于 initial_condition；缺少逐时刻外力/释放日志时 external_intervention=unknown。球的 free_motion 指没有与骨牌接触的候选证据，不排除与地面相互作用。候选接触、传播边与真实接触监督分别记录。

## 自动化核验与人审

```bash
"$PYTHON_BIN" -m unittest discover -s tests -v
"$PYTHON_BIN" scripts/verify_domino_physics.py --data-root "$DATA_ROOT" \
  --output-dir outputs/domino_physics_schema_v1_2
```

验证器重算 HTML 中的全部抽样轨迹，逐样本比较确定性序列化结果，并校验原始成员哈希、原生划分及自包含图片。`verification.json` 是抽样重算证据，不宣称已第二次重算全量数据。重复验证应使用新输出路径或独立核查程序，禁止覆盖原证据。

打开最终的 `review_120_audited.html`，逐项记录身份和时序 pass/fail/uncertain、审阅人和证据，再导出 JSON。早期 `review_120.html` 保留为构建记录，其相机 JSON fy 投影已被最终审阅页取代。生成 HTML、自动检查或模型看图均不等于人审通过。独立字段级真值的格式由 `physics_evaluation.evaluate_completions` 定义：reference（完整修正样本）、trusted_fields、reviewer、evidence。没有独立可信真值的指标返回 null。

最终发现 RGB/物理首帧对齐未经证实：run 0 的球 USD 初始位置与物理 COM 第 0 帧相差约 5.86 cm；相机 JSON fy 与实际渲染宽高比也不一致。`alignment_audit.json` 保存数值和证据。现有 high_confidence JSONL 仅是物理流内的候选索引，**可放行进入首轮 SFT 的样本数为 0**。不能把未证实的同编号 RGB/physics 帧强行组成监督对，也不能根据肉眼拟合统一时间偏移。

```bash
"$PYTHON_BIN" scripts/eval_domino_physics.py \
  --manifest outputs/domino_physics_schema_v1_2/datasets/physics_test_id.jsonl \
  --predictions /path/to/predictions.jsonl --annotations /path/to/reviewed_references.jsonl \
  --output /path/to/new_metrics.json
```

`predictions.jsonl` 每行包含 transition_id 和 prediction（event、external_intervention 两字段）。评测入口只评分，不调用模型。

`configs/domino_physics/idm_sft_next_stage.json` 仅是门禁通过后的待用草案。至少 100 个样本的人审、可靠 val/test 指标分母及映射确认缺失时，门禁必须为 false，不启动 continued-SFT。
