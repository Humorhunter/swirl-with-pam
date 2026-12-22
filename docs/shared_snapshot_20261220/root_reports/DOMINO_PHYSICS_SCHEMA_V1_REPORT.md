# Physics-Factorized IDM schema v1 执行报告

本轮已完成 CPU 数据审计、契约实现、全量候选数据构建与自动化核验。**进入 IDM continued-SFT 的门禁未通过；没有启动训练。** 最终产物目录为 `outputs/domino_physics_schema_v1_2/`。

## 已完成

读取现有运行手册、validation_summary、qualitative_review、physics_schema_audit 以及 `src/domino/`；仓库及祖先目录未发现 AGENTS.md。保留旧 SWIRL 核心行为、用户未跟踪文件、旧 outputs/eval/checkpoints。所有新代码使用 apply_patch 写入；没有提交数据或模型，没有破坏性 Git 操作。

采用 swirl 虚拟环境，8 个 CPU 工作进程，`CUDA_VISIBLE_DEVICES` 为空。构建和后续核验通过独立 tmux 会话执行，现已完成。进程父链实测为 Python → worker shell → tmux server → PID 1，不依赖 SSH 会话；没有实际断开用户 SSH。可重入入口、文件锁、原子 run checkpoint、输入/代码/配置哈希和日志见运行手册。

| 产物 | 路径 |
|---|---|
| 契约、提取、流水线、数据加载、评分、叠图 | `src/domino/physics_*.py` |
| 完整样本 JSON schema | `configs/domino_physics/schema_v1.json` |
| 带单位、说明的版本化阈值 | `configs/domino_physics/thresholds_v1.json` |
| 对象映射 manifest | `outputs/domino_physics_schema_v1_2/object_mapping_manifest.jsonl` |
| 完整逐轨迹样本和原始成员哈希 | `outputs/domino_physics_schema_v1_2/runs/` |
| baseline / physics 两套候选 JSONL 索引 | `outputs/domino_physics_schema_v1_2/datasets/` |
| 最终 120 样本自包含人审页 | `outputs/domino_physics_schema_v1_2/review_120_audited.html` |
| 泄漏审计 | `outputs/domino_physics_schema_v1_2/leakage_audit.json` |
| 重算验证 | `outputs/domino_physics_schema_v1_2/verification.json` |
| RGB/物理对齐阻塞证据 | `outputs/domino_physics_schema_v1_2/alignment_audit.json` |
| 分 split 评测支持度与 null 指标 | `outputs/domino_physics_schema_v1_2/metrics_by_split.json` |
| 下一阶段待用配置，当前禁止运行 | `configs/domino_physics/idm_sft_next_stage.json` |
| 启动、恢复、人审、评分说明 | `DOMINO_PHYSICS_SCHEMA_V1_RUNBOOK.md` |

## 数据与对象身份

完整保留原始 8,779 个 run、70,232 个 transition 的 train/val/id_test/ood_test 划分。

| 项目 | 数量 |
|---|---:|
| 通过颜色表直接连接的动态对象 | 287,341 |
| 唯一静态几何匹配推断的地面 | 6,801 |
| 尚未完成地面状态核验的对象 | 1,978 |
| 物理流内高置信状态候选 | 51,431 |
| 物理流内 uncertain 候选 | 18,801 |
| train 高置信状态候选索引 | 36,188 |
| val 高置信状态候选索引 | 4,652 |
| test_id 全部样本 | 6,336 |
| test_ood 全部样本 | 6,872 |
| **可放行进入第一轮 SFT 的样本** | **0** |

动态身份直接来自 `ThreeQuarter_static.json: objects[].segmentation_color → prim_path`，与 NPZ 的颜色键连接，未按数组顺序猜球或骨牌编号。地面不在该 static 对象表内，因此采用唯一世界原点/静态姿态匹配并明确标为 inferred。

1,978 个 run 保守降级：1,968 个 USD/物理首帧姿态不一致、9 个 COM/rotation/velocity 颜色顺序不一致、1 个缺物理字段。即使状态核验失败，仍保留可由颜色表确认的对象身份。9 个颜色顺序异常尚未重排后重新核验，列为待处理数据缺口。

高置信候选仅说明物理数组内的运动状态满足固定规则，**不说明其与 RGB 帧对已经正确对齐**。unknown/uncertain 的 source/target/direction 不伪造。候选接触保存几何规则、阈值、时刻和低置信分数；没有接触日志，不提供 contact GT。传播前沿和有向时序边也只作为推断测量。

## 已验证

- **31 项测试通过**，包括原有 10 项回归与新增 21 项：整轨迹划分、颜色置换/冲突、四元数倾角、状态、source/target、候选接触边界、未来字段拒绝、无证据外力拒绝、unknown 分母、schema、确定性、缺失降级、投影、两种 completion mask、训练门禁。日志：`tests_delivered.log`。
- 全部 70,232 条构建样本通过 schema、availability 和 history-only 条件检查。事件、文本、目标统计和模拟器特权字段均不进入自主 FDM 条件；目前仅允许静态 domino_count。posterior 条件接口必须显式命名。
- 固定 seed=42 抽取 64 个 train run 审计阈值分布，其中 48 个通过状态核验；正常样本速度 p90 约 0.00921 m/s，与固定 0.01 m/s 静止包络相符。没有为提高 coverage 放宽阈值；规则分数未经概率校准。
- 120 个不同 run 的样本从原始 tar 重新提取，原始成员 SHA256 匹配，确定性序列化结果 **120/120 完全一致**。这是抽样重算，不宣称第二次重算全量 70,232 条。
- 最终 HTML 含 120 个样本、240 张内嵌图片，无外部资源依赖。覆盖 13–133 块骨牌，以及 toppling 36、free_motion 25、settling 16、approaching 12、static 5、uncertain 26 个样本。联系人审边界可查看每个样本的候选接触/时序边；缺失的真实接触阶段不伪造。
- 独立 IDM 数据加载器复用旧 VQ 检查与 collator，默认训练用途必须通过全局门禁及图像/物理对齐门禁；inspection 模式仅用于 CPU 审计。
- 使用真实 VQ 缓存和现有 tokenizer 完成 CPU smoke：baseline 两条长度均 2,076，physics 两条长度 4,992 / 6,019，completion-only mask 与 padding 通过；默认训练用途确实被门禁拒绝。未加载模型权重，见 `real_vq_dataset_smoke.json`。

## 仍不确定：新增的首要阻塞

最终看图复查发现，不能把相同编号的物理数组帧直接当成 RGB 同时刻状态：run 0 球的 USD 初始位置与 COM 第 0 帧相差 **0.0586176 m**。初始 USD 球位置投影与 RGB 首帧更接近，而 raw COM 球已经向前移动。当前没有渲染曝光/物理采样时间戳，不能据此拟合一个未经证实的统一时间偏移。

相机 JSON 的归一化 fy=0.784786，与 1920×1080 方形像素渲染下由 fx 推得的 fy=1.018055 不一致。最终 `review_120_audited.html` 按 USD 水平光圈、视频尺寸和补边记录投影，并明确标记 **RAW STATE / RGB time alignment UNVERIFIED**。早期 `review_120.html` 保留为构建记录，不能作为最终投影验收依据。

因此 `datasets/*high_confidence*` 目前是待审计的物理流候选索引，不能直接作为已核实的图像 IDM 监督。本轮没有输出“已人审通过”的标记；加载器默认拒绝用于训练。

初速度来自 USD `physics:velocity` 与场景初始化代码，只记为 initial_condition。缺少逐时刻外力/释放日志，external_intervention=unknown。球 free_motion 仅表示没有与骨牌接触的候选证据，不排除与地面相互作用。

## 数据缺口和最小补采集

1. 导出逐物理采样时刻、渲染帧曝光时刻及对应关系；提供导出器 quaternion/坐标系/相机内参 convention。优先解决 RGB/物理同步，不能靠标签覆盖率调整。
2. 保存稳定 prim ID、各物理数组的独立 ID/颜色表，包含 Floor；解释并核验 USD 初始姿态与物理首帧不一致的轨迹。
3. 逐物理子步记录接触对象 ID 对、点、法线、冲量；当前几何接近只能作为 candidate_contact。
4. 保存外部 force/impulse/release 的对象、向量、持续时间与明确空日志；现有初始化速度不能冒充逐步 agent action。
5. 对最终 HTML 至少 100 样本开展真实人工身份/时序核查，并为 val/test 提供独立字段级事件真值和审阅证据。

## 门禁结论

**未通过，不建议进入 IDM continued-SFT。** 原因是 RGB/物理时序未核实、部分状态/地面映射未通过、人审未完成、物理机制评测缺少独立真值与预测分母。无有效分母的 F1、对象/方向准确率、校准和轨迹指标返回 null；候选支持度单独报告。

严格 baseline 与 physics 接口、下一阶段配置已经准备好，但必须先解除上述数据阻塞。此前格式 exact match、训练集过拟合或 token loss 下降均不构成本轮的物理机制学习证据。
