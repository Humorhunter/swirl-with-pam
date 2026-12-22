# 从 B1 继续：多帧 baseline 与物理方法工程验证

**2026-09-28 新授权归因排查：** [作者原生能力／SFT／实际 GRPO 三分支](SWIRL_ROOT_CAUSE_DIAGNOSTIC_20260928.md)。旧 rollout 诊断已正常完成但门禁未通过；本轮不再据此跳过诊断性 GRPO，保留独立 SFT 和原生 AURORA 对照。见 [新状态](../outputs/clevrer/20260928_swirl_root_cause/RUN_STATUS.json)。

**2026-09-28 新执行：SWIRL baseline 多候选覆盖／奖励检查 → 门禁通过后有界交替 GRPO → 仅历史预测前后评估。** 不含 PAM，使用现有 CLEVRER 适配检查点。见 [固定协议](SWIRL_BASELINE_ROLLOUT_20260928.md) 与 [状态](../outputs/clevrer/20260928_swirl_baseline_rollout/RUN_STATUS.json)。

**2026-09-28 进展汇总与下一步计划：** 见 [物理一致未来帧预测阶段报告](WORLD_MODEL_PROGRESS_AND_PLAN_20260928.md)。已汇总 Dominoes、潜变量/PAM、CLEVRER 条件诊断及替代模型结果；FLUX 三例筛查已完成且控制门禁未通过。下一步先复用旧潜变量消融并验证 FWM 的表征利用，再验证历史预测与 PAM；计划尚未启动。下文按日期保留历史执行记录。

**2026-09-28 当前验证：FLUX.2-klein-base-4B。** 固定三案例和一次丢弃结果的LoRA更新；先下载并校验权重，再自动选择GPU，保留swirl现有依赖。见 [筛查协议](FLUX_KLEIN_SCREENING_20260928.md)。


**2026-09-27 已完成：固定权重 FWM 输入格式 A/B。** 27张新生成及6张复用结果全部完成，所有变体完整门禁均0/3；仅换格式未恢复可靠控制，优先筛选替代基座，保留Liquid为对照。见 [协议](FWM_FORMAT_AB_20260927.md)。


**2026-09-27 已完成检查：FWM 条件响应与自回归差异。** 冻结两组控制能力测试 checkpoint，核验 prompt/缓存解码、复制倾向及真实前缀干预；不训练。见 [检查协议](FWM_AUTOREGRESSIVE_AUDIT_20260927.md)。


**2026-09-27：新增 FWM 确定目标控制能力测试。** 同一源图对应红球左/右/上/下移动64像素及保持原位，4 train / 4 dev场景。比较官方底座新LoRA与原CLEVRER LoRA两种初始化，各320步；先验证VQ定位保真，再以动作正确率、中心误差、重复对象与背景保持判断控制能力。该程序渲染数据不是物理仿真，也不改变主项目路线。见[协议](FWM_CONTROL_CAPACITY_20260927.md)与[状态](../outputs/fwm_control_capacity/20260927_matched_targets/RUN_STATUS.json)。

**2026-09-27：启动 CLEVRER 条件学习 SFT。** 从原 checkpoint-0512 开始，CE / COND 两组各256步，64 train / 32 dev；以词汇平衡的对象状态交换负例学习条件匹配，保留普通CE对照。自动运行720组条件评分和120张生成，联合检查运动改善、源图复制对照及背景保持。IDM/PAM不更新，不运行GRPO。见[协议](CLEVRER_CONDITION_SFT_20260927.md)与[状态](../outputs/clevrer/20260927_condition_sft/RUN_STATUS.json)。

**2026-09-27：启动 CLEVRER FWM 转移语义诊断。** 固定现有 IDM；从同一 CLEVRER FWM 检查点进行短描述/扩展运动描述两组 8 视频、各 128 步过拟合，对照原检查点，另用 8 个开发视频验证。先做文本梯度与解码接口核验，再自动完成条件替换评分和 60 张自由生成。见[协议](CLEVRER_FWM_DIAGNOSTIC_20260927.md)与[状态](../outputs/clevrer/20260927_fwm_semantic_diagnostic/RUN_STATUS.json)。不启动 GRPO。

**2026-09-26：新增 CLEVRER 官方数据与 SFT/奖励验证流水线。** 固定按视频划分，256 train / 64 internal-dev 小规模适配，官方 validation 封存；独立运行 IDM/FWM SFT、FWM 描述区分诊断和 PAM 真实运动/复制排序验证，不启动 GRPO。见[固定协议](CLEVRER_OFFICIAL_PILOT_20260926.md)与[运行状态](../outputs/clevrer/20260926_official_pilot/RUN_STATUS.json)。

**2026-09-26：PAM 静态复制偏差修正验证已完成，门禁未通过。** 新排序器将真实运动优于复制的比例由 0 提升到 val 17/30、dev 7/11，但 fit 为 118/118、train 留出仅 14/28，存在明显泛化差距。较晚帧、打乱运动及历史反转诊断仍不足以支持物理奖励。没有更新 FWM、没有运行 GRPO。见[修正协议](PAM_RANK_REPAIR_20260926.md)、[诊断结论](../outputs/natural_language_idm/20260926_pam_rank_audit/DIAGNOSIS.md)和[状态](../outputs/natural_language_idm/20260926_pam_rank_audit/RUN_STATUS.json)。

**2026-09-25 新一轮：仅历史条件的四组可学习转移表征对比。** 用户授权补齐 HISTORY / LANGUAGE / LATENT / LATENT_PAM；统一 FWM 初始化、48 步预算和图像生成协议，单独增加自然语言历史描述分支与高斯潜变量先验/后验。使用 8 train / 4 val / 16 dev，计划 80 张主评估图及 24 张消融图。PAM 为冻结视觉变化代理，不能当作物理定律验证器。协议及限制见[四组对比计划](LATENT_COMPARISON_PILOT_20260925.md)，进度见[新运行状态](../outputs/natural_language_idm/20260925_causal_latent_comparison/RUN_STATUS.json)。以下保留此前阶段记录。

**2026-09-25 当前执行：小规模 IDM/FWM 联合接口 SFT 与固定前后评估。** 已修复 IDM 缺失 Gemma 对话模板的问题；语义与奖励诊断仍不支持直接启动 GRPO。使用助手逐对审查的 8 train / 4 val 独立场景，两角色各 48 步，自动保存检查点、描述和 28 张条件生成对比。仅适配第一未来帧；oracle/后验描述使用真实未来，不作为历史条件预测证据。见[本轮计划](JOINT_INTERFACE_PILOT_20260925.md)和[运行状态](../outputs/natural_language_idm/20260925_joint_interface_pilot/RUN_STATUS.json)。以下为历史阶段记录。

**2026-09-22 当前执行：公开自然语言 IDP 初始化 + FWM 奖励诊断 → 门禁通过后一个有界交替 GRPO 周期。** 旧三档描述 GRPO 保持暂停，新任务独立运行；本轮先测试第一预测时刻，不报告为完整两帧因果预测评估。见[本轮协议](NATURAL_IDM_REWARD_PILOT.md)。

**2026-09-22 当前路线：按用户要求放弃位移表征，改用开放式自然语言转移 IDM。** 先实施原生两图后验描述与小样本图文审查；历史条件提议器和自然语言 SFT 在描述有效后开展。GRPO 继续暂停。见[当前协议](NATURAL_LANGUAGE_TRANSITION_IDM.md)。以下记录按历史阶段保留。

**2026-09-22 前一阶段：GRPO 已按用户要求暂停，优先实现可复用 IDM 转移表征。** 已保留旧进程内存和输出，单独开展有证据的视觉点位移描述与 IDM 弱监督验证；不会自动恢复 GRPO。见 [实现、数据与运行记录](TRANSFERABLE_TRANSITION_IDM.md)。该位移路线现已停用，以下为历史阶段记录。

**2026-09-22 第二轮：修正 IDM 文本条件后启动配对 GRPO。** 第一轮发现图像编辑伪描述和图像边界符污染，在共同生成检查处停止。第二轮使用训练集 RGB 变化弱标签和有限转移文本，baseline 推理使用共同冻结 IDM，PAM 仅作额外奖励，详见 [第二轮协议](DOMINO_SWIRL_PAM_V2.md)。

**2026-09-22 当前工作：SWIRL 无动作适配 / SWIRL + PAM 奖励小规模配对。** V3 已完成，未得到明确运动区域增益。按用户最新授权进入共同接口预热、两组交替 GRPO 及固定 dev 评估，详见 [本轮协议](DOMINO_SWIRL_PAM_PILOT.md)。下面“当前下一轮”和“不进入 GRPO”等文字为此前阶段的历史记录。

**当前下一轮：Dominoes V3 稀疏 / 密集历史配对。** V2 已完成且分层采样未显示明确增益；本轮固定 V2 轨迹、预测起点、目标、UNIFORM 窗口顺序与 1,024 步预算，仅把历史间隔从 15 帧缩短为 5 帧，并加入保持最后一帧不变的历史干预。Sparse 经代码/协议核验后只读复用 V2 UNIFORM。新任务状态见 [RUN_STATUS.json](../outputs/domino_temporal_v3/20260920T145152Z/RUN_STATUS.json)，协议见 [DOMINO_TEMPORAL_V3.md](DOMINO_TEMPORAL_V3.md)。

**前轮已完成：Dominoes V2 数据重构配对实验。** 256 条独立轨迹、同预算 UNIFORM / STRATIFIED B-SEQ 对照均完成，分层采样的 motion LPIPS 配对 CI 包含零，生成仍接近复制输入。详见 [数据重构协议](DOMINO_DATA_REBUILD_V2.md)。以下为既有实验历史。

V2 完成记录：[RUN_STATUS.json](../outputs/domino_data_rebuild/20260920T083605Z/RUN_STATUS.json)。已完成数据准备、两组各 1,024 步训练、同开发集生成、历史 B-SEQ 参考评估和 CPU 编解码对照；报告与案例页位于同目录。

**2026-09-19 当前工作已切回 Dominoes。** 新增不增加 token 的零初始化门控潜动力学模块及三组自动训练/评估流水线，详见 [Dominoes gated pilot](DOMINO_GATED_PILOT.md)。以下内容保留为 9 月 18 日 MOVi-A 冒烟历史记录，不代表当前正在运行的实验。

2026-09-20：三组训练与配对评估均已完成，结果为 `NOT_YET_IMPROVED`，见 `outputs/domino_gated_pilot/20260920T024717Z/REPORT.md`。进一步诊断发现三组预测与最后历史帧的 VQ token 一致率约 98.9%，当前主要失败表现为静态复制；尚不能唯一归责底座、数据或方法。用户已授权开展编解码对照、固定 checkpoint 条件干预和八轨迹过拟合，协议见 [归因排查](DOMINO_ATTRIBUTION_DIAGNOSTICS.md)，使用独立输出目录，保留原实验。

归因排查运行状态：[RUN_STATUS.json](../outputs/domino_attribution/20260920T063326Z/RUN_STATUS.json)。完成后查看同目录 `REPORT.md`、`RESULTS.json`、`comparison.html` 和 `NEXT_STEPS.md`。

2026-09-18 实现记录。当前阶段是工程冒烟；尚无支持方法优于 baseline 的实验结论。

**生成效果审查更新：三组执行均已结束，但内容/学习门禁未通过，正式 pilot 保持未启动。** 场景 3017 中，P-BASE/P-PHYS 各两张未来图均丢失物体。固定权重的交叉前缀诊断表明：移除 P-BASE 前缀后物体恢复，给 B-SEQ 加该前缀后物体消失；共享状态前缀接入是该样本上的直接故障点，不能归因于“物理损失必然破坏生成”。B-SEQ 保留了物体，但本样本 source-copy 的 PSNR/LPIPS 更好，尚不能声称学会正确运动。

审查报告：[GENERATION_REVIEW.md](../outputs/future_frame_pilot/movi_a/20260918T113152Z/generation_review/GENERATION_REVIEW.md)；可视化：[comparison.html](../outputs/future_frame_pilot/movi_a/20260918T113152Z/generation_review/comparison.html)。后续先验证能严格退化为 baseline 的条件接入，再做对象槽位学习与物体保持检查；不直接放大当前方法训练。

一次启动检查（UTC 11:34）：B-SEQ（PID/会话 924698，GPU 1）与 P-BASE（PID/会话 924703，GPU 4）均已完成 8 个训练 step 并进入两帧解码，峰值分配显存分别约 20.38 / 20.41 GiB；控制器 PID/会话 924676 存活。P-PHYS 等待 P-BASE 全部冒烟检查成功后在 GPU 4 启动。新增 5 项测试及原 Dominoes 10 项回归测试通过。该信息为启动快照，后续状态以输出目录为准。

## 已落地接口

- 输入：3 张历史 RGB 图像及相对时间；输出：2 张未来图像，各 1024 个 VQ token。MOVi-A 为 12 fps，图像统一从 128² LANCZOS 放大到 512² 后编码。
- 共同图像初始化：`/villa/wanghao26/models/domino_swirl_fdm` 加载当前 B1 `checkpoints/domino_action_free_stage1/B1/20260914T182240Z/overfit64/checkpoint-128`，继续该 rank-16 / alpha-32 / dropout-0.05 LoRA，优化器重置。
- B-SEQ：历史图像序列直接预测未来图像，完整词表 Global CE。仅目标图像 token 参与 CE，历史、边界、时间提示及方法前缀不参与 CE。
- P-BASE：历史 RGB 经小型卷积编码器、10 个对象查询和注意力估计历史位置/速度；共享动力学模块递推两步；预测状态投影为 20 个连续前缀 embedding 输入 FDM。增加状态和存在性监督。
- P-PHYS：与 P-BASE 架构、监督、初始化相同；额外加 `0.1 × (kinematic_loss + gravity_loss)`。当前是运动学和自由飞行约束原型，不含精确碰撞求解器。
- P 组均不接收真实状态、mask、相机参数、碰撞标注或未来图像作为推理输入。对象匹配仅用历史状态监督，监督对象资格仅依据历史可见性。
- 生成第二张未来图时使用第一张预测图的 token；不使用第一张真实未来图。固定 greedy、KV cache、每图 1024 token。

## 本次有界训练

| 项目 | 本次设置 |
|---|---|
| 数据 | 官方 MOVi-A 128x128 v1.0.0 train 第一个分片，123,150,722 bytes |
| 选择 | SHA256(seed + scene_id) 排序固定 10 场景；8 train、2 tuning-val |
| 窗口 | 每场景 SHA256 固定一个连续 5 帧窗口，不按结果选择 |
| 步数 | 每组 8 optimizer steps，batch 1，累积 1，seed 42 |
| 图像目标预算 | 每组 16,384 token |
| 学习率 | 1e-5；无超参搜索、无 GRPO |
| 小解码 | 每组同一条 tuning-val，2 张未来图；不读取官方 validation 保留集 |
| 资源 | 两张合适卡时 B-SEQ 与 P-BASE 并行；P-PHYS 在 P-BASE 成功后同卡顺序运行；单卡时顺序运行 |
| 内存边界 | 每个训练进程 PyTorch allocator 上限 36,000 MiB；启动要求至少余 42,000 MiB |

只覆盖一次训练样本遍历，旨在检查梯度、显存、保存重载和两帧生成；不能用它判断学习收敛、物理改进或跨数据集泛化。冒烟权重不能直接作为正式配对起点；正式实验仍从同一 B1 重新开始。正式 32 轨迹学习检查和 512 轨迹 pilot 尚未启动。

## 数据与实现检查

- TFRecord 每条记录验证长度及数据 CRC；记录来源 URL、分片 SHA256、manifest SHA256、RGB SHA256、VQ 配置及 checkpoint SHA256。
- 10 场景全部所选帧的世界坐标通过相机投影与官方 image_positions 对齐，归一化坐标最大误差约 `5.7e-8`。检查了场景 7137 的源帧投影叠图。
- 查看 20 组源图/VQ 重建对比，主要物体和布局保留，无空白或损坏。重建平均 PSNR 约 37.93 dB。该检查仅允许工程冒烟，不是完整小物体保持率验收。
- Kubric `Scene` 的重力默认值是 `(0,0,-10)`，已用样本自由飞行速度差验证；未套用地球重力 9.81。自由飞行 loss 仅应用于双端无碰撞记录、包围盒离地且 GT 加速度符合条件的区间；这些条件只筛选训练 loss。
- 运动学使用梯形近似；仿真离散积分带来约 0.02083 m/s 的 GT 速度残差，不能将残差零值当作仿真精确解或使用未经校准的误差门槛。
- 新增测试覆盖：未来标签变化不改变 prompt；推理无需未来文件或监督文件；跨 split 场景拒绝；分块 CE 与 Gemma 原生 CE 数值及梯度一致；自由飞行与接触 mask；RGB→动力学→前缀梯度及状态模块重载。
- 分块 CE 仍使用完整 264192 词表，只跳过无监督位置，并分块重计算输出层以降低显存。没有缩小分类词表或改变 CE 定义。

## 文件及复现

实现位于 `src/future_frame/`：`prepare.py`、`data.py`、`model.py`、`train.py`、`launch.py`。使用 swirl Python；新增加的轻量数据读取依赖见 `configs/future_frame/requirements.txt`。

数据及审计：`data/future_frame/movi_a_128/`。实际运行目录：`outputs/future_frame_pilot/movi_a/20260918T113152Z/`。

```bash
PYTHONPATH=src /villa/wanghao26/miniforge3/envs/swirl/bin/python -m unittest discover -s tests -p 'test_future_frame.py' -v
# 创建新的输出目录后启动有界后台任务；不要重复启动现有任务：
PYTHONPATH=src /villa/wanghao26/miniforge3/envs/swirl/bin/python -m future_frame.launch
```

后台控制器和各训练进程均使用独立会话、关闭标准输入，日志落盘，SSH 断开不影响进程。控制器通过子进程退出事件推进，未实现持续查询 GPU 的队列。资源不足时记录原因并结束，不抢占资源。既有目录拒绝覆盖；保存优化器和 RNG 供后续断点支持，本入口目前未实现 resume。

`RUN_STATUS.json` 记录控制器与各任务 PID、会话、GPU UUID、配置、日志、输出路径及状态；每组 `STATUS.json` 记录实时阶段，`metrics.jsonl` 记录 step、损失、梯度、显存和耗时。队列任务尚无 PID 时明确标为 queued，不称为已训练。

## 仍需完成

1. 已完成预测图审查、三组初始化/输入哈希核对及前缀交叉诊断；工程运行通过，生成内容门禁失败。先修正前缀接入并重新审查，不将可解码等同于可用。
2. 扩大至固定 32 轨迹学习检查，确认图像和状态均能学习，评估方法是否实际使用状态条件。
3. P-FULL 的状态—生成图像一致性机制、预测图像状态读出与物理评价尚未实现；当前物理损失作用于预测潜状态，不能据此宣称生成图像已物理一致。
4. 完成这些检查后再冻结正式 pilot、场景级 bootstrap 与图像/运动/背景门禁，不沿用旧 Dominoes 的裁剪区域和阈值。

官方来源：<https://github.com/google-research/kubric/blob/main/challenges/movi/movi_a.py>；<https://github.com/google-research/kubric/blob/main/kubric/core/scene.py>。
