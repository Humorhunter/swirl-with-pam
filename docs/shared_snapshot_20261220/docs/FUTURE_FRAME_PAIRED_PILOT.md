# 未来帧预测：baseline 与物理方法同步验证方案

状态：正式 pilot 的建议协议。2026-09-18 用户要求以当前 B1 为起点开展构建与训练；先按 MOVi-A 推荐方案实现并启动 8 轨迹工程冒烟。正式 512 轨迹阶段尚未启动；已落地范围见 [实现与训练记录](FUTURE_FRAME_IMPLEMENTATION.md)。

## 1. 本轮要回答的问题

相同历史 RGB 图像序列、相同未来目标时刻下，加入结构化状态演化与物理约束，是否改善未来图像中的运动与物体保持，同时维持图像质量？

同步开展的是 baseline 实现和方法模块实现。两条线共享一份已冻结的数据协议，随后接入同一生成与评价框架。方法内部使用真实状态的诊断不能与 RGB-only baseline 混成主结果。

## 2. 已完成的一次准备检查

- swirl Python：`/villa/wanghao26/miniforge3/envs/swirl/bin/python`；torch、transformers、PIL、yaml 可发现，tensorflow 与 tensorflow_datasets 未安装。
- 当前基座本地配置：`/villa/wanghao26/models/domino_swirl_fdm/config.json`，GemmaForCausalLM，最大位置数 8192。
- 当前 Stage 1 入口仍固定单源帧、单目标帧；仅改 history/horizon 配置不能得到多帧任务。
- 原 `DominoDataset` 的连续窗口、未来标签隔离、padding、数据划分等 10 项既有 CPU 测试在 swirl 环境通过。该结果不代表新的 MOVi 数据接口或物理方法已经实现。
- Dominoes `outputs/domino_physics_schema_v1_2/alignment_audit.json` 仍为 `unverified_alignment_blocks_all_first_sft`，可进入第一轮物理 SFT 的样本数为 0。RGB baseline 可以单独调试，但不能将未对齐的物理标签用于主配对比较。
- MOVi-A 128x128 v1.0.0 元数据入口已读取：train 9703 条、512 个分片；validation 250 条、16 个分片。元数据报告大小分别约 62.3 GB、1.61 GB，不能将小样本训练等同于小体积整库下载；应先验证按分片读取及转换流程，避免默认下载全库。
- 本轮 GPU 快照（不构成资源预留）：GPU 0/1 约余 24 GB、利用率 72%/71%；GPU 2 约余 8 GB、利用率 92%；GPU 3 显存 17 MiB 但利用率 100%，不能判为空闲；GPU 4 约余 40 GB，但仍有其他进程。未占用、终止或重启任何 GPU 进程。

## 3. 共享数据协议（建议初值）

| 项目 | 初版建议 |
|---|---|
| 数据 | MOVi-A，一个数据版本与一份下载来源记录 |
| 输入 | K=3 张连续历史 RGB，保留真实时间信息 |
| 输出 | H=2 张连续未来图像，两个目标时刻来自同一历史截止点 |
| 时间间隔 | MOVi 官方 12 fps，对应约 1/12 s；解码后核验实际帧索引和时间映射 |
| 小规模划分 | 从官方 train 中按 scene_id 划分 512 train、64 tuning-val；从官方 validation 固定选 64 held-out evaluation，明确不是官方 test split |
| 冒烟/过拟合 | 8 条 train 轨迹检查接口，32 条 train 轨迹检查学习能力 |
| 窗口 | 按 scene_id 与固定 seed 选择窗口并记录 cutoff；同轨迹所有窗口留在同一划分，不按结果挑选更容易的窗口 |
| 图像处理 | 同一 resize/padding 与 VQ 编码；先检查源 RGB、VQ 重建及对象保持，重建不合格则先统一修正编码方案 |
| 主任务输入权限 | RGB 与时间信息；真实状态、mask、相机及物理参数只作训练监督/评估参考，不作为主方法测试输入 |
| 状态参考实验 | 若输入真实状态或相机参数，独立标为 privileged diagnostic |

MOVi 原始图像为 128x128 或 256x256，不能默认与当前 512x512、1024 VQ token 的 Dominoes 编码接口兼容。若使用 128 版本并统一放大到既有 VQ 输入尺寸，放大不会增加物理细节；是否足够保留小物体必须先看重建。

统一 manifest 至少包含 scene_id、split、历史/目标 frame_id、timestamps、RGB 路径与哈希、VQ 路径、状态监督路径、对象可见性、样本有效性。模型输入和监督从不同字段构造，推理路径不访问监督文件。

三个历史帧与两个未来帧在当前每图 1024 token 协议下共占 5120 个视觉 token，另加边界、时间提示和状态前缀。原 Stage 1 的 max_length=4096 不够；可将 6144 作为待验证配置，必须逐样本检查实际总长与 8192 模型上限，不做静默截断。

## 4. 同步实施的两条线

```mermaid
flowchart TD
    D["共享数据、时间对齐与 VQ 重建审计"] --> M["冻结 manifest 与输入输出协议"]
    M --> B["线 A：RGB-only baseline，3 帧到 2 帧"]
    M --> P["线 B：历史状态编码与动力学模块"]
    P --> S["同一状态架构：无物理约束 / 有物理约束"]
    S --> C["将预测状态接入同一个图像生成骨架"]
    B --> E["相同窗口、目标时刻和解码协议的配对评估"]
    C --> E
```

### 线 A：工程 baseline

复用已审计的 SWIRL FDM 基座及 VQ 编码器，并加载 B1 选中的 `checkpoints/domino_action_free_stage1/B1/20260914T182240Z/overfit64/checkpoint-128` LoRA；使用全局目标 token CE，移除动作依赖。三组均继续同一 B1 LoRA 并重置优化器。新增数据适配层与多帧生成接口，不改变旧 Stage 1 结果。

验收：输入与目标时刻正确；history、padding 与条件 token 不参与图像 CE；生成第二张图时不能读取第一张真实未来图；保存/重载一致；实际输出两张可解码图像；小样本学习后运动预测优于复制源图诊断。

### 线 B：物理方法

先建立历史 RGB → 对象状态/上下文 → 未来状态模块，并提供同架构无约束版本。训练可使用 MOVi 的状态与实例标注；推理需从 RGB 估计，不能直接读取未来对象状态或由未来可见性选择输入对象。

可用真实初始状态做一次单独的动力学诊断，判断问题来自状态估计还是演化，但诊断结果不算端到端方法结果。首轮不要求额外部署 IDM/PAM 大模型或 GRPO。

物理约束先限定为可核验的小集合：运动学位置—速度一致性，以及标注确认的无接触飞行区间中的重力残差。未来接触标签仅可决定训练监督/损失的适用区间，不能进入推理条件。接触几何和时间分辨率未核实前，不宣称实现精确碰撞、冲量或全过程非穿透约束；有阻力等其他作用的区间不能套用自由落体残差。

随后把**模型从历史预测的状态**经小投影器接入 FDM，验证其条件是否被图像生成使用。不能只用真实未来状态训练生成器、再在测试突然换成预测状态。状态—图像一致性模块需单独验证梯度路径：当前离散 VQ 采样不能直接当作可微图像路径；若采用连续代理或隐藏状态读出，必须额外在真实生成图像上检查，不能将代理 loss 等同于完成了图像一致性验证。

## 5. 实验组与结论边界

使用新实验编号，避免与旧 B1/M1 结果混淆：

| 组别 | 设置 | 比较目的 |
|---|---|---|
| B-SEQ | 相同历史序列直接预测未来帧，Global CE | 工程基线 |
| P-BASE | 状态编码、动力学、状态条件 FDM；状态监督，未加物理残差及额外状态—图像约束 | 排除仅增加状态监督、条件模块的影响 |
| P-PHYS | 与 P-BASE 架构和监督字段相同，增加适用物理残差 | 物理约束的增量效果 |
| P-FULL | P-PHYS 加状态—图像一致性机制 | 核心完整方法；该机制实现并通过单独检查后才运行 |

B-SEQ 与方法模块可并行开发和小规模验证。第一轮先完成 B-SEQ/P-BASE/P-PHYS；该轮只支持物理残差机制的初步结论，不能声称 P-FULL 已完成。P-FULL 的强机制归因还需要相同架构下保留图像一致性而移除物理残差的消融。

各组共享原始基座 revision/hash、B1 checkpoint-128 adapter、VQ、manifest、窗口、LoRA 设置、图像分支初始化、目标 token 预算、checkpoint 选择规则和生成协议。P 组共享状态模块初始化、训练标签和训练日程；模块预训练、额外参数与算力均计入披露。B-SEQ 与 P 组监督和容量不同，因此机制归因主要依赖 P 组内部消融。

建议从 seed=42、batch_size=1、梯度累积=4、128 optimizer steps 开始检查流程，对应每组 128×4×2×1024=1,048,576 个目标图像 token；数据集、长度、显存审计后再冻结。冒烟和过拟合权重丢弃，主实验从共同初始化重新开始；单训练 seed 的结果仅作 pilot 证据。

## 6. 分阶段验收与评估成本

1. **数据阶段**：完成 8 条样本的 RGB/状态/时间与 VQ 叠图核对；检查轨迹划分、输入监督隔离、token 上限。公共数据标签也需要适配验证。
2. **接口阶段**：每条线完成一次前向、反向、保存、重载与两张未来图解码；先用实际峰值显存决定可用 GPU。
3. **学习阶段**：32 条 train 轨迹验证能学习运动；明显不学习、冻结运动或物体严重丢失时停在该阶段。
4. **小规模配对阶段**：在共享 train 上按冻结预算训练；只在 tuning-val 选 checkpoint。先对固定 16 条 tuning-val 做一次 greedy 解码，3 组×16 条×2 帧=96 张预测图，不做多 seed 大规模生成。
5. **保留集阶段**：实现与编码验收通过后，对固定 64 条 held-out evaluation 使用相同已冻结协议；3 组为 384 张预测图。先测少量样本的秒/图并据此报告预计成本，不承诺未经测量的运行时长。

报告每个未来时刻的 global/motion-region PSNR、SSIM、LPIPS，对象位置误差、存在/身份保持、位移方向与有效率；状态与图像指标分开。所有方法使用同一只用于评估的 GT motion mask，不用各自预测的 mask 决定评价区域。物理残差在独立测量的预测图像证据上验证，缺少可靠读出时标为 unavailable，不以状态真值替代预测。

差值按原始 scene_id 聚合，再做配对 bootstrap 95% CI；同一轨迹多个帧/窗口不能当作独立样本。改进门槛、背景容忍范围和测量覆盖要求应在查看保留集之前由 train/tuning-val 与测量噪声确定，不能沿用未经验证的旧 Dominoes 阈值。即便单 seed 的轨迹 bootstrap CI 较窄，也不能推断多训练 seed 稳定性。

## 7. 资源与输出约定

所有训练使用 swirl 环境。先完成单 batch 显存测量，再根据启动时资源情况安排；不因某张卡利用率瞬间低或显存未满就认为适合容纳另一套完整模型。不终止其他用户进程，不将目前 GPU 3 的异常快照当作空闲证据。

有两张满足实际需求的卡时，baseline 与小状态模型可以并行；资源不足时 baseline 用一张卡，数据转换/CPU 测试并行，其他 GPU 阶段顺序执行。方法接入完整 FDM 后，避免在同一卡同时加载两份 7B 模型。

后台任务采用独立持久会话或可靠 detach，日志落盘，记录 PID、会话、GPU UUID、配置与数据哈希、输出目录、UTC 启动时间。启动后只检查一次存活与首个训练 step，不持续轮询。断点复用前核对配置、数据和 checkpoint 身份。

输出根目录：`outputs/future_frame_pilot/<dataset>/<run_id>/`，按 `B-SEQ`、`P-BASE`、`P-PHYS`、`P-FULL` 隔离；旧 `outputs/domino_action_free_stage1/` 保留。首个工程冒烟目录已创建：`outputs/future_frame_pilot/movi_a/20260918T113152Z/`，后台进程与阶段结果以该目录 `RUN_STATUS.json` 及组内 `STATUS.json` 为准。

数据依据：[MOVi 官方说明](https://github.com/google-research/kubric/blob/main/challenges/movi/README.md)；[本次读取的 128x128 元数据](https://storage.googleapis.com/kubric-public/tfds/movi_a/128x128/1.0.0/dataset_info.json)。
