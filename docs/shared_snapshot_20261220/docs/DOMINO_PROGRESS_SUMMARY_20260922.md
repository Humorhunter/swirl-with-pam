# Dominoes 无动作未来帧预测：短期工作总结

**汇报日期：2026-09-22；最新实验：Dominoes Temporal V3。**

本阶段已完成从 Dominoes 原始视频抽帧、VQ 编码、LoRA continued-SFT 到固定开发集生成、配对统计及可视化的完整流程。最新实验训练 1,024 步，并于 **2026-09-21 12:05 UTC** 完成开发评估和干预诊断。

当前取得的是一个可复现、可比较的无动作未来帧预测基线，以及定位“复制最后一帧”问题的证据。**密集历史输入带来很小的 LPIPS 改善，但没有形成可靠的运动预测提升，也尚未验证物理一致性。**

## 1. 项目目标与本阶段范围

输入若干张历史观测图像，在没有外部动作指令的情况下，预测指定未来时刻的图像；后续目标是让预测具有时间和物理一致性。本项目当前任务是 **3 张历史图像 → 2 张未来预测图像**，不是任意长度的视频生成。

本阶段完成：

- 建立基于现有 Liquid/SWIRL 检查点的 Dominoes 图像序列 SFT 基线。
- 实现门控潜动力学试验，并通过消融判断其初步收益。
- 重构轨迹级数据划分、采样和复制/编解码对照。
- 在固定数据预算下比较稀疏与密集历史输入，完成开发集配对评估。

本报告的主结果为最新 **SPARSE / DENSE** 配对；早期方法试验仅作为阶段性工作记录。当前主结果没有使用 GRPO，也没有额外物理定律损失或经过验证的物理属性监督。

## 2. 当前模型架构与训练方式

### 2.1 数据流

```mermaid
flowchart LR
    H[三张历史 RGB 图像] --> V[冻结的 Chameleon VQ 编码器]
    V --> T[每张图像 1024 个视觉 token]
    T --> M[Liquid / SWIRL 自回归模型 + LoRA]
    P[固定预测指令 + 历史与未来时间] --> M
    M --> F1[第一张未来图像 token]
    F1 --> C[追加到原历史上下文]
    C --> M2[同一模型生成第二张未来图像 token]
    F1 --> D[冻结的 VQ 解码器]
    M2 --> D
    D --> O[未来 0.5 秒和 1.0 秒的 RGB 图像]
```

项目所用模型沿用 Liquid-7B / SWIRL 名称；实际加载本地 `models/domino_swirl_fdm`，配置类为 `GemmaForCausalLM`。这里的模型名称不作为本次重新核算参数量的结论。

初始化关系为：

```text
本地 Liquid/SWIRL 基座 + 已有 Dominoes B1 LoRA（checkpoint-128）
├── 稀疏历史数据 continued-SFT 1024 步 → SPARSE
└── 密集历史数据 continued-SFT 1024 步 → DENSE
```

两组独立从相同 B1 权重开始，优化器均重置；DENSE 不是从 SPARSE 接着训练。SPARSE 复用上一轮已完成的 UNIFORM checkpoint 与生成结果，相关实现经过代码哈希匹配。

### 2.2 输入与输出

| 项目 | 实际设置 |
|---|---|
| 历史输入 | 3 张图像，各 1,024 个 VQ token |
| 文本条件 | 固定被动场景预测指令，以及相对时间戳 |
| 输出 | 未来 +0.5 秒、+1.0 秒的 2 张图像 |
| 动作、场景描述、物理属性标签 | 未作为本轮输入 |
| IDM / PAM / 门控潜动力学模块 | 未接入本轮 SPARSE / DENSE 主结果 |
| 推理 | 贪心解码，每张固定生成 1,024 token，开启 KV cache |
| 第二张图像的条件 | 原历史上下文 + 模型自己生成的第一张图像 |

DENSE 的实际文本提示为：

```text
Predict the next two images of the passive scene. Historical times (seconds): -0.333333,-0.166667,0.000000. Future times (seconds): 0.500000,1.000000.
```

因此，模型形式接近“无动作条件的前向动力学/未来观测预测”，不能称为已经推断了动作或物理规律。三张历史图像为推断运动提供信息，但是否真正使用历史必须由生成结果和干预检查判断。

### 2.3 SFT 配置

| 项目 | 设置 |
|---|---|
| 可训练参数 | 仅 LoRA；基座和 VQ 编解码器冻结 |
| LoRA | rank=16，alpha=32，dropout=0.05；注意力与 MLP 投影层 |
| 优化目标 | 两张真实未来图像共 2,048 个视觉 token 的全局交叉熵 |
| 标签遮罩 | 历史图像、文本、图像边界 token 不计入监督 loss |
| 训练方式 | 教师强制；不使用生成前缀训练 |
| 训练步数 / seed | 1,024 / 42 |
| batch / 梯度累积 | 1 / 2；共 2,048 次训练窗口采样 |
| 优化器 | AdamW，固定学习率 1e-5，weight decay 0.01，梯度裁剪 1.0 |
| 精度与序列 | BF16 autocast；每条完整训练序列 5,200 token，无截断 |
| checkpoint 选择 | step 256 / 512 / 1024 中，固定验证集 Global CE 最低者 |

训练学习的是视觉 token 的条件分布。损失下降不能单独证明未来运动正确，尤其在画面多数区域保持不变时。

## 3. 数据集与配对设计

数据来源为 NVIDIA [PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes) 的 Dominoes 场景。官方数据由物理仿真生成；本项目使用其中球触发骨牌连锁运动的 RGB 视频。原始视频为 30 FPS、1920×1080；本地使用 ThreeQuarter 视角。

本轮只使用 RGB 和时间信息。数据源虽然提供物理标注，但本次没有将质量、速度、受力、动作文字或真实未来物理状态输入模型。

### 3.1 当前划分

| 用途 | 轨迹数 | 窗口数 | 使用方式 |
|---|---:|---:|---|
| train | 256 | 1,280 | 每条轨迹 5 个候选窗口；均匀采样训练 |
| val | 32 | 32 | 教师强制 CE 选择 checkpoint |
| dev | 16 | 16 | 每窗口生成 2 张，共 32 张；比较模型效果 |
| 额外干预诊断 | 2 | 2 | 从上述 val 选定，正常/交换旧帧/重复最后帧 |

按轨迹隔离划分，避免同一视频的相邻窗口跨 train/val/dev。当前 train 来自本地 native train，新的 val/dev 来自排除已知历史曝光轨迹后的 native val。V2/V3 复用了该 dev 做方法开发，不能视为盲测。

**历史早期 pilot 曾使用部分原始 ID/OOD 轨迹作为开发样本；它们已从后续最终测试保留集合中排除。本轮没有评估最终保留测试集。**

### 3.2 稀疏 / 密集历史

以最后输入图像为时间零点，原视频帧号为 t：

| 组别 | 历史帧号 | 历史相对时间 | 未来相对时间 |
|---|---|---|---|
| SPARSE | t−30, t−15, t | −1.0, −0.5, 0 秒 | +0.5, +1.0 秒 |
| DENSE | t−10, t−5, t | −0.333333, −0.166667, 0 秒 | +0.5, +1.0 秒 |

两组使用相同轨迹划分、最后输入帧、未来目标、窗口采样顺序、初始化、LoRA 设置、步数、seed 和解码协议。改变的是前两张历史图像及其真实时间戳；同时改变了时间间隔和历史覆盖长度，不能将结果单独归因为其中一个因素。

图像保持宽高比，填充后缩放为 512×512；有效画面区域为 `[0,112,512,400]`，指标在有效区域统计。本轮补抽并编码 **2,656 张**历史图像；1,328 个 train/val/dev 窗口通过配对与目标 token 一致性检查。

## 4. 定量结果：固定开发集

“精度”在这里指未来图像预测质量，不是分类准确率。PSNR、SSIM 越高越好，LPIPS 越低越好；另用 token 一致率诊断复制行为。

评估先对每条轨迹的两个预测时刻取有效值均值，再对轨迹平均。Global/Background 指标为 16 条轨迹；运动区域指标有 12 条有效轨迹，空运动 mask 不按零误差处理。运动区域由最后输入与真实未来图像的 RGB 差异产生，是固定视觉变化代理，不是实例分割或物理状态标注；GT 仅用于评估与训练监督，不进入推理。

### 4.1 全局图像质量

| 模型 / 对照 | Global PSNR ↑ (dB) | Global SSIM ↑ | Global LPIPS ↓ |
|---|---:|---:|---:|
| SPARSE | 22.72154 | 0.55372 | 0.16308 |
| DENSE | 22.72542 | 0.55350 | 0.16274 |
| RAW_COPY | 34.49264 | 0.97875 | 0.01969 |
| VQ_COPY | 22.71558 | 0.55324 | 0.16301 |
| GT_VQ_RECONSTRUCTION | 23.78780 | 0.56341 | 0.15139 |

### 4.2 运动区域与背景质量

| 模型 / 对照 | Motion PSNR ↑ (dB) | Motion SSIM ↑ | Motion LPIPS ↓ | Background LPIPS ↓ |
|---|---:|---:|---:|---:|
| SPARSE | 10.99607 | 0.18718 | 0.30335 | 0.16033 |
| DENSE | 11.00542 | 0.18517 | 0.30236 | 0.16001 |
| RAW_COPY | 11.12954 | 0.22420 | 0.23898 | 0.01595 |
| VQ_COPY | 11.01174 | 0.18709 | 0.30456 | 0.16023 |
| GT_VQ_RECONSTRUCTION | 18.95638 | 0.61171 | 0.13077 | 0.15155 |

对照定义：

- **RAW_COPY**：直接复制最后一张原始输入 RGB，完全不预测运动。
- **VQ_COPY**：复制最后输入的 VQ token 再解码，与模型输出共享编解码路径。
- **GT_VQ_RECONSTRUCTION**：真实未来图像经 VQ 编解码后的重建，仅用于衡量表示损失；使用了真实未来，不能作为可部署预测模型，也不是严格数学性能上界。

DENSE Motion LPIPS 比 SPARSE 下降约 **0.33%**，幅度很小；Motion SSIM 从 0.18718 降至 0.18517，指标并非一致改善。RAW_COPY 的全局指标明显更好，提示静态区域及 VQ 重建损失会影响评价；VQ_COPY 是判断模型是否超越同编解码路径复制行为的关键对照。

### 4.3 配对统计与生成有效性

| 指标 | DENSE − SPARSE | 配对 bootstrap 95% CI | 解读 |
|---|---:|---|---|
| global_lpips | -0.000343 | [-0.000975, +0.000336] | 跨 0，未确认改善 |
| motion_lpips | -0.000986 | [-0.002610, +0.000537] | 跨 0，未确认运动感知质量改善 |
| motion_ssim | -0.002010 | [-0.004025, -0.000445] | 区间为负，本开发子集上出现退化 |
| background_lpips | -0.000320 | [-0.000955, +0.000367] | 跨 0，未见明确变化 |

按轨迹配对 bootstrap 2,000 次，使用 1 个训练 seed。Motion SSIM 的负向区间值得关注，但小规模开发子集、单 seed、多指标探索仍限制结论，不应外推为所有场景必然退化。

DENSE 相对 VQ_COPY 的 Motion LPIPS 差值为 **−0.002194**，95% CI **[−0.004957, +0.000016]**，仍跨 0。当前实验结论为 **NO_CLEAR_MOTION_GAIN**。

SPARSE / DENSE 均为：有效图像率 **100%**、空白/损坏率 **0%**、严重坍塌筛查失败率 **0%**。这些仅说明输出可解码且没有明显空白或严重边缘丢失，不能替代物体身份、运动方向、碰撞顺序和物理一致性验证。

### 4.4 验证损失与复制诊断

| 组别 | 初始 val Global CE ↓ | 所选 checkpoint CE ↓ | 所选步数 |
|---|---:|---:|---:|
| SPARSE | 0.77755 | 0.63786 | 1024 |
| DENSE | 0.78144 | 0.64187 | 1024 |

相同初始化在不同历史条件下的初始 CE 不必相同。两组均降低了教师强制损失，但自由生成仍接近保持当前状态：

| 指标 | SPARSE | DENSE | 真实未来参考 |
|---|---:|---:|---:|
| 输出与最后输入的 VQ token 一致率 | 98.97% | 98.23% | — |
| 输出与目标的 token 一致率 | 82.71% | 82.77% | 直接复制最后输入约 82.99% |
| 两个预测时刻平均变化 token 数 / 1024 | 0.125 | 0.4375 | 137.5625 |
| 两个预测时刻 token 完全相同的轨迹 | 14/16 | 12/16 | — |

报告中的像素阈值 `source_copy_rate` 对两模型均为 0%，**不代表没有复制**：VQ 重建已经改变了像素，完全复制 VQ token 也可能逃过此阈值。token 一致率与跨时刻变化数更直接地揭示静态延续行为；其中全图 token 一致率还包含固定填充和静态背景，不能单独当成运动准确率。

## 5. 典型结果对比

以下是按照 **DENSE − SPARSE 场景平均 Motion LPIPS** 选取的最好/最差案例，不是随机代表样本，也不表示“最好案例已预测正确”。所有展示均来自固定 dev；图片是已有评估原图的逐字节副本，未作美化或重生成。

| 案例（场景编号后缀） | SPARSE Motion LPIPS ↓ | DENSE Motion LPIPS ↓ | DENSE − SPARSE | 选择依据 |
|---|---:|---:|---:|---|
| 2630 | 0.42721 | 0.42109 | -0.00612 | 按场景均值排序，改善最大 |
| 5017 | 0.29659 | 0.29059 | -0.00600 | 改善第二大 |
| 8141 | 0.55781 | 0.56054 | +0.00274 | 退化最大 |

### 5.1 场景 2630：相对改善最大，仍未正确预测倒牌过程

真实未来中部分骨牌已进一步倒下，模型输出仍保留较早的竖立状态，且出现局部形状失真。两模型的 +0.5 秒与 +1.0 秒预测 token 完全相同，真实两个未来帧之间有 **185 / 1024** 个 token 变化。

| 预测时刻 | 最后输入帧 | 真实未来 GT | SPARSE | DENSE |
|---|---|---|---|---|
| +0.5 秒 | ![最后输入](assets/domino_progress_20260922/2630_input.png) | ![真实未来](assets/domino_progress_20260922/2630_gt_1.png) | ![SPARSE预测](assets/domino_progress_20260922/2630_sparse_1.png) | ![DENSE预测](assets/domino_progress_20260922/2630_dense_1.png) |
| +1.0 秒 | ![最后输入](assets/domino_progress_20260922/2630_input.png) | ![真实未来](assets/domino_progress_20260922/2630_gt_2.png) | ![SPARSE预测](assets/domino_progress_20260922/2630_sparse_2.png) | ![DENSE预测](assets/domino_progress_20260922/2630_dense_2.png) |

### 5.2 场景 8141：平均退化最大，球位置与骨牌姿态存在偏差

该场景两个时刻平均 Motion LPIPS 为 SPARSE 0.55781、DENSE 0.56054。两模型仍生成相同的两张未来 token 序列，而真实未来变化 **173 / 1024** 个 token。注意“平均退化”不意味着每个时刻都更差：+1.0 秒的 DENSE LPIPS 略好，平均退化来自两个时刻合并后的结果。

| 预测时刻 | 最后输入帧 | 真实未来 GT | SPARSE | DENSE |
|---|---|---|---|---|
| +0.5 秒 | ![最后输入](assets/domino_progress_20260922/8141_input.png) | ![真实未来](assets/domino_progress_20260922/8141_gt_1.png) | ![SPARSE预测](assets/domino_progress_20260922/8141_sparse_1.png) | ![DENSE预测](assets/domino_progress_20260922/8141_dense_1.png) |
| +1.0 秒 | ![最后输入](assets/domino_progress_20260922/8141_input.png) | ![真实未来](assets/domino_progress_20260922/8141_gt_2.png) | ![SPARSE预测](assets/domino_progress_20260922/8141_sparse_2.png) | ![DENSE预测](assets/domino_progress_20260922/8141_dense_2.png) |

更多案例：[完整最好/最差对比页面](../outputs/domino_temporal_v3/20260920T145152Z/comparison.html)；[历史干预对比页面](../outputs/domino_temporal_v3/20260920T145152Z/intervention_comparison.html)。

## 6. 短期工作演进与方法尝试

| 阶段 | 已完成工作 | 证据与结论 |
|---|---|---|
| 门控方法 pilot | B-SEQ、G-BASE（门控模块+CE）、G-DYN（加潜动力学监督）配对 | G-DYN−B-SEQ Motion LPIPS 约 −0.000028，CI 跨 0，未确认收益 |
| 归因诊断 | 小样本过拟合、编解码对照、历史输入与门控干预 | 已有小样本结果支持“模型能够拟合训练运动”；不能由此证明开发集泛化 |
| V2 数据重构 | 256 条训练轨迹；UNIFORM / STRATIFIED 同预算比较 | Motion LPIPS 0.30335 → 0.30319，差值 CI 跨 0；调整运动采样尚未解决问题 |
| V3 时间间隔消融 | SPARSE / DENSE 配对；原始视频补抽与缓存核验 | DENSE Motion LPIPS 0.30236，仍无明确运动收益，且 Motion SSIM 有退化信号 |

早期门控方法从历史 VQ 视觉特征构建空间潜表示，通过有界残差注入未来图像起始位置；G-DYN 加入未来特征与时间变化监督。这些是视觉潜表示，尚未对应经验证的物理状态。本轮 SPARSE/DENSE 未启用该模块。

**各阶段的数据划分与预算不同，不能把早期 0.4168 与当前 0.3024 的差异直接当成方法带来的提升。**应引用各阶段内部的配对差值。本轮基线消融也不是新的物理约束方法与 baseline 的最终对比。

本轮还完成保持最后输入不变的历史干预，仅有 2 条 val 诊断样本：

| 模型 | 交换较早两帧：改变 token / 4096 | 三帧均重复最后输入：改变 token / 4096 |
|---|---:|---:|
| SPARSE | 82 | 42 |
| DENSE | 67 | 103 |

历史条件确实可以影响输出，但变化仍少；“依赖历史”不等于“运动预测正确”。这两条诊断轨迹不能替代正式开发集成绩。

## 7. 本阶段结论与下一步

**已建立的能力：**训练评估链路完整可复现；同初始化、同未来目标、同预算的配对基线可用；场景外观总体保留，生成有效性筛查通过；已发现并量化了静态复制问题。

**尚未达到的目标：**没有证明输出遵循正确运动演化或物理规律；没有稳定超越同编解码复制对照；密集历史帧和已有采样调整均不足以解决问题。当前不能仅凭 SFT loss 降低或背景清晰宣称物理世界模型有效。

后续建议按证据推进，以下均为计划，未在本报告编写时启动新训练或评估：

1. 在既有样本中区分静止、运动已发生、未来运动才出现的窗口，核查历史是否提供充分运动线索。
2. 在可预测的运动窗口上比较教师强制与自由生成的运动 token 表现，定位复制是优化目标、生成前缀偏差还是观测不足所致。
3. 如果确认窗口缺少可观测前兆，再调整窗口构建；如果运动条件充分而自由生成仍复制，优先设计针对时间变化的训练/约束消融。已有 Motion-aware CE 尝试不能作为新方法重复宣称创新。
4. 保持 baseline 和方法相同数据与预算，优先在固定 dev 验证是否真正超越 VQ_COPY、保持背景和对象完整性；得到稳定证据后再增加 seed、冻结方案并开展保留测试评估。

## 8. 结果索引与复现依据

| 内容 | 本地记录 |
|---|---|
| 最新配置、seed、数据路径与校验哈希 | [V3 config.json](../outputs/domino_temporal_v3/20260920T145152Z/config.json) |
| 全部阶段运行状态 | [V3 RUN_STATUS.json](../outputs/domino_temporal_v3/20260920T145152Z/RUN_STATUS.json) |
| 汇总指标、配对 CI、token 审计 | [V3 RESULTS.json](../outputs/domino_temporal_v3/20260920T145152Z/RESULTS.json) |
| 数据划分与输入检查 | [data_audit.json](../outputs/domino_temporal_v3/20260920T145152Z/data/data_audit.json)、[preflight.json](../outputs/domino_temporal_v3/20260920T145152Z/data/preflight.json) |
| DENSE checkpoint | [checkpoint-1024](../outputs/domino_temporal_v3/20260920T145152Z/DENSE/checkpoint-1024) |
| SPARSE checkpoint | [UNIFORM/checkpoint-1024](../outputs/domino_data_rebuild/20260920T083605Z/UNIFORM/checkpoint-1024) |
| 原始逐图指标 | [DENSE metrics](../outputs/domino_temporal_v3/20260920T145152Z/DENSE/dev/metrics.jsonl)、[SPARSE metrics](../outputs/domino_data_rebuild/20260920T083605Z/UNIFORM/dev/metrics.jsonl) |
| 早期门控方法配对 | [pilot REPORT](../outputs/domino_gated_pilot/20260920T024717Z/REPORT.md) |
| 小样本归因诊断 | [attribution REPORT](../outputs/domino_attribution/20260920T063326Z/REPORT.md) |
| 数据重构与采样配对 | [V2 REPORT](../outputs/domino_data_rebuild/20260920T083605Z/REPORT.md) |
| 输入格式 / 训练 / 生成实现 | [data.py](../outputs/domino_temporal_v3/20260920T145152Z/code/future_frame/data.py)、[rebuild.py](../outputs/domino_temporal_v3/20260920T145152Z/code/domino_pilot/rebuild.py)、[evaluate.py](../outputs/domino_temporal_v3/20260920T145152Z/code/domino_pilot/evaluate.py) |
| 本报告图像来源与 SHA256 | [asset_manifest.json](assets/domino_progress_20260922/asset_manifest.json) |

报告中的图片可随 `DOMINO_PROGRESS_SUMMARY_20260922.md` 与 `assets/domino_progress_20260922/` 一起分享，保持相对目录结构即可显示；运行记录链接则需要保留仓库目录。Mermaid 架构图需要支持 Mermaid 的 Markdown 预览器。
