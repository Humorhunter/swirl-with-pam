# Dominoes V2：独立轨迹覆盖与运动窗口采样

2026-09-20。用户授权执行：复用现有 RGB/VQ 缓存，增加独立轨迹，构建运动分层采样，训练评估 B-SEQ。保持旧数据、代码快照和实验结果。本轮不改抽帧密度、不换 tokenizer、不加入方法模块或物理标签、不做 GRPO。

运行目录：`outputs/domino_data_rebuild/20260920T083605Z/`。源码已冻结，实际进度见该目录 `RUN_STATUS.json`。新增八项测试与原门控 pilot 八项回归测试通过。

## 数据协议

- 数据源：现有 NVIDIA PhysicalAI Dominoes 本地处理结果；只取 ThreeQuarter 普通 RGB，0/15/.../120 帧。保留原先补边和 512×512 缩放，复用已编码的 1024 个视觉 token；不重新处理第 135 帧。
- 256 条训练轨迹：从本地 native train 的 6,336 条中选择，按 train-only domino_count / mean_curvature 四分位联合分箱轮流选取；箱内按 seed=42 的固定 SHA256 排序。强调独立轨迹覆盖，不用 dev 结果挑轨迹。
- 每条训练轨迹生成五个 3-history / 2-future 窗口，共 1,280 窗；历史和未来间隔仍为 0.5 秒，预测当前后 0.5 秒和 1 秒。目标图像仅参与监督、训练采样统计和离线评估，不作为模型推理输入。
- 32 条选模 val + 16 条开发评估 dev，全部来自原 native val，排除已有 Stage1 val/dev 清单及 Dominoes pilot manifest 中的轨迹。两个集合互斥。每条按固定哈希选择 start=0..4 的一个窗口，不根据目标运动大小筛选评估窗口。本轮不跑原 ID/OOD 测试。
- 旧 paper_test_runs.json 含后来用于 dev 的 64 ID + 64 OOD 轨迹；旧文件保留，新版 heldout_test_runs.json 从该名单中剔除已记录开发暴露轨迹，不再把它们称为盲测。仅能保证排除了已列明的本项目历史清单，不声称排除了上游预训练暴露。
- 全部样本保存原 run_id、native split、真实帧号和时刻、RGB/VQ 相对路径、hash、数量/曲率元数据与运动统计。检查原生 transition 连通性、token 范围、2048 个因果目标 label、BOI 位置、无截断；每个训练 worker 再做一次 CUDA VQ 重编码核对。

## 同数据、同预算配对

两组均为现有 B-SEQ 架构，从原 B1 checkpoint-128 初始化；不使用八轨迹过拟合权重。各训练 1,024 optimizer steps，batch 1、accumulation 2、seed 42、LoRA lr=1e-5、Global CE、AdamW weight_decay=.01、clip=1，优化器重置。

先打乱轨迹顺序，每个周期每条轨迹恰好访问一次。两组轨迹顺序完全相同，共 2,048 次窗口曝光，每条轨迹八次：

| 组 | 轨迹内部窗口选择 |
|---|---|
| UNIFORM | 五个窗口均匀采样 |
| STRATIFIED | 先选运动强度箱，再在该箱内均匀选窗口 |

运动强度使用既有、已由训练集冻结的 RGB motion-mask 参数，统计最后历史图到两张目标图的有效区域变化占比。低/中/高箱边界只由本轮 train 的窗口三分位确定。箱权重预先固定为 0.15/0.35/0.50，在该轨迹实际具有的箱内重新归一化；这不是整个数据集最终必达的采样比例。低运动轨迹不会因缺少高运动窗口被丢弃。保存实际箱比例、平均运动面积、不同窗口数和逐轨迹曝光审计。

另保存历史运动、两个未来时刻之间的运动统计。所有 RGB 变化均为代理，包含渲染噪声、阴影等，不解释成接触/速度真值。分层采样只改变数据分布，不额外加 motion CE。

在 step 256/512/1024 保存 checkpoint，按相同 32 条 val 的 Global CE 选择。重新加载核对 CE 后，在冻结的 16 条 dev 上各生成 32 张图。现有旧 B-SEQ checkpoint-128 也在相同 dev 上生成 32 张参考图，但它与两新组的数据/预算不同，不能把其差异全部归因于采样。总计新增 96 张 GPU 预测，单次配对实验，不是超参搜索。

## 对照与报告

CPU 对相同 dev 生成原图复制、历史 VQ 解码复制、真实未来 VQ 重建对照。保持原始全图/运动区域 PSNR、SSIM、LPIPS、背景 LPIPS、valid/blank、严重坍塌和像素 source-copy 指标；另外保存源 token 一致率、目标 token 一致率及预测帧间变化量。

两时刻先按 scene 聚合，随后做 2,000 次 scene-paired bootstrap，给出 STRATIFIED 减 UNIFORM/历史 B-SEQ/两种复制对照的 95% CI。只有 UNIFORM 与 STRATIFIED 是同数据、同预算采样消融。报告整体自然窗口分布及 train-defined motion strata 的样本数与成绩，空 motion mask 不算作零误差。

自动输出 RUN_STATUS.json、各组 STATUS.json / run.log、数据预检和采样审计、RESULTS.json、REPORT.md、最佳/最差 comparison.html、NEXT_STEPS.md。单训练 seed、16 个开发场景不支持最终泛化或物理规律结论。

## 执行和资源

入口：`python -m domino_pilot.rebuild --root outputs/domino_data_rebuild/<UTC stamp>`，使用 swirl 环境。启动时复制源码、保存配置与输入哈希。CPU 准备完毕后，CPU 编解码与单 GPU 训练可并行；两训练组和旧 B-SEQ 参考评估按顺序执行。

每次 GPU job 启动前检查一次资源：空闲显存 >=34,096 MiB，利用率 <=70%，优先低利用率；本 worker allocator 上限 30,000 MiB。不停止他人进程，不选满利用率异常卡。资源不足记录 resource_unavailable，完成已有 CPU 工作后退出，不循环等待。控制器与 worker 均独立 session，stdin 关闭、日志落盘，SSH 断开继续；失败保留已有产物，不自动覆盖重跑。

完成后先审查配对 CI、运动分层、token 复制与图像质量。只有得到可靠的运动预测 baseline 后，才另行改接入方式或补抽更密历史帧；不在这一轮同时改变这些因素。
