# SWIRL / PAM 第二轮：修正文本接口后的小规模 GRPO

2026-09-22。第一轮在共同预热评估后停止，GRPO 未启动。[失败审查](../outputs/domino_swirl_pam_pilot/20260922T031700Z/FAILURE_REVIEW.md)记录了图像编辑伪标签、混入 BOI 等特殊 token、FWM 条件插入 EOS 的问题。[图文对照](../outputs/domino_swirl_pam_pilot/20260922T031700Z/failure_review.html)保留原始图像。各因素的独立因果效应尚未做生成干预拆分。

本轮不继续训练受错误伪标签影响的 adapter，从原 DENSE checkpoint-1024 重新开始。复用原数据划分、图像/VQ、预测时间及固定 dev，最终测试集不打开。旧运行目录及其代码快照不修改。

## 固定条件与文本监督

为了先验证互相预测训练链路，使用三个有限自然语言描述：

1. `The objects remain nearly stationary.`
2. `The objects undergo a small visible change.`
3. `The objects undergo a large visible change.`

弱标签来自训练 manifest 的 `future_motion_density`：零变化、非零且不超过训练集非零中位数、超过该中位数。只在 train 计算阈值并选样；seed 哈希选择八条不同轨迹，类别数量 2/3/3。不从 dev 生成或挑选监督文字。

这些是 RGB 变化代理，不是速度、接触、重力或真实动作标签，也不保证“零变化”等于完全静止。有限语法只能保证输出属于三个描述，不能保证类别正确。该限制是新适配设计，不是原 SWIRL 的开放文本协议；本轮只能检验粗粒度变化先验的收益。

采样与 GRPO 似然均按同一前缀语法归一化。FWM 条件拒绝非 EOS 特殊 token，并剔除末尾 EOS，保持图像边界由图像序列接口管理。训练 reward 仍计算指定描述的文本词表平均 log 概率，不能与语法采样的策略概率混淆。

## baseline 和 PAM 的边界

- 两组 FWM 接收历史图像和 IDM 文本；训练阶段保留 FWM / IDM 交替互相预测奖励。
- IDM 预热同时学习后验接口（历史 + 未来 → 描述）和因果接口（历史 → 描述），按每八个样本切换接口。
- 推理只使用共同冻结的预热 IDM 因果接口，不读取未来图像；两组生成描述应完全一致。该因果扩展是对无动作任务的适配，不声称严格复现原论文。
- **baseline 的生成条件不再由 PAM 提供。** PAM 是单独的历史图像条件先验，只在方法组提供系数 0.2 的附加奖励；baseline 系数为 0。
- 两组仍调用相同评分路径以保持计算预算一致；FWM 阶段 PAM 评分候选未来对应的 IDM 描述，避免固定描述的组内常数奖励被抵消。

## 预算、检查与完成后安排

共同预热：FWM、IDM、PAM 各 96 步，lr=1e-5，相同 DENSE 初始化；只有 LoRA 可训练。图像及语法文本概率必须与真实模型 logits 对齐，后验须对未来图像变化有响应，共同生成的固定 32 张 dev 图须通过坍塌筛查。门禁不放宽；失败保留输出并停止。

两组各两个周期，每周期 8 FWM + 8 IDM，group=4、lr=1e-6、temperature=0.75、clip=0.2、KL=0.04、seed=42。计数为每组 **32 个计划更新组**。有限文本可能产生四个相同描述、奖励方差为零，此时记录并跳过 optimizer.step，不重抽、不把它记为有效更新。报告实际更新数和 PAM 优势改变；无 PAM 优势变化则方法门禁失败，仍保存评估供诊断。

生成固定 greedy、每图 1024 token、两步自回归、KV cache；完成后输出相同 dev 上 global/motion 指标、背景与有效性、复制率、VQ token 审计、场景级 paired bootstrap 95% CI 及最佳/最差案例。保留共同预热参考，区分预热与 RL 的收益。dev 已用于前轮开发，结果不是独立最终测试结论。

运行在 swirl 环境，独立后台会话与落盘日志，断开 SSH 不影响执行。预热通过后按可用显存并行或顺序启动两组，允许此前授权的高负载共享，排除故障 GPU 3；不停止其他进程。

完成后首先看 `RUN_STATUS.json`、`REPORT.md`、`RESULTS.json`、`comparison.html`。特别检查失败场景 4751 是否恢复、运动区域是否优于 VQ 复制、IDM 是否只输出单一类别、两组实际有效更新数及奖励投机。通过后才讨论更丰富的转移描述和可验证物理约束；不自动扩大预算或改奖励搜索。

本轮运行：[RUN_STATUS.json](../outputs/domino_swirl_pam_pilot/20260922T041843Z/RUN_STATUS.json)。启动时处于 prepare；实际 GRPO 开始以 grpo_started 字段为准。
