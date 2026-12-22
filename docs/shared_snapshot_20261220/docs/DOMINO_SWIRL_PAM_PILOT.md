# Dominoes：SWIRL 无动作适配与 PAM 奖励配对

**本页为第一轮历史协议。** 第一轮因文本条件污染和一张预测坍塌而停止，GRPO 未启动。后续修正及新运行见 [第二轮协议](DOMINO_SWIRL_PAM_V2.md)。

2026-09-22。用户授权从当前 SFT 结果开展小规模训练和评估。目标是检验历史条件转移先验能否改善未来预测，不把文本一致性或 GRPO 直接等同于物理规律学习。

## 两组定义

输入三个历史图像及请求时间，输出两个未来图像。FWM 预测图像，IDM 从历史与未来推断短转移描述 z，PAM 从历史图像预测 z 的分布。z 表述自然运动和交互，不要求动作标注。

| 项目 | SWIRL | SWIRL_PAM |
|---|---|---|
| 初始化、数据、预热、训练预算 | 相同 | 相同 |
| FWM / IDM 交替互相预测奖励 | 开启 | 开启 |
| PAM 奖励系数 | 0 | 0.2 |
| 推理时历史条件提案 | 同一个冻结 PAM | 同一个冻结 PAM |
| 推理时未来真值、真实动作 | 不输入 | 不输入 |

这是原 SWIRL 机制的 **3→2 无动作适配基线**，不是原论文协议的严格复现，也不能称为完全不含 PAM 的 baseline。共同因果提案解决没有外部动作时 FWM 的条件输入；配对隔离额外 PAM 奖励的贡献。纯 SFT DENSE 与共同预热模型另作参考，避免把预热收益归因于 RL。

## 奖励

记 X 为历史、Y 为训练未来、F 为 FWM、Q 为 IDM、A 为冻结 PAM；log 概率均按输出 token 平均。

- FWM 阶段：采样 z ~ Q(z|X,Y)，F 生成四个候选 Ŷ。基础奖励 log Q(z|X,Ŷ)。方法组再推断各候选的描述 ẑ，加入 0.2 log A(ẑ|X)。固定 z 的 A(z|X) 在组内是常数，会被优势归一化抵消，故不采用该形式。
- IDM 阶段：采样四个 z ~ Q(z|X,Y)，基础奖励 log F(Y|X,z)，方法组加入 0.2 log A(z|X)。
- 两组执行相同 PAM 评分调用，baseline 系数为零。PAM 冻结；FWM / IDM 分阶段更新，各自保留独立冻结参考模型。
- GRPO：group 4，temperature 0.75，clip 0.2，KL 0.04，学习率 1e-6，seed 42。不做 top-p/top-k 截断；分别限制图像/文本词表，行为和更新概率采用同一分布。更新关闭 dropout 并开启梯度检查点；生成开启 KV cache。

PAM 使用训练集 IDM 伪描述监督，没有物理规律真值。描述可能遗漏或幻觉，两个模型可能互相迎合；奖励增加不证明物理正确。

## 数据和预算

- 初始化：`outputs/domino_temporal_v3/20260920T145152Z/DENSE/checkpoint-1024`；复用 base 和 rank-16 LoRA，仅训练 LoRA。
- 复用 V3 Dominoes manifest、划分、编码、motion mask。按 seed 哈希选八条不同训练轨迹，各一个活动窗口；不按 dev 效果选样本。
- 共同预热：FWM、IDM、PAM 各自从相同 DENSE adapter 训练 32 步，学习率 1e-5。三个角色保留独立 LoRA，共享冻结底座。
- 每组两个周期，每周期 8 FWM + 8 IDM 步，共 16 FWM + 16 IDM 更新。FWM 每组产生 64 个双帧候选，即 128 张训练预测图。
- 固定评估：16 个 dev 场景、32 张未来图；greedy，每图 1024 token，第二张条件为第一张预测。共同预热及两组分别评估，共 96 张图。dev 已用于历史开发，不称为独立最终测试；最终测试集不使用。

## 门禁和产出

预热先检查伪描述有效性/多样性、梯度、实际模型概率对齐、IDM 对未来图像替换的敏感性，以及共同预热模型的 dev 生成坍塌筛查。失败即停止并保留已有文件。边缘保留筛查不能代替物体检测，也不是物理验证。

两组记录候选的基础/PAM 奖励、组内方差、PAM 对优势的改变、KL、梯度、显存和 rollout token。比较 global/motion PSNR、SSIM、LPIPS，背景 LPIPS、有效/损坏/复制率及 VQ token 复制；按场景聚合两时刻后做 2000 次 paired bootstrap 95% CI。自动输出 `REPORT.md`、`RESULTS.json`、`comparison.html` 和 `NEXT_STEPS.md`。运动增益仍须审查背景、物体、时间顺序和奖励投机；单 seed 八轨迹只支持初步机制验证。

## 实现和运行

入口：[swirl_pam.py](../src/domino_pilot/swirl_pam.py)，测试：[test_swirl_pam.py](../tests/test_swirl_pam.py)。原仓库图像 GRPO trainer 只调用首个 reward，且不能直接用于 IDM 文本生成；独立入口显式组合奖励，保留旧实验。

使用 swirl 虚拟环境，控制器和 worker 均为独立后台会话，日志落盘，SSH 断开后继续。先共用预热，通过后有两张合适卡就并行，否则顺序。允许已授权高负载共享；空余至少 34096 MiB，每进程 allocator 上限 30000 MiB。排除故障 GPU UUID `GPU-aa132e2c-447d-956e-bb3e-9264bccbbdc1`，不停止其他进程。保存代码快照和输入哈希；不自动扩大训练或搜索超参。

参考：[SWIRL 论文](https://arxiv.org/abs/2602.06130)、[官方实现](https://github.com/yfqiu-nlp/swirl)。多帧条件、共同历史提案和 PAM 奖励为本项目适配设计。

运行目录：[RUN_STATUS.json](../outputs/domino_swirl_pam_pilot/20260922T031700Z/RUN_STATUS.json)。当前阶段与 PID 以该文件及各阶段 STATUS.json 为准；GRPO 是否实际启动由 grpo_started 字段区分。
