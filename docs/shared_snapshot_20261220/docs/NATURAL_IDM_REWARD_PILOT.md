# 自然语言 IDM 初始化、FWM 奖励诊断与有界交替训练

> 2026-09-25 核对发现：此前冻结 IDM prompt 漏掉 baseline 的 Gemma user/model 对话外壳。旧空描述结果属于接口失配条件下的结果，不能据此判定官方权重无效。当前源码已修复，原冻结结果保留；修复证据和独立小样本对照见 [协议核对报告](NATURAL_IDM_PROTOCOL_AUDIT_20260925.md)。原 FWM 奖励门禁仍未通过。

2026-09-22 用户授权：核实自然语言 IDM 初始化，检查 FWM 奖励的区分性，通过后开展小规模交替训练。

运行目录：[RUN_STATUS.json](../outputs/natural_language_idm/20260922_verified_init_reward_pilot/RUN_STATUS.json)。代码 `src/natural_language_idm/{launch_probe,paired_probe}.py`。使用 swirl 环境、冻结代码副本、独立后台会话和落盘日志；不会恢复仍暂停的旧三档描述 GRPO。

## 初始化溯源

此前外部 `Liquid_7B-sft-domino/final` 不是已经核实的原 SWIRL 自然语言 IDM。本地 `scripts/generate_actions.py` 明确定义 `n_moved/max_disp/avg_speed/n_toppled/dir/summary` 混合数值标签，与失败输出的形式一致。共享目录 `scripts/build_trajectory_data.py` 的 IDM 输入则为 C+N 张图像及 `Infer the actions:<eos>`，与本次两图 native prompt 不同。对应训练脚本的模型路径和实验命名还存在不一致，所以这些证据支持“旧任务/接口不匹配”的解释，但不足以证明压缩包权重的完整训练血统。

本轮采用作者公开的 IDP 专用 checkpoint：

- 仓库：`cohort-rlwm/Liquid_V1_7B-pico-aurora-multiturn-iter1-sft_grpo_idp-vidgen-option-1`
- 固定 revision：`26e4ef80767e89ec35469dad023f5daedd82451e`
- 本地：`/villa/wanghao26/models/swirl_official_idm_iter1`
- 约 18.75 GB safetensors；下载器检查上游 LFS SHA256 和 metadata Git blob hash，全部通过才写 `source_provenance.json`。公开 IDP 来源不等于已验证 Dominoes 能力。

FWM 保持已有 `domino_swirl_fdm` + DENSE `checkpoint-1024`，不加载外部数值 IDM 权重，不更改旧检查点。IDM 在独立公开底座上添加 rank-16/alpha-32 LoRA；两个角色不共享底座权重。

## 固定诊断

复用上一审查的 4 train / 2 val 独立场景，不打开 dev/test。六对图像均经 Codex 直接查看，为每对写出合理描述及改写、相反描述及改写。这些是诊断对照，非独立人工物理真值，且不作为 SFT 标签。每场景从新 IDM 采样 4 条候选，另做两条复制输入检查。温度 0.8、top_p=1、top_k=0、最多 128 文本 token、seed=42 派生；无固定类别、无位移 JSON。

FWM 奖励使用真实第一目标图像的 1024 个 VQ token 在**完整 264192 词表**上的平均 log probability。先比较对照描述，再比较真实采样候选；绝不把“数值不相等”直接称为正确区分。固定目标图像长度避免候选文字长度直接进入奖励分母；改写对照减轻措辞偶然性，但不能完全排除位置或语言偏好。

工程门禁（不是物理准确率门禁）：

| 项目 | 阈值 |
|---|---|
| 正常结束且不含结构化/控制符污染的候选比例 | ≥75% |
| 合理描述及改写均优于两条相反描述 | train ≥3/4，val ≥1/2 |
| 上述最小平均 log-prob 间隔 | >1e-4 |
| train 内至少两条不同有效候选且奖励 std ≥1e-4 | ≥3/4 场景 |
| 同条件重复评分最大误差 | <1e-5 |

复制输入的自然语义仍需审查；自动文本门禁只检查基本形式，不宣称描述全部正确。若门禁失败，记录全部诊断，结束任务，不自动修改 prompt/阈值、不搜索、不循环重采样。

## 门禁通过后的固定小周期

保留 DENSE 的三历史帧及两目标时刻 prompt，但本轮**仅生成/评分第一目标（0.5 秒后）**。这是聚焦第一预测时刻的机制测试，不是完整两帧评估，不与历史双帧指标直接比较。

1. 冻结 IDM，FWM 每个 train 场景生成 2 张候选未来图，以 IDM 对同一转移描述的完整词表 log probability 为奖励。4 组更新。
2. 冻结更新后的 FWM，IDM 每场景生成 2 条候选描述，以 FWM 对真实第一目标图的平均 log probability 为奖励。4 组更新。

两阶段各自保留冻结初始 LoRA 作为 KL reference，lr=5e-7、beta=0.04、clip=0.2；无额外 SFT、PAM、超参搜索。词表限制只用于采样及对应策略概率：图像为 8192 个 VQ token，文字为排除控制符的开放文本词表；奖励保持完整词表。每组更新前检查第一 token 的采样/评分概率一致性。无奖励差异的组记录但不更新。

每阶段保存 adapter、optimizer 和 RNG；候选 token/文本、奖励、梯度和有效更新数落盘。运行目录创建 `PAUSE_REQUESTED` 可在下一组边界保存当前阶段并退出。异常保留此前阶段检查点及所有已写输出，不自行重启。

本轮真实未来图参与后验描述，**不能作为只输入历史图像的预测性能证据**。完成后只做固定 val 的文本/teacher-forced 奖励检查；生成候选以 VQ token 存档，尚不输出完整图像指标或配对 bootstrap。下一步审查这些结果，建立历史条件提议器，再扩展到统一协议下 baseline/+PAM 配对与完整图像评价。

## 资源与阶段推进

GPU 高负载共享已获授权；启动要求余量 ≥34096 MiB，allocator ≤30000 MiB，排除故障 GPU 3。只有一个 GPU 上交替放置两模型，另一个角色放 CPU，避免同时占用两份显存。先执行现有 FWM 对照评分；若 IDM 下载未完成，卸下 FWM 释放模型显存，以进程退出事件等待下载，无轮询队列。下载完成后再次检查显存，资源不足则记录失败退出。

已通过 9 项 CPU 测试（含当前 swirl Python 下的进程退出事件等待兼容性），覆盖原生 prompt/完成部分 mask、场景划分、单目标 token 范围、开放文字词表限制、采样与更新归一化、完整词表奖励与受限策略的区分。GPU 真实概率对齐检查在每组训练前执行。
