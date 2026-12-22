# 当前路线：自然语言转移 IDM

**最新执行（2026-09-22）：用户已授权核实公开 IDP 初始化、诊断 FWM 奖励，通过后开展一个小规模交替 GRPO 周期。** 见[固定诊断及训练协议](NATURAL_IDM_REWARD_PILOT.md)。不要求先把 IDM 描述训练到完全正确；本轮也不直接自举此前失败权重的输出。下面“审查后下一步”为更早的阶段安排。

2026-09-22 用户确认：先放弃位移表征，使用自然语言转移 IDM。`src/transition_idm/` 和对应输出作为历史实验保留，不再作为当前标签生成、预热或 PAM 输入。旧三档变化描述也不作为新路线的动作词表。GRPO 继续暂停，不自动恢复旧进程。

## 接口与含义

第一步实现原 SWIRL 的两图后验接口：`q(z | I_t, I_{t+Δ})`，z 是自然语言状态转移描述。

输入为按时间排列的两张图像，输出简短开放式自然语言。native prompt 和 BOS/图像边界/VQ 拼接沿用仓库 `scripts/build_fdp_idp_data.py`；为先检查现有权重的接口兼容性，保留其原 action 用词。Dominoes 中将 z 解释为可见的被动状态转移，不能自动解释为机器人控制或外力。当前增加纯文本输出 mask（图像 token/特殊控制符禁用、EOS 保留），属于明确的实现保护，不是有限短语选择器。

描述应说明对象、可见状态变化、图像中的相对方向和可观察的关系，例如倾斜、倒下、滚动、保持直立。不得从端点图强行推断中间碰撞时刻、隐含推力、质量或摩擦。遮挡、身份不清和观察不足须在描述或审核中明确。自然语言没有数值位移要求，也不把光流结果换成文字继续使用。

示意（仅解释表达形式，不是本轮生成或已审核标签）：

> Several dominoes near the ball change from upright to tilted, while the farther end of the row remains upright.

是否符合具体图像必须逐样本核验。“沿骨牌链传播”需要序列证据；只看两帧时不能把合理故事当成已观测事实。

## 后验与真正预测分开

后验 IDM 读取真实未来帧，仅用于训练标签提取、重建/一致性评分和诊断。它不能直接用于“仅历史图像预测未来”的测试输入。

后续需单独训练历史条件转移提议器 `p(z | I_history, Δ)`，用训练集上审核过的后验描述监督；或者采用事先冻结、仅依赖历史的其他提议策略。当前尚未实现/训练该新先验，不能把后验质量当作无未来输入的预测能力。

后续 baseline 与 +PAM 使用相同自然语言 IDM、历史提议器、FWM 初始化、数据、采样与训练预算；PAM 只增加与观测演化一致性有关的约束。与原 SWIRL 的差异（无外部动作、多帧历史、历史提议器）须明确报告，不能称为完整复现。文本流畅或循环重建成功均不等于物理一致性。

## 已实现与当前审查

本轮目录：[RUN_STATUS.json](../outputs/natural_language_idm/20260922_native_caption_audit/RUN_STATUS.json)。完成后查看同目录 `review.html`、`descriptions.jsonl` 和 `RESULTS.json`。5 项接口测试已通过，真实 Liquid tokenizer/VQ 检查通过，两图 prompt 为 2,090 token。该审查没有训练更新。

- `src/natural_language_idm/protocol.py`：原生两图后验、开放自然文本、completion-only 标签、VQ/长度校验、场景级 train/val 选取。
- `src/natural_language_idm/audit.py`：只读 checkpoint 的有界描述生成；6 个场景（4 train、2 val），第一条额外复制/反序对照，共 8 次，greedy、最多 128 token、KV cache、单卡 inference 模式。
- 输入图像和 VQ 复制到审查目录，代码与输入哈希冻结；生成文本、逐项状态、图像审查 HTML 和日志落盘。独立后台会话支持 SSH 断开；不启动训练、不自动采用伪标签、不恢复 GRPO。
- 使用用户提供的 `Liquid_7B-sft.tar.gz` 已核验本地副本 `/villa/huangyt24-srt/swirl/rlwm-checkpoints/Liquid_7B-sft-domino/final` 做**候选权重诊断**。此权重的原生 IDM 训练任务、数据重叠仍未知，不能称为已验证的 SWIRL IDM。不得用 FWM 专用权重或位移 adapter 冒充原始 IDM。
- 本轮不打开 dev/test 图像、不改现有 FWM 权重，也不重新训练旧位移模型。

资源规则：使用 swirl 环境；允许此前已授权的高负载共享，但至少余 34,096 MiB，allocator 上限 30,000 MiB；排除故障 GPU 3。旧暂停 GRPO 仍保留 GPU 内存，本轮不终止这些进程。

## 审查后下一步

1. 对照前后图逐条审查：对象/变化是否正确，有无虚构动作、图像编辑指令、泛化套话；检查复制输入能否识别不变、反序后描述能否改变。反序仅是诊断，不作为真实训练样本。
2. 如果候选权重不具备可用 IDM 能力，先定位具备 IDP 监督的 warm-start 或建立少量经图像审核的自然语言标注；不循环训练其错误伪标签。
3. 在固定 train/val 上完成自然语言 IDM SFT 与区分性验证。接着单独验证历史转移提议、FWM 对正确/错配文本的响应。
4. 接口成立后，再用相同接口开展 baseline/+PAM 配对训练。恢复 GRPO 是之后的阶段，不由本次描述审查自动触发。

审核记录应包含样本/场景/划分、两图路径与时间间隔、描述、来源模型或标注者、结论及错误类型。`unreviewed` 输出不能自动变成 `approved`。
