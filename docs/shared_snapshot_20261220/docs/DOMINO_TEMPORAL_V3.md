# Dominoes V3：固定预测目标的历史采样间隔配对

2026-09-20。用户授权开展下一轮优化、训练、评估。本轮只改变输入历史的采样间隔，并用保持最后一帧的干预诊断历史条件使用。不同时改变未来预测时长、数据划分、训练损失、模型接入或 tokenizer。

本轮输出：`outputs/domino_temporal_v3/20260920T145152Z/`，实际进度见 `RUN_STATUS.json`。真实原视频抽帧冒烟及受保护源码哈希检查见 `outputs/domino_temporal_preflight/SMOKE.json`。新增六项测试与数据重构八项回归通过；真实 tokenizer 检查两种协议总长均为 5,200，prompt 均为 3,149，未来监督均为 2,048 token。

## 固定协议

| 项目 | Sparse | Dense |
|---|---|---|
| 历史帧（原视频 30 FPS） | t−30, t−15, t | t−10, t−5, t |
| 目标帧 | t+15, t+30 | 完全相同 |
| 相对历史时间 | −1, −0.5, 0 秒 | −1/3, −1/6, 0 秒 |
| 未来时长 | +0.5, +1 秒 | 完全相同 |
| 轨迹 | V2 256 train / 32 val / 16 dev | 完全相同 |
| 样本与顺序 | 原 UNIFORM 的 2,048 个窗口曝光 | 完全相同 |
| 初始化 | 原 B1 checkpoint-128 | 完全相同 |
| 训练 | B-SEQ Global CE、LoRA lr=1e-5、batch1、accum2、seed42、1,024步 | 完全相同 |
| 选模 | step256/512/1024 中最低固定 val Global CE | 相同规则、使用各自真实历史协议 |
| 生成 | greedy、KV cache、每图 1,024 token，两时刻自回归 | 完全相同 |

Sparse 只读复用 `outputs/domino_data_rebuild/20260920T083605Z/UNIFORM` 的完成结果。启动前比较旧代码快照与现实现中数据序列构造、训练、损失、推理、图像 tokenizer 等关键源码的 SHA256；不相同则拒绝复用。Dense 独立从原 B1 开始，不从旧 UNIFORM 或八轨迹过拟合 checkpoint 继续。

真实时间提示随历史间隔变化，不能为追求字符串相同而给密集帧伪造 −1/−0.5 秒。预检记录序列长度与未来 label 完全一致性；若时间文本分词长度不同，这是本轮历史协议输入变化的一部分。目标 token 数和优化步数相同。

## 从原视频补帧

复用本地 `frames/frames_index.jsonl` 中的 `source_tar` 和普通 `ThreeQuarter.mp4` 成员索引；从已有 tar 选择性读取视频，不下载整套数据、不使用速度/旋转伪彩色视频、不对旧 PNG 插值。

256 条 train 每条新增十张历史图，48 条 val/dev 每条新增两张，总计 2,656 张；旧图像和 VQ 文件通过只读使用的文件链接复用。以真实帧号选帧，校验 1920×1080 / 30 FPS；严格复现先补边 `(122,116,104)` 再 LANCZOS 缩放到 512×512 的流程。

每条轨迹额外重抽一张已有共同 anchor，要求与旧 RGB 缓存逐像素完全一致，否则停止。记录所用视频 SHA256、tar 成员、帧号和验证结果。新增帧由 CUDA VQ 编码；编码前核验一张原有 anchor 的 VQ token 精确一致。数据预检遍历全部窗口，验证目标图/token、anchor、split、窗口索引、监督 label 和训练 schedule 不变。

新增数据在独立运行目录，不修改原 NAS、V2 data、原 checkpoint 或测试清单。旧 dev 已用于开发，本轮明确为配对开发实验，保留最终 ID/OOD 测试。

## 保持当前图像不变的条件干预

从原 val 清单按原训练集运动箱固定取一条中运动、一条高运动轨迹，启动前冻结 sample_id，不按本轮结果挑选。两组各运行：

1. 正常历史 `[I1,I2,I3]`。
2. 交换较早两帧 `[I2,I1,I3]`。
3. 重复最后帧 `[I3,I3,I3]`。

三者始终保持当前图像 I3、时间提示、未来目标、seed、解码协议相同。干预的图像—时间对应关系是有意构造的诊断，不作为正式任务成绩。分别保存 teacher-forcing global/motion CE、token accuracy、自由生成、与正常条件的 token 差异、输入复制率和两未来帧变化量。新增 24 张诊断生成；Dense dev 新增 32 张，共 56 张 GPU 预测。

## 报告与资源

复用相同目标的 V2 原图复制、VQ 复制、GT VQ 重建对照。报告 global/motion/background 指标、空 mask 数、按原 train-defined motion bins 的分组、source-token 一致率及未来变化量。两 horizon 先按 scene 平均，再进行 2,000 次 paired bootstrap；仅一个训练 seed，不能宣称物理一致性。

自动输出 `RUN_STATUS.json`、各 stage `STATUS.json`/`run.log`、`REPORT.md`、`RESULTS.json`、`comparison.html`、`intervention_comparison.html` 和 `NEXT_STEPS.md`。

阶段依次为 CPU extract → GPU encode → GPU DENSE train/eval → GPU interventions。使用 swirl 环境、冻结源码和配置，控制器与 worker 独立后台 session、stdin 关闭、日志落盘，SSH 断开继续。每个 GPU 阶段启动前检查一次空闲显存 >=34,096 MiB、利用率 <=70%，allocator 限制30,000 MiB，不停止他人进程。资源不足退出并记录，不循环轮询；新增 `--resume` 仅接续尚未启动的阶段，复用完成产物，拒绝覆盖半成品。

后续先判断密集历史是否改变静态复制及运动预测；本轮不自动增加更早预测起点、不改 padding loss、不插入空间条件模块、不运行 GRPO。
