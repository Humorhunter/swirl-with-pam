# Dominoes SFT 执行报告（2026-09-14）

本次在当前目录执行，保留用户原有未跟踪文件；未修改 GRPO/PAM，未提交数据或权重。
本地 HEAD 与远端 HEAD 均为 `368d85eb0846cbf28aa5e46cce7a0f7d98aba32a`，未发现适用 AGENTS.md。
使用 `swirl` 环境：Python 3.10、PyTorch 2.7.1+cu126、Transformers 4.57.1、PEFT 0.15.2。

## 审计发现

- 原 `build_sft_data.py` 将 FDM/IDM 和 train/val/id_test/ood_test 合并，丢弃 trajectory ID 和 split；旧 trainer 再随机拆分，造成泄漏。
- 原 `build_trajectory_data.py` 的 FDM 数据保存未来 action_ids，没有真正的未来图像监督；原 SFT 转换器将未来 action 当 completion。
- 原 action 的 n_moved/max_disp/avg_speed/n_toppled/dir 来自帧间物理状态变化；输入 FDM 会泄漏未来答案。
- 原 trainer 无条件 resize 到 264192、强制 flash_attention_2、从左截断上下文；旧非 DeepSpeed 累积没有除以累积次数。
- 本次 Dominoes 模式使用独立 Trainer 后端纠正这些问题；旧入口仍可用，但丢失 run_id 的污染数据会被拒绝。旧非 DS 累积缩放也已修正。
- 核查了 dataset.py、dataset_video.py、tokenize_dataset.py、tokenize_grpo_dataset.py、three_body_train.py 和 pam_module.py；三体流程未接入本次任务。
- 原动作提取代码对 aggregate n_moved/n_toppled 应用阈值，不提供 contact event、外部施力时间、施力对象或强度。
- scene tar 中的 dominoes.py 显示 TriggerBall 以初始速度接近第一块骨牌。不能将每个帧对或 step=0 直接标成 agent 推骨牌。
- 现有 2B 基座的交接记录是 google/gemma-2b 扩视觉词表并复制 Liquid tokenizer；词表兼容并不等于视觉 embedding 已经过可靠对齐训练。

## 原生数据与划分

轨迹字段 run_id；帧索引 frame_from/frame_to；图像 image_from/image_to；step 为 transition 顺序。
VQ 路径由原生 run/frame 规则构造：vq_tokens/dominoes/{run}/{frame:04d}.pt。
action 是含 JSON 的字符串，主表和 actions_index.jsonl 均有；缺失时新 builder 可使用索引回填。
静态 metadata/run_feature.jsonl 有 domino_count、mean_curvature；目前只输入 domino_count。
全量确认 70,232 对均为 ThreeQuarter 相机，间隔 15 帧/0.5 秒；输入帧为 0–105（步长15），目标帧为 15–120。评估当前窗口终点不能冒充完整视频最终时刻。
com/rot/velocity npz 存于物理档案，当前 physics_extracted 和 scene_extracted 目录没有读取权限；tar 可读。
已直接读取 tar 内 run0 的原始 NPZ：ThreeQuarter_com.npz 的 data 为 float32 [32,150,3]；rot.npz 的 data 为 float32 [32,150,4]；velocity.npz 的 velocities/data 均为 float32 [32,150,3]；segmentation_colors 为 uint8 [32,4]。
数组索引不能未经对象映射就冒充 target_object 语义标签。审计结果在 physics_schema_audit.json。

| split | 轨迹 | F1 / IDM 帧对 | unknown mechanism | 阈值 static |
|---|---:|---:|---:|---:|
| train | 6,336 | 50,688 | 50,261 | 427 |
| val | 792 | 6,336 | 6,260 | 76 |
| test | 1,651 | 13,208 | 13,155 | 53 |

test 保留 id_test/ood_test 原标记，仅在外层合并；没有样本回流 train。
train 机制 unknown 比例 99.1576%；外部干预、对象、方向、强度没有可靠已知监督。
数据报告与整轨迹 split：`outputs/domino_sft/data/`。
manifest SHA256：`e6cb6e6cf18ce159b1fe9eb0b8d9c345eea4fd83c56e269cd613f0bd1aa36066`。

| 模式 | train 窗口 | val 窗口 | test 窗口 | 序列长度范围 |
|---|---:|---:|---:|---:|
| F1 history1/horizon1 | 50,688 | 6,336 | 13,208 | 2100–2101 |
| F2 history2/horizon1 | 44,352 | 5,544 | 11,557 | 3126–3127 |
| F3 history2/horizon2 | 38,016 | 4,752 | 9,906 | 4152–4153 |
| F3 history3/horizon2 | 31,680 | 3,960 | 8,255 | 5178–5179 |
| F4 history3/horizon4 | 19,008 | 2,376 | 4,953 | 7230–7231 |
| IDM | 50,688 | 6,336 | 13,208 | 2128–2129 |

截断比例均为 0，超过 max_length 会报错。完整直方图在 sequence_lengths.json。
FDM 八样本 prompt=1075、target block=1025、有效 labels=1024。
IDM 八样本 prompt=2100、completion=28、有效 labels=28。
FDM EOI/BOI 也被 mask，只计算未来 VQ 的损失；IDM 只计算 JSON completion + EOS。

## 兼容性与设备

文本词表 256000；模型 input/output embedding 应为 264192 行；图像 offset=256000，范围 [256000,264192)。
BOI=7、EOI=8、BOS=2、EOS=1、PAD=0；512×512，每帧 1024 token。
提供的 VQGAN 重新编码两个真实输入帧与缓存完全一致。VQ 权重 SHA256：
`4ede986bf6b171db3081ce171ad88e4ac970793cea14c180b3e5ac5105f4cb43`。
这验证了提供的 VQGAN 与现有缓存及 SWIRL 代码接口兼容；公开模型元数据没有训练时 VQ 权重的独立哈希，不能把接口验证表述为对历史文件身份的额外证明。

5 卡均已有其他用户进程，未停止任何已有任务。本次短训练实际采用 FDM=GPU4、IDM=GPU1。
GPU2/3 持续满载，不采用默认四卡 FDM 分配。统一脚本仍支持默认 0,1,2,3 / 4 以及 0,1,2 / 3,4。
W&B 本次 disabled，日志落盘；启用后两条线使用不同 run name 与端口 29611/29612。

## IDM 实测

LoRA 可训练参数 **19,611,648**；含 adapter 总参数 2,542,561,280。
单 batch 完成 forward/backward/step/save/reload，loss=14.2343，梯度范数=9.5921，峰值显存 12.14 GB。
初次测试的训练/推理 autocast 路径略有数值差异；统一 bf16 autocast 后重新运行 batch_verified，保存和重载 loss 均为 **13.9655580521**，完全一致。

32 样本诊断结果：

| 阶段 | optimizer steps | 学习率 | JSON exact match | invalid format rate |
|---|---:|---:|---:|---:|
| 从基座过拟合 | 100 | 1e-4 | 28.125% | 71.875% |
| 从 checkpoint-100 恢复到 200 | +100 | 1e-4 | 84.375% | 15.625% |
| 从 adapter 继续，重置优化器 | +200 | 3e-5 | 100% | 0% |

最后训练集 token loss=0.000015535。32 条标签均为 unknown，机制 accuracy / intervention F1 / direction / target accuracy 因已知标签支持数为 0 而为 null。
因此**格式过拟合通过，机制能力过拟合未通过验收**。没有用完美 exact match 替代真实物理监督。
吞吐约 2.1 samples/s，峰值显存约 12.31 GB；按 50,688 个帧对外推约 6.7 小时/epoch，来自单卡 32 样本诊断，非 pilot 实测或完整训练承诺。

输出：checkpoints/domino_idm_2b/{batch,overfit,overfit_resume,overfit_refined}/。
最终诊断 adapter：checkpoints/domino_idm_2b/overfit_refined/final。
评估：eval/idm_overfit_refined/；日志：outputs/domino_sft/logs/idm_*.log。

## 测试与门禁

10 个单元测试通过：future leakage、未来帧对齐、image-only labels、IDM completion、padding、拒绝截断/错误 VQ、禁止伪造因果标签、严格指标分母、物理指标、split 冲突/保留 test。
Python 编译和 shell 语法检查通过。GPU 重叠启动被正确拒绝；缺少 readiness report 的 pilot 被正确拒绝。
新流程不执行任何 PAM 或 GRPO。

## FDM 预检与基线

下载 checkpoint 的 11 个 JSON/权重文件已完成完整大小与上游哈希验证，见 outputs/domino_sft/logs/checkpoint_hashes.log。
基座实际参数 8,562,846,720（模型名称为 7B），LoRA 可训练 **50,003,968**；含 adapter 总参数 8,612,850,688。
F1 batch 初始 loss=0.8605，峰值显存 24.60 GB；保存/重载 loss=1.5084044933，完全一致。
F3 history2/horizon2 batch loss=1.2495，峰值显存 31.49 GB；保存/重载 loss=1.4195432663，完全一致。
这验证了短历史、多未来帧的真实 forward/backward/save/reload，不代表完成全量 F3 课程训练。

最初 greedy 诊断在 8 条不同测试轨迹上完成，部分结果退化为空白场景；该诊断保存在 eval/zero_shot_swirl_fdm/。
核对仓库 src/grpo/grpo_trainer.py / bytemorph wrapper 后，采用 SWIRL 的 temperature=0.75、top_p=0.96、top_k=4096 采样设置。
采样基线在固定 4 条测试轨迹上完成，test token loss=1.2265244126，保存在 eval/zero_shot_swirl_fdm_sampled/。
已检查的采样图像恢复了 Dominoes 场景，贪心退化不能被当成模型在正确解码设置下的全部表现。
每条 transition 的采样种子在模型和 VAE 加载后重置，前后比较共用 fixed_test_f1_sampled.json。
原基座在完整 32 样本过拟合集上的 token loss=1.2550757844。

FDM 首轮 32 样本、200 steps、LR=1e-5：训练集固定 token loss 从 1.2550757844 降至 0.9390363880（25.18%）；固定测试集从 1.2265244126 降至 0.9705629647（20.87%）。
该轮 validation 子集（32样本）loss=1.1053726673，吞吐 0.8030 samples/s，峰值显存 25.00 GB；按当前单卡负载外推全量 F1 约17.53小时/epoch。
首 batch loss=0.8605、末 batch loss=1.2261；两者来自不同难度样本，所以应同时查看固定样本集的前后 loss 和 rolling mean。
在训练样本 run0/t00 的解码中，场景结构可辨认，但小球位置和最早倒塌状态仍错误。因此进一步执行32样本、300 steps、LR=3e-5 的有限诊断；该学习率仅用于过拟合，不改变默认 continued-SFT 参数。

## FDM 最终诊断结论

追加300 steps后，32样本固定 token loss=**0.0552437262**，相对基座下降约95.60%；该轮末 batch loss=0.0650。
但 validation 32样本 loss=1.8554205894，固定4轨迹 test loss=1.6868198812，均显示小样本记忆不能充当泛化能力。
4个训练样本自回归解码核查：run1/t00 与 run1002/t00 接近目标场景；run0/t00 疑似多出小球残影；run10/t00 的小球仍停留在右侧，目标应位于骨牌排列内部，倒塌状态也不同。
因此**token 数值过拟合通过；可靠下一状态和对象一致性验收未通过**。此时继续声称“训练完成”或启动全量训练会掩盖实际失败。

| 比较（同一4轨迹测试子集、输入与种子） | token loss |
|---|---:|
| SWIRL SFT+GRPO FDM zero-shot，原采样设置 | 1.2265244126 |
| +32样本200 steps，LR=1e-5 | 0.9705629647 |
| 再+300 steps，LR=3e-5，过拟合诊断 | 1.6868198812 |

FDM初轮 adapter：checkpoints/domino_fdm_liquid7b/overfit/final。
FDM加强过拟合 adapter：checkpoints/domino_fdm_liquid7b/overfit_refined/final；这是诊断产物，不是更优的泛化 checkpoint。
训练状态分别保存在对应目录的 checkpoint-N，未与 IDM 共用。
图像：eval/fdm_refined_reconstruction/ 与 eval/continued_swirl_fdm_refined/。
独立的贪心失败诊断也保留在 eval/zero_shot_swirl_fdm/，没有隐去。

物理评估器实现了所要求的对象计数/身份、倒塌方向、接触顺序、最终覆盖、首次错误时间和位置/角度误差入口；**本次没有可靠的预测对象状态轨迹，以上定量指标为 null**。
这不是已完成物理评估；定性失败例记录在 outputs/domino_sft/qualitative_review.json。
F2/F3 已完成数据窗口/长度验证，F3 真实单 batch 通过；完整 F2/F3 continued-SFT 课程尚未执行。

## 文件与复现

修改现有 .gitignore、scripts/sft_trajectory.py；其余旧 GRPO/PAM/原始 SWIRL 数据脚本未改。
新增共享模块 src/domino/{data,compat,train,evaluate}.py、包入口、两份 configs/domino_sft YAML；
新增 prepare_domino_sft.py、summarize_domino_sft.py、fetch_domino_fdm.py、merge_domino_adapter.py；
新增 run_domino_sft.sh 与 FDM/IDM/parallel 启动包装、eval_domino_fdm.py、eval_domino_idm.py；
新增 tests/test_domino_sft.py、DOMINO_SFT_RUNBOOK.md 和本报告。

本机路径仅在被 gitignore 忽略的 .env.domino.local 中。以下是本次主要训练命令；目录已存在时应使用 resume 或新的 OUTPUT_ROOT，不能覆盖已有检查点：

```bash
source .env.domino.local
# 已执行：两模型分别 smoke / batch；FDM F3 额外真实 batch
PHASE=smoke bash scripts/run_domino_idm_sft.sh
PHASE=batch bash scripts/run_domino_idm_sft.sh
PHASE=smoke bash scripts/run_domino_fdm_sft.sh
PHASE=batch bash scripts/run_domino_fdm_sft.sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PHASE=batch \
  bash scripts/run_domino_fdm_sft.sh --history 2 --horizon 2 \
  --output_dir checkpoints/domino_fdm_liquid7b/f3_batch

# 已执行：FDM baseline 完成后再训练
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PHASE=overfit \
  bash scripts/run_domino_fdm_sft.sh --limit 32 --max_steps 200
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PHASE=overfit \
  bash scripts/run_domino_fdm_sft.sh --limit 32 --max_steps 300 --lr 0.00003 \
  --adapter_path checkpoints/domino_fdm_liquid7b/overfit/final \
  --output_dir checkpoints/domino_fdm_liquid7b/overfit_refined

# 已执行：IDM过拟合、断点恢复、格式微调
PHASE=overfit bash scripts/run_domino_idm_sft.sh --limit 32 --max_steps 100
PHASE=overfit bash scripts/run_domino_idm_sft.sh --limit 32 --max_steps 200 \
  --resume checkpoints/domino_idm_2b/overfit/checkpoint-100 \
  --output_dir checkpoints/domino_idm_2b/overfit_resume
PHASE=overfit bash scripts/run_domino_idm_sft.sh --limit 32 --max_steps 200 --lr 0.00003 \
  --adapter_path checkpoints/domino_idm_2b/overfit_resume/final \
  --output_dir checkpoints/domino_idm_2b/overfit_refined
```

所有精确的训练/评估参数也分别保存在各输出目录的 config.json，模型/adapter 哈希和固定 subset 随评估保存。
完整启动、resume、课程、merge、pilot 和正式训练命令见 DOMINO_SFT_RUNBOOK.md。

报告产物：

- outputs/domino_sft/qualitative_comparison.html：固定测试输入的 zero-shot / 初轮 / 加强版 / target 对照（自包含页面）。
- outputs/domino_sft/loss_curves.png：两条独立诊断的 loss 曲线。
- outputs/domino_sft/validation_summary.json：机器可读状态与阻塞项。
- outputs/domino_sft/logs/：数据、两模型训练/评估、哈希、门禁与测试日志。

## 未解决项与停止点

1. IDM 缺少可可靠监督的外部干预、接触/重力机制标签；99%以上机制为 unknown。需要带证据的事件/接触标注或明确并验证的标签构造方案。
2. FDM 虽可拟合训练 token，仍有自回归对象位置/身份错误；仅继续优化全图 token CE 没有通过可靠状态重建验收。
3. 缺少预测图像中的对象状态/身份测量，无法交付可信的定量物理指标；完整轨迹评估也尚未完成。
4. F2/F3全量课程、200–500 step的两个full-data pilot及正式训练均未启动。原因是上述能力门禁未通过，不是缺少用户再次批准。

本次 GPU 训练与生成作业均已结束，没有遗留 pilot、PAM、GRPO 或长训练进程。用户原有文件和其他 GPU 任务保留。
**当前未达到用户提出的“两模型可靠基础能力”完成标准。**

