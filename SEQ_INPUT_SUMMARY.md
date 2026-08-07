# SWIRL 序列化输入 — 改造总结

## 目标

在**保留现有单步代码不变**的前提下，增加**序列化输入选项**：

```
单步:        (Img_t, a_t)                      →  predict Img_{t+1}
序列:  (Img_0..t-1, a_0..t-2, a_{t-1})       →  predict Img_t
```

输出格式不变（FDP 仍生成下一帧，IDP 仍生成动作文本），但输入从单帧+单动作扩展为**连续 K 步的历史窗口**。

## 设计原则

- 零改动现有代码 — 全部通过**新增类/方法/参数**实现
- `--window_size 1` = 原始单步行为（兼容）
- `--window_size N` = 序列输入模式

## 改动的文件

| 文件 | 改动量 | 内容 |
|---|---|---|
| `src/data/dataset.py` | +30 行 | 新增 `SequenceRawSample` 数据类、`AbstractSequenceDynamicsDataset` 基类 |
| `src/data/dataset_video.py` | +120 行 | 新增 `SequenceVideoEditingDataset`（滑窗加载、_build_sequences） |
| `src/liquid/tokenize_grpo_dataset.py` | +160 行 | 新增 `_process_sequence_fdp`、`_process_sequence_idp`、`--window_size` CLI |
| `src/grpo/reward_module.py` | +40 行 | 新增 `_extract_image_sequence`、`__call__` 自动检测单步/序列 |

## 用法

### 数据预处理

```bash
# 单步（原始行为）
python src/liquid/tokenize_grpo_dataset.py \
    --dataset kinetics --base_dir datasets/unsupervised-frames-ucf-kinetics-mit \
    --model_path models/Liquid_V1_7B \
    --vae_config_path vision_tokenizers/chameleon/vqgan.yaml \
    --vae_checkpoint_path vision_tokenizers/chameleon/vqgan.ckpt \
    --mode fdp \
    --output_dir_name tokenized_liquid_kinetics_grpo

# 序列输入（window_size=3）
python src/liquid/tokenize_grpo_dataset.py \
    --dataset kinetics --base_dir datasets/unsupervised-frames-ucf-kinetics-mit \
    --model_path models/Liquid_V1_7B \
    --vae_config_path vision_tokenizers/chameleon/vqgan.yaml \
    --vae_checkpoint_path vision_tokenizers/chameleon/vqgan.ckpt \
    --mode fdp \
    --window_size 3 \
    --output_dir_name tokenized_liquid_kinetics_seq3_fdp_grpo
```

### 训练

训练脚本无需改动，只需将 `--dataset_paths` 指向序列化 tokenized 数据即可。

## 技术要点

| 问 | 答 |
|---|---|
| 直接拼接行吗？ | 行。causal mask 自然让后续 token 看到全部历史 |
| 改模型架构吗？ | 不改。输入变长但输出不变 |
| 改 GRPO 生成逻辑吗？ | 不改。仍生成 1024 个图像 token |
| VQ token 没有时间标签？ | `<boi><eoi>` 提供帧边界信号，模型可自学习 |
| 奖励模块怎么改？ | 自动检测 prompt 中图像块数量，>1 时用全部历史做 IDP 上下文 |

---

## ThreeBody 三体互推扩展

在 SEQ_INPUT 基础上，将模型扩展为 FDM + IDM + PAM 三体互推，输入输出均序列化。

### 架构

```
FDM (Forward Dynamics):  (O_past, A_past)               →  O_future_pred（多帧图像）
IDM (Inverse Dynamics):  (O_past, O_future)              →  A_future_pred（多步动作）
PAM (Predict Action):    (A_past)                        →  A_future_pred（多步动作）
```

三个模型通过 GRPO 轮流训练，每轮训一个，另两个冻结做 reward。

### 新增/改动的文件

| 文件 | 改动 | 说明 |
|---|---|---|
| `src/data/dataset.py` | + `TrajectoryRawSample`, `AbstractTrajectoryDataset` | 全轨迹数据类 |
| `src/data/dataset_video.py` | + `PhysicsTrajectoryDataset` | 从连续帧对构建滑窗轨迹 |
| `src/liquid/tokenize_grpo_dataset.py` | + `_tokenize_trajectory_fdm/idm/pam`, `--trajectory` | 三模型全序列 tokenize |
| `src/grpo/grpo_trainer.py` | + `gen_len` 参数 → `max_new_tokens = gen_len × 1024` | FDM 可生成多帧 |
| `src/grpo/reward_module.py` | + `frame_token_length`, 多帧 completion 自动拆解 | 奖励适配多帧 |
| `src/grpo/pam_module.py` | **新增** | 纯文本动作先验奖励模型 |
| `src/grpo/three_body_train.py` | **新增** | 三模型轮流训练调度器 |

### 关键设计

- **不改 `model.generate()`** — FDM 全程图像词表，IDM/PAM 全程文本词表，不切换
- **不改 logits_processor** — 各模型词表约束与单步一致
- **Reward 公式不变** — 仍是冻结模型对真实目标的 CrossEntropy Loss
- **三模型 CPU offload** — 每次只加载一个可训练模型到 GPU

### 使用

```bash
# 1. 预处理轨迹数据
python src/liquid/tokenize_grpo_dataset.py \
    --trajectory --mode fdm --context_len 2 --gen_len 2 \
    --dataset kinetics --base_dir ... \
    --output_dir_name tokenized_trajectory_fdm

# 2. 三体训练
python src/grpo/three_body_train.py \
    --base_model_path models/Liquid_V1_7B \
    --fdm_dataset_paths .../tokenized_trajectory_fdm \
    --idm_dataset_paths .../tokenized_trajectory_idm \
    --pam_dataset_paths .../tokenized_trajectory_pam \
    --num_iterations 3 --steps_per_phase 100 \
    --output_dir outputs/three_body
```

### 三文档迁移

| 旧文件 | 新文件 | 内容 |
|---|---|---|
| `SEQ_INPUT_DESIGN.md` | `SEQUENCE_DESIGN.md` | 三体互推框架完整设计 |
| `SEQ_INPUT_PLAN.md` | `SEQUENCE_PLAN.md` | 三体互推实施计划 |
| `SEQ_INPUT_SUMMARY.md` | `SEQUENCE_SUMMARY.md` | 三体互推总结（本文件为存档） |
