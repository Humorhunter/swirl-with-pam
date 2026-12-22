# SWIRL 序列化世界模型 — 会话交接文档

> **作者**: 学生C / 黄元涛 (huangyt24-srt)
> **日期**: 2026-08-06
> **用途**: 把本会话的全部工作、决策、坑、下一步传给下一个 agent，避免从零开始。
> **代码根**: `/villa/huangyt24-srt/swirl`
> **数据集根**: `/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes`（下文简称 `$DATA`）

---

## 0. TL;DR 当前状态

- 原始 SWIRL 是**单步** action-observation 联合预测；本会话把它扩展为**序列（轨迹窗口）**输入，且输出保持单模态（FDM 只出图像、IDM/PAM 只出动作）。
- **数据管线 100% 完成并验证**：VQ 编码 → action 标注 → 单步 FDP/IDP → 轨迹窗口 FDM/IDM/PAM，全部转成 HF Dataset。
- **训练入口已备好**（`train_trajectory.sh`），但**一次真实训练都没跑成功**——被两个环境问题卡住（见 §5）。
- 下一步：解决环境问题 → 按 §4 的实验顺序跑测试与训练。

---

## 1. 原始 SWIRL 思路与代码框架

### 1.1 任务定义（三体模型）
| 模型 | 输入 | 输出 |
|---|---|---|
| **FDM**（正向动力学） | 图像 + action | 下一帧图像 |
| **IDM**（逆动力学） | 相邻两帧图像 | 中间的 action |
| **PAM**（动作预测） | action 历史 | 未来 action |

原始实现是**单步**：一次只预测一帧/一条动作。GRPO 互训：FDM 用 IDP 模型当 reward（检查生成图是否与动作一致），IDP 用 FDP 模型当 reward。

### 1.2 模型与 token 约定（重要，勿改）
- **Liquid_V1_7B**：Gemma 架构，28 层、16 头、hidden 3072、vocab 264192。权重在 `swirl/models/Liquid_V1_7B`（18GB，**已是 SFT 后的 checkpoint**——目录里有 `trainer_state.json`/`training_args.bin`，不是裸预训练权重）。
- **Chameleon VQ-VAE**：512×512 图像 → **1024 个离散 token**，取值范围 **[256000, 264192)**（`IMAGE_VOCAB_OFFSET = 256000`）。
- 特殊 token：`<boi>` `<image>` `<eoi>` `<eos>`。图像用 `tokenizer_image_token()` 展开（`LIQUID_IMAGE_TOKEN_INDEX`），文本与图像 token 交错拼接成一条序列。
- `LiquidImageTokenLogitsProcessor`：生成时把 logits 范围锁死在 [256000, 256000+8192)，防止模型输出文本 token。

### 1.3 原始训练流程（三段式）
```
原始视频/帧
  → ① preprocess_liquid.sh    （tokenize + 标注）
  → ② sft_liquid.sh           （SFT，8节点×8卡 FSDP）
  → ③ grpo_liquid.sh          （GRPO，accelerate + DeepSpeed zero2，8 卡）
  → ④ 迭代 RL                 （IDP 标注新数据 → 交替训练 FDP/IDP）
```

各入口脚本职责：
| 脚本 | 职责 | 用的程序 |
|---|---|---|
| `scripts/preprocess_liquid.sh` | VQ 编码 + action 标注 + 产出 tokenized 数据集 | `src/liquid/tokenize_dataset.py`（SFT 格式）、`src/liquid/tokenize_grpo_dataset.py`（GRPO 格式）、`preprocess/annotate_*.py` |
| `scripts/sft_liquid.sh` | 监督微调 → 基座 checkpoint | `src/train/sft.py`（FSDP, 64 卡） |
| `scripts/grpo_liquid.sh` | RL 训练入口 | `src/grpo/train_grpo.py`（FDP）+ `src/grpo_idp/train_grpo.py`（IDP） |

> **GRPO 内存模型（关键）**：policy 模型（7B bf16 ≈14GB）常驻 GPU；reward/ref 模型（IDP 或 FDP，同样 7B ≈14GB）**CPU offload**，打分时 `to_device()` 搬上 GPU、算完 `to_cpu()` 放回（`reward_module.py`）。**打分阶段两模型同时在 GPU = 峰值 ~28GB+**。原脚本用 DeepSpeed zero2 + 8 卡解决。

---

## 2. 我们的改动思路与新框架

### 2.1 核心改动：单步 → 轨迹序列
- 数据源是 PhysX 生成的 domino 场景，**每个 run 8 条连续 transition**（t00–t07，`dt_frames=15`，`dt_seconds=0.5`），天然构成轨迹。
- 滑窗：`context_len=C` 条历史 + `gen_len=N` 条未来，**约束 C+N ≤ 8**，窗口数 = `8 - C - N + 1`。
- 三体序列定义：
```
FDM: (O_{s..s+C-1}, A_{s..s+C-1})        → 生成 O_{s+C..s+C+N-1}     (N×1024 图像 token)
IDM: (O_{s..s+C-1}, O_{s+C..s+C+N-1})    → 生成 A_{s+C..s+C+N-1}     (文本)
PAM: (A_{s..s+C-1})                       → 生成 A_{s+C..s+C+N-1}     (文本)
```
- 输出仍是单模态：FDM 只生成图像，IDM/PAM 只生成动作。

### 2.2 数据管线（我们的 5 个脚本，替代 preprocess 阶段）
| 脚本 | 输入 | 输出 |
|---|---|---|
| `scripts/vq_encode_frames.py` | `frames/dominoes/{run}/*.png` | `$DATA/vq_tokens/dominoes/{run}/{frame:04d}.pt`（87,790 个） |
| `scripts/generate_actions.py` | PhysX 物理 ground truth（com/velocity/rot/spin npz） | `$DATA/vq_tokens/actions_index.jsonl`（70,232 条） |
| `scripts/build_fdp_idp_data.py` | transitions + vq_tokens + actions | `$DATA/tokenized/{fdp,idp}/{split}/data.jsonl` |
| `scripts/convert_jsonl_to_hf.py` | 上面 jsonl | `$DATA/tokenized/{fdp,idp}/{split}/hf_dataset/`（HF save_to_disk） |
| `scripts/build_trajectory_data.py` | 单步 transitions + vq + actions，滑窗 | `$DATA/tokenized/trajectory_{fdm,idm,pam}/{split}/hf_dataset/` |

**action 格式（混合）**：JSON 字段（`n_moved, max_disp, avg_speed, n_toppled, dir, dir_label`）+ 自然语言 `summary`，示例：
```json
{"n_moved": 17, "max_disp": 0.2207, "avg_speed": 0.0839, "n_toppled": 3,
 "dir": [0.8813, -0.4726], "dir_label": "right-backward",
 "summary": "17 dominoes move, 3 topple, cascade toward right-backward, max displacement 0.2207m, avg speed 0.0839 m/s."}
```

**transition 字段**：`transition_id`（如 `dominoes_21b8d802_0__t00`）、`run_id`、`step`（0-7）、`frame_from`、`frame_to`、`image_from/image_to`、`action`、`split`。

### 2.3 SWIRL 适配代码（我们对原代码的改动）
| 文件 | 改动 | 作用 |
|---|---|---|
| `src/grpo/train_grpo.py` | `LiquidGRPOConfig` 加 `gen_len: int = 1`；传给 Trainer | 让 FDM 支持生成 N 帧（原来硬编码 1 帧） |
| `src/grpo/grpo_trainer.py` | `__init__` 加 `gen_len=1`；生成时 `gen_len_tokens = image_token_length * gen_len` | 同上 |
| `src/grpo/reward_module.py` | 加 `frame_token_length: int = 1024`；`__call__` 里多帧 completion 按 1024 拆分 | IDP reward 支持多帧生成结果 |
| `src/grpo/pam_module.py` | **新建**，PAM 纯文本 reward | PAM 训练用 |
| `src/grpo/three_body_train.py` | **新建**，FDM+IDM+PAM 轮流 GRPO 的 orchestrator | 可选的三体互推 |
| `scripts/train_trajectory.sh` | **新建**，训练入口，`CONTEXT_LEN/GEN_LEN/NUM_GENERATIONS/GRAD_ACCUM` 变量化 | 对应原 `grpo_liquid.sh` |

> **train_trajectory.sh 与 train_grpo.py 的关系**：脚本是入口（原 grpo_liquid.sh 的角色），train_grpo.py 是真正被调用的训练程序。**不是替代**。PAM 段因原脚本无支持，需用 `three_body_train.py`（train_trajectory.sh 里已注释掉）。

---

## 3. 数据管线最终状态（2026-08-06 核对）

| 数据 | 位置 | 数量 | 说明 |
|---|---|---|---|
| VQ tokens | `$DATA/vq_tokens/dominoes/` | **87,790** .pt | 每帧一个 |
| Actions | `$DATA/vq_tokens/actions_index.jsonl` | **70,232** | transition_id → action |
| FDP 单步 | `$DATA/tokenized/fdp/` | 70,232（train 50,688 / val 6,336 / id_test 6,336 / ood_test 6,872） | HF Dataset |
| IDP 单步 | `$DATA/tokenized/idp/` | 70,232（同上） | HF Dataset |
| 轨迹 FDM | `$DATA/tokenized/trajectory_fdm/` | **35,116**（train 25,344 / val 3,168 / id_test 3,168 / ood_test 3,436） | HF Dataset |
| 轨迹 IDM | `$DATA/tokenized/trajectory_idm/` | 35,116（同上） | HF Dataset |
| 轨迹 PAM | `$DATA/tokenized/trajectory_pam/` | 35,116（同上） | HF Dataset |

轨迹构建参数（记录在 `$DATA/tokenized/trajectory.done.json`）：`context_len=3, gen_len=2, window_count_per_run=4, skipped=0`。

**HF Dataset 列**：
- `trajectory_fdm`: `fdp_prompt_ids, action_ids, raw_action, transition_id`
- `trajectory_idm`: `idp_prompt_ids, action_ids, raw_action, transition_id`
- `trajectory_pam`: `pam_prompt_ids, action_ids, raw_action, transition_id`

（collate_fn 用 `torch.tensor(ex['xxx_prompt_ids'])` 转张量，加载后是 list 类型，能正常用。）

---

## 4. 实验具体顺序（下一步按此执行）

> 用户明确指示过：**遇到问题不要立刻执行修改，先报告问题+解决方案，等确认再动手。**

| 阶段 | 内容 | 状态 |
|---|---|---|
| 0 | 环境检查（GPU/版本） | ✅ |
| 1 | **DataLoader 测试**：`python scripts/pretrain_tests/test_dataloader.py --dataset_root $DATA` | ✅ 6/6 通过 |
| 2 | **过拟合测试**：`python scripts/pretrain_tests/test_overfit.py --dataset_root $DATA`（小样本 16 条，20 步，loss 降 50% 判 PASS） | ⛔ 被 OOM 阻塞（旧环境）→ 新环境已解决 |
| 3 | **短程预训练**：在 trajectory_fdm 上小步数跑 `train_grpo.py`，验证 GRPO 能跑通 | ⛔ 未开始 |
| 4 | **checkpoint 恢复**：save → 中断 → 恢复，验证 resume 正常 | ⛔ 未开始 |
| 5 | **正式训练**：`bash scripts/train_trajectory.sh`（FDM → IDM → PAM；PAM 用 three_body_train.py） | ⛔ 未开始 |
| 6 | 评估（原脚本 `scripts/eval_*`） | 未开始 |
| 7 | 预训练测试报告写入 `scripts/pretrain_tests/` | 未开始 |

**训练命令**（DATASET_ROOT 已在脚本内写死，直接跑即可）：
```bash
cd /villa/huangyt24-srt/swirl
bash scripts/train_trajectory.sh
```

---

## 5. 待解决的问题（含解决方案）

### 5.1 [已解决] DATASET_ROOT 被环境变量覆盖
- **症状**：加载路径变成 `.../datasets/tokenized/trajectory_fdm`（不存在）。
- **根因**：shell 里 export 了 `DATASET_ROOT=/home/huangyt24-srt/swirl/datasets`，`${DATASET_ROOT:-默认}` 只在变量为空时用默认值，非空就用环境值。
- **修复**：`train_trajectory.sh` 顶部直接 `export DATASET_ROOT=$DATA`（写死，读注释），删掉 `:-` 写法。

### 5.2 [已解决·新环境] flash_attn GLIBC 不兼容
- **症状**：`train_grpo.py` 硬编码 `attn_implementation='flash_attention_2'`，旧环境 cluster40 GLIBC 2.31 加载 flash_attn 2.7.4 失败。
- **根因**：flash_attn 2.7.4 需要 GLIBC 2.32，旧环境只有 GLIBC 2.31。
- **新环境解决**：GLIBC 2.35 + flash_attn 2.7.4.post1，正常加载。**无需任何修改。**

### 5.3 [已解决·因 5.2] sdpa/eager 下 vmap causal mask OOM
- **原因**：旧环境 flash_attn 不可用，回退到 sdpa/eager 触发 vmap mask OOM。
- **新环境解决**：flash_attn 正常运行，不会走 sdpa/eager 路径，该问题不再触发。**无需 monkey-patch。**

### 5.4 [已解决·新环境] GPU 显存
- **旧环境**：7×A100-40GB 全被占，空闲碎片只有 ~20GB/卡。
- **新环境**：5×A100-80GB，空闲 16-50GB/卡。policy(14GB) + reward(14GB) ≈ 28GB 完全够用。

---

## 6. 环境与路径速查

- **conda env**：`swirl`（`miniconda3/envs/swirl`，python 3.10）
- **版本**：torch 2.7.1+cu126，transformers 4.57.1，trl（GRPOTrainer），flash_attn 2.7.4.post1（✅）
- **GPU**：5×A100-SXM4-80GB
- **GLIBC**：2.35（Ubuntu）
- **PYTHONPATH**：需要 `$REPO_ROOT` 和 `$REPO_ROOT/src`（chameleon 在 `vision_tokenizers/chameleon`，`tokenizer_image_token` 在 `src/utils.py`）
- **模型**：`swirl/rlwm-checkpoints/Gemma_2B_Liquid-sft/final`（SFT 后，2.52B，vocab 264192）
  - 原始基座：`google/gemma-2b`（已下载到 `models/Gemma_2B_Liquid/`）
  - 模型替换记录：参见 §8
- **VQ tokenizer**：`swirl/vision_tokenizers/chameleon/vqgan.yaml` + `vqgan.ckpt`
- **数据根**：`$DATA = /DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes`
- **代码根**：`/villa/huangyt24-srt/swirl`

---

## 7. 重要但易丢失的上下文（踩过的坑 / 决策记录）

1. **团队分工（3 人协作）**：
   - 学生A（符媛茹）：metadata / splits / actions
   - 学生B（郭霁月）：frames / transitions
   - 学生C（黄元涛/本人）：vq_tokens / tokenized / pretrain_tests / SWIRL 适配代码
   - 交接靠 `.done.json` 文件 + 版本化索引，**别覆盖别人的产物**。

2. **方向标签 bug（已修）**：`direction_label()` 里 `idx = int(round(angle / (np.pi/4))) % 8`，**不要加 +pi**（加了方向就错）。

3. **意外覆盖教训（重要）**：用 `--limit 5` 测试 build_trajectory_data.py 时，**覆盖了全量 trajectory 数据**。已后台重建 context=3, gen=2 全量（FDM/IDM/PAM 各 35,116）。**以后测试 build 脚本务必输出到临时目录**。

4. **`safe_torch_save` monkey-patch**：`train_grpo.py`/`grpo_idp/train_grpo.py` 顶部把 `torch.save` 改成 `_use_new_zipfile_serialization=False`——这是原项目为了兼容旧 torch 加载的 hack，**别删**。

5. **IDP reward 机制**：`-per_token_loss`（只对 action 部分算 CE loss，屏蔽其余），clamp 到 [-10, 0]。多帧生成时按 `frame_token_length=1024` 拆帧拼 `[boi, frame, eoi]`。

6. **`three_body_train.py` 是新增的三体互推 orchestrator**，原项目没有，属于可选项；默认正式训练先走 `train_trajectory.sh` 的 FDM/IDM 两段。

7. **原始 SFT 不需要重跑**：`models/Liquid_V1_7B` 就是 SFT 产物，直接当 GRPO 起点。

8. **数据格式兼容性已确认**：原 SWIRL 脚本能直接消费我们的 HF Dataset（正确 keys + collate_fn），FDM 需 `--gen_len 2`（已适配），IDM 直接可跑，PAM 需 three_body_train.py。

---

---

## 8. 模型替换记录（2026-08-11）

### 原因
Liquid_V1_7B (8.56B) 太大，5×A100-80GB 训不动 GRPO（policy + reward 同时 ≈ 28GB+）。

### 替换方案
**Gemma 2B (`google/gemma-2b`)** — 同架构 `GemmaForCausalLM`，2.52B 参数（含扩充 vocab），代码改量最小。

### 已完成的改动

| 类型 | 内容 |
|---|---|
| 模型 | `models/Gemma_2B_Liquid/` — tokenizer 从 Liquid 复制，config.json 改 vocab_size=264192，权重 resize 后保存 |
| 代码 | 6 处模型加载点加 `model.resize_token_embeddings(264192)`：`src/grpo/train_grpo.py`, `src/grpo_idp/train_grpo.py`, `src/grpo/reward_module.py`, `src/grpo/pam_module.py`, `src/grpo/three_body_train.py`, `src/train/sft.py` |
| SFT 数据 | `scripts/build_sft_data.py` — 从 trajectory_fdm/idm 转换 70,232 条 SFT 样本到 `$DATA/tokenized/trajectory_sft/` |
| SFT 训练 | `scripts/sft_trajectory.py` + `scripts/sft_trajectory.sh` — 简化版，单节点 5 GPU torchrun |
| GRPO 入口 | `scripts/train_trajectory.sh` — MODEL_PATH 改为 `rlwm-checkpoints/Gemma_2B_Liquid-sft/final` |

### 训练流程

```bash
# Step 1: SFT（必须先跑，训练图像 token embedding）
bash scripts/sft_trajectory.sh

# Step 2: GRPO（SFT 完成后跑）
bash scripts/train_trajectory.sh
```

### 显存估算
- SFT: 2.52B bf16 ≈ 5GB，5 GPU 轻松
- GRPO: policy(5GB) + reward(5GB) ≈ 10GB 峰值，单卡都够

### 注意事项
- SFT 只训练 3 epochs，目标是对齐图像 token（256000-264192），不需要完美收敛
- huggingface-hub 已降级到 0.36.2（原 1.27.0 与 transformers 4.57.1 不兼容）
- `--model_size` 在新 SFT 脚本中未使用（原 sft.py 的遗留参数），不影响功能

---

## 附：常用命令清单

```bash
# 激活环境
source ~/miniconda3/bin/activate swirl
export PYTHONPATH=$PYTHONPATH:/villa/huangyt24-srt/swirl:/villa/huangyt24-srt/swirl/src

# SFT 训练（必须先跑）
bash scripts/sft_trajectory.sh

# 正式 GRPO 训练（SFT 后）
bash scripts/train_trajectory.sh

# DataLoader 测试
python scripts/pretrain_tests/test_dataloader.py --dataset_root $DATA

# 过拟合测试
python scripts/pretrain_tests/test_overfit.py --dataset_root $DATA
```
