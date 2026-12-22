# Dominoes 独立 FDM / IDM SFT

本入口使用 `scripts/sft_trajectory.py --mode fdm|idm`，不启动 PAM 或 GRPO。
FDM 初始化为 **SWIRL SFT+GRPO FDM**：
`cohort-rlwm/Liquid_V1_7B-pico-aurora-multiturn-iter1-sft_grpo_fdp-vidgen-option-1`，
固定 revision `76bb2c08f512f5aba054b1f538774c14cee9d150`。
旧的 `Junfeng5/Liquid_V1_7B` 不能冒充该 checkpoint。

## 环境与路径

```bash
conda activate swirl
export DATA_ROOT=/your/data/root
export VAE_PATH=/your/chameleon  # 包含 vqgan.yaml、vqgan.ckpt；chameleon Python 包也必须可导入
export FDM_MODEL_PATH=cohort-rlwm/Liquid_V1_7B-pico-aurora-multiturn-iter1-sft_grpo_fdp-vidgen-option-1
export IDM_MODEL_PATH=/your/Gemma_2B_Liquid
export OUTPUT_ROOT="$PWD/checkpoints"
export PYTHONPATH="$PWD/src:$VAE_PATH:${PYTHONPATH:-}"
export WANDB_PROJECT=domino-sft
export FDM_GPUS=0,1,2,3 IDM_GPUS=4
```

本机发现的真实路径记录在未跟踪的 `.env.domino.local`，执行 `source .env.domino.local` 即可复用。
如需下载固定 checkpoint（也适用于 HEAD 元数据被代理剥离的网络），使用：

```bash
python scripts/fetch_domino_fdm.py --output_dir /your/domino_swirl_fdm
export FDM_MODEL_PATH=/your/domino_swirl_fdm
```

下载支持分块续传，所有权重对照上游 LFS SHA256 验证后才写 source_provenance.json；`--verify_only` 可重新验证已有文件。
训练脚本本身没有集群绝对路径。可用 `PYTHON_BIN` 指定 swirl 的 Python。
GPU 必须有足够空闲显存；并行入口检查列表重复、重叠、端口和剩余显存，默认 FDM 每卡需要 36 GB、IDM 20 GB。
多卡默认 DDP，每卡放完整基座；也可传 `--deepspeed_config` 使用 Trainer 支持的配置。
2B 显存不足时可设 `FDM_GPUS=0,1,2 IDM_GPUS=3,4` 并选择 ZeRO 配置。

## 数据格式与标注边界

原生字段为 `run_id`, `transition_id`, `step`, `frame_from`, `frame_to`,
`image_from`, `image_to`, `action`, `split`。`image_*` 相对 DATA_ROOT。
缓存为 `vq_tokens/dominoes/{run_id}/{frame:04d}.pt`，int64 `[1024]`，已带 offset。
`metadata/run_feature.jsonl` 提供 `domino_count`, `mean_curvature`；默认只使用静态 domino_count。
`com/rot/velocity` 状态存在物理档案中，当前展开目录可能没有读权限。

FDM：历史帧 → 静态物理上下文 + 已知的有限事件条件 → 未来图像。
只监督未来 VQ token，历史、文本、BOI/EOI、padding 的 label 均为 -100。
IDM：一对连续帧 + 静态上下文 → JSON completion（含 EOS）；prompt 和 padding 全部忽略。
长度超限直接报错，不截断图像或偷偷丢历史。horizon 按真实相邻 transition 链构造，不能按猜测的固定 dt 合成帧号。

`INITIAL_PUSH` 是外部初始干预；`PASSIVE_GRAVITY` 和 `CONTACT_PROPAGATION` 是内生机制；
`NO_EXTERNAL_INTERVENTION` 只说明不存在新的外部干预，不等于 static。
原生 action 中的 `max_disp/n_toppled/avg_speed/dir` 从未来状态计算，不进入 FDM prompt。
不能仅凭 `step == 0` 判定发生推力，也不能仅凭 `n_moved > 1` 判定接触传播。
现有 scene 脚本采用有初速度的小球触发，不能伪造“agent 推第 0 块骨牌”的标签。
当前没有证据的字段输出 `unknown`；`n_moved == 0 && n_toppled == 0` 只构造汇总测量意义的 static 标签。
IDM `direction` 表示干预方向，不能用整体运动的 XY 方向替代。

准备数据保留原始整轨迹 split，test 合并 id_test/ood_test，但记录原类别，完全不参与训练：

```bash
python scripts/prepare_domino_sft.py --data_root "$DATA_ROOT" --output_dir outputs/domino_sft/data
```

支持 `--annotations evidence.jsonl`。每行含 transition_id、evidence、label（五字段中的可靠字段）。
如提供 FDM 条件，必须加 `known_at_frame_from: true`，`fdm_condition` 只允许 event 和 external_intervention。
例如人工核实没有新外力的传播帧可标：

```json
{"transition_id":"<audited transition ID>","evidence":"<contact/event log source>","label":{"external_intervention":"none","transition_mechanism":"contact_propagation"}}
```

不要将这个模板作为真实监督。修改标注要生成新 data 目录，旧划分和 manifest 不覆盖。
保存 splits/train_runs.json、val_runs.json、test_runs.json 和数据哈希。
新 2B 模型必须预先具有兼容的视觉词表与 embedding；普通纯文本模型不会自动扩词表后直接训练。

## 依次验证

```bash
python -m unittest discover -s tests -v
PHASE=smoke bash scripts/run_domino_fdm_idm_parallel.sh --dry_run
PHASE=smoke bash scripts/run_domino_fdm_idm_parallel.sh
PHASE=batch bash scripts/run_domino_fdm_idm_parallel.sh
PHASE=overfit bash scripts/run_domino_fdm_idm_parallel.sh --limit 32 --max_steps 100
```

smoke 每条线打印 8 个样本，验证 mask，加载 VQGAN 重编码两个输入帧并要求 token 完全一致。
兼容性报告包括 vocab、embedding 行数（真实模型加载后）、特殊 token、分辨率、VQ 哈希与重编码结果。
不会调用 resize_token_embeddings。LoRA 从模型真实 Linear 层名检测 target modules。
训练默认 bf16、SDPA、gradient checkpointing、LoRA r16/alpha32/dropout0.05。
`--full_finetune` 可选，IDM full 默认 LR 2e-5，LoRA 默认 1e-4。
`--trust_remote_code` 默认关闭；启用需提供固定 revision，并记录执行远程 Python 的风险。

batch 执行 forward/backward/step、保存 Trainer checkpoint 和 final adapter，再用新基座加载 adapter，比较 loss。
checkpoint-N 保存优化器、调度器、RNG；final 只供推理/下一个课程阶段。
每条线独立保存配置、数据摘要、参数数量、metrics.jsonl、result.json。
失败不会删除另一条线的 checkpoint。用 `FDM_RESUME` / `IDM_RESUME` 指向本阶段 checkpoint-N 续训。
若改变阶段或样本集，应使用新目录，而不是加载旧 optimizer。

## 固定零样本基线及评估

**在 continued-SFT 前运行零样本生成。** smoke 和单 batch 为丢弃的测试，不更改原基座。

```bash
CUDA_VISIBLE_DEVICES="$FDM_GPUS" python scripts/eval_domino_fdm.py \
  --model_path "$FDM_MODEL_PATH" --data_root "$DATA_ROOT" \
  --data_path outputs/domino_sft/data/transitions.jsonl --vae_path "$VAE_PATH" \
  --subset_file outputs/domino_sft/fixed_test_f1.json \
  --output_dir eval/zero_shot_swirl_fdm --limit 8 --seed 42

CUDA_VISIBLE_DEVICES="$FDM_GPUS" python scripts/eval_domino_fdm.py \
  --model_path "$FDM_MODEL_PATH" --adapter_path "$OUTPUT_ROOT/domino_fdm_liquid7b/overfit/final" \
  --data_root "$DATA_ROOT" --data_path outputs/domino_sft/data/transitions.jsonl --vae_path "$VAE_PATH" \
  --subset_file outputs/domino_sft/fixed_test_f1.json \
  --output_dir eval/continued_swirl_fdm --limit 8 --seed 42

CUDA_VISIBLE_DEVICES="$IDM_GPUS" python scripts/eval_domino_idm.py \
  --model_path "$IDM_MODEL_PATH" --adapter_path "$OUTPUT_ROOT/domino_idm_2b/overfit/final" \
  --data_root "$DATA_ROOT" --data_path outputs/domino_sft/data/transitions.jsonl \
  --split train --limit 32 --subset_file outputs/domino_sft/fixed_idm_overfit.json \
  --output_dir eval/idm_overfit
```

相同 subset 文件会校验 manifest、seed、输入 token 哈希、trajectory/transition ID 和 FDM 采样参数，杜绝换输入比较。
FDM 默认对齐仓库 SWIRL GRPO 的采样设置：temperature=0.75、top_p=0.96、top_k=4096；`--greedy` 仅用于额外诊断。
每条 transition 的采样 seed 在加载模型/adapter/VAE 后重置，保证构造 LoRA 消耗 RNG 不影响可复现性。
评估 test/val 时使用固定随机种子选择不同轨迹；train 默认对应过拟合前 N 条，可用 `--sample_stride 8 --limit 32` 解码四条不同轨迹的样本。
FDM 每帧只在视觉 codebook 生成固定 1024 token，保存预测与目标 VQ 重建图。
`--loss_only --split train --limit 32` 可在完整小样本集上比较训练前后 teacher-forced token loss，不能用该结果替代图像解码验收。
报告指定 split 的 token loss；IDM 单独报告 exact match、机制分类、外部干预 F1、方向、对象、非法 JSON 比例。
未知监督排除在字段指标分母外，并输出已知标签 support；全 unknown 的完美 exact match 不代表机制能力。

物理指标需要**预测图像中测得/人工审阅的状态**，不能把 ground truth 拷贝成预测。
`--state_annotations` 接受 JSONL，每行 transition_id 和按时间排列的 frames：
`{time, predicted: {objects:[{id, position:[x,y,z], angle, fallen, fall_direction}], contact_order:[id,...]}, reference: {...}}`。
position 单位米、angle 弧度、time 秒。只可比较同一坐标系的有效测量。
支持对象计数、一致身份/持续性、倒塌方向、接触顺序、最终覆盖率、首次物理错误时间、位置角度误差。
位置>2 cm 或角度>15°、计数/身份/方向/接触错误计入首次错误；未出错轨迹作为右删失，不能当时间 0。
缺少预测状态时这些指标为 null，并明确标示 unavailable，不能据图像外观或低 token loss宣称物理达标。
FDM 过拟合也应在 `--split train --limit 32` 上解码核对，不能只看 loss。

## Pilot、课程和 merge

统一 pilot 启动可通过 FDM_READINESS_REPORT / IDM_READINESS_REPORT 分别提供证据；FDM_HISTORY / FDM_HORIZON / FDM_ADAPTER_PATH 与 IDM_ADAPTER_PATH 支持独立配置。
为防止两任务复用目录或状态，parallel 入口拒绝共同的 --output_dir / --model_path / --resume 等参数；需要自定义这些参数时调用各自入口。

pilot 被 readiness 门禁保护。证据 JSON 必须包含与 experiment.json 相同的 fingerprint，
以及 batch_reload_passed、overfit_passed、labels_reviewed 均为 true；FDM 还要求
 decoded_scene_review_passed、zero_shot_saved 均为 true。证据应在实际检查后填写，禁止绕过未知标签阻塞。
当前数据的 unknown 比例过高时，不应写 labels_reviewed=true 来启动正式 IDM。

```bash
PHASE=pilot bash scripts/run_domino_fdm_sft.sh --max_steps 200 --readiness_report /your/fdm_readiness.json
PHASE=pilot bash scripts/run_domino_idm_sft.sh --max_steps 200 --readiness_report /your/idm_readiness.json
```

课程 F1 history=1/horizon=1；F2 history=2 或3/horizon=1；F3 history=2 或3/horizon=2；F4 可选 horizon=4。
先通过每阶段短测试。新阶段传 `--adapter_path <上阶段/final>` 与新的 `--output_dir`；不用旧 optimizer。
各阶段零样本/continued 比较必须采用相同 history/horizon 的独立固定 subset。

```bash
PHASE=overfit bash scripts/run_domino_fdm_sft.sh --history 2 --horizon 1 \
  --adapter_path "$OUTPUT_ROOT/domino_fdm_liquid7b/overfit/final" \
  --output_dir "$OUTPUT_ROOT/domino_fdm_liquid7b/f2_overfit" --limit 32 --max_steps 100
# 下一阶段将 --horizon 改为 2，且使用新的 output_dir。
```

pilot 通过后才运行 `PHASE=train ... --readiness_report ... --num_epochs 1`。
默认不复制完整 7B。仅在需要时显式 merge：

```bash
python scripts/merge_domino_adapter.py --model_path "$FDM_MODEL_PATH" \
  --adapter_path "$OUTPUT_ROOT/domino_fdm_liquid7b/pilot/final" --output_dir /your/new/merged/model
```
