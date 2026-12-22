# Dominoes Stage 1：复现与单次后台启动

所有新增实现位于 `src/domino_action_free/`，不改变旧训练入口。使用 `.env.domino.local` 中的 swirl Python、DATA_ROOT、FDM_MODEL_PATH 和 VAE_PATH。模型源和 revision 固定在两个 YAML，权重重新核对 SHA256，不加载旧 overfit adapter。

## 已准备的数据

`outputs/domino_action_free_stage1/data/`：train_pilot 512 runs / 1,024 transitions，overfit64 64 runs，smoke8 8 runs，val_fixed 128 runs，dev_eval 128 runs（ID/OOD 各 64）。每个 pilot run 最多两条样本，保留原始轨迹划分。paper test 成员原样记录，本轮不解码、不调参。

RGB mask threshold=32/255，由 64 个 train run 的差分直方图 Otsu 候选、预注册 [8/255,32/255] 范围确定。有效区 `[0,112,512,400]`；去除小于 4 像素连通域，一次半径 1 像素膨胀，16×16 max pooling 到 32×32。异常仅标记，空 mask 不删样本。该 mask 是 RGB 变化代理，可能包含阴影、反射和抗锯齿变化，不是真实物理分割。

`vq_mapping_v1/mapping_validation.json` 使用真实 VQ encoder、非对称局部变化和 latent/codebook 最近邻核对索引，验证 row-major；同时保留受影响代码与像素/token mask。CPU 缓存复编码 agreement=1021/1024；每个 GPU worker 都必须独立通过 CUDA 精确缓存复编码门禁，不能把 CPU 近似一致冒充 exact。

## 启动

```bash
source .env.domino.local
export PYTHONPATH="$PWD/src:$VAE_PATH:${PYTHONPATH:-}"
"$PYTHON_BIN" -m domino_action_free.launch
```

入口一次查询设备。无空闲卡则保存 `RUN_STATUS.json` 和未启动日志后退出，不安排轮询。两卡空闲则使用两个独立 tmux 单卡会话；一卡空闲则 B1 先跑、M1 独立会话通过一次阻塞 FIFO 依赖读取等 B1 结束，并重新确认卡空闲。GPU 上存在其他计算进程则拒绝重叠。不会停止其他用户进程。

用户随后明确允许利用已有任务所在 GPU 的剩余显存。该授权通过显式参数启用，默认独占策略保留：

```bash
"$PYTHON_BIN" -m domino_action_free.launch --allow-shared --retry-blocked \
  --memory-budget-mib 27648 --reserve-mib 4096
```

共享模式按 NVML 实际 free memory 判断，不再要求 utilization=0 或无其他 PID。每个任务的 PyTorch allocator 上限为 27 GiB，额外保留至少 4 GiB；优先选择剩余显存最多的两张卡。此前相同基座 history=1 LoRA 的实测峰值约 25.0 GB（十进制），为本次预算参考，实际新 loss 仍由 smoke 验证。worker 启动前重新核验余量；预算超限只使本作业失败，不终止其他进程。`--retry-blocked` 仅归档此前从未启动的 blocked 状态，再写新的 RUN_STATUS，不删除旧记录。

启动器对首 step 通知做一次最多 45 秒的事件等待，然后仅一次检查 PID/会话和每个日志最后 50 行，写 RUN_STATUS 后退出。若首 step 尚未到达，记录 `first_step_observed=false`，不继续等待或轮询；worker 不依赖启动器继续存活。日志与 checkpoint 持续落盘，SSH 断开不结束 tmux 作业。

已存在 RUN_STATUS 时拒绝覆盖。重新尝试启动应先保留旧状态，并使用新启动目录/显式状态管理；不要手动把 blocked 改成 running。每次实际训练使用独立时间戳输出目录。

## GPU worker 的有界流程

1. 核对模型哈希与 CUDA VQ 缓存；仅一张可见 GPU。
2. 8 样本 smoke：batch=1，accumulation=8，forward/backward/optimizer step，保存 adapter，擦除并重载同一冻结基座的 LoRA，检查 loss 一致。没有同时加载第二份完整模型。
3. 丢弃 smoke 更新，释放完整模型后重新加载公共基座，先生成 B0 固定诊断。每个独立作业保存自己的相同 seed B0 记录。
4. 从该公共基座的新 LoRA 开始，64-run overfit 128 optimizer steps；B1/M1 有效目标 token 数相同，LR=1e-5、rank=16、batch=1、accumulation=8。除 lambda=0/1 外训练配置相同。
5. 每 32 步保存 checkpoint，用相同 128-run val_fixed global NLL 选择 checkpoint；不使用 test。训练与验证分别落盘。
6. 用 greedy 和四个固定 SWIRL sampling seeds，解码 8 个固定 overfit 样本及 8 个固定 val 样本。所有 seed 都保留，失败记录保留。不是 paper test 或完整 held-out 效果验证。
7. 生成 gate.json 后停止，等待成对生成审阅。**不自动运行 pilot、lambda sweep 或 full/final 训练。** Pilot 配置仅准备，不因 overfit loss 下降而放行。

`--resume` 仅接受本作业 overfit64 checkpoint，校验配置/输入，恢复 optimizer、RNG、sampler；不会加载另一实验的 adapter。恢复入口只继续该有界训练阶段，后续生成须写新评估目录，避免覆盖旧评估。

## 评测和盲审接口

`evaluate.py` 保存 raw codes/PNG、per-sample 指标、aggregate 和 source-copy control。LPIPS 使用 spatial map 区域加权；空 motion mask 的区域指标为 null。没有可靠球检测器时球存在性代理为 null。训练 loss、生成指标和 source-copy 分开记录。

`compare.py` 要求相同 run/transition/四个固定 seed，先在 run 内平均 seeds，再以 trajectory 为单位做 2,000 次 paired bootstrap。预注册终点为 motion LPIPS、motion SSIM，非劣效 margins 写在 YAML。测试集不参与 lambda 选择；lambda=1.0 是当前预注册值，未声称通过 sweep 选优。

```bash
"$PYTHON_BIN" -m domino_action_free.compare \
  --baseline eval/domino_action_free_stage1/B1/<launch>/val_fixed \
  --motion eval/domino_action_free_stage1/M1/<launch>/val_fixed \
  --output eval/domino_action_free_stage1/paired_<new_name>
```

`blind_review` 函数要求同一组至少 100 个不同 run 的 B0/B1/M1 固定 seed 输出，缺样本则拒绝拼凑报告。当前 8 样本 overfit 诊断不足以生成 100-run 最终盲审；该交付在后续门禁与固定评估完成后生成。匿名映射独立保存，页面不含真实方法名或 Domino ID。

## CPU 测试

```bash
"$PYTHON_BIN" -m unittest discover -s tests -v
```

52 项通过（21 项新增 Stage 1 + 31 项原有测试）。GPU smoke、overfit 和 held-out 方法结论只能由实际运行产物确认，不能由 CPU 测试代替。
