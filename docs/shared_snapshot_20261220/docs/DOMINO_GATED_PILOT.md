# Dominoes：从 B1 继续的门控潜动力学配对 pilot

2026-09-19。用户授权自主完成实现、训练、评估；长任务后台执行，结束后自动输出结果和具体下一步。本轮运行目录：`outputs/domino_gated_pilot/20260919T160637Z/`。

**2026-09-20 更新：B-SEQ 已完成；方法组补跑已提交。** B-SEQ 完成 128 步，选中 checkpoint-128，验证 8 张、dev 32 张均通过严重坍塌筛查。其 dev motion LPIPS 均值 0.4168，source-copy 为 0.3716，尚未表现出运动预测优势；局部报告与案例见原运行目录 `BASELINE_REPORT.md`、`baseline_comparison.html`。

G-BASE 原任务在首次训练前被参数哈希函数阻断：零维 gate 参数不能直接 `.view(torch.uint8)`。已修正为先展平再读取字节，并新增标量/旧哈希兼容性回归测试；现有 8 项 domino-pilot 测试通过。模型、损失、数据、生成协议均未改变，旧日志和结果保留。补跑目录：`outputs/domino_gated_pilot/20260920T024717Z/`，只读复用原 B-SEQ，顺序完成 G-BASE/G-DYN 后自动生成完整配对报告；不会重新训练 baseline。

启动检查：控制器 PID/会话 `1445314`，B-SEQ worker PID/会话 `1445365`，GPU `4`。启动时仅一张卡满足资源条件，三组采用单卡顺序安排。检查时尚在 B1 初始参考生成，首张参考图约 48.8 秒且未触发严重坍塌筛查；尚未观察到训练 step。G-BASE、G-DYN 排队，由控制器自动衔接。该信息是启动快照，后续以运行状态和各组日志为准。

## 本轮目标与方法边界

建立一个可以复现、比较和继续优化的初步模型：3 张历史 RGB 图像 → 两张未来图像。图像经已有 VQ 编码，所有推理输入来自历史图像和时刻，不使用动作文本。

旧 MOVi 方法在首个目标图前插入 20 个连续前缀，造成物体消失；交叉诊断已确认此前缀接入在该样本上的直接影响。本轮不新增 token、不改变位置序列，只对现有的两个目标 `<boi>` embedding 施加零初始化门控残差。关闭门控时恢复同一 B1 序列 baseline；不是用“20 个零 token”近似关闭条件。

Dominoes 3D 状态到图像的对齐仍未验证，因此不使用现有质量、速度、碰撞等数组训练，也不绕过旧物理标签门禁。本轮潜状态是固定视觉 embedding 的空间特征，不是经校准的物理状态；损失是视觉未来预测与时间差分一致性，不宣称已实现重力、碰撞或守恒约束。物理一致性仍是项目目标，须后续在生成图像中独立测量。

## 三组配对

| 组别 | 图像分支 | 额外模块与训练损失 |
|---|---|---|
| B-SEQ | 当前 B1 + 多帧 Global CE continued-SFT | 无 |
| G-BASE | 相同 B1、相同多帧输入和 Global CE | 空间潜状态、递推动力学、门控接入；仅 CE 更新 |
| G-DYN | 与 G-BASE 相同 | 增加未来视觉潜状态与时间差分一致性监督 |

G-BASE 与 G-DYN 使用完全相同的模块初始化、优化器组、样本顺序、训练预算和验证选择规则，仅辅助损失权重为 0 / 1。B-SEQ 与方法组容量不同，因此辅助目标的归因主要比较 G-DYN 与 G-BASE。

视觉特征：历史 VQ token 查询冻结的 B1 视觉 embedding，取固定 64 个坐标、逐 token LayerNorm、32×32 网格平均池化为 8×8。固定坐标和冻结监督避免由可训练 target encoder 自行收缩表示。3 帧空间特征经卷积编码器形成上下文，共享卷积动力学按真实 dt 递推两次。每个未来空间图投影为对应 `<boi>` 的残差。

门控为 `0.1*tanh(gate)`，gate 从 0 开始。残差按原 `<boi>` embedding 的 RMS 归一化，最大相对 RMS 为 10%。门控零值下输入 embedding、序列长度、位置和模型输出保持 baseline 等价。第一个更新仍可通过 CE 学习 gate；G-DYN 同时由辅助 loss 学习动力学，G-BASE 的动力学 CE 梯度在 gate 打开后才生效。

辅助目标使用 detach 的未来 VQ 特征，只参与损失，不参与推理或历史条件。监督有效区域排除 Dominoes 上下补边，并用有界特征变化权重减轻静态区域占比；该权重不被解释成物理标签。没有额外 Motion CE，也未直接沿用失败的 M1 训练目标。

## 数据与预算（已冻结）

| 项目 | 设置 |
|---|---|
| 共同初始化 | 原 SWIRL base + B1 `20260914T182240Z/overfit64/checkpoint-128` LoRA；重置优化器 |
| 训练集 | 32 条原 train 轨迹，来自 B1 既有 64 条训练轨迹子集 |
| 训练窗口 | 前 9 帧中的全部 5 个连续 5 帧窗口，合计 160 样本 |
| 验证集 | 8 条原 val 轨迹；固定窗口 start=0，共 8 样本 |
| 开发评估 | 16 条既有 dev 轨迹，ID/OOD 各 8；固定 start=0 |
| 时间 | 原生 transition 链核验，0.5 s 间隔；不读取第 135 帧 |
| 每组训练 | 128 optimizer steps，batch 1，累积 2，seed 42 |
| 每组目标 token | 128×2×2×1024 = 524,288 |
| LoRA 学习率 | 1e-5；沿用 B1 r16/alpha32/dropout0.05 |
| 新模块 / gate 学习率 | 3e-4 / 5e-3，两方法组一致 |
| checkpoint | step 64、128；按 8 条 val 的 mean Global CE 选择 |
| 生成 | greedy、KV cache，每图固定 1024 token；第二帧使用第一张预测图 |
| 生成预算 | B1 初始参考 4 张；每组 val 8 张 + dev 32 张；三组全通过时共 124 张 |

这是开发集 pilot。B1 已见过这些训练轨迹；dev 已在之前 Stage1 开发评估使用，不是全新论文保留集。不得将结果包装成未见场景上的最终泛化证据。三组训练/验证/开发轨迹彼此不重叠，不依据 dev 结果挑训练样本或参数。

数据落在本地 `data/domino_gated_pilot/v1/`，避免训练逐步读取 NAS。816 个图像/token 文件已校验 SHA256；184 个窗口验证每条仅 2048 个未来 label，总长度均为 5200，无截断。两个源 RGB 经 CUDA VQ 重编码与缓存逐 token 完全一致。CPU 量化可能与 CUDA 不同，原 CPU 精确检查失败日志保留，未将它静默视为通过；采用与既有 Stage1 相同的 CUDA 精确标准。各 GPU worker 还会独立复核一张缓存。

## 自动运行顺序

1. B-SEQ 与 G-BASE 分配两张满足资源条件的卡；若只有一张则顺序执行。GPU 空闲显存至少 34,096 MiB，当前利用率不高于 30%；每 worker 的 PyTorch allocator 上限 30,000 MiB，不结束其他用户进程。
2. worker 核对输入/B1 hash，做 CUDA VQ 核验，以及真实 7B 模型的零门控 CE/embedding 等价检查。
3. B-SEQ 在 continued-SFT 之前生成同一多帧协议下的 B1 初始参考；三组均保存初始验证损失。
4. 训练、保存、验证集选 checkpoint；重新载入后核验 CE 一致。
5. 对固定 4 条 val 生成 8 张图。若出现 blank 或严重边缘退化，保存 `generation_gate_failed`，不继续该组 dev 评估。该检查仅筛查明显坍塌，不声称检测全部物体。
6. 完成固定 16 条 dev 配对评估。G-BASE 全部完成后，G-DYN 在同一卡顺序启动；若共享架构失败则暂不盲目启动 G-DYN。
7. 自动生成 `REPORT.md`、`PAIRED_RESULTS.json`、可携带图片的 `comparison.html`、`NEXT_STEPS.md`，更新 `RUN_STATUS.json`。不轮询等待 GPU，不自动开启新的超参数搜索或 GRPO。

控制器与 worker 均独立后台会话、标准输入关闭、日志落盘，SSH 断开后继续。整个运行使用 `swirl` Python。运行目录保存代码副本及 SHA256，所有后台 worker 使用该副本，后续仓库修改不会改变排队的 G-DYN 实现。

## 比较与门禁

共享原 Dominoes RGB motion-mask 校准和有效画面区域 `[0,112,512,400]`，报告 Global/Motion PSNR、SSIM、LPIPS、背景 LPIPS、source-copy rate、valid/blank rate及严重坍塌筛查。所有组使用相同 GT proxy mask。另计算复制最后历史帧对照。

G-DYN 减 B-SEQ、G-DYN 减 G-BASE、G-DYN 减 source-copy 均按 scene 聚合两个 horizon，再在 ID/OOD 内做 2000 次 paired bootstrap，给出 95% CI；不把两帧当两个独立轨迹。空 motion mask 的配对数单独体现。单训练 seed 不代表优化稳定性。

预注册的初步“值得扩大”筛查：motion LPIPS 优于 B-SEQ、G-BASE 和 copy，CI 上界均小于 0；背景 LPIPS 差值 CI 上界不超过 +0.02；无无效/空白/严重坍塌图。+0.02 是工程容忍值，尚不是经测量噪声校准的科学非劣效界限。即使数值筛查通过，仍需审查物体保持、方向和时间顺序，不能宣称已验证物理一致性。

## 已完成测试

7 个新增测试：门控零值的 embedding/logits/greedy token 精确等价；CE 可打开 gate 且残差有界；训练与第二帧推理接入一致；未来监督 detach；历史输入隔离；模块重载；scene 级配对 bootstrap。另有既有 future-frame 5 项、Domino SFT 10 项通过，共 22 项。

入口：`src/domino_pilot/{data,model,preflight,train,evaluate,collect,launch}.py`；测试：`tests/test_domino_pilot.py`。

## 完成后的具体安排

- 正常完成：先读 `REPORT.md` 和 `PAIRED_RESULTS.json`，再查看 `comparison.html` 的最佳/最差轨迹；检查 motion mask 覆盖、两个 horizon、source-copy 和 G-BASE 消融。
- 数值及图像均改善：从共同 B1 重新开始，将训练扩大至 128 条轨迹，至少增加 3 个训练 seed，保留未使用的最终测试集；届时再冻结正式门槛。
- 未优于 source-copy：先在 8 条训练轨迹上检验能否过拟合运动，区分数据时间跨度、状态预测、gate 使用和生成器问题，不直接加训练规模。
- 方法出现画面坍塌：检查 gate/残差幅度与条件关闭对照；保留当前 checkpoint，仅修复必要环节。
- 任一程序失败：只读对应 `STATUS.json` 与日志最后 40 行；不重复启动仍运行的任务。当前入口没有隐式 resume，修复后需明确选择新的输出目录或实现受 hash 校验的续跑。
- 真正物理规律监督：另行解决 Dominoes RGB/3D 时间与相机对齐，并建立生成图像中的状态测量；当前标签门禁不变。
