# Dominoes：静态复制归因实验

2026-09-20，用户授权按归因建议执行。独立入口 `src/domino_pilot/diagnose.py`；保留既有三个 pilot 的 checkpoint、日志和指标，不修改原训练/生成协议。

本次输出：`outputs/domino_attribution/20260920T063326Z/`。进度以该目录的 `RUN_STATUS.json` 和各 worker 的 `STATUS.json` 为准；源码与配置已随运行冻结。

## 固定安排

1. CPU 编解码对照：原八条 val（16 张未来图），加下述十个训练窗口；分别测原图复制、历史 VQ 解码复制、真实未来 VQ 重建。记录 global / motion / background 指标，保留重建图。
2. 固定 checkpoint 条件干预：原 val manifest 前两条轨迹，B-SEQ 采用 repeat-last、reverse 历史；G-DYN 将自身 checkpoint 的 gate 置零，保留其他全部参数。正常生成直接复用同 checkpoint 的已有 val 输出。共新增 12 张预测。时间提示、目标、seed、greedy、1024 token、两步自回归均保持不变。倒序图配原时刻是有意的诊断干预，不作为正式任务成绩。
3. 单次八轨迹过拟合：仅从 train 按固定 seed 哈希选八条轨迹，每条取 RGB 运动 mask 平均面积最大的窗口，再加入这八条轨迹内两个最低运动的非重复窗口作为安静对照。共十窗；使用训练目标进行窗口选择仅限 train，不看 dev。数据来源仍是原 Dominoes manifest。
4. 从已完成的 B-SEQ checkpoint-128 继续同一 LoRA，重置 AdamW；Global CE、lr=1e-5、batch=1、accum=2、seed=42、clip=1、weight_decay=.01，固定 256 步；不加 motion CE、不加方法模块、不搜索。保存 step128/256，固定评估最终 step256，不按 val/dev 选择。
5. 保存训练前后全部十窗的生成（各 20 张），以及训练后独立固定两条 val 的四张预测；val 初始预测复用已有结果。保存 train/val 的 teacher-forcing global/motion CE、token accuracy，以及自由生成的源 token 一致率、目标一致率、两个 horizon 的变化量。新增 GPU 预测合计 56 张。
6. 自动汇总 `RESULTS.json`、`REPORT.md`、`comparison.html`、`NEXT_STEPS.md`。HTML 展示所有固定训练和干预样本，不仅挑最好结果。此结果只用于定位可学习性和条件使用，不能当作泛化或物理规律证据。

## 资源与恢复边界

使用 swirl Python；代码快照、配置和输入哈希冻结在新输出目录。训练数据 RGB/VQ 在启动前核验原 SHA256；worker 核验 manifest、motion-mask 配置和两个参考 checkpoint。

CPU 编解码与 GPU 条件干预独立后台执行；两者成功后，控制器重新检查一次 GPU 资源再启动过拟合。选择空闲显存至少 34,096 MiB 且利用率不超过 70% 的共享卡，优先利用率低者；PyTorch allocator 限制为 30,000 MiB。不停止他人进程，不选择异常满利用率卡。没有合适 GPU 时完成 CPU 检查并记录 `resource_unavailable`，不循环轮询。

控制器和每个 worker 均独立 session，stdin 关闭、日志落盘，SSH 断开不影响执行。控制器仅阻塞等待其子进程退出，不做高频查询。失败即保留结果并停止后续训练；没有隐式覆盖或自动重训。

## 解释顺序

- GT token 重建失真：先定位编解码/预处理能力；不能全部归责语言模型。
- 历史干预不影响输出：提示历史信息使用不足；两条样本不是普遍结论。
- gate 开关几乎不影响输出：提示新增条件支路作用弱；要结合原 CE、潜状态与模型参数判断。
- 训练子集 teacher-forcing 改善而自由生成仍复制：优先查条件使用和自回归行为。
- 训练子集生成改善、独立 val 不改善：优先查覆盖/泛化；不依据 dev 调参。
- 先按证据选下一项单因素修正，不自动扩大训练、切换底座、启动 GRPO。

## 验证

新增测试覆盖：历史干预不改变未来标签/时刻；推理不读取未来；选样不依赖 val/dev；VQ offset 与静态复制检测；GPU 资源过滤；原子状态写入；后台阶段顺序；无空闲 GPU 时保留 CPU 工作且不启动训练。
