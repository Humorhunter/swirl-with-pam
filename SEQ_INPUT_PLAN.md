# 序列化输入改造：实施计划

> 此计划描述如何**在保留现有单步代码不变的前提下**，新增一个序列化输入的选项。
> 所有改动通过新增类/方法/CLI 参数实现，默认行为与改造前完全一致。

---

## 进度总览

```
Done   Phase 0: 设计文档  (SEQUENCE_DESIGN.md)
                    ↓
Todo 1  Phase 1: 数据层 — 序列化 raw sample 支持
                    ↓
Todo 2  Phase 2: 数据层 — 视频滑窗加载
                    ↓
Todo 3  Phase 3: Tokenization — 序列化 prompt 构造
                    ↓
Todo 4  Phase 4: Tokenization — CLI 入口集成
                    ↓
Todo 5  Phase 5: 奖励模块 — 多历史图像提取
                    ↓
Todo 6  Phase 6: 训练脚本 — 参数传递
                    ↓
Todo 7  Phase 7: 端到端验证
```

---

## Phase 1: 数据层抽象 — 序列化 raw sample

**文件：** `src/data/dataset.py`

**改动方式：** 新增 `SequenceRawSample` 类型和 `AbstractSequenceDynamicsDataset` 基类，不修改现有类。

**代码：**

```python
# 在 dataset.py 末尾追加

from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class SequenceRawSample:
    """序列化样本：包含连续 K 步的历史观测和动作"""
    input_image_paths: List[Path]   # [X_0, X_1, ..., X_{K-1}]，长度 = window_size
    action_sequence: List[str]      # [a_0, a_1, ..., a_{K-2}]，长度 = window_size - 1
    target_image_path: Path         # X_K，用于 FDP
    target_action: str              # a_{K-1}，用于 IDP


class AbstractSequenceDynamicsDataset(Dataset, ABC):
    """
    序列化动力学数据集基类。
    一个样本包含连续 window_size 步的观测和 window_size-1 步动作。
    
    输出格式 (FDP 模式):
        {
            "input_images": List[Image.Image],      # 长度 window_size
            "actions": List[str],                    # 长度 window_size - 1
            "target_action": str,                    # 当前步动作
            "target_image": Image.Image              # 目标图像
        }
    
    输出格式 (IDP 模式):
        {
            "input_images": List[Image.Image],      # 长度 window_size + 1
            "actions": List[str],                    # 长度 window_size - 1
            "target_action": str                     # 待预测动作
        }
    """
    
    def __init__(self, data: List[SequenceRawSample], window_size: int = 1):
        self._data = data
        self.window_size = window_size
    
    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pass
```

**验证点：** `window_size=1` 时，`AbstractSequenceDynamicsDataset` 的返回格式应与现有的 `ForwardDynamicsDataset` 格式兼容（注意：现有取单图，序列化取列表）。

---

## Phase 2: 视频滑窗加载

**文件：** `src/data/dataset_video.py`

**改动方式：** 新增 `SequenceVideoEditingDataset` 类，不修改现有 `UnsupervisedVideoEditingDataset`。

**核心逻辑：**

```
加载 JSONL → 读取全部帧对到内存列表 → 按 window_size 做滑窗

例如 JSONL 有 20 行连续帧对，window_size=3 时：
  窗口 0: frames[0:3]  + actions[0:2]  → target = frames[3]
  窗口 1: frames[1:4]  + actions[1:3]  → target = frames[4]
  窗口 2: frames[2:5]  + actions[2:4]  → target = frames[5]
  ...
```

**代码结构：**

```python
class SequenceVideoEditingDataset(AbstractSequenceDynamicsDataset):
    """
    从视频帧对 JSONL 加载滑窗序列。
    
    假设 JSONL 中连续行是同一视频的连续帧对。
    每个样本包含连续 window_size 步的上下文。
    """
    
    def __init__(self, base_dir, window_size=3, datasets_to_load=None, min_likelihood=None):
        self.base_dir = Path(base_dir)
        self.window_size = window_size
        self.min_likelihood = min_likelihood
        
        # 1. 读取所有帧对
        all_pairs = self._load_all_frame_pairs(datasets_to_load)
        
        # 2. 滑窗分组
        sequence_samples = self._build_sequences(all_pairs)
        
        super().__init__(sequence_samples, window_size)
    
    def _load_all_frame_pairs(self, datasets_to_load) -> List[dict]:
        """读取所有 JSONL 中的帧对，保持顺序"""
        ...
    
    def _build_sequences(self, pairs: List[dict]) -> List[SequenceRawSample]:
        """
        从连续帧对构建滑窗序列。
        window_size=K 时，每个窗口包含 K 张历史图 + K-1 条动作。
        """
        sequence_samples = []
        for i in range(len(pairs) - self.window_size):
            window_pairs = pairs[i : i + self.window_size]
            
            sample = SequenceRawSample(
                input_image_paths=[p["input_image_path"] for p in window_pairs],
                action_sequence=[p["textual_action"] for p in window_pairs[:-1]],
                target_image_path=window_pairs[-1]["output_image_path"],
                target_action=window_pairs[-1]["textual_action"],
            )
            sequence_samples.append(sample)
        return sequence_samples
    
    def __getitem__(self, idx):
        sample = self._data[idx]
        # 加载图像 PIL
        images = [self._load_image(p) for p in sample.input_image_paths]
        target_img = self._load_image(sample.target_image_path)
        return {
            "input_images": images,
            "actions": sample.action_sequence,
            "target_action": sample.target_action,
            "target_image": target_img,
        }
```

**⚠️ 前提条件：** JSONL 中行顺序必须对应实际时间顺序。如果数据是按视频分组但帧随机排列的，需要先按视频 ID 分组再滑窗，不能直接全局滑窗。

**验证点：**
- window_size=1 时，每条样本退化为单步，与 `UnsupervisedVideoEditingDataset` 的输出一致
- window_size=3 时，每个样本正好包含 3 张历史图 + 2 条历史动作 + 1 条当前动作

---

## Phase 3: Tokenization — 序列化 prompt 构造

**文件：** `src/liquid/tokenize_grpo_dataset.py`

**改动方式：** 新增两个 tokenize 方法，新增 `--window_size` CLI 参数。不修改现有 `_process_sample_fdp` 和 `_process_sample_idp`。

### 3.1 FDP 序列化 tokenize

```python
def _process_sequence_fdp(self, raw_sample: dict) -> Optional[dict]:
    """
    输入 raw_sample 格式:
      {
          "input_images": List[PIL.Image],     # [X_0, ..., X_{K-1}]
          "actions": List[str],                  # [a_0, ..., a_{K-2}]
          "target_action": str,                  # a_{K-1}
          "target_image": PIL.Image             # X_K（不使用，仅用于 IDP）
      }
    
    Prompt 格式 (简洁版):
      <boi>Img0<eoi><boi>Img1<eoi>...<boi>Img_{K-1}<eoi>
      Previous actions: a_0, a_1, ..., a_{K-2}
      Modify the image: a_{K-1}<boi>
    
    生成: Img_K (1024 图像 token)
    """
    images = raw_sample["input_images"]
    history_actions = raw_sample["actions"]
    current_action = raw_sample["target_action"]
    
    # step 1: tokenize 所有历史图像
    image_tokens = []
    for img in images:
        proc_img = self._prepare_image(img)
        vq_codes = self._tokenize_image(proc_img)
        image_tokens.append(vq_codes)
    
    # step 2: 构建文本 prompt
    # 图部分用 <image> 占位，之后替换为实际 VQ codes
    img_placeholders = '<boi><image><eoi>' * len(image_tokens)
    
    if history_actions:
        action_history_str = ", ".join(history_actions)
        text_prompt = f'{img_placeholders}\nPrevious actions: {action_history_str}\n'
    else:
        text_prompt = f'{img_placeholders}\n'
    
    instruction = self.sample_fdp_instructions()
    text_prompt += f'{instruction} {current_action}<boi>'
    
    # step 3: tokenize + 替换 <image> 占位为 VQ codes
    text_ids = tokenizer_image_token(text_prompt, self.text_tokenizer,
                                     LIQUID_IMAGE_TOKEN_INDEX, return_tensors='pt')
    
    image_token_indices = torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0]
    if len(image_token_indices) != len(image_tokens):
        return None
    
    # 交替拼接：文本段 → VQ code → 文本段 → VQ code → ...
    segments = []
    prev_end = 0
    for i, img_idx in enumerate(image_token_indices):
        segments.append(text_ids[prev_end:img_idx])
        segments.append(image_tokens[i])
        prev_end = img_idx + 1
    segments.append(text_ids[prev_end:])  # 剩余文本（含 <boi> 生成起始标记）
    
    fdp_prompt_ids = torch.cat(segments, dim=0)
    action_ids = self.text_tokenizer.encode(current_action, add_special_tokens=False)
    
    return {
        "fdp_prompt_ids": fdp_prompt_ids.numpy(),
        "action_ids": np.array(action_ids),
        "raw_action": current_action,
    }
```

### 3.2 IDP 序列化 tokenize

```python
def _process_sequence_idp(self, raw_sample: dict) -> Optional[dict]:
    """
    输入 raw_sample 格式 (IDP 模式需要多一张图):
      {
          "input_images": List[PIL.Image],     # [X_0, ..., X_{K-1}] 历史
          "actions": List[str],                  # [a_0, ..., a_{K-2}] 历史  
          "target_action": str,                  # a_{K-1} 目标预测
          "target_image": PIL.Image             # X_K（附加帧，用于推理动作）
      }
    
    实际上 IDP 需要历史图 + 最新两张图来推断动作：
      Prompt: <boi>Img0<eoi>...<boi>Img_{K-1}<eoi><boi>Img_K<eoi>
              Given these K+1 consecutive images...<eos>
    
    生成: a_{K-1} (文本)
    """
    history_images = raw_sample["input_images"]
    target_image = raw_sample.get("target_image")
    all_images = history_images + [target_image]  # K+1 张图（如果存在）
    target_action = raw_sample["target_action"]
    
    # tokenize 所有图像
    all_image_tokens = []
    for img in all_images:
        proc_img = self._prepare_image(img)
        vq_codes = self._tokenize_image(proc_img)
        all_image_tokens.append(vq_codes)
    
    # IDP prompt 与现有格式一致，只是图的数量增加
    instruction = self.sample_idp_instructions()
    img_placeholders = '<boi><image><eoi>' * len(all_images)
    prompt_content = f'{img_placeholders}\n{instruction}'
    
    # 使用 Gemma 对话模板（与现有 IDP 一致）
    conv = conv_templates['gemma'].copy()
    conv.append_message(conv.roles[0], prompt_content)
    conv.append_message(conv.roles[1], None)
    text_prompt = conv.get_prompt()
    
    # tokenize + 替换占位
    text_ids = tokenizer_image_token(text_prompt, self.text_tokenizer,
                                     LIQUID_IMAGE_TOKEN_INDEX, return_tensors='pt')
    
    image_token_indices = [-1] + torch.where(text_ids == LIQUID_IMAGE_TOKEN_INDEX)[0].tolist() + [text_ids.shape[0]]
    if len(all_image_tokens) != (len(image_token_indices) - 2):
        return None
    
    segments = []
    for i in range(len(all_image_tokens) + 1):
        segments.append(text_ids[image_token_indices[i]+1 : image_token_indices[i+1]])
        if i < len(all_image_tokens):
            segments.append(all_image_tokens[i])
    
    idp_prompt_ids = torch.cat(segments, dim=0)
    action_ids = self.text_tokenizer.encode(target_action, add_special_tokens=False)
    
    return {
        "idp_prompt_ids": idp_prompt_ids.numpy(),
        "source_image_ids": all_image_tokens[0].numpy() if all_image_tokens else np.array([]),
        "target_image_ids": all_image_tokens[-1].numpy() if all_image_tokens else np.array([]),
        "action_ids": np.array(action_ids),
    }
```

### 3.3 主流程修改

```python
def process_dataset(self, dataset, output_dir, mode, window_size=1, debug_sample_size=None):
    ...
    for i in tqdm(indices):
        raw_sample = dataset[i]
        
        if window_size == 1:
            processed = self._process_sample_fdp(raw_sample) if mode == "fdp" else self._process_sample_idp(raw_sample)
        else:
            processed = self._process_sequence_fdp(raw_sample) if mode == "fdp" else self._process_sequence_idp(raw_sample)
        ...
```

---

## Phase 4: Tokenization — CLI 入口集成

**文件：** `src/liquid/tokenize_grpo_dataset.py`（main 函数）

```python
parser.add_argument('--window_size', type=int, default=1,
                    help="Number of historical context steps. 1 = single step (default).")

# 新增序列化数据集调度
if args.window_size > 1:
    # 只有视频类数据集支持序列
    if args.dataset in ["ucf", "kinetics", "mit"]:
        from data.dataset_video import SequenceVideoEditingDataset
        dataset = SequenceVideoEditingDataset(
            base_dir=args.base_dir,
            window_size=args.window_size,
            datasets_to_load=[args.dataset],
            min_likelihood=args.min_likelihood_filter,
        )
    else:
        raise NotImplementedError(f"Sequence mode not implemented for {args.dataset}")
```

**数据预处理调用示例：**

```bash
# 单步（现有行为，不变）
python src/liquid/tokenize_grpo_dataset.py \
    --dataset kinetics --base_dir datasets/unsupervised-frames-ucf-kinetics-mit \
    --model_path models/Liquid_V1_7B \
    --vae_config_path vision_tokenizers/chameleon/vqgan.yaml \
    --vae_checkpoint_path vision_tokenizers/chameleon/vqgan.ckpt \
    --mode fdp \
    --output_dir_name tokenized_liquid_kinetics_grpo

# 序列输入（新增）
python src/liquid/tokenize_grpo_dataset.py \
    --dataset kinetics --base_dir datasets/unsupervised-frames-ucf-kinetics-mit \
    --model_path models/Liquid_V1_7B \
    --vae_config_path vision_tokenizers/chameleon/vqgan.yaml \
    --vae_checkpoint_path vision_tokenizers/chameleon/vqgan.ckpt \
    --mode fdp \
    --window_size 3 \
    --output_dir_name tokenized_liquid_kinetics_seq3_fdp_grpo
```

---

## Phase 5: 奖励模块 — 多历史图像提取

**文件：** `src/grpo/reward_module.py`

**改动方式：** 新增 `_extract_all_images` 方法，保留原有的 `_extract_source_image` 不动。

### 5.1 新增提取方法

```python
def _extract_all_images(self, prompt_ids: torch.Tensor) -> torch.Tensor:
    """
    提取 prompt 中所有 <boi>...<eoi> 区间内的图像 token。
    用于序列模式下构建完整的 IDP 评估上下文。
    """
    starts = torch.where(prompt_ids == self.boi_id)[0]
    ends = torch.where(prompt_ids == self.eoi_id)[0]
    
    if len(starts) == 0 or len(ends) == 0:
        return prompt_ids[:0]
    
    # 将最后一张图（当前生成目标）与其他历史图分开
    # 取前 len(ends)-1 张作为历史上下文
    history_blocks = []
    for s, e in zip(starts[:-1], ends[:-1]):
        history_blocks.append(prompt_ids[s : e + 1])  # 包含 <boi>...<eoi>
    
    return torch.cat(history_blocks, dim=0) if history_blocks else prompt_ids[:0]
```

### 5.2 `__call__` 中的条件分支

```python
def __call__(self, prompts, completions, action_input_ids, **kwargs):
    ...
    for i in range(len(prompts)):
        prompt = prompts[i].to(self.target_device)
        completion = completions[i].to(self.target_device)
        action = action_input_ids[i].to(self.target_device)
        
        num_images = (prompt == self.boi_id).sum().item()
        
        if num_images > 1:
            # 序列模式：所有历史图作为上下文
            history_context = self._extract_all_images(prompt)
            # 最后一张图 <boi>...<eoi> 是生成目标，已有 completion 替代
            idp_seq = torch.cat([
                bos,
                history_context,
                boi, completion, eoi,
                self.idp_instruction_tensor,
                eos
            ])
        else:
            # 单步模式：原有逻辑
            source_img = self._extract_source_image(prompt)
            idp_seq = torch.cat([
                bos,
                boi, source_img, eoi,
                boi, completion, eoi,
                self.idp_instruction_tensor,
                eos
            ])
        
        full_seq = torch.cat([idp_seq, action])
        ...
```

**验证点：** `num_images > 1` 判断逻辑也依赖 num_images 在 token 中的分布。实际上可以用一个更鲁棒的方式——检查 prompt 末尾是否有多组 `<boi>`（但上面的方法已经够了，`num_images > 1` 表示不止一个图）。

---

## Phase 6: 训练脚本参数传递

**文件：** `src/grpo/train_grpo.py`

### 6.1 LiquidGRPOConfig 新增字段

```python
@dataclass
class LiquidGRPOConfig(GRPOConfig):
    dataset_paths: List[str] = field(default_factory=list)
    eval_dataset_path: Optional[str] = field(default=None)
    chunk_size: int = field(default=4)
    window_size: int = field(default=1, metadata={
        "help": "Number of history context steps. 1 = single step (default)."
    })
```

注意：`window_size` 其实已经在 tokenize 阶段确定（tokenized 数据已经包含了历史信息），训练器只需要知道这个值用于验证。或者，可以不在 config 里加这个字段，因为 tokenized 数据的 prompt 已经编码了历史信息，训练器通过 `input_ids.shape` 自然处理。

**更简洁的方案：** tokenize 时历史已编码进 prompt，训练器代码**完全不需改动**。

### 6.2 训练启动脚本

**文件：** `scripts/grpo_liquid.sh`

新增序列训练的启动块（可选），在现有 FDP / IDP 训练块下方添加：

```bash
# ---------- 序列 FDP 训练 (window_size=3) ----------
RUN_NAME=Liquid_V1_7B-seq3_fdp_kinetics+ucf+mit_roll8_lr1e6...
accelerate launch ... src/grpo/train_grpo.py \
    --model_name_or_path ${CKPT_PATH} \
    --dataset_paths \
        ${DATASET_ROOT}/unsupervised-frames-ucf-kinetics-mit/tokenized_liquid_kinetics_seq3_fdp_grpo \
        ... \
    --output_dir ${CKPT_ROOT}/${RUN_NAME} \
    ...
```

---

## Phase 7: 端到端验证

### 7.1 回归测试

```bash
# 1. 用 window_size=1 预处理
python src/liquid/tokenize_grpo_dataset.py \
    --dataset kinetics --base_dir ... --window_size 1 --mode fdp \
    --output_dir_name tokenized_liquid_kinetics_grpo_seq1_test

# 2. 用 window_size=1 的序列方法预处理（应等价）
python src/liquid/tokenize_grpo_dataset.py \
    --dataset kinetics --base_dir ... --window_size 1 --mode fdp \
    --output_dir_name tokenized_liquid_kinetics_grpo_seq1_v2_test

# 3. 比较两个数据集：fdp_prompt_ids 应完全一致
```

### 7.2 序列模式验证

```bash
# 用 window_size=3 预处理
python src/liquid/tokenize_grpo_dataset.py \
    --dataset kinetics --base_dir ... --window_size 3 --mode fdp \
    --output_dir_name tokenized_liquid_kinetics_seq3_fdp_test

# 检查输出格式
python -c "
from datasets import load_from_disk
ds = load_from_disk('.../tokenized_liquid_kinetics_seq3_fdp_test')
print(f'Samples: {len(ds)}')
print(f'Keys: {ds[0].keys()}')
print(f'fdp_prompt_ids shape: {len(ds[0][\"fdp_prompt_ids\"])}')  # 应远长于单步
print(f'action_ids: {ds[0][\"action_ids\"]}')
"
```

### 7.3 小规模 GRPO 训练验证

```bash
# 在 1 个节点上跑少量步数，验证流程走通
python src/grpo/train_grpo.py \
    --model_name_or_path ${CKPT_PATH} \
    --dataset_paths .../tokenized_liquid_kinetics_seq3_fdp_test \
    --max_steps 10 \
    --per_device_train_batch_size 1 \
    --num_generations 2 \
    ...
```

### 7.4 基线对比

| 实验 | 配置 | 预期 |
|---|---|---|
| 单步基线 | window_size=1, 现有数据 | 已有结果 |
| 序列对比 | window_size=3, 同数据源 | 待观察 |

---

## 结构变更总览

```
src/
├── data/
│   ├── dataset.py                       # + SequenceRawSample, AbstractSequenceDynamicsDataset
│   └── dataset_video.py                 # + SequenceVideoEditingDataset
├── liquid/
│   └── tokenize_grpo_dataset.py         # + _process_sequence_fdp, _process_sequence_idp, --window_size
├── grpo/
│   ├── reward_module.py                 # + _extract_all_images, 条件分支
│   └── train_grpo.py                    # 极小改动或不变
scripts/
├── grpo_liquid.sh                       # + 序列训练启动块（可选）
SEQUENCE_DESIGN.md                        # 技术讨论文档
SEQUENCE_PLAN.md                          # 本文件
```

**未改动的文件（关键）：**
- `src/grpo/grpo_trainer.py` — 生成 1024 token 逻辑不变
- `src/train/sft.py`, `src/train/trainer.py` — 单步 SFT 不受影响
- `src/train/data_utils.py` — 注册新数据集路径即可

---

## 工作量估算

| Phase | 文件 | 预估行数 | 难度 |
|---|---|---|---|
| 1. 数据抽象 | dataset.py | ~30 行 | 低 |
| 2. 滑窗加载 | dataset_video.py | ~100 行 | 中（需验证数据连续性） |
| 3. Tokenization | tokenize_grpo_dataset.py | ~150 行 | 中（prompt 模板设计） |
| 4. CLI 集成 | tokenize_grpo_dataset.py main | ~20 行 | 低 |
| 5. 奖励模块 | reward_module.py | ~30 行 | 低 |
| 6. 训练脚本 | train_grpo.py / grpo_liquid.sh | ~10 行 | 低 |
| 7. 验证 | 测试脚本 | ~50 行 | 低 |
| **总计** | | **~390 行新代码** | |
