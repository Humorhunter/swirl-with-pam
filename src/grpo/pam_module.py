"""
PAM (Predict Action Model) — 动作先验奖励模块。

PAM 是纯文本模型，作为奖励模型时评估:
  P(真实未来动作 | 过去动作 + 生成的未来动作)

用于:
  1. 训练 IDM 时: 评估 IDM 生成的动作序列是否符合动作先验
  2. 训练 PAM 自身时: 冻结 PAM 作为 reference model
  3. 作为额外奖励信号约束 FDM 的生成

使用方式与 IDPRewardModule 相同:
  - CPU offload 加载
  - GPU 按需评分
  - __call__ 返回奖励值
  - compute_ref_log_probs 计算 KL 散度
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
import transformers.modeling_utils

from utils import ensure_token_embeddings
import gc
import contextlib
from typing import List, Optional


class PAMRewardModule:
    """
    PAM 奖励模型 — 纯文本动作先验。

    Reward = -CE(TRUE_future_actions | past_actions + generated_future_actions)
    即: 给定过去动作+预测动作序列，能否正确预测真实动作。
    """

    def __init__(
        self,
        model_path: str,
        tokenizer,
        device: torch.device,
        torch_dtype=torch.bfloat16,
        attn_implementation: Optional[str] = None,
    ):
        self.__name__ = "pam_reward"
        self.tokenizer = tokenizer
        self.target_device = device
        self.torch_dtype = torch_dtype
        self._requested_attn_impl = attn_implementation

        print("[PAM Module] Loading Frozen Model to CPU RAM (Offload Mode)...")

        with self._disable_zero3_init():
            self.model = self._load_model(model_path)

        self.model.eval()
        self.model.requires_grad_(False)

        self.bos_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else 2
        self.eos_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 1
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        # PAM instruction: 告诉模型它接下来需要预测什么
        # 这里使用简单的指令，实际使用中可随机化
        self.pam_instruction_text = (
            "\nBased on the action history above, predict the next actions."
        )
        self.pam_instruction_ids = tokenizer.encode(self.pam_instruction_text, add_special_tokens=False)
        self.pam_instruction_tensor = torch.tensor(self.pam_instruction_ids, dtype=torch.long)

    @contextlib.contextmanager
    def _disable_zero3_init(self):
        """Safely disable ZeRO-3 initialization so we get a dense model."""
        original_check = transformers.modeling_utils.is_deepspeed_zero3_enabled
        transformers.modeling_utils.is_deepspeed_zero3_enabled = lambda: False
        ds_context = contextlib.nullcontext()
        try:
            import deepspeed
            if hasattr(deepspeed.zero, "Init"):
                ds_context = deepspeed.zero.Init(enabled=False)
        except ImportError:
            pass
        try:
            with ds_context:
                yield
        finally:
            transformers.modeling_utils.is_deepspeed_zero3_enabled = original_check

    def to_device(self):
        """Move model to GPU for the scoring phase."""
        if self.model.device.type != "cpu":
            return
        self.model.to(self.target_device)
        self.pam_instruction_tensor = self.pam_instruction_tensor.to(self.target_device)

    def to_cpu(self):
        """Move model to CPU to free VRAM."""
        if self.model.device.type == "cpu":
            return
        self.model.to("cpu")
        self.pam_instruction_tensor = self.pam_instruction_tensor.to("cpu")
        gc.collect()

    def compute_ref_log_probs(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, chunk_size: int = 4
    ) -> torch.Tensor:
        """
        计算序列的对数概率，用于 KL 散度（Reference Model）。
        """
        self.to_device()

        all_log_probs = []
        with torch.no_grad():
            for i in range(0, len(input_ids), chunk_size):
                batch_ids = input_ids[i : i + chunk_size].to(self.target_device)
                batch_mask = attention_mask[i : i + chunk_size].to(self.target_device)

                outputs = self.model(input_ids=batch_ids, attention_mask=batch_mask)
                logits = outputs.logits[:, :-1, :]
                labels = batch_ids[:, 1:]

                log_probs = F.log_softmax(logits, dim=-1)
                token_log_probs = torch.gather(log_probs, 2, labels.unsqueeze(-1)).squeeze(-1)
                all_log_probs.append(token_log_probs)

        return torch.cat(all_log_probs, dim=0)

    def __call__(
        self,
        prompts: List[torch.Tensor],
        completions: Optional[List[torch.Tensor]] = None,
        action_input_ids: Optional[List[torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        PAM scoring in two explicit modes.

        Generated-action mode (``action_input_ids is None``):
          [bos, prompt, completion]
          reward = mean log P(completion | prompt)

        True-action mode (``action_input_ids`` supplied):
          [bos, prompt, completion, eos, true_action]
          reward = mean log P(true_action | prompt, completion)

        The old implementation always bundled the true action and appended a
        second instruction, which made the score ambiguous.  Keeping the two
        modes separate prevents a constant true-prior score from being used
        as if it were a policy reward.
        """
        self.to_device()

        batch_input_ids = []
        batch_labels = []
        bos = torch.tensor([self.bos_id], device=self.target_device)
        eos = torch.tensor([self.eos_id], device=self.target_device)

        for i in range(len(prompts)):
            prompt = prompts[i].to(self.target_device)

            if completions is not None:
                completion = completions[i].to(self.target_device)
            else:
                completion = torch.tensor([], device=self.target_device)
            completion = completion[completion != self.pad_id] if completion.numel() else completion

            if action_input_ids is None:
                # Score what the policy actually generated.
                full_seq = torch.cat([bos, prompt, completion], dim=0)
                labels = torch.full_like(full_seq, -100)
                labels[len(bos) + len(prompt):] = completion
            else:
                action = action_input_ids[i].to(self.target_device)
                prefix = torch.cat([bos, prompt, completion, eos], dim=0)
                full_seq = torch.cat([prefix, action], dim=0)
                labels = torch.full_like(full_seq, -100)
                if action.numel() > 0:
                    labels[len(prefix):] = action

            batch_input_ids.append(full_seq)
            batch_labels.append(labels)

        if not batch_input_ids:
            return torch.zeros(len(prompts), device=self.target_device)

        # padding
        max_len = max(x.size(0) for x in batch_input_ids)
        padded_inputs = torch.full(
            (len(batch_input_ids), max_len), self.pad_id, device=self.target_device
        )
        padded_labels = torch.full(
            (len(batch_labels), max_len), -100, device=self.target_device
        )
        attention_mask = torch.zeros(
            (len(batch_input_ids), max_len), device=self.target_device
        )

        for i, (ids, labs) in enumerate(zip(batch_input_ids, batch_labels)):
            l = ids.size(0)
            padded_inputs[i, :l] = ids
            padded_labels[i, :l] = labs
            attention_mask[i, :l] = 1

        with torch.no_grad():
            outputs = self.model(
                input_ids=padded_inputs, attention_mask=attention_mask
            )
            logits = outputs.logits[:, :-1, :]
            shift_labels = padded_labels[:, 1:]

            loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
            token_losses = loss_fct(
                logits.reshape(-1, logits.size(-1)), shift_labels.reshape(-1)
            )
            token_losses = token_losses.view(shift_labels.shape)

            seq_loss = token_losses.sum(dim=1)
            valid_count = (shift_labels != -100).sum(dim=1).float().clamp(min=1.0)
            per_token_loss = seq_loss / valid_count
            rewards = (-per_token_loss).clamp(min=-10.0)

        return rewards

    def _load_model(self, model_path: str):
        load_kwargs = {
            "torch_dtype": self.torch_dtype,
            "use_cache": False,
            "device_map": "cpu",
        }

        attn_impl = (self._requested_attn_impl or "flash_attention_2").lower()
        if attn_impl in {"default", "auto"}:
            attn_impl = "flash_attention_2"

        candidates = [attn_impl]
        if attn_impl == "flash_attention_2":
            candidates.append("eager")
        else:
            candidates.append("eager")

        last_error = None
        for impl in candidates:
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_path, attn_implementation=impl, **load_kwargs
                )
                ensure_token_embeddings(model, self.tokenizer)
                return model
            except ImportError as exc:
                last_error = exc
                print(f"[PAM Module] Attention backend '{impl}' unavailable ({exc})", flush=True)
                continue

        raise ImportError(
            "Unable to load PAM reward model. Last error: " + str(last_error)
        )
