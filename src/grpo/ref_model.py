from __future__ import annotations

import contextlib
import gc
from typing import Optional

import torch
import torch.nn.functional as F
import transformers.modeling_utils
from transformers import AutoModelForCausalLM

from utils import ensure_token_embeddings


class RefModelProvider:
    """Frozen policy snapshot used for the GRPO KL reference.

    Reward models and the reference policy serve different purposes.  The
    previous trainers silently used ``reward_funcs[0]`` as the reference,
    which computes KL against an IDM/PAM reward model rather than the policy
    that generated the rollouts.  This provider loads the phase checkpoint
    explicitly and keeps it off GPU when it is not being scored.
    """

    def __init__(
        self,
        model_path: str,
        tokenizer,
        device: torch.device,
        torch_dtype=torch.bfloat16,
        attn_implementation: Optional[str] = None,
    ):
        self.tokenizer = tokenizer
        self.target_device = device
        self.torch_dtype = torch_dtype
        self._requested_attn_impl = attn_implementation

        print("[Ref Model] Loading frozen policy to CPU RAM (Offload Mode)...")
        with self._disable_zero3_init():
            self.model = self._load_model(model_path)

        self.model.eval()
        self.model.requires_grad_(False)

    @contextlib.contextmanager
    def _disable_zero3_init(self):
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
                print(
                    f"[Ref Model] Attention backend '{impl}' unavailable ({exc})",
                    flush=True,
                )
                continue

        raise ImportError(
            "Unable to load reference policy. Last error: " + str(last_error)
        )

    def to_device(self):
        if self.model.device.type != "cpu":
            return
        self.model.to(self.target_device)

    def to_cpu(self):
        if self.model.device.type == "cpu":
            return
        self.model.to("cpu")
        gc.collect()

    def compute_ref_log_probs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        chunk_size: int = 4,
    ) -> torch.Tensor:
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
                token_log_probs = torch.gather(
                    log_probs, 2, labels.unsqueeze(-1)
                ).squeeze(-1)
                all_log_probs.append(token_log_probs)

        return torch.cat(all_log_probs, dim=0)
