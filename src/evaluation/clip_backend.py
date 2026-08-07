from __future__ import annotations

from typing import Callable, Tuple

import torch


class ClipBackend:
    def __init__(self, name: str) -> None:
        self.name = name
        self._backend = None
        self._clip = None
        self._open_clip = None
        self._tokenizer: Callable[[list[str], bool], torch.Tensor] | None = None

        try:
            import clip as clip_module

            if hasattr(clip_module, "load") and hasattr(clip_module, "tokenize"):
                self._backend = "openai"
                self._clip = clip_module
                return
        except ImportError:
            pass

        try:
            import open_clip as open_clip_module

            self._backend = "open_clip"
            self._open_clip = open_clip_module
        except ImportError as exc:
            raise ImportError(
                "No supported CLIP backend found. Install one of:\n"
                "- pip install git+https://github.com/openai/CLIP\n"
                "- pip install open_clip_torch"
            ) from exc

    def load(self, device: torch.device | str, download_root: str | None = None) -> Tuple[torch.nn.Module, object]:
        if self._backend == "openai":
            return self._clip.load(self.name, device=device, download_root=download_root)

        try:
            model, _, preprocess = self._open_clip.create_model_and_transforms(
                self.name, pretrained="openai", cache_dir=download_root
            )
        except TypeError:
            model, _, preprocess = self._open_clip.create_model_and_transforms(
                self.name, pretrained="openai"
            )
        model.to(device)
        return model, preprocess

    def get_tokenizer(self) -> Callable[[list[str], bool], torch.Tensor]:
        if self._tokenizer is not None:
            return self._tokenizer

        if self._backend == "openai":
            self._tokenizer = lambda text, truncate=True: self._clip.tokenize(text, truncate=truncate)
            return self._tokenizer

        tokenizer = self._open_clip.get_tokenizer(self.name)
        self._tokenizer = lambda text, truncate=True: tokenizer(text)
        return self._tokenizer
