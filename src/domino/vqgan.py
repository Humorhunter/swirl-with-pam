"""Workspace-local Chameleon VQGAN encoder/decoder.

The encoder uses the Hugging Face Chameleon VQ-VAE implementation already
present in the project's Transformers version.  Transformers does not expose
the matching VQGAN decoder, so this module implements the deterministic
512px VQGAN decoder architecture from ``vqgan.yaml`` and loads the shared
checkpoint read-only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from transformers.models.chameleon.configuration_chameleon import ChameleonVQVAEConfig
from transformers.models.chameleon.modeling_chameleon import ChameleonVQVAE


def _normalize(in_channels: int) -> nn.Module:
    return nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)


class _ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = _normalize(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=1, padding=1)
        self.norm2 = _normalize(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1)
        if in_channels != out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + h


class _AttnBlock(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.norm = _normalize(in_channels)
        self.q = nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0)
        self.k = nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0)
        self.v = nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0)
        self.proj_out = nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        q = self.q(h)
        k = self.k(h)
        v = self.v(h)
        b, c, hh, ww = q.shape
        q = q.reshape(b, c, hh * ww).permute(0, 2, 1)
        k = k.reshape(b, c, hh * ww)
        w = torch.bmm(q, k) * (c ** -0.5)
        w = F.softmax(w, dim=2)
        v = v.reshape(b, c, hh * ww)
        w = w.permute(0, 2, 1)
        out = torch.bmm(v, w)
        out = out.reshape(b, c, hh, ww)
        return x + self.proj_out(out)


class _Upsample(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class _VQGANDecoder(nn.Module):
    def __init__(self, params: Mapping[str, Any]):
        super().__init__()
        dd = params["ddconfig"]
        ch = int(dd["ch"])
        ch_mult = tuple(int(v) for v in dd["ch_mult"])
        num_res_blocks = int(dd["num_res_blocks"])
        z_channels = int(dd["z_channels"])
        out_ch = int(dd.get("out_ch", 3))
        resolution = int(dd["resolution"])
        attn_resolutions = {int(v) for v in dd.get("attn_resolutions", [])}
        dropout = float(dd.get("dropout", 0.0))
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.ch = ch
        self.ch_mult = ch_mult
        self.resolution = resolution
        self.attn_resolutions = attn_resolutions

        block_in = ch * ch_mult[self.num_resolutions - 1]
        self.conv_in = nn.Conv2d(z_channels, block_in, 3, stride=1, padding=1)

        self.mid = nn.Module()
        self.mid.block_1 = _ResnetBlock(block_in, block_in, dropout)
        self.mid.attn_1 = _AttnBlock(block_in)
        self.mid.block_2 = _ResnetBlock(block_in, block_in, dropout)

        # Module indices follow the checkpoint: index 0 is the final 128-channel
        # block and index 4 is the first 512-channel block after conv_in.
        self.up = nn.ModuleList()
        for i_level in range(self.num_resolutions):
            block_out = ch * ch_mult[i_level]
            if i_level + 1 < self.num_resolutions:
                level_in = ch * ch_mult[i_level + 1]
            else:
                level_in = ch * ch_mult[self.num_resolutions - 1]
            block = nn.Module()
            block.block = nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                block.block.append(_ResnetBlock(level_in, block_out, dropout))
                level_in = block_out
            if i_level != 0:
                block.upsample = _Upsample(block_out)
            self.up.append(block)

        final_channels = ch * ch_mult[0]
        self.norm_out = _normalize(final_channels)
        self.conv_out = nn.Conv2d(final_channels, out_ch, 3, stride=1, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        for i_level in reversed(range(self.num_resolutions)):
            block = self.up[i_level]
            for resnet in block.block:
                h = resnet(h)
            if i_level != 0:
                h = block.upsample(h)
        h = self.norm_out(h)
        h = F.silu(h)
        return self.conv_out(h)


class LocalChameleonVQ:
    """Minimal Chameleon image tokenizer API backed by local modules."""

    def __init__(self, cfg_path: str | Path, ckpt_path: str | Path, device: str = "cpu"):
        self.cfg_path = str(cfg_path)
        self.ckpt_path = str(ckpt_path)
        self.device = torch.device(device)
        raw = yaml.safe_load(Path(cfg_path).read_text())
        params = raw["model"]["params"]
        dd = params["ddconfig"]
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("state_dict", checkpoint)

        enc_cfg = ChameleonVQVAEConfig(
            embed_dim=int(params["embed_dim"]),
            num_embeddings=int(params["n_embed"]),
            double_latent=bool(dd.get("double_z", False)),
            latent_channels=int(dd["z_channels"]),
            resolution=int(dd["resolution"]),
            in_channels=int(dd["in_channels"]),
            out_channels=int(dd.get("out_ch", 3)),
            base_channels=int(dd["ch"]),
            channel_multiplier=list(dd["ch_mult"]),
            num_res_blocks=int(dd["num_res_blocks"]),
            attn_resolutions=list(dd.get("attn_resolutions", [])),
            dropout=float(dd.get("dropout", 0.0)),
        )
        self._encoder = ChameleonVQVAE(enc_cfg)
        encoder_keys = {
            k: v
            for k, v in state.items()
            if k.startswith(("encoder.", "quantize.", "quant_conv."))
        }
        missing, unexpected = self._encoder.load_state_dict(encoder_keys, strict=False)
        if missing != ["post_quant_conv.weight", "post_quant_conv.bias"] or unexpected:
            raise RuntimeError(
                f"VQ encoder checkpoint mismatch: missing={missing}, unexpected={unexpected}"
            )
        self._decoder = _VQGANDecoder(params)
        decoder_keys = {k: v for k, v in state.items() if k.startswith("decoder.")}
        missing_dec, unexpected_dec = self._decoder.load_state_dict(
            {k[len("decoder."):]: v for k, v in decoder_keys.items()}, strict=False
        )
        if missing_dec or unexpected_dec:
            raise RuntimeError(
                "VQ decoder checkpoint mismatch: "
                f"missing={missing_dec}, unexpected={unexpected_dec}"
            )

        self.post_quant_conv = nn.Conv2d(
            int(params["embed_dim"]), int(dd["z_channels"]), 1
        )
        self.post_quant_conv.load_state_dict(
            {"weight": state["post_quant_conv.weight"], "bias": state["post_quant_conv.bias"]}
        )
        self._encoder.eval()
        self._decoder.eval()
        self.post_quant_conv.eval()
        self._encoder.to(self.device)
        self._decoder.to(self.device)
        self.post_quant_conv.to(self.device)
        self.embed_dim = int(params["embed_dim"])
        self.num_embeddings = int(params["n_embed"])
        self.resolution = int(dd["resolution"])
        self.grid_size = self.resolution // 2 ** (len(dd["ch_mult"]) - 1)
        self._vq_model = self._encoder

    @torch.inference_mode()
    def img_tokens_from_pil(self, image) -> torch.Tensor:
        from PIL import Image
        from torchvision import transforms

        if not isinstance(image, Image.Image):
            raise TypeError(f"Expected PIL.Image.Image, got {type(image)!r}")
        image = image.convert("RGB")
        if image.size != (self.resolution, self.resolution):
            side = max(image.size)
            square = Image.new("RGB", (side, side), (122, 116, 104))
            square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
            image = square.resize((self.resolution, self.resolution), Image.Resampling.LANCZOS)
        tensor = transforms.functional.to_tensor(image)
        tensor = (tensor - 0.5) / 0.5
        _, _, indices = self._encoder.encode(tensor.unsqueeze(0).to(self.device))
        return indices.reshape(-1).to("cpu")

    @torch.inference_mode()
    def pil_from_img_toks(self, tokens: torch.Tensor):
        from PIL import Image

        ids = torch.as_tensor(tokens, dtype=torch.long, device=self.device).reshape(-1)
        if ids.numel() != self.grid_size * self.grid_size:
            raise ValueError(
                f"Expected {self.grid_size * self.grid_size} VQ tokens, got {ids.numel()}"
            )
        if ids.min().item() < 0 or ids.max().item() >= self.num_embeddings:
            raise ValueError(
                "VQ token ids must be in [0, "
                f"{self.num_embeddings}); got range [{ids.min().item()}, {ids.max().item()}]"
            )
        emb = self._encoder.quantize.embedding(ids)
        emb = emb.reshape(1, self.grid_size, self.grid_size, self.embed_dim)
        emb = emb.permute(0, 3, 1, 2).contiguous()
        emb = self.post_quant_conv(emb)
        pixels = self._decoder(emb)
        pixels = pixels.clamp(-1.0, 1.0)
        pixels = ((pixels + 1.0) * 0.5).clamp(0.0, 1.0)
        array = pixels[0].detach().float().cpu().permute(1, 2, 0).numpy()
        array = (array * 255.0).round().astype("uint8")
        return Image.fromarray(array, mode="RGB")
