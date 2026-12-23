from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

V3_ROOT = Path(__file__).resolve().parents[1]
STARVLA_ROOT = Path(os.environ.get("LEADVLA_STARVLA_ROOT", V3_ROOT.parent / "starVLA"))
if str(STARVLA_ROOT) not in sys.path:
    sys.path.insert(0, str(STARVLA_ROOT))
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from starVLA.model.framework.share_tools import apply_config_compat

from train.config import load_v3_config
from train.model.qwen_leadvla_v3_5 import QwenLeadVLAv35


def load_v3_5_checkpoint(
    checkpoint: str | Path,
    *,
    config_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    base_vlm: str | Path | None = None,
    dtype: torch.dtype | None = None,
    attn_implementation: str | None = "sdpa",
    strict: bool = True,
) -> QwenLeadVLAv35:
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if config_path is None:
        candidate = checkpoint.parent.parent / "config.full.yaml"
        if not candidate.is_file():
            raise FileNotFoundError(
                f"cannot infer config.full.yaml from {checkpoint}; pass config_path explicitly"
            )
        config_path = candidate
    cfg = load_v3_config(config_path)
    if base_vlm is not None:
        base_vlm = Path(base_vlm).expanduser().resolve()
        if not base_vlm.is_dir():
            raise FileNotFoundError(base_vlm)
        OmegaConf.update(cfg, "framework.qwenvl.base_vlm", str(base_vlm), force_add=True)
    if attn_implementation is not None:
        OmegaConf.update(
            cfg,
            "framework.qwenvl.attn_implementation",
            attn_implementation,
            force_add=True,
        )
    cfg = apply_config_compat(cfg)
    model = QwenLeadVLAv35(cfg)
    if dtype is not None:
        model = model.to(dtype=dtype)
    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(checkpoint))
    else:
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        except TypeError:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=strict)
    del state
    return model.to(device=device).eval()
