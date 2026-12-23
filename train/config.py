from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf


def load_v3_config(path: str | Path):
    path = Path(path)
    cfg = OmegaConf.load(path)
    defaults = cfg.pop("defaults", None)
    if defaults:
        cfg = OmegaConf.merge(OmegaConf.load(path.parent / str(defaults)), cfg)
    return cfg
