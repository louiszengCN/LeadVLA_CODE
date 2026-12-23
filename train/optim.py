from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from starVLA.training.trainer_utils.trainer_tools import build_param_lr_groups


def load_checkpoint_modules(model, checkpoint: str, prefixes: list[str]) -> dict:
    path = Path(checkpoint)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    current = model.state_dict()
    selected = {
        key: value
        for key, value in state.items()
        if any(key == prefix or key.startswith(prefix + ".") for prefix in prefixes)
        and key in current
        and current[key].shape == value.shape
    }
    result = model.load_state_dict(selected, strict=False)
    return {
        "checkpoint": str(path),
        "prefixes": prefixes,
        "loaded_tensors": len(selected),
        "missing_tensors": len(result.missing_keys),
        "unexpected_tensors": len(result.unexpected_keys),
    }


def build_optimizer(model, cfg):
    groups = build_param_lr_groups(model=model, cfg=cfg)
    opt_cfg = cfg.trainer.optimizer
    return torch.optim.AdamW(
        groups,
        lr=float(cfg.trainer.learning_rate.base),
        betas=tuple(opt_cfg.betas),
        eps=float(opt_cfg.eps),
        weight_decay=float(opt_cfg.weight_decay),
        fused=torch.cuda.is_available(),
    )


def save_checkpoint(accelerator, model, cfg, output_dir: Path, step: int) -> Path:
    accelerator.wait_for_everyone()
    path = output_dir / "checkpoints" / f"steps_{step}_pytorch_model.pt"
    if accelerator.is_main_process:
        state = accelerator.get_state_dict(model)
        torch.save(state, path)
        (output_dir / "training_state.json").write_text(json.dumps({"step": step}, indent=2) + "\n")
    accelerator.wait_for_everyone()
    return path


def append_metrics(path: Path, step: int, metrics: dict[str, float]) -> None:
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", *metrics.keys()])
        if not exists:
            writer.writeheader()
        writer.writerow({"step": step, **metrics})
