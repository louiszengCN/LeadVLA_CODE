from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .base import PolicyAction


@dataclass(frozen=True)
class VLAPolicyConfig:
    checkpoint: Path
    config: Path
    base_vlm: Path
    device: str = "cuda"
    dtype: str = "bf16"
    version: str = "leadvla_t1"


class VLAPolicyAdapter:
    def __init__(self, config: VLAPolicyConfig) -> None:
        import torch

        from train.checkpoint import load_v3_5_checkpoint

        dtypes = {
            "auto": None,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }
        if config.dtype not in dtypes:
            raise ValueError(f"unsupported dtype {config.dtype!r}")
        if str(config.device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA policy device requested but unavailable")
        self.config = config
        self.model = load_v3_5_checkpoint(
            config.checkpoint,
            config_path=config.config,
            device=config.device,
            base_vlm=config.base_vlm,
            dtype=dtypes[config.dtype],
            strict=True,
        )

    @property
    def policy_id(self) -> str:
        return f"leadvla_{self.config.version}:{self.config.checkpoint.stem}"

    def reset(self) -> None:
        return None

    def predict(self, sample: dict[str, Any]) -> PolicyAction:
        output = self.model.predict_action(sample)
        predicted_residual = np.asarray(output["residual_pred"][0], dtype=np.float32)
        scaled_reference = np.asarray(output["scaled_reference"][0], dtype=np.float32)
        waypoints = scaled_reference + predicted_residual

        waypoints[:, 2] = (waypoints[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
        scale_profile = np.asarray(output["scale_profile_pred"][0], dtype=np.float32)
        scale = float(np.asarray(output["scale_pred"]).reshape(-1)[0])
        timing = {key: float(value) for key, value in output["timing"].items()}
        review_keys = (
            "cot_phrase_derived",
            "target_bbox",
            "target_lateral",
            "target_distance",
            "target_observation",
            "target_motion",
            "formation_state",
            "action_fusion_delta_norm",
            "action_query_norm",
            "fusion_to_query_ratio",
            "scale_fusion_delta_norm",
            "residual_fusion_delta_norm",
        )
        review = {key: output[key] for key in review_keys if key in output}
        review["timing"] = timing
        return PolicyAction(
            waypoints_local=waypoints,
            scale=scale,
            scale_profile=scale_profile,
            latency_ms=timing["total_inference_ms"],
            predictions=review,
        )

    def close(self) -> None:
        self.model = None
