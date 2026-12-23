from __future__ import annotations

from pathlib import Path

from leadbench.policies import (
    OnlineInputBuilder,
    OnlineInputConfig,
    VLAPolicyAdapter,
    VLAPolicyConfig,
)
from leadbench.runner.policy_runtime import ClosedLoopPolicyRuntime
from train.config import load_v3_config


def build_vla_runtime(
    *,
    checkpoint: Path,
    model_config: Path,
    base_vlm: Path,
    device: str = "cuda",
    dtype: str = "bf16",
    decision_interval_frames: int = 2,
    controller_lookahead_m: float = 0.8,
    controller_stop_scale_threshold: float = 1e-3,
    version: str = "leadvla_t1",
) -> ClosedLoopPolicyRuntime:
    model_cfg = load_v3_config(model_config)
    data_cfg = model_cfg.datasets.vla_data
    policy = VLAPolicyAdapter(
        VLAPolicyConfig(
            checkpoint=checkpoint,
            config=model_config,
            base_vlm=base_vlm,
            device=device,
            dtype=dtype,
            version=version,
        )
    )
    return ClosedLoopPolicyRuntime(
        policy,
        OnlineInputBuilder(
            OnlineInputConfig(
                horizon=int(data_cfg.get("horizon", data_cfg.get("chunk_size", 24))),
                num_history_frames=int(data_cfg.num_history_frames),
                history_window=int(data_cfg.history_window),
                image_size=int(data_cfg.obs_image_size),
            )
        ),
        decision_interval_frames=decision_interval_frames,
        controller_lookahead_m=controller_lookahead_m,
        controller_stop_scale_threshold=controller_stop_scale_threshold,
    )
