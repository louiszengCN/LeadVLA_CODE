import argparse
import json
from pathlib import Path

import numpy as np

from leadbench.policies import (
    OnlineInputBuilder,
    OnlineInputConfig,
    VLAPolicyAdapter,
    VLAPolicyConfig,
)


def read_sample(path):
    builder = OnlineInputBuilder(OnlineInputConfig())
    with np.load(path, allow_pickle=False) as data:
        front, rear = data["front_bgr"], data["rear_bgr"]
        if front.ndim != 4 or front.shape != rear.shape or not len(front):
            raise ValueError("Expected paired nonempty [T,H,W,3] BGR sequences")
        for f, r in zip(front[-32:], rear[-32:]):
            builder.observe(f, r)
        return builder.build(
            path_reference=data["path_reference"],
            path_progress=data["path_progress"],
            path_origin=data["path_origin"],
            instruction_prompt=str(data["instruction"].item()),
            scale_executed=float(data["scale_executed"].item()),
            reaction_enabled=True,
        )


def main():
    parser = argparse.ArgumentParser(description="Predict one LeadVLA trajectory")
    parser.add_argument("observation", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/leadvla_t1.pt"))
    parser.add_argument("--base-vlm", type=Path, default=Path("models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--config", type=Path, default=Path("train/configs/leadvla_t1.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--states", action="store_true", help="Include the six predicted follower states")
    args = parser.parse_args()
    sample = read_sample(args.observation)
    policy = VLAPolicyAdapter(
        VLAPolicyConfig(
            checkpoint=args.checkpoint,
            config=args.config,
            base_vlm=args.base_vlm,
            version="leadvla_t1",
        )
    )
    try:
        action = policy.predict(sample)
        result = {
            "waypoints_local": action.waypoints_local.tolist(),
            "scale": float(action.scale),
            "scale_profile": action.scale_profile.tolist(),
        }
        if args.states:
            fields = (
                "target_bbox",
                "target_lateral",
                "target_distance",
                "target_observation",
                "target_motion",
                "formation_state",
            )
            result["states"] = {
                key: np.asarray(action.predictions[key])[0].tolist() for key in fields
            }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    finally:
        policy.close()


if __name__ == "__main__":
    main()
