from __future__ import annotations

import argparse
import json
from pathlib import Path

from infra.tools.run_episode import main as run_infra
from leadbench.policies.registry import POLICY_NAMES
from leadbench.runner.failure_protocol import effective_failure_rules
from leadbench.runner.suite import _policy_runtime


def main() -> int:
    parser = argparse.ArgumentParser(description="Episode worker")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument(
        "--policy",
        choices=POLICY_NAMES,
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--controller-stop-scale-threshold", type=float)
    failure = parser.add_mutually_exclusive_group()
    failure.add_argument("--failure-rule-overrides-json")
    failure.add_argument("--effective-failure-rules-json")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--episode-spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--record-debug-video", action="store_true")
    parser.add_argument(
        "--image-recording-mode",
        choices=("full", "metrics_only", "state_only"),
        default="full",
    )
    parser.add_argument("--image-stride", type=int, default=1)
    args = parser.parse_args()

    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    runtime = _policy_runtime(
        plan,
        args.policy,
        args.checkpoint,
        controller_stop_scale_threshold_override=(args.controller_stop_scale_threshold),
        model_config_override=args.model_config,
    )
    failure_rules = (
        json.loads(args.effective_failure_rules_json)
        if args.effective_failure_rules_json is not None
        else effective_failure_rules(
            plan.get("failure_rules"),
            json.loads(args.failure_rule_overrides_json)
            if args.failure_rule_overrides_json
            else None,
        )
    )
    try:
        run_infra(
            [
                "--config",
                str(args.config.resolve()),
                "--episode-spec",
                str(args.episode_spec.resolve()),
                "--output",
                str(args.output.resolve()),
                "--host",
                args.host,
                "--port",
                str(args.port),
            ],
            policy_runtime=runtime,
            record_debug_video=args.record_debug_video,
            benchmark_failure_rules=failure_rules,
            image_recording_mode=args.image_recording_mode,
            image_stride=args.image_stride,
        )
    finally:
        if runtime is not None:
            runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
