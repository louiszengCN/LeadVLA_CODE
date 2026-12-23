from __future__ import annotations

import argparse
import json
from pathlib import Path

from leadbench.policies.registry import POLICY_NAMES
from leadbench.runner.failure_protocol import add_fast_fail_arguments, cli_failure_rule_overrides
from leadbench.runner.suite import run_suite


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run suite")
    parser.add_argument(
        "--plan",
        type=Path,
        default=root / "suites/leadbench_108/run_plan.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--policy",
        choices=POLICY_NAMES,
        required=True,
    )
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--episode-id", action="append")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--continue-on-error", action="store_true")
    add_fast_fail_arguments(parser)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="override only the selected policy checkpoint; architecture config stays frozen",
    )
    args = parser.parse_args()
    result = run_suite(
        args.plan,
        args.output,
        policy=args.policy,
        port=args.port,
        selected_episode_ids=None if args.episode_id is None else set(args.episode_id),
        max_episodes=args.max_episodes,
        continue_on_error=args.continue_on_error,
        checkpoint_override=args.checkpoint,
        failure_rule_overrides=cli_failure_rule_overrides(
            args.fast_fail_target_overtake, args.fast_fail_follower_goal
        ),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
