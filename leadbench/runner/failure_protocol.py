import argparse
import math
from typing import Any, Mapping


TARGET_OVERTAKE_FAST_FAIL_V1 = "leadbench_target_overtake_fast_fail_v1"
FOLLOWER_GOAL_FAST_FAIL_V1 = "leadbench_follower_goal_fast_fail_v1"
COMBINED_FAST_FAIL_V2 = "leadbench_target_overtake_and_follower_goal_fast_fail_v2"
MARGIN_KEY = "target_overtake_margin_m"
TIMEOUT_KEY = "target_overtake_timeout_s"
ENABLE_KEY = "terminate_on_target_overtake"
FOLLOWER_GOAL_ENABLE_KEY = "terminate_on_follower_goal_before_robot"
FOLLOWER_GOAL_HOLD_KEY = "follower_goal_before_robot_hold_s"
FOLLOWER_GOAL_SPEED_KEY = "follower_goal_before_robot_max_speed_mps"
PROTOCOL_KEY = "termination_protocol_id"
TARGET_OVERTAKE_MARGIN_M = 2.0
TARGET_OVERTAKE_TIMEOUT_S = 5.0
FOLLOWER_GOAL_HOLD_S = 0.5
FOLLOWER_GOAL_MAX_SPEED_MPS = 0.15


def add_fast_fail_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--fast-fail-target-overtake",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable diagnostic overtake termination. The paper suite disables this "
        "and follower-goal fast fail by default.",
    )
    parser.add_argument(
        "--fast-fail-follower-goal",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Detect the target settled at its goal while still ahead of the robot. "
        "Disable only this rule to reproduce the overtake-only v1 protocol.",
    )


def cli_failure_rule_overrides(
    target_overtake: bool | None, follower_goal: bool | None
) -> dict[str, bool]:
    return {
        key: value
        for key, value in ((ENABLE_KEY, target_overtake), (FOLLOWER_GOAL_ENABLE_KEY, follower_goal))
        if value is not None
    }


def effective_failure_rules(
    frozen_plan: Mapping[str, Any] | None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    base, requested = dict(frozen_plan or {}), dict(overrides or {})
    paper_suite = base.get("evaluation_protocol_id") == "leadbench_collision_v1"
    enable = requested.pop(ENABLE_KEY, not paper_suite)
    enable_follower_goal = requested.pop(FOLLOWER_GOAL_ENABLE_KEY, enable)
    if not isinstance(enable, bool) or not isinstance(enable_follower_goal, bool):
        raise ValueError("Fast-fail toggles must be boolean")
    if (MARGIN_KEY in requested) != (TIMEOUT_KEY in requested):
        raise ValueError("Target overtake margin and duration must be overridden together")
    if MARGIN_KEY in requested:
        for k in (MARGIN_KEY, TIMEOUT_KEY):
            request = float(requested[k])
            if not math.isfinite(request) or request <= 0:
                raise ValueError(f"{k} must be finite and positive")
            requested[k] = request
    result = {**base, **requested}
    for key in (
        ENABLE_KEY,
        FOLLOWER_GOAL_ENABLE_KEY,
        FOLLOWER_GOAL_HOLD_KEY,
        FOLLOWER_GOAL_SPEED_KEY,
        PROTOCOL_KEY,
    ):
        result.pop(key, None)
    if enable:
        result.update(
            {
                ENABLE_KEY: True,
                PROTOCOL_KEY: TARGET_OVERTAKE_FAST_FAIL_V1,
                MARGIN_KEY: requested.get(MARGIN_KEY, TARGET_OVERTAKE_MARGIN_M),
                TIMEOUT_KEY: requested.get(TIMEOUT_KEY, TARGET_OVERTAKE_TIMEOUT_S),
            }
        )
    if enable_follower_goal:
        result.update(
            {
                FOLLOWER_GOAL_ENABLE_KEY: True,
                FOLLOWER_GOAL_HOLD_KEY: FOLLOWER_GOAL_HOLD_S,
                FOLLOWER_GOAL_SPEED_KEY: FOLLOWER_GOAL_MAX_SPEED_MPS,
                PROTOCOL_KEY: COMBINED_FAST_FAIL_V2 if enable else FOLLOWER_GOAL_FAST_FAIL_V1,
            }
        )
    return result
