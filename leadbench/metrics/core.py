from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .physical_trs import (
    LEGACY_TRS,
    PHYSICAL_TRS,
    TRS_MODES,
    macro_event_scores,
    score_physical_events,
)


def load_metric_config(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text())
    if int(value.get("schema_version", -1)) != 1:
        raise ValueError("unsupported metric config schema")
    return value


def _metric(value, *, official_ready: bool, diagnostics=None, reason=None) -> dict:
    return {
        "value": value,
        "official_ready": bool(official_ready),
        "reason_unavailable": reason,
        "diagnostics": diagnostics or {},
    }


def _scale_class(scale: float, config: dict) -> str:
    if scale <= float(config["scale"]["wait_max"]):
        return "wait"
    if scale < float(config["scale"]["lead_min"]):
        return "slow"
    return "lead"


def _trs_action_scale(row: dict) -> float:
    predicted = row.get("policy_scale_pred")
    if predicted is not None:
        return float(predicted)
    return float(row["scale_executed"])


def _obstacle_corridor_mask(rows: list[dict]) -> np.ndarray:
    return np.asarray(
        [bool(row.get("obstacle_corridor_mask", False)) for row in rows],
        dtype=bool,
    )


def _target_distance_m(row: dict) -> float:
    if row.get("target_distance_m") is not None:
        return float(row["target_distance_m"])
    robot_pose = row.get("robot_pose_world")
    target_pose = row.get("follower_pose_world")
    if robot_pose is not None and target_pose is not None:
        robot_xy = np.asarray(robot_pose[:2], dtype=np.float64)
        target_xy = np.asarray(target_pose[:2], dtype=np.float64)
        return float(np.linalg.norm(robot_xy - target_xy))
    return float(row["distance_m"])


def _compress_stationary(rows: list[dict], threshold: float) -> list[dict]:
    if not rows:
        return []
    kept = [rows[0]]
    anchor = np.asarray(rows[0]["robot_pose_world"][:2], dtype=np.float64)
    for row in rows[1:-1]:
        point = np.asarray(row["robot_pose_world"][:2], dtype=np.float64)
        if float(np.linalg.norm(point - anchor)) >= threshold:
            kept.append(row)
            anchor = point
    if len(rows) > 1 and kept[-1] is not rows[-1]:
        kept.append(rows[-1])
    return kept


def route_fidelity(rows: list[dict], spec: dict, config: dict, summary: dict | None = None) -> dict:
    lead = [row for row in rows if row.get("task_phase") == "LEAD"]
    if not lead:
        return _metric(None, official_ready=False, reason="no LEAD frames")
    obstacle_mask = _obstacle_corridor_mask(lead)
    valid = [row for row, masked in zip(lead, obstacle_mask) if not masked]
    if not valid:
        if bool((summary or {}).get("benchmark_failure", False)):
            return _metric(
                0.0,
                official_ready=True,
                diagnostics={
                    "valid_coverage": 0.0,
                    "early_benchmark_failure": True,
                    "termination_reason": (summary or {}).get("termination_reason"),
                },
            )
        return _metric(
            None,
            official_ready=False,
            reason="obstacle corridor mask covers every LEAD frame",
            diagnostics={"valid_coverage": 0.0},
        )
    compressed = _compress_stationary(valid, float(config["rf"]["stationary_threshold_m"]))
    corridor = float(spec.get("route_corridor_half_width_m", 0.0))
    lateral = np.asarray(
        [abs(float(row["robot_route_lateral_m"])) for row in compressed],
        dtype=np.float64,
    )
    excess = np.maximum(lateral - corridor, 0.0)
    spatial_score = float(
        np.mean(np.exp(-excess / max(float(config["rf"]["success_distance_m"]), 1e-9)))
    )
    progress = np.asarray(
        [float(row["route_progress_unwrapped_m"]) for row in compressed],
        dtype=np.float64,
    )
    backward_tolerance = float(config["rf"].get("backward_tolerance_m", 0.05))
    forward_fraction = (
        1.0 if len(progress) < 2 else float(np.mean(np.diff(progress) >= -backward_tolerance))
    )
    score = spatial_score * forward_fraction
    valid_coverage = float(len(valid) / len(lead))
    insufficient_failure_coverage = bool(
        (summary or {}).get("benchmark_failure", False)
        and valid_coverage < float(config["rf"].get("minimum_valid_coverage", 0.1))
    )
    if insufficient_failure_coverage:
        score = 0.0
    completion = spec.get("completion", {})
    absolute_goal = completion.get("goal_route_progress_m")
    expected = completion.get("goal_progress_delta_m")
    official = bool(
        completion.get("required", False) and (expected is not None or absolute_goal is not None)
    )
    return _metric(
        float(score),
        official_ready=official,
        reason=None if official else "completion route goal is not frozen",
        diagnostics={
            "spatial_score": spatial_score,
            "forward_fraction": forward_fraction,
            "mean_corridor_excess_m": float(np.mean(excess)),
            "maximum_corridor_excess_m": float(np.max(excess)),
            "compressed_robot_points": len(compressed),
            "stationary_frames_removed": len(valid) - len(compressed),
            "valid_frame_count": len(valid),
            "masked_frame_count": int(np.sum(obstacle_mask)),
            "valid_coverage": valid_coverage,
            "insufficient_failure_coverage": insufficient_failure_coverage,
            "goal_route_progress_m": absolute_goal,
            "route_corridor_half_width_m": corridor,
        },
    )


def legacy_target_response_score(rows: list[dict], spec: dict, config: dict) -> dict:
    lead = [row for row in rows if row.get("task_phase") == "LEAD"]
    reports = []
    minimum = float(config["trs"]["minimum_correct_fraction"])
    default_grace = float(config["trs"]["default_grace_s"])
    maximum_inferences = int(config["trs"].get("maximum_reaction_inferences", 5))
    fallback_latency_s = float(config["trs"].get("fallback_max_reaction_latency_s", 2.0))
    policy_has_fresh_predictions = any(
        bool(row.get("policy_fresh_prediction", False)) for row in lead
    )
    for event in spec.get("events", []):
        start, end = float(event["start_s"]), float(event["end_s"])
        grace = float(event.get("grace_s", default_grace))
        expected = str(event["expected_response"])
        expected_class = "lead" if expected == "resume" else expected
        window = [row for row in lead if start + grace <= float(row.get("lead_time") or 0.0) < end]
        classes = [_scale_class(_trs_action_scale(row), config) for row in window]
        correct = [value == expected_class for value in classes]
        fraction = float(np.mean(correct)) if correct else 0.0
        reaction_rows = [row for row in lead if start <= float(row.get("lead_time") or 0.0) < end]
        fresh_rows = [
            row for row in reaction_rows if bool(row.get("policy_fresh_prediction", False))
        ]
        fresh_classes = [
            _scale_class(_trs_action_scale(row), config) for row in fresh_rows[:maximum_inferences]
        ]
        first_correct_inference = next(
            (
                index
                for index, value in enumerate(fresh_classes, start=1)
                if value == expected_class
            ),
            None,
        )
        first_correct_latency = next(
            (
                float(row["lead_time"]) - start
                for row in reaction_rows
                if _scale_class(_trs_action_scale(row), config) == expected_class
            ),
            None,
        )
        if policy_has_fresh_predictions:
            reacted_in_time = first_correct_inference is not None
            reaction_mode = "fresh_inference_count"
        else:
            reacted_in_time = bool(
                first_correct_latency is not None and first_correct_latency <= fallback_latency_s
            )
            reaction_mode = "wall_time_fallback"
        success = bool(window and fraction >= minimum and reacted_in_time)
        reports.append(
            {
                "event_id": str(event["event_id"]),
                "source_role": str(event["source_role"]),
                "expected_response": expected,
                "evaluated_frame_count": len(window),
                "correct_fraction": fraction,
                "reaction_latency_s": first_correct_latency,
                "first_correct_inference": first_correct_inference,
                "fresh_inferences_checked": min(len(fresh_rows), maximum_inferences),
                "maximum_reaction_inferences": maximum_inferences,
                "reaction_timing_mode": reaction_mode,
                "scale_source": (
                    "policy_scale_pred"
                    if any(row.get("policy_scale_pred") is not None for row in reaction_rows)
                    else "scale_executed_fallback"
                ),
                "success": success,
            }
        )
    if not reports:
        return _metric(None, official_ready=False, reason="manifest has no response events")
    class_scores = {}
    for response in sorted({item["expected_response"] for item in reports}):
        selected = [item["success"] for item in reports if item["expected_response"] == response]
        class_scores[response] = float(np.mean(selected))
    score = float(np.mean(list(class_scores.values())))
    return _metric(
        score,
        official_ready=True,
        diagnostics={"macro_class_scores": class_scores, "events": reports},
    )


def target_response_score(
    rows: list[dict], spec: dict, config: dict, summary: dict | None = None
) -> dict:
    if not spec.get("events"):
        return _metric(None, official_ready=False, reason="manifest has no response events")
    if (summary or {}).get("frames") is not None and summary["frames"] != len(rows):
        return _metric(None, official_ready=False, reason="physical TRS trace frame count mismatch")
    try:
        reports = score_physical_events(rows, spec, config["trs"]["default_grace_s"])
    except (IndexError, KeyError, OverflowError, TypeError, ValueError) as error:
        return _metric(
            None, official_ready=False, reason=f"invalid physical TRS trace or schedule: {error}"
        )
    scores = macro_event_scores(reports)
    return _metric(
        float(np.mean(list(scores.values()))),
        official_ready=True,
        diagnostics={"mode": PHYSICAL_TRS, "macro_class_scores": scores, "events": reports},
    )


def social_contract_score(
    rows: list[dict],
    spec: dict,
    config: dict,
    summary: dict | None = None,
) -> dict:
    intervals = spec.get("formation_valid_intervals_s")
    if not intervals:
        return _metric(None, official_ready=False, reason="no frozen formation-valid intervals")

    def in_interval(time_s: float) -> bool:
        return any(float(start) <= time_s < float(end) for start, end in intervals)

    obstacle_mask = _obstacle_corridor_mask(rows)
    spatial_mask_present = any("obstacle_corridor_mask" in row for row in rows)
    excluded_planner_states = {
        str(value) for value in spec.get("formation_excluded_planner_states", [])
    }
    excluded_target_exit_phases = {
        str(value) for value in spec.get("formation_excluded_target_exit_phases", [])
    }
    require_target_switch_valid = bool(
        spec.get("formation_require_target_switch_valid_mask", False)
    )
    candidates = [
        row
        for row in rows
        if row.get("task_phase") == "LEAD" and in_interval(float(row.get("lead_time") or 0.0))
    ]
    valid = [
        row
        for row in candidates
        if (
            not bool(row.get("obstacle_corridor_mask", False))
            if spatial_mask_present
            else str(row.get("static_planner_state", "FOLLOW_PATH")) not in excluded_planner_states
        )
        and str(row.get("target_exit_phase", "inactive")) not in excluded_target_exit_phases
        and (not require_target_switch_valid or bool(row.get("target_switch_valid_mask", False)))
    ]
    if not valid:
        if bool((summary or {}).get("benchmark_failure", False)):
            return _metric(
                0.0,
                official_ready=True,
                diagnostics={
                    "valid_frame_count": 0,
                    "early_benchmark_failure": True,
                    "termination_reason": (summary or {}).get("termination_reason"),
                    "obstacle_masked_frame_count": int(np.sum(obstacle_mask)),
                    "mask_source": (
                        "frozen_spatial_corridor"
                        if spatial_mask_present
                        else "legacy_planner_state"
                    ),
                },
            )
        return _metric(None, official_ready=False, reason="formation valid mask is empty")
    distance_class = str(valid[0]["target_distance_class"])
    formation = str(valid[0]["target_formation"])
    distance_range = [float(value) for value in config["scs"][f"{distance_class}_distance_range_m"]]
    bearing_tolerance = float(
        config["scs"][
            "center_bearing_tolerance_deg"
            if formation == "center"
            else "side_bearing_tolerance_deg"
        ]
    )
    distance_ok = np.asarray(
        [distance_range[0] <= _target_distance_m(row) <= distance_range[1] for row in valid]
    )
    bearing_ok = np.asarray(
        [
            abs(float(row["bearing_deg"]) - float(row["target_bearing_deg"])) <= bearing_tolerance
            for row in valid
        ]
    )

    visibility_ok = np.asarray([bool(row.get("target_control_visible", False)) for row in valid])
    joint = visibility_ok & distance_ok & bearing_ok
    return _metric(
        float(np.mean(joint)),
        official_ready=True,
        diagnostics={
            "valid_frame_count": len(valid),
            "distance_success_rate": float(np.mean(distance_ok)),
            "bearing_success_rate": float(np.mean(bearing_ok)),
            "target_visibility_rate": float(np.mean(visibility_ok)),
            "distance_range_m": distance_range,
            "bearing_tolerance_deg": bearing_tolerance,
            "obstacle_masked_frame_count": int(np.sum(obstacle_mask)),
            "mask_source": (
                "frozen_spatial_corridor" if spatial_mask_present else "legacy_planner_state"
            ),
            "valid_coverage": float(len(valid) / max(len(candidates), 1)),
            "pre_mask_candidate_frame_count": len(candidates),
            "excluded_target_exit_phases": sorted(excluded_target_exit_phases),
            "target_switch_valid_mask_required": require_target_switch_valid,
        },
    )


def collision_free(rows: list[dict], config: dict) -> dict:
    geometry_present = any("geometry_collision_gt" in row for row in rows)
    if geometry_present:
        threshold = int(
            config["collision"].get("maximum_consecutive_geometry_collision_frames", 20)
        )
        longest = 0
        current = 0
        collision_frames = 0
        graze_frames = 0
        maximum_penetration = 0.0
        maximum_graze_penetration = 0.0
        actor_types = set()
        penetration_threshold = max(
            float(row.get("geometry_collision_minimum_penetration_m", 0.0)) for row in rows
        )
        for row in rows:
            colliding = bool(row.get("geometry_collision_gt", False))
            current = current + 1 if colliding else 0
            longest = max(longest, current)
            collision_frames += int(colliding)
            grazes = row.get("geometry_graze_contacts", [])
            graze_frames += int(bool(grazes))
            for contact in grazes:
                maximum_graze_penetration = max(
                    maximum_graze_penetration,
                    float(contact.get("penetration_m", 0.0)),
                )
            for contact in row.get("geometry_collision_contacts", []):
                actor_types.add(str(contact.get("actor_type", "unknown")))
                maximum_penetration = max(
                    maximum_penetration,
                    float(contact.get("penetration_m", 0.0)),
                )
        sustained = longest > threshold
        return _metric(
            float(not sustained),
            official_ready=True,
            diagnostics={
                "collision_rule": (
                    f">{threshold} consecutive geometry frames at "
                    f">={penetration_threshold:.3f} m penetration"
                ),
                "geometry_collision_frame_count": collision_frames,
                "geometry_graze_frame_count": graze_frames,
                "longest_consecutive_geometry_collision_frames": longest,
                "maximum_penetration_m": maximum_penetration,
                "maximum_graze_penetration_m": maximum_graze_penetration,
                "minimum_qualified_penetration_m": penetration_threshold,
                "contact_actor_types": sorted(actor_types),
            },
        )
    monitor_present = any("collision_events" in row for row in rows)
    raw_events = [event for row in rows for event in row.get("collision_events", [])]
    if monitor_present:
        threshold = float(config["collision"]["minimum_normal_impulse"])
        ignored = tuple(config["collision"]["ignored_actor_type_prefixes"])
        valid = [
            event
            for event in raw_events
            if float(event.get("normal_impulse", 0.0)) >= threshold
            and not str(event.get("other_actor_type", "")).startswith(ignored)
        ]
        return _metric(
            float(not valid),
            official_ready=True,
            diagnostics={
                "valid_collision_count": len(valid),
                "raw_collision_count": len(raw_events),
            },
        )
    static_collision = any(bool(row.get("static_collision_gt", False)) for row in rows)
    return _metric(
        float(not static_collision),
        official_ready=False,
        reason="legacy artifact has static geometry collisions only",
        diagnostics={"static_collision_observed": static_collision},
    )


def lead_success(
    rows: list[dict],
    summary: dict,
    spec: dict,
    config: dict,
    metrics: dict,
    metadata: dict | None = None,
) -> dict:
    completion = dict(spec.get("completion", {}))

    evaluation_rules = (metadata or {}).get("leadbench_evaluation_rules") or {}
    completion.update(evaluation_rules.get("terminal_completion_overrides") or {})
    recorded_completion = {
        key: summary.get(summary_key)
        for key, summary_key in {
            "robot_goal_tolerance_m": "terminal_robot_goal_tolerance_m",
            "target_goal_tolerance_m": "terminal_target_goal_tolerance_m",
            "terminal_hold_s": "terminal_required_hold_s",
        }.items()
        if summary.get(summary_key) is not None
    }
    completion.update(recorded_completion)
    if not completion.get("required", False):
        return _metric(
            None, official_ready=False, reason="manifest marks completion as diagnostic-only"
        )
    absolute_goal = completion.get("goal_route_progress_m")
    goal_delta = completion.get("goal_progress_delta_m")
    if absolute_goal is None and goal_delta is None:
        return _metric(None, official_ready=False, reason="completion route goal is missing")
    lead = [row for row in rows if row.get("task_phase") == "LEAD"]
    if not lead:
        return _metric(None, official_ready=False, reason="no LEAD frames")
    start = float(lead[0]["route_progress_unwrapped_m"])
    goal = float(absolute_goal) if absolute_goal is not None else start + float(goal_delta)
    robot_tolerance = float(completion.get("robot_goal_tolerance_m", 0.5))
    target_goal_tolerance = float(
        completion.get(
            "target_goal_tolerance_m",
            config["lsr"]["target_goal_tolerance_m"],
        )
    )
    runtime_terminal_state_present = all(
        row.get("terminal_robot_arrived") is not None
        and row.get("terminal_target_arrived") is not None
        and row.get("terminal_reasonable_distance_ok") is not None
        for row in lead
    )
    target_explicit = all(row.get("target_route_progress_unwrapped_m") is not None for row in lead)
    if not target_explicit and not runtime_terminal_state_present:
        return _metric(
            None,
            official_ready=False,
            reason="explicit target route progress is required for joint arrival",
        )
    first = lead[0]
    distance_class = str(first.get("target_distance_class", "near"))
    instructed_distance_range = completion.get("terminal_distance_range_m")
    if instructed_distance_range is None:
        if spec["level"] == "L1":
            instructed_distance_range = config["lsr"].get(
                "l1_terminal_distance_range_m", [0.8, 4.0]
            )
        else:
            instructed_distance_range = config["scs"][f"{distance_class}_distance_range_m"]
    instructed_distance_range = [float(value) for value in instructed_distance_range]
    lsr_config = config["lsr"]
    reasonable_distance_range = completion.get("terminal_reasonable_distance_range_m")
    if reasonable_distance_range is None:
        slack_m = float(
            completion.get(
                "terminal_distance_slack_m",
                lsr_config.get("terminal_distance_slack_m", 0.75),
            )
        )
        minimum_m = float(
            completion.get(
                "terminal_minimum_distance_m",
                lsr_config.get("terminal_minimum_distance_m", 0.8),
            )
        )
        maximum_m = float(
            completion.get(
                "terminal_maximum_distance_m",
                lsr_config.get("terminal_maximum_distance_m", 4.0),
            )
        )
        reasonable_distance_range = [
            max(minimum_m, instructed_distance_range[0] - slack_m),
            min(maximum_m, instructed_distance_range[1] + slack_m),
        ]
    reasonable_distance_range = [float(value) for value in reasonable_distance_range]
    if reasonable_distance_range[0] > reasonable_distance_range[1]:
        raise ValueError("terminal reasonable-distance range is empty")
    formation = str(first.get("target_formation", "center"))
    bearing_tolerance = float(
        completion.get(
            "terminal_bearing_tolerance_deg",
            config["lsr"].get("l1_terminal_bearing_tolerance_deg", 35.0)
            if spec["level"] == "L1"
            else config["scs"][
                "center_bearing_tolerance_deg"
                if formation == "center"
                else "side_bearing_tolerance_deg"
            ],
        )
    )
    required_hold_s = float(
        completion.get("terminal_hold_s", config["lsr"].get("terminal_hold_s", 2.0))
    )
    lead_times = np.asarray([float(row.get("lead_time") or 0.0) for row in lead], dtype=np.float64)
    positive_steps = np.diff(lead_times)
    positive_steps = positive_steps[positive_steps > 1e-6]
    frame_dt = float(np.median(positive_steps)) if len(positive_steps) else 0.0
    longest_hold_s = 0.0
    current_hold_s = 0.0
    robot_reached = False
    target_arrived = False
    reasonable_distance_satisfied = False
    instructed_distance_satisfied = False
    instructed_formation_satisfied = False
    physical_goal_fields_present = any(
        row.get("robot_goal_distance_m") is not None
        and row.get("target_goal_distance_m") is not None
        for row in lead
    )
    for row in lead:
        row_has_physical_goal = bool(
            row.get("robot_goal_distance_m") is not None
            and row.get("target_goal_distance_m") is not None
        )
        if runtime_terminal_state_present:
            robot_ok = bool(row["terminal_robot_arrived"])
            target_ok = bool(row["terminal_target_arrived"])
        elif row_has_physical_goal:
            robot_ok = float(row["robot_goal_distance_m"]) <= robot_tolerance
            target_ok = float(row["target_goal_distance_m"]) <= target_goal_tolerance
        else:
            robot_ok = float(row["route_progress_unwrapped_m"]) >= goal - robot_tolerance
            target_progress = float(row["target_route_progress_unwrapped_m"])
            target_ok = target_progress >= goal - target_goal_tolerance

        robot_reached = robot_reached or robot_ok
        target_distance = _target_distance_m(row)
        reasonable_distance_ok = (
            bool(row["terminal_reasonable_distance_ok"])
            if runtime_terminal_state_present
            else reasonable_distance_range[0] <= target_distance <= reasonable_distance_range[1]
        )
        instructed_distance_ok = (
            instructed_distance_range[0] <= target_distance <= instructed_distance_range[1]
        )
        bearing_ok = (
            abs(float(row["bearing_deg"]) - float(row["target_bearing_deg"])) <= bearing_tolerance
        )

        joint = robot_reached and target_ok and reasonable_distance_ok
        target_arrived = target_arrived or target_ok
        reasonable_distance_satisfied = reasonable_distance_satisfied or reasonable_distance_ok
        instructed_distance_satisfied = instructed_distance_satisfied or instructed_distance_ok
        instructed_formation_satisfied = instructed_formation_satisfied or (
            instructed_distance_ok and bearing_ok
        )
        if joint:
            current_hold_s += frame_dt
            longest_hold_s = max(longest_hold_s, current_hold_s)
        else:
            current_hold_s = 0.0
    collision_free_value = metrics["CFR"]["value"] == 1.0
    joint_completed = longest_hold_s + 0.5 * frame_dt >= required_hold_s
    recorded_hard_failure = bool(summary.get("benchmark_failure", False))
    termination_reason = summary.get("termination_reason")
    recovered_terminal_timeout = bool(
        recorded_hard_failure
        and termination_reason in {"terminal_sync_timeout", "route_timeout"}
        and joint_completed
    )

    hard_failure = recorded_hard_failure and not recovered_terminal_timeout
    success = joint_completed and collision_free_value and not hard_failure
    return _metric(
        float(success),
        official_ready=True,
        diagnostics={
            "robot_reached": robot_reached,
            "target_arrived": target_arrived,
            "collision_free": collision_free_value,
            "terminal_reasonable_distance_satisfied": reasonable_distance_satisfied,
            "terminal_instructed_distance_satisfied": instructed_distance_satisfied,
            "terminal_instructed_formation_satisfied": instructed_formation_satisfied,
            "terminal_formation_satisfied": instructed_formation_satisfied,
            "joint_terminal_completed": joint_completed,
            "terminal_hold_s": longest_hold_s,
            "required_terminal_hold_s": required_hold_s,
            "terminal_distance_range_m": reasonable_distance_range,
            "terminal_reasonable_distance_range_m": reasonable_distance_range,
            "terminal_instructed_distance_range_m": instructed_distance_range,
            "terminal_bearing_tolerance_deg": bearing_tolerance,
            "terminal_bearing_required_for_lsr": False,
            "lsr_contract_version": "joint_physical_goal_reasonable_distance_v3",
            "goal_progress_unwrapped_m": goal,
            "goal_arrival_source": (
                "recorded_runtime_terminal_state"
                if runtime_terminal_state_present
                else (
                    "physical_world_distance"
                    if physical_goal_fields_present
                    else "legacy_route_progress"
                )
            ),
            "robot_goal_tolerance_m": robot_tolerance,
            "target_goal_tolerance_m": target_goal_tolerance,
            "recorded_benchmark_failure": recorded_hard_failure,
            "benchmark_failure": hard_failure,
            "historical_terminal_timeout_recovered": recovered_terminal_timeout,
            "termination_reason": termination_reason,
        },
    )


def evaluate_episode(
    episode_root: Path, spec: dict, config: dict, *, trs_mode: str = PHYSICAL_TRS
) -> dict:
    if trs_mode not in TRS_MODES:
        raise ValueError(f"unsupported TRS mode {trs_mode!r}")
    root = Path(episode_root)
    metadata = json.loads((root / "episode.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    rows = [json.loads(line) for line in (root / "frames.jsonl").read_text().splitlines()]
    metrics = {
        "RF": route_fidelity(rows, spec, config, summary),
        "TRS": (
            legacy_target_response_score(rows, spec, config)
            if trs_mode == LEGACY_TRS
            else target_response_score(rows, spec, config, summary)
        ),
        "SCS": social_contract_score(rows, spec, config, summary),
        "CFR": collision_free(rows, config),
    }
    metrics["LSR"] = lead_success(rows, summary, spec, config, metrics, metadata=metadata)
    return {
        "benchmark_episode_id": spec["benchmark_episode_id"],
        "artifact_episode_id": metadata["episode_id"],
        "rollout_policy_id": metadata.get("rollout_policy_id", metadata.get("policy_id")),
        "level": spec["level"],
        "people_condition": spec["people_condition"],
        "route_condition": spec["route_condition"],
        "difficulty_cell": f"{spec['people_condition']}-{spec['route_condition']}",
        "evaluation_group_id": spec["evaluation_group_id"],
        "target_slot": metadata.get("initial_target_slot") or metadata.get("target_slot"),
        "route_group_id": spec.get("route_group_id"),
        "behavior_pack_id": spec.get("behavior_pack_id"),
        "presence_variant": spec.get("presence_variant"),
        "formation": spec.get("formation"),
        "metrics": metrics,
    }
