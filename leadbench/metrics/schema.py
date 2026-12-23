from __future__ import annotations


RESPONSES = {"lead", "slow", "wait", "resume"}
LEVELS = {"L1", "L2", "L3"}


def validate_manifest(manifest: dict) -> None:
    if int(manifest.get("schema_version", -1)) != 1:
        raise ValueError("unsupported benchmark manifest schema")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("manifest episodes must be a non-empty list")
    identities = set()
    coverage = {}
    for episode in episodes:
        identity = str(episode.get("benchmark_episode_id", ""))
        if not identity or identity in identities:
            raise ValueError(f"invalid or duplicate benchmark_episode_id={identity!r}")
        identities.add(identity)
        level = str(episode.get("level"))
        people = str(episode.get("people_condition"))
        route = str(episode.get("route_condition"))
        if level not in LEVELS or people not in {"S", "M"} or route not in {"E", "C", "N"}:
            raise ValueError(f"{identity}: invalid level/condition")
        if not episode.get("evaluation_group_id"):
            raise ValueError(f"{identity}: missing evaluation_group_id")
        corridor = float(episode.get("route_corridor_half_width_m", -1.0))
        if corridor < 0.0:
            raise ValueError(f"{identity}: route corridor must be non-negative")
        completion = episode.get("completion", {})
        if completion.get("required") and all(
            completion.get(field) is None
            for field in ("goal_progress_delta_m", "goal_route_progress_m")
        ):
            raise ValueError(f"{identity}: official completion requires a frozen route goal")
        if (
            completion.get("target_goal_tolerance_m") is not None
            and float(completion["target_goal_tolerance_m"]) <= 0.0
        ):
            raise ValueError(f"{identity}: target goal tolerance must be positive")
        event_ids = set()
        for event in episode.get("events", []):
            event_id = str(event.get("event_id", ""))
            if not event_id or event_id in event_ids:
                raise ValueError(f"{identity}: invalid or duplicate event_id={event_id!r}")
            event_ids.add(event_id)
            if event.get("source_role") not in {"target", "distractor"}:
                raise ValueError(f"{identity}/{event_id}: invalid source_role")
            if event.get("expected_response") not in RESPONSES:
                raise ValueError(f"{identity}/{event_id}: invalid expected_response")
            if float(event["end_s"]) <= float(event["start_s"]):
                raise ValueError(f"{identity}/{event_id}: event window must be positive")
        if level in {"L2", "L3"} and not episode.get("formation_valid_intervals_s"):
            raise ValueError(f"{identity}: {level} requires formation_valid_intervals_s")
        excluded_states = episode.get("formation_excluded_planner_states", [])
        if not isinstance(excluded_states, list) or any(
            not isinstance(value, str) or not value for value in excluded_states
        ):
            raise ValueError(f"{identity}: invalid formation_excluded_planner_states")
        excluded_exit_phases = episode.get("formation_excluded_target_exit_phases", [])
        if not isinstance(excluded_exit_phases, list) or any(
            not isinstance(value, str) or not value for value in excluded_exit_phases
        ):
            raise ValueError(f"{identity}: invalid formation_excluded_target_exit_phases")
        require_switch_mask = episode.get("formation_require_target_switch_valid_mask", False)
        if not isinstance(require_switch_mask, bool):
            raise ValueError(f"{identity}: invalid formation_require_target_switch_valid_mask")
        coverage.setdefault(level, set()).add(f"{people}-{route}")
    if manifest.get("official"):
        aggregation = manifest.get("aggregation", {})
        required = set(
            str(value) for value in aggregation.get("required_cells", ("S-E", "S-C", "M-E", "M-C"))
        )
        if not required:
            raise ValueError("official manifest required_cells must be non-empty")
        for level, cells in coverage.items():
            missing = required - cells
            if missing:
                raise ValueError(f"official {level} manifest missing cells {sorted(missing)}")
