from __future__ import annotations

import argparse
import hashlib
from copy import deepcopy
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
INFRA_ROOT = HERE.parent
for import_root in (HERE, INFRA_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from rendering import (
    BBOX_CONTRACT_VERSION,
    DebugRenderer,
    EpisodeRecorder,
    SensorRig,
    actor_bbox_observation,
)
from trajectory import (
    ArcLengthPath,
    DistanceReactionController,
    GridMap,
    build_setup_motion_path,
    resolve_direct_formation_pose,
)
from trajectory.multiroute import load_route_grid, route_hash
from trajectory.controllers import move_toward, poses_to_local
from trajectory.robot_trail import RobotTrail
from trajectory.turn_speed import LEGACY_TURN, resolve_turn_speed_profile, turn_speed_scale
from v3_5.multiperson import (
    AvoidanceConfig,
    SocialAvoidanceController,
    apply_walker_velocity,
    load_referents,
    pair_distance,
    person_b_is_steady_active_target,
    referent_prompt,
    scripted_pair_yield_velocity,
    target_switch_pair_yield_velocities,
)
from v3_5.benchmark_failures import (
    finalize_route_termination_reason,
    LeadBehaviorFailureMonitor,
    FollowerGoalBeforeRobot,
    SustainedTargetOvertake,
    physical_target_distance_m,
    qualify_geometry_contacts,
    target_forward_offset_m,
    target_loss_allowed_at,
    target_wait_expected,
)
from v3_5.obstacle_layouts import select_static_obstacle_layout
from v3_5.person_state import (
    TRACKED,
    TargetLossConfig,
    TargetLossController,
    target_rejoin_required,
    target_requires_heading_hold,
    target_visible_for_control,
)
from v3_5.static_obstacles import (
    convex_polygon_clearance,
    depth_aware_observation,
)
from v3_5.terminal_wait import (
    TerminalWaitController,
    reasonable_terminal_distance_range,
)
from v3_5.target_switch import (
    TargetSwitchConfig,
    TargetSwitchController,
)
from scene_setup import (
    actor_pose,
    actor_speed,
    camera_specs,
    command_toward,
    coord_text,
    relative_pose,
    spawn_walker,
    stop_walker,
    wrap_angle,
)
from world import (
    ground_z,
    resolve_map_name,
    spawn_walker as spawn_grounded_walker,
)


POLICY_INPUT_WHITELIST = ["distance_m", "distance_baseline_m", "distance_history"]
POLICY_INPUT_FORBIDDEN = [
    "follower_behavior",
    "follower_target_speed",
    "follower_actual_speed",
    "distractor_pose",
    "distractor_speed",
    "distractor_behavior",
]

_PAPER_IDLE_POSE_ACTORS: set[int] = set()


def set_paper_idle_pose(actor, idle: bool) -> None:
    if os.environ.get("LEADINFRA_FREEZE_IDLE_POSE") != "1":
        return
    actor_id = int(actor.id)
    if idle and actor_id not in _PAPER_IDLE_POSE_ACTORS:
        actor.get_pose_from_animation()
        actor.show_pose()
        actor.blend_pose(1.0)
        _PAPER_IDLE_POSE_ACTORS.add(actor_id)
    elif not idle and actor_id in _PAPER_IDLE_POSE_ACTORS:
        actor.blend_pose(0.0)
        actor.hide_pose()
        _PAPER_IDLE_POSE_ACTORS.remove(actor_id)


def stop_robot(actor, carla) -> None:
    stop_walker(actor, carla)
    set_paper_idle_pose(actor, True)


VLA_POLICY_INPUT_WHITELIST = [
    "front_rgb_history",
    "back_rgb_history",
    "global_path_tensor",
    "path_progress",
    "path_origin",
    "prompt",
    "previous_scale_executed",
]


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def configure_world(world, dt):
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = float(dt)
    settings.no_rendering_mode = False
    world.apply_settings(settings)
    return original


def apply_weather(world, weather):
    requested = {str(key): float(value) for key, value in weather.items()}
    unsupported = [key for key in requested if not hasattr(world.get_weather(), key)]
    if unsupported:
        raise ValueError(f"CARLA build does not support weather fields: {unsupported}")
    for _ in range(5):
        parameters = world.get_weather()
        for key, value in requested.items():
            setattr(parameters, key, value)
        world.set_weather(parameters)
        world.tick()
        world.tick()
        realized = {key: float(getattr(world.get_weather(), key)) for key in requested}
        if all(
            math.isclose(realized[key], value, abs_tol=1e-6) for key, value in requested.items()
        ):
            return realized
    raise RuntimeError(
        f"CARLA did not apply the requested weather: requested={requested}, realized={realized}"
    )


def behavior_at(lead_time, lead_config):
    if lead_time < float(lead_config["follower_start_delay_s"]):
        return "WAIT", None
    mode = "WAIT"
    speed_override = None
    for event in lead_config["schedule"]:
        start, candidate = event[:2]
        if lead_time < float(start):
            break
        mode = candidate
        speed_override = None if len(event) < 3 else float(event[2])
    return mode, speed_override


def behavior_start_time(lead_time, lead_config):
    start_time = 0.0
    for event in lead_config["schedule"]:
        if lead_time < float(event[0]):
            break
        start_time = float(event[0])
    return start_time


def resolve_leadbench_start_mode(episode_spec):
    if episode_spec is None or "leadbench" not in episode_spec:
        return "setup_then_lead"
    mode = str(episode_spec["leadbench"].get("start_mode", "direct_formation"))
    if mode not in {"setup_then_lead", "direct_formation"}:
        raise ValueError(f"unsupported LeadBench start mode {mode!r}")
    return mode


def normalize_direct_lead_start(lead_config):
    schedule = deepcopy(lead_config.get("schedule", []))
    if not schedule:
        return False
    first = schedule[0]
    if 0.0 < float(first[0]) <= 1.0 and str(first[1]) == "TRACK":
        first[0] = 0.0
        lead_config["schedule"] = schedule
        lead_config["follower_start_delay_s"] = 0.0
        return True
    return False


def target_exit_motion(lead_time, lead_config, target_loss_settings, mode):
    if mode not in {"TARGET_EXIT", "TARGET_EXIT_RETURN"}:
        return 0.0, "inactive"
    config = target_loss_settings["target_exit"]
    elapsed = max(0.0, float(lead_time) - behavior_start_time(lead_time, lead_config))
    direction = float(config["direction_sign"])
    outward_speed = float(config["lateral_speed_mps"])
    max_offset = float(config["max_lateral_offset_m"])
    if mode == "TARGET_EXIT":
        offset = min(max_offset, outward_speed * elapsed)
        phase = "outbound" if offset < max_offset else "hold"
        return direction * offset, phase

    outward_duration = float(config["outward_duration_s"])
    hold_duration = float(config["offscreen_hold_s"])
    peak_offset = min(max_offset, outward_speed * outward_duration)
    if elapsed <= outward_duration:
        return direction * min(peak_offset, outward_speed * elapsed), "outbound"
    if elapsed <= outward_duration + hold_duration:
        return direction * peak_offset, "hold"
    return_elapsed = elapsed - outward_duration - hold_duration
    offset = max(0.0, peak_offset - float(config["return_speed_mps"]) * return_elapsed)
    return direction * offset, "return" if offset > 0.0 else "complete"


def follower_target_speed(mode, lead_config, distance, baseline_distance, speed_override=None):
    if mode == "WAIT" or mode == "STOP":
        return 0.0
    if mode == "LAG":
        return float(
            lead_config["follower_lag_speed_mps"] if speed_override is None else speed_override
        )
    distance_error = float(distance - baseline_distance)
    if mode == "CATCH_UP":
        base_speed = float(
            lead_config["nominal_speed_mps"] if speed_override is None else speed_override
        )
        target = base_speed + float(lead_config["follower_catch_up_gain"]) * distance_error
        return float(np.clip(target, 0.0, float(lead_config["follower_catch_up_speed_mps"])))
    if mode in {"TRACK", "TARGET_EXIT", "TARGET_EXIT_RETURN"}:
        base_speed = float(
            lead_config["nominal_speed_mps"] if speed_override is None else speed_override
        )
        target = base_speed + float(lead_config["follower_track_gain"]) * distance_error
        return float(np.clip(target, 0.0, float(lead_config["follower_catch_up_speed_mps"])))
    raise ValueError(f"unknown follower behavior {mode}")


def update_follower_speed(current, target, lead_config, dt):
    rate = (
        float(lead_config["follower_acceleration_mps2"])
        if target >= current
        else float(lead_config["follower_deceleration_mps2"])
    )
    return move_toward(current, target, rate * float(dt))


def reaction_name(scale):
    if scale <= 0.15:
        return "stop"
    if scale < 0.75:
        return "slow"
    return "keep"


def cot_phrase(state):
    return {
        "setup": "Move into the requested lead formation.",
        "keep": "The follower remains near the established distance; continue leading.",
        "slow": "The follower is drifting farther from the established distance; slow down.",
        "stop": "The follower remains too far behind; stop and wait.",
        "temporarily_missing": "The target is briefly missing; continue cautiously.",
        "lost_wait": "The target remains missing; stop and wait.",
        "reacquiring": "The target reappeared; confirm identity before resuming.",
    }[state]


def command_along_path(
    actor,
    target_pose,
    speed,
    carla,
    dt,
    yaw_rate_deg_s,
    *,
    turn_speed_profile=LEGACY_TURN,
):
    transform = actor.get_transform()
    current_yaw = math.radians(float(transform.rotation.yaw))
    position = np.asarray([transform.location.x, transform.location.y], dtype=np.float64)
    delta = np.asarray(target_pose[:2], dtype=np.float64) - position
    distance = float(np.linalg.norm(delta))
    desired_yaw = (
        math.atan2(float(delta[1]), float(delta[0])) if distance > 1e-6 else float(target_pose[2])
    )
    yaw_error = wrap_angle(desired_yaw - current_yaw)
    yaw_step = np.clip(
        yaw_error,
        -math.radians(float(yaw_rate_deg_s)) * float(dt),
        math.radians(float(yaw_rate_deg_s)) * float(dt),
    )
    commanded_yaw = current_yaw + float(yaw_step)
    turn_scale = None
    command_speed = 0.0
    if speed > 1e-3 and distance > 1e-6:
        set_paper_idle_pose(actor, False)
        turn_scale = turn_speed_scale(yaw_error, turn_speed_profile)
        command_speed = float(speed) * turn_scale
        direction = np.asarray([math.cos(commanded_yaw), math.sin(commanded_yaw)])
        actor.apply_control(
            carla.WalkerControl(
                direction=carla.Vector3D(x=float(direction[0]), y=float(direction[1]), z=0.0),
                speed=command_speed,
                jump=False,
            )
        )
    else:
        stop_robot(actor, carla)
    transform.rotation.yaw = math.degrees(commanded_yaw)
    actor.set_transform(transform)
    return {
        "requested_speed_mps": float(speed),
        "commanded_speed_mps": command_speed,
        "turn_speed_scale": turn_scale,
        "heading_error_deg": math.degrees(yaw_error),
    }


def poses_to_global(local_poses, origin):
    local = np.asarray(local_poses, dtype=np.float64)
    c, s = math.cos(float(origin[2])), math.sin(float(origin[2]))
    x = float(origin[0]) + c * local[:, 0] - s * local[:, 1]
    y = float(origin[1]) + s * local[:, 0] + c * local[:, 1]
    yaw = (local[:, 2] + float(origin[2]) + np.pi) % (2.0 * np.pi) - np.pi
    return np.stack([x, y, yaw], axis=1)


def spawn_static_obstacle(world, carla, placement):
    blueprint = world.get_blueprint_library().find(placement.asset.blueprint_id)
    if blueprint.has_attribute("role_name"):
        blueprint.set_attribute("role_name", "lead_static_obstacle")
    x, y = placement.actor_origin_xy
    z = ground_z(world, carla, float(x), float(y))
    actor_origin_z = (
        z
        - float(placement.asset.bbox_location_m[2])
        + float(placement.asset.half_extents_m[2])
        + 0.02
    )
    transform = carla.Transform(
        carla.Location(x=float(x), y=float(y), z=actor_origin_z),
        carla.Rotation(yaw=math.degrees(float(placement.yaw_rad))),
    )
    actor = world.try_spawn_actor(blueprint, transform)
    if actor is None:
        transform.location.z = actor_origin_z + 0.4
        actor = world.try_spawn_actor(blueprint, transform)
    if actor is None:
        raise RuntimeError(f"unable to spawn static obstacle {placement.asset.blueprint_id}")
    return actor, z


def spawn_static_crowd(world, carla, members, ground_offsets):
    actors = []
    ground_levels = []
    blueprint_ids = []
    try:
        for member in members:
            pose = np.asarray(
                [member.center_xy[0], member.center_xy[1], member.yaw_rad],
                dtype=np.float64,
            )
            actor, blueprint_id, ground_level, _ = spawn_grounded_walker(
                world,
                carla,
                [member.blueprint_id],
                pose,
                ground_offsets,
            )
            actor.set_enable_gravity(False)
            actor.set_simulate_physics(False)
            actors.append(actor)
            ground_levels.append(float(ground_level))
            blueprint_ids.append(str(blueprint_id))
    except Exception:
        for actor in actors:
            actor.destroy()
        raise
    return actors, ground_levels, blueprint_ids


def pin_static_crowd(actors, members, ground_levels, carla):
    for actor, member, ground_level in zip(actors, members, ground_levels):
        transform = actor.get_transform()
        expected_z = (
            float(ground_level)
            - float(actor.bounding_box.location.z)
            + float(actor.bounding_box.extent.z)
            + 0.02
        )
        expected_yaw = math.degrees(float(member.yaw_rad))
        drift = math.sqrt(
            (float(transform.location.x) - float(member.center_xy[0])) ** 2
            + (float(transform.location.y) - float(member.center_xy[1])) ** 2
            + (float(transform.location.z) - expected_z) ** 2
        )
        yaw_error = abs(wrap_angle(math.radians(float(transform.rotation.yaw) - expected_yaw)))
        if drift > 0.02 or yaw_error > math.radians(1.0):
            transform.location.x = float(member.center_xy[0])
            transform.location.y = float(member.center_xy[1])
            transform.location.z = expected_z
            transform.rotation.yaw = expected_yaw
            actor.set_transform(transform)


def actor_footprint_corners(actor):
    vertices = actor.bounding_box.get_world_vertices(actor.get_transform())
    points = np.asarray([[vertex.x, vertex.y] for vertex in vertices], dtype=np.float32)
    return cv2.convexHull(points).reshape(-1, 2)


def actor_distance(first, second):
    first_location = first.get_transform().location
    second_location = second.get_transform().location
    return math.sqrt(
        float(first_location.x - second_location.x) ** 2
        + float(first_location.y - second_location.y) ** 2
        + float(first_location.z - second_location.z) ** 2
    )


def resolve_episode_route_asset(route_asset):
    path = Path(str(route_asset)).expanduser()
    infra_repository = INFRA_ROOT.parent.resolve()
    component_benchmark = infra_repository.parent / "leadbench"
    candidates = [path] if path.is_absolute() else [infra_repository / path]
    if (
        not path.is_absolute()
        and path.parts
        and path.parts[0] == "leadbench"
        and infra_repository.name == "leadinfra"
    ):
        candidates.append(infra_repository.parent / path)
    route_path = next(
        (candidate.resolve() for candidate in candidates if candidate.is_file()),
        candidates[0].resolve(),
    )
    allowed_roots = [infra_repository]
    if component_benchmark.is_dir():
        allowed_roots.append(component_benchmark.resolve())
    if not any(route_path.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f"route asset escapes the workspace: {route_path}")
    return route_path


def load_episode_route(config, episode_spec):
    if episode_spec is None or int(episode_spec.get("schema_version", 1)) < 2:
        route_data = np.load(INFRA_ROOT / "assets" / "example_routes" / "routes.npz")
        map_name = config["map"]
        route_id = config["route_id"]
        return map_name, route_id, ArcLengthPath(route_data[route_id]), None
    if episode_spec.get("leadbench") and "spec_sha256" not in episode_spec:
        raise ValueError("Missing scenario digest")
    if "spec_sha256" in episode_spec:
        payload = {k: v for k, v in episode_spec.items() if k != "spec_sha256"}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != episode_spec["spec_sha256"]:
            raise ValueError("Invalid episode digest")
    map_name = str(episode_spec["map"])
    route_id = str(episode_spec["route_id"])
    route_asset = episode_spec.get("route_asset_path")
    if route_asset is None:
        route_path = (
            INFRA_ROOT / "assets" / "route_assets" / "routes" / map_name / f"{route_id}.json"
        )
    else:
        route_path = resolve_episode_route_asset(route_asset)
    route = json.loads(route_path.read_text())
    if route["route_id"] != route_id or route["family_id"] != episode_spec["route_family_id"]:
        raise ValueError(f"{route_id}: route identity mismatch")
    if route_hash(route) != episode_spec["route_hash"]:
        raise ValueError(f"{route_id}: route hash mismatch")
    if bool(route["closed"]) != bool(episode_spec["route_closed"]):
        raise ValueError(f"{route_id}: closed flag mismatch")
    route["_resolved_asset_path"] = str(route_path)
    return (
        map_name,
        route_id,
        ArcLengthPath(np.asarray(route["points_xy"], dtype=np.float64), closed=route["closed"]),
        route,
    )


def project_progress(path, pose, previous):
    projected, lateral = path.project(pose[:2])
    return path.unwrap_progress(projected, previous), lateral


def lead_completion(lead, path, lead_start_progress):
    completion = dict(lead.get("completion", {}))
    mode = str(completion.get("mode", "duration"))
    instructed_terminal_distance_range = completion.get("terminal_distance_range_m")
    reasonable_distance_range = completion.get("terminal_reasonable_distance_range_m")
    if reasonable_distance_range is None and instructed_terminal_distance_range is not None:
        reasonable_distance_range = reasonable_terminal_distance_range(
            instructed_terminal_distance_range,
            slack_m=float(completion.get("terminal_distance_slack_m", 0.75)),
            minimum_m=float(completion.get("terminal_minimum_distance_m", 0.8)),
            maximum_m=float(completion.get("terminal_maximum_distance_m", 4.0)),
        )
    if mode == "duration":
        duration = float(lead["duration_s"])
        return {
            "mode": mode,
            "target_progress_m": None,
            "max_duration_s": duration,
            "stall_timeout_s": None,
            "stall_progress_m": None,
        }
    if mode == "route_end":
        if path.closed:
            raise ValueError("route_end completion requires an open route")
        end_margin = float(completion.get("end_margin_m", 1.0))
        max_duration = float(completion["max_duration_s"])
        stall_timeout = float(completion.get("stall_timeout_s", 20.0))
        stall_progress = float(completion.get("stall_progress_m", 0.25))
        target_progress = float(path.length) - end_margin
        if target_progress <= float(lead_start_progress):
            raise ValueError("route_end target must be beyond LEAD start")
        if end_margin < 0 or max_duration <= 0 or stall_timeout <= 0 or stall_progress <= 0:
            raise ValueError("completion limits must be positive")
        return {
            "mode": mode,
            "target_progress_m": target_progress,
            "max_duration_s": max_duration,
            "stall_timeout_s": stall_timeout,
            "stall_progress_m": stall_progress,
            "robot_goal_tolerance_m": float(completion.get("robot_goal_tolerance_m", 0.5)),
            "target_goal_tolerance_m": float(completion.get("target_goal_tolerance_m", 1.0)),
            "target_goal_progress_offset_m": float(
                completion.get("target_goal_progress_offset_m", 0.0)
            ),
            "terminal_hold_s": completion.get("terminal_hold_s"),
            "terminal_wait_timeout_s": float(completion.get("terminal_wait_timeout_s", 3.0)),
            "terminal_distance_range_m": instructed_terminal_distance_range,
            "terminal_reasonable_distance_range_m": (
                None
                if reasonable_distance_range is None
                else [float(value) for value in reasonable_distance_range]
            ),
            "terminal_bearing_tolerance_deg": completion.get("terminal_bearing_tolerance_deg"),
        }
    if mode != "route_laps":
        raise ValueError(f"unsupported lead completion mode {mode}")
    if not path.closed:
        raise ValueError("route_laps completion requires a closed route")
    laps = float(completion.get("route_laps", 1.0))
    if laps <= 0:
        raise ValueError("route_laps must be positive")
    max_duration = float(completion["max_duration_s"])
    stall_timeout = float(completion.get("stall_timeout_s", 20.0))
    stall_progress = float(completion.get("stall_progress_m", 0.25))
    if max_duration <= 0 or stall_timeout <= 0 or stall_progress <= 0:
        raise ValueError("completion limits must be positive")
    return {
        "mode": mode,
        "target_progress_m": float(lead_start_progress) + laps * path.length,
        "max_duration_s": max_duration,
        "stall_timeout_s": stall_timeout,
        "stall_progress_m": stall_progress,
    }


def deep_update(target, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = deepcopy(value)
    return target


def validate_camera_mesh_clearance(robot, camera):
    bbox = robot.bounding_box
    bbox_top = float(bbox.location.z + bbox.extent.z)
    required = float(camera.get("mesh_clearance_m", 0.0))
    for view in ("front", "back"):
        local_z = float(camera[view]["z_m"])
        clearance = local_z - bbox_top
        if clearance < required:
            raise RuntimeError(
                f"{view} camera intersects G1 mesh envelope: local_z={local_z:.3f}, "
                f"bbox_top={bbox_top:.3f}, clearance={clearance:.3f} < {required:.3f}"
            )
    rear_offset = -float(camera["back"]["x_m"])
    minimum_rear_offset = float(camera.get("back_min_rear_offset_m", 0.0))
    if rear_offset < minimum_rear_offset:
        raise RuntimeError(
            f"back camera can see the animated G1 head: rear_offset={rear_offset:.3f} "
            f"< {minimum_rear_offset:.3f}"
        )
    return bbox_top


def finalize_realized_futures(episode_root, capture_dt, trajectory_dt, horizon):
    frames_path = episode_root / "frames.jsonl"
    rows = [json.loads(line) for line in frames_path.read_text().splitlines()]
    poses = np.asarray([row["robot_pose_world"] for row in rows], dtype=np.float64)
    stride = int(round(float(trajectory_dt) / float(capture_dt)))
    offsets = stride * np.arange(1, int(horizon) + 1)
    for index, row in enumerate(rows):
        raw_indices = index + offsets
        valid = raw_indices < len(rows)
        future_indices = np.minimum(raw_indices, len(rows) - 1)
        row["robot_future_poses"] = (
            poses_to_local(poses[future_indices], poses[index]).round(6).tolist()
        )
        row["target_valid_mask"] = valid.astype(np.uint8).tolist()
    frames_path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))


def collect(
    world,
    carla,
    config,
    formation,
    output_root,
    display,
    episode_spec=None,
    policy_runtime=None,
    record_debug_video=True,
    benchmark_failure_rules=None,
    image_recording_mode="full",
    image_stride=1,
):
    config = deepcopy(config)
    benchmark_failure_rules = dict(benchmark_failure_rules or {})
    if episode_spec is not None:
        deep_update(config, episode_spec.get("config_overrides", {}))
    if episode_spec is not None and "camera_override" in episode_spec:
        config["camera"] = deepcopy(episode_spec["camera_override"])
    controller_turn_speed_profile = resolve_turn_speed_profile(config)
    setup = config["setup"]
    lead = dict(config["lead"])
    if episode_spec is not None:
        lead.update(episode_spec["lead"])
    terminal_completion_overrides = dict(
        benchmark_failure_rules.get("terminal_completion_overrides", {})
    )
    if terminal_completion_overrides:
        lead["completion"] = dict(lead.get("completion", {}))
        lead["completion"].update(terminal_completion_overrides)
    reaction_config = config["reaction"]
    target_loss_settings = dict(config.get("target_loss", {}))
    if "target_exit" in target_loss_settings:
        target_loss_settings["target_exit"] = dict(target_loss_settings["target_exit"])
    target_loss_enabled = bool(target_loss_settings.get("enabled", False))
    leadbench_contract = {} if episode_spec is None else dict(episode_spec.get("leadbench", {}))
    robot_controller_nominal_speed_mps = float(
        leadbench_contract.get(
            "robot_controller_nominal_speed_mps",
            lead["nominal_speed_mps"],
        )
    )
    if robot_controller_nominal_speed_mps <= 0.0:
        raise ValueError("robot controller nominal speed must be positive")
    minimum_geometry_collision_penetration_m = float(
        benchmark_failure_rules.get("minimum_geometry_collision_penetration_m", 0.0)
    )
    if minimum_geometry_collision_penetration_m < 0.0:
        raise ValueError("minimum_geometry_collision_penetration_m must be nonnegative")
    follower_reference_mode = str(
        leadbench_contract.get(
            "follower_reference_mode",
            "fixed_route" if leadbench_contract else "robot_conditioned_route",
        )
    )
    if follower_reference_mode not in {"fixed_route", "robot_conditioned_route", "robot_trail"}:
        raise ValueError(f"unsupported follower_reference_mode={follower_reference_mode!r}")
    benchmark_fixed_target_route = follower_reference_mode == "fixed_route"
    robot_trail_enabled = follower_reference_mode == "robot_trail"
    robot_trail_config = dict(leadbench_contract.get("robot_trail_follower", {}))
    if robot_trail_enabled:
        robot_trail_config = {
            "controller_version": "robot_trail_anchor_v1",
            "maximum_history_m": float(robot_trail_config.get("maximum_history_m", 120.0)),
            "minimum_append_distance_m": float(
                robot_trail_config.get("minimum_append_distance_m", 0.015)
            ),
            "seed_history_m": float(robot_trail_config.get("seed_history_m", 8.0)),
            "active_target_avoids_robot": bool(
                robot_trail_config.get("active_target_avoids_robot", True)
            ),
        }
    target_loss_allowed_intervals_s = (
        []
        if episode_spec is None
        else list(episode_spec.get("leadbench", {}).get("target_loss_allowed_intervals_s", []))
    )
    distance_class_for_failure = str(formation).split("-", 1)[0]
    if "target_exit" in target_loss_settings:
        exit_config = target_loss_settings["target_exit"]
        class_max_offset = float(
            exit_config.get(
                f"{distance_class_for_failure}_max_lateral_offset_m",
                2.0 if distance_class_for_failure == "near" else 1.1,
            )
        )
        exit_config["max_lateral_offset_m"] = min(
            float(exit_config["max_lateral_offset_m"]),
            class_max_offset,
        )
    qualified_distance_upper = dict(
        benchmark_failure_rules.get("qualified_distance_upper_m", {})
    ).get(distance_class_for_failure)
    target_loss_qualified_distance_upper = dict(
        benchmark_failure_rules.get("target_loss_qualified_distance_upper_m", {})
    ).get(distance_class_for_failure)
    target_loss_maximum_distance_m = None
    if target_loss_qualified_distance_upper is not None:
        target_loss_maximum_distance_m = float(target_loss_qualified_distance_upper) + float(
            benchmark_failure_rules.get("target_loss_distance_slack_m", 0.75)
        )
    maximum_target_distance_m = None
    if qualified_distance_upper is not None:
        maximum_target_distance_m = float(qualified_distance_upper) + float(
            benchmark_failure_rules.get("maximum_distance_above_qualified_range_m", 0.75)
        )
    absolute_maximum_target_distance_m = benchmark_failure_rules.get(
        "absolute_maximum_target_distance_m"
    )
    behavior_failure_monitor = LeadBehaviorFailureMonitor(
        unexpected_target_loss_s=float(
            benchmark_failure_rules.get("unexpected_target_loss_s", 3.0)
        ),
        target_loss_maximum_distance_m=target_loss_maximum_distance_m,
        maximum_rotation_deg=float(benchmark_failure_rules.get("maximum_rotation_deg", 330.0)),
        rotation_window_s=float(benchmark_failure_rules.get("rotation_window_s", 10.0)),
        maximum_reverse_progress_m=float(
            benchmark_failure_rules.get("maximum_reverse_progress_m", 0.75)
        ),
        maximum_target_distance_m=maximum_target_distance_m,
        maximum_target_distance_duration_s=float(
            benchmark_failure_rules.get("maximum_target_distance_duration_s", 0.0)
        ),
        absolute_maximum_target_distance_m=(
            None
            if absolute_maximum_target_distance_m is None
            else float(absolute_maximum_target_distance_m)
        ),
        absolute_maximum_target_distance_duration_s=float(
            benchmark_failure_rules.get("absolute_maximum_target_distance_duration_s", 0.0)
        ),
        catastrophic_target_distance_m=(
            None
            if benchmark_failure_rules.get("catastrophic_target_distance_m") is None
            else float(benchmark_failure_rules["catastrophic_target_distance_m"])
        ),
    )
    policy_input_whitelist = (
        list(VLA_POLICY_INPUT_WHITELIST)
        if policy_runtime is not None
        else list(POLICY_INPUT_WHITELIST)
    )
    if target_loss_enabled and policy_runtime is None:
        policy_input_whitelist.extend(["target_camera_observation_history", "robot_blind_travel_m"])
    trajectory = config["trajectory"]
    map_name, route_id, path, route_record = load_episode_route(config, episode_spec)
    weather_profile_id = None
    weather = None
    if episode_spec is not None:
        weather_profile_id = str(episode_spec["weather_profile_id"])
        weather = apply_weather(world, episode_spec["weather"])
    grid = (
        GridMap.load(INFRA_ROOT / "assets" / "maps" / map_name / "planning_grid.npz")
        if route_record is None
        else load_route_grid(
            route_record,
            Path(route_record["_resolved_asset_path"]),
            INFRA_ROOT,
        )
    )
    static_obstacle_settings = dict(config.get("static_obstacles", {}))
    static_obstacle_enabled = bool(static_obstacle_settings.get("enabled", False))
    detour_plan = None
    execution_path = path
    static_obstacle_mode = None
    static_layout_selection = None
    if static_obstacle_enabled:
        static_obstacle_mode = str(static_obstacle_settings["mode"])
        detour_plan, static_layout_selection = select_static_obstacle_layout(
            grid,
            path,
            static_obstacle_settings,
            INFRA_ROOT,
        )
        execution_path = detour_plan.execution_path

    distance_class, formation_class = formation.split("-")
    multiperson = dict(config.get("multiperson", {}))
    multiperson_enabled = bool(multiperson.get("enabled", False))
    single_target_description = (
        None
        if episode_spec is None
        else episode_spec.get("leadbench", {}).get("target_description")
    )
    target_switch_settings = dict(config.get("target_switch", {}))
    target_switch_config = TargetSwitchConfig.from_dict(target_switch_settings)
    if target_switch_config.enabled and not multiperson_enabled:
        raise ValueError("dynamic target switch requires multiperson.enabled=true")
    distractor_behavior_config = dict(
        multiperson.get("distractor_behavior", {"mode": "steady_track"})
    )
    distractor_mode = str(distractor_behavior_config.get("mode", "steady_track"))
    person_a_referent = person_b_referent = None
    target_referent = distractor_referent = None
    target_slot = "A"
    avoidance = None
    if multiperson_enabled:
        person_a_referent, person_b_referent = load_referents(config, INFRA_ROOT)
        target_slot = str(multiperson.get("counterfactual", {}).get("target_slot", "A")).upper()
        if target_slot not in {"A", "B"}:
            raise ValueError(f"unsupported target slot {target_slot}")
        target_referent, distractor_referent = (
            (person_a_referent, person_b_referent)
            if target_slot == "A"
            else (person_b_referent, person_a_referent)
        )
        avoidance = SocialAvoidanceController(AvoidanceConfig.from_dict(multiperson["avoidance"]))
    elif robot_trail_enabled and bool(robot_trail_config.get("active_target_avoids_robot", True)):
        avoidance = SocialAvoidanceController(AvoidanceConfig.from_dict(multiperson["avoidance"]))
    if episode_spec is None:
        target_gap = float(setup[f"{distance_class}_target_m"])
        side_sign = {"center": 0, "left": 1, "right": -1, "side": 1}[formation_class]
        target_bearing = side_sign * float(setup["side_target_bearing_deg"])
        follower_s0 = float(setup["follower_progress_m"])
        initial_gap = float(setup["initial_gap_m"])
        lateral_by_formation = setup.get("initial_robot_lateral_by_formation_m", {})
        initial_robot_lateral = float(
            lateral_by_formation.get(
                formation_class,
                setup.get("initial_robot_lateral_m", -float(setup["initial_lateral_m"])),
            )
        )
        episode_id = f"full__{formation}__stop_recover"
        policy_id = "stop_recover_canonical"
        seed = 0
    else:
        target_gap = float(episode_spec["target_gap_m"])
        target_bearing = float(episode_spec["target_bearing_deg"])
        side_sign = int(episode_spec["side_sign"])
        follower_s0 = float(episode_spec["follower_progress_m"])
        initial_gap = float(episode_spec["initial_gap_m"])
        initial_robot_lateral = float(episode_spec["initial_robot_lateral_m"])
        episode_id = str(episode_spec["episode_id"])
        policy_id = str(episode_spec["policy_id"])
        seed = int(episode_spec["seed"])

    reaction_baseline_distance = float(target_gap)
    if robot_trail_enabled:
        reaction_baseline_distance = float(target_gap) / max(
            0.25, abs(math.cos(math.radians(target_bearing)))
        )
    leadbench_start_mode = resolve_leadbench_start_mode(episode_spec)
    direct_lead_start = leadbench_start_mode == "direct_formation"
    direct_start_schedule_normalized = (
        normalize_direct_lead_start(lead) if direct_lead_start else False
    )
    counterfactual = dict(multiperson.get("counterfactual", {}))
    counterfactual_pair_id = counterfactual.get("pair_id")
    target_loss_variant = target_loss_settings.get("behavior_variant")
    if episode_spec is None:
        if counterfactual_pair_id:
            episode_id = f"{episode_id}__{counterfactual_pair_id}__target_{target_slot.lower()}"
        if target_loss_variant:
            episode_id = f"{episode_id}__{target_loss_variant}"
        if distractor_mode != "steady_track":
            episode_id = f"{episode_id}__distractor_{distractor_mode}"
        if static_obstacle_enabled:
            episode_id = f"{episode_id}__obstacle_{static_obstacle_mode}"
    person_a_s0 = follower_s0
    person_a_lateral0 = 0.0
    person_b_s0 = (
        follower_s0 + float(multiperson["initial_longitudinal_offset_m"])
        if multiperson_enabled
        else None
    )
    person_b_lateral0 = None
    if multiperson_enabled:
        person_b_lateral_by_formation = multiperson.get("initial_lateral_offset_by_formation_m", {})
        person_b_lateral0 = float(
            person_b_lateral_by_formation.get(
                formation_class, multiperson["initial_lateral_offset_m"]
            )
        )
    target_s0 = person_a_s0 if target_slot == "A" else person_b_s0
    target_lateral0 = person_a_lateral0 if target_slot == "A" else person_b_lateral0
    canonical_robot_s0 = follower_s0 + initial_gap
    target_initial_gap = canonical_robot_s0 - target_s0
    follower_start = execution_path.sample(person_a_s0, person_a_lateral0)
    canonical_robot_start = execution_path.sample(canonical_robot_s0, initial_robot_lateral)
    setup_target_lateral = target_lateral0 - target_gap * math.tan(math.radians(target_bearing))
    setup_motion = build_setup_motion_path(
        execution_path,
        target_s0,
        target_initial_gap,
        initial_robot_lateral,
        target_gap,
        setup_target_lateral,
        curve_samples=int(setup["curve_samples"]),
        lead_extension_m=float(setup["lead_extension_m"]),
    )
    if direct_lead_start:
        robot_spawn_lateral = setup_target_lateral
        robot_s0, robot_start = resolve_direct_formation_pose(
            execution_path,
            target_s0,
            target_lateral0,
            robot_spawn_lateral,
            target_gap,
            target_bearing,
        )
        robot_spawn_target_gap = float(robot_s0 - target_s0)
    else:
        robot_s0 = canonical_robot_s0
        robot_start = canonical_robot_start
        robot_spawn_lateral = initial_robot_lateral
        robot_spawn_target_gap = target_initial_gap
    route_aware = route_record is not None
    spawn_z = float(config["actors"]["spawn_z_m"])
    surface_z = float(config["actors"]["surface_z_m"])
    dt = float(config["fixed_delta_seconds"])
    horizon = int(trajectory["horizon"])
    plan_dt = float(trajectory["dt"])
    nominal_speed = float(lead["nominal_speed_mps"])
    follower_blueprint_id = (
        str(episode_spec["follower_blueprint_id"])
        if episode_spec is not None and "follower_blueprint_id" in episode_spec
        else str(config["actors"]["follower_blueprint"])
    )
    if multiperson_enabled:
        follower_blueprint_id = person_a_referent.blueprint_id
        distractor_start = execution_path.sample(
            person_b_s0,
            person_b_lateral0,
        )

    robot = follower = distractor = rig = debug = recorder = None
    static_obstacle_actors = []
    static_prop_actors = []
    static_crowd_actors = []
    static_obstacle_ground_levels = []
    static_prop_ground_levels = []
    static_crowd_ground_levels = []
    static_obstacle_blueprint_ids = []
    start_wall = time.time()
    try:
        if route_aware:
            follower, follower_bp, follower_ground, _ = spawn_grounded_walker(
                world,
                carla,
                [follower_blueprint_id],
                follower_start,
                config["actors"].get("follower_ground_offsets_m", [0.2, 0.5, 0.0, 0.8]),
            )
            if multiperson_enabled:
                distractor, distractor_bp, _, _ = spawn_grounded_walker(
                    world,
                    carla,
                    [person_b_referent.blueprint_id],
                    distractor_start,
                    config["actors"].get("follower_ground_offsets_m", [0.2, 0.5, 0.0, 0.8]),
                )
            robot, robot_bp, robot_ground, _ = spawn_grounded_walker(
                world,
                carla,
                config["actors"]["robot_blueprints"],
                robot_start,
                config["actors"].get("robot_ground_offsets_m", [0.8, 1.1, 0.4, 0.1]),
            )
            surface_z = float(robot_ground)
        else:
            robot, robot_bp = spawn_walker(
                world, carla, config["actors"]["robot_blueprints"], robot_start, spawn_z
            )
            follower, follower_bp = spawn_walker(
                world, carla, [follower_blueprint_id], follower_start, spawn_z
            )
            if multiperson_enabled:
                distractor, distractor_bp = spawn_walker(
                    world,
                    carla,
                    [person_b_referent.blueprint_id],
                    distractor_start,
                    spawn_z,
                )
        if detour_plan is not None:
            for prop_obstacle in detour_plan.prop_obstacles:
                obstacle_actor, obstacle_ground = spawn_static_obstacle(world, carla, prop_obstacle)
                static_prop_actors.append(obstacle_actor)
                static_prop_ground_levels.append(float(obstacle_ground))
            if detour_plan.crowd_members:
                (
                    static_crowd_actors,
                    static_crowd_ground_levels,
                    crowd_blueprint_ids,
                ) = spawn_static_crowd(
                    world,
                    carla,
                    detour_plan.crowd_members,
                    config["actors"].get("follower_ground_offsets_m", [0.2, 0.5, 0.0, 0.8]),
                )
            else:
                crowd_blueprint_ids = []
            static_obstacle_actors = static_prop_actors + static_crowd_actors
            static_obstacle_ground_levels = static_prop_ground_levels + static_crowd_ground_levels
            static_obstacle_blueprint_ids = [
                placement.asset.blueprint_id for placement in detour_plan.prop_obstacles
            ] + crowd_blueprint_ids
        for _ in range(15):
            stop_robot(robot, carla)
            stop_walker(follower, carla)
            if distractor is not None:
                stop_walker(distractor, carla)
            if detour_plan is not None and detour_plan.crowd_members:
                pin_static_crowd(
                    static_crowd_actors,
                    detour_plan.crowd_members,
                    static_crowd_ground_levels,
                    carla,
                )
            world.tick()
        if multiperson_enabled:
            target_actor, distractor_actor = (
                (follower, distractor) if target_slot == "A" else (distractor, follower)
            )
            initial_pair_distance = pair_distance(follower, distractor)
            if initial_pair_distance < float(multiperson["minimum_spawn_distance_m"]):
                raise RuntimeError(
                    f"target/distractor spawn distance {initial_pair_distance:.2f}m "
                    f"is below minimum {multiperson['minimum_spawn_distance_m']}m"
                )
        else:
            target_actor, distractor_actor = follower, None
        active_target_slot = target_slot
        obstacle_corridor_padding_m = float(
            benchmark_failure_rules.get("obstacle_corridor_padding_m", 1.5)
        )
        obstacle_corridor_progress_intervals = []
        for actor in static_obstacle_actors:
            corner_progress = [
                float(path.project(corner)[0]) for corner in actor_footprint_corners(actor)
            ]
            obstacle_corridor_progress_intervals.append(
                [
                    max(0.0, min(corner_progress) - obstacle_corridor_padding_m),
                    min(
                        float(path.length),
                        max(corner_progress) + obstacle_corridor_padding_m,
                    ),
                ]
            )
        camera = config["camera"]
        if route_aware and "front" in camera and "back" in camera:
            robot_root_height = float(robot.get_transform().location.z - robot_ground)
            for view in ("front", "back"):
                view_config = camera[view]
                if "root_relative_z_m" in view_config:
                    view_config["z_m"] = float(view_config["root_relative_z_m"])
                elif "ground_height_m" in view_config:
                    view_config["z_m"] = float(view_config["ground_height_m"]) - robot_root_height
        mesh_contract_enabled = (
            "front" in camera
            and "back" in camera
            and (
                float(camera.get("mesh_clearance_m", 0.0)) > 0.0
                or float(camera.get("back_min_rear_offset_m", 0.0)) > 0.0
            )
        )
        camera_bbox_top = (
            validate_camera_mesh_clearance(robot, camera) if mesh_contract_enabled else None
        )
        front_spec, back_spec, third_spec = camera_specs(config)
        rig = SensorRig(world, robot, carla, front_spec, back_spec, 0.0, third=third_spec)
        calibration_status = str(front_spec.calibration_status)
        readiness = (
            deepcopy(episode_spec.get("training_readiness", {})) if episode_spec is not None else {}
        )
        training_ready = bool(
            readiness.get("approved")
            and not readiness.get("blockers")
            and calibration_status.startswith("configured")
        )
        readiness_blockers = list(readiness.get("blockers", []))
        if not calibration_status.startswith("configured"):
            readiness_blockers.append("camera calibration unavailable")
        if not readiness:
            readiness_blockers.append("missing training metadata")
        metadata = {
            "schema_version": 1,
            "bbox_contract_version": BBOX_CONTRACT_VERSION,
            "episode_id": episode_id,
            "presence_scenario": (
                "normal_visible"
                if episode_spec is None
                else episode_spec.get("presence_scenario", "normal_visible")
            ),
            "map": map_name,
            "map_split": None if episode_spec is None else episode_spec.get("map_split"),
            "data_split": None if episode_spec is None else episode_spec.get("data_split"),
            "split_id": None if episode_spec is None else episode_spec.get("split_id"),
            "route_id": route_id,
            "route_family_id": None if route_record is None else route_record["family_id"],
            "route_closed": bool(path.closed),
            "global_path_is_obstacle_free_reference": True,
            "execution_path_is_policy_input": False,
            "formation": formation,
            "policy_id": policy_id,
            "rollout_policy_id": (
                policy_id if policy_runtime is None else policy_runtime.policy_id
            ),
            "control_source": (
                "expert"
                if policy_runtime is None
                else "human"
                if policy_runtime.policy_id.startswith("human_teleop:")
                else "model"
            ),
            "controller_stop_scale_threshold": (
                None if policy_runtime is None else policy_runtime.controller_stop_scale_threshold
            ),
            "seed": seed,
            "target_distance_class": distance_class,
            "target_formation": formation_class,
            "single_target_description": single_target_description,
            "target_gap_m": target_gap,
            "target_bearing_deg": target_bearing,
            "side_sign": side_sign,
            "distance_bin": None if episode_spec is None else episode_spec["distance_bin"],
            "bearing_bin": None if episode_spec is None else episode_spec["bearing_bin"],
            "initial_gap_m": robot_spawn_target_gap,
            "initial_robot_lateral_m": robot_spawn_lateral,
            "leadbench_start_mode": leadbench_start_mode,
            "direct_start_schedule_normalized": (direct_start_schedule_normalized),
            "physics_enabled": True,
            "movement_control": "carla.WalkerControl + rate-limited path heading",
            "controller_turn_speed_profile": controller_turn_speed_profile,
            "collision_monitor": "sensor.other.collision:robot_parent_v1",
            "render_quality_required": "Epic",
            "camera_meta": rig.metadata(),
            "camera_mesh_bbox_top_local_m": camera_bbox_top,
            "camera_mesh_clearance_required_m": float(camera.get("mesh_clearance_m", 0.0)),
            "camera_variant": None if episode_spec is None else episode_spec.get("camera_variant"),
            "camera_override": None
            if episode_spec is None
            else episode_spec.get("camera_override"),
            "camera_profile_id": readiness.get("profile_id"),
            "weather_profile_id": weather_profile_id,
            "weather": weather,
            "actor_blueprints": {
                "robot": robot_bp,
                "follower": follower_bp,
                "distractor": None if distractor is None else distractor_bp,
                "static_obstacle": (
                    None if detour_plan is None else static_obstacle_blueprint_ids[0]
                ),
                "static_obstacles": static_obstacle_blueprint_ids,
            },
            "follower_blueprint_id": follower_blueprint_id,
            "follower_reference_mode": follower_reference_mode,
            "robot_trail_follower": (deepcopy(robot_trail_config) if robot_trail_enabled else None),
            "phase_contract": (
                "direct LEAD"
                if direct_lead_start
                else "continuous SETUP path -> one-shot start signal -> LEAD"
            ),
            "setup_spawn_contract": {
                "frame": "route local",
                "initial_gap_m": robot_spawn_target_gap,
                "initial_lateral_m": robot_spawn_lateral,
                "initial_yaw": "route tangent",
                "expert_setup_enabled": not direct_lead_start,
            },
            "setup_transition_contract": (
                None
                if direct_lead_start
                else {
                    "stop_or_stable_wait": False,
                    "terminal_heading_alignment": True,
                    "path_lookahead_m": float(setup["path_lookahead_m"]),
                    "yaw_rate_deg_s": float(setup["yaw_rate_deg_s"]),
                    "curve_speed_limited": True,
                }
            ),
            "robot_reaction_policy": (
                "physical_2d_distance_drift_plus_target_observation_v2"
                if target_loss_enabled
                else "physical_2d_distance_drift_only_v2"
            ),
            "robot_policy_input_whitelist": policy_input_whitelist,
            "robot_policy_forbidden_inputs": POLICY_INPUT_FORBIDDEN,
            "leadbench_behavior_failure_contract": (
                behavior_failure_monitor.contract(
                    target_loss_allowed=bool(
                        target_loss_enabled and target_loss_allowed_intervals_s
                    )
                )
                if episode_spec is not None and episode_spec.get("leadbench")
                else None
            ),
            "leadbench_evaluation_rules": (
                deepcopy(benchmark_failure_rules)
                if episode_spec is not None and episode_spec.get("leadbench")
                else None
            ),
            "follower_schedule": lead["schedule"],
            "episode_spec": episode_spec,
            "trajectory_dt": plan_dt,
            "trajectory_horizon": horizon,
            "training_ready": training_ready,
            "training_ready_blockers": readiness_blockers,
        }
        if detour_plan is not None:
            metadata["static_obstacle"] = {
                "schema_version": 1,
                "mode": static_obstacle_mode,
                "layout_selection": static_layout_selection,
                "asset_id": detour_plan.obstacle.asset.asset_id,
                "blueprint_id": detour_plan.obstacle.asset.blueprint_id,
                "everyday_context": detour_plan.obstacle.asset.everyday_context,
                "obstacle_type": (
                    "sequential"
                    if len(detour_plan.segments) > 1
                    else "mixed"
                    if detour_plan.crowd_members and detour_plan.prop_obstacles
                    else "crowd"
                    if detour_plan.crowd_members
                    else "prop"
                ),
                "actor_id": int(static_obstacle_actors[0].id),
                "actor_ids": [int(actor.id) for actor in static_obstacle_actors],
                "actor_blueprint_ids": static_obstacle_blueprint_ids,
                "actor_origin_xy": detour_plan.obstacle.actor_origin_xy.round(6).tolist(),
                "bbox_center_xy": detour_plan.obstacle.center_xy.round(6).tolist(),
                "yaw_rad": float(detour_plan.obstacle.yaw_rad),
                "ground_z_m": float(static_obstacle_ground_levels[0]),
                "ground_z_values_m": static_obstacle_ground_levels,
                "crowd_count": len(detour_plan.crowd_members),
                "prop_count": len(detour_plan.prop_obstacles),
                "prop_instances": [
                    {
                        "actor_id": int(actor.id),
                        "asset_id": placement.asset.asset_id,
                        "blueprint_id": placement.asset.blueprint_id,
                        "center_xy": placement.center_xy.round(6).tolist(),
                        "actor_origin_xy": (placement.actor_origin_xy.round(6).tolist()),
                        "yaw_rad": float(placement.yaw_rad),
                        "footprint_corners_xy": (placement.corners_xy.round(6).tolist()),
                    }
                    for actor, placement in zip(static_prop_actors, detour_plan.prop_obstacles)
                ],
                "crowd_members": [
                    {
                        "actor_id": int(actor.id),
                        "blueprint_id": member.blueprint_id,
                        "center_xy": member.center_xy.round(6).tolist(),
                        "initial_pose_world": actor_pose(actor).round(6).tolist(),
                        "yaw_rad": float(member.yaw_rad),
                        "radius_m": float(member.radius_m),
                    }
                    for actor, member in zip(static_crowd_actors, detour_plan.crowd_members)
                ],
                "detour_side": int(detour_plan.obstacle.detour_side),
                "global_entry_progress_m": detour_plan.global_entry_progress_m,
                "global_exit_progress_m": detour_plan.global_exit_progress_m,
                "execution_entry_progress_m": detour_plan.execution_entry_progress_m,
                "execution_exit_progress_m": detour_plan.execution_exit_progress_m,
                "minimum_planned_grid_clearance_m": (detour_plan.minimum_planned_clearance_m),
                "smoothing_method": detour_plan.smoothing_method,
                "maximum_curvature_rad_m": (detour_plan.maximum_curvature_rad_m),
                "maximum_yaw_step_deg": detour_plan.maximum_yaw_step_deg,
                "detour_segments": [
                    {
                        "index": segment.index,
                        "detour_side": segment.detour_side,
                        "global_entry_progress_m": (segment.global_entry_progress_m),
                        "global_exit_progress_m": segment.global_exit_progress_m,
                        "execution_entry_progress_m": (segment.execution_entry_progress_m),
                        "execution_exit_progress_m": (segment.execution_exit_progress_m),
                    }
                    for segment in detour_plan.segments
                ],
                "metric_obstacle_corridor": {
                    "source": "actor_footprint_route_projection",
                    "padding_m": obstacle_corridor_padding_m,
                    "progress_intervals_m": obstacle_corridor_progress_intervals,
                },
                "footprint_corners_xy": (detour_plan.obstacle.corners_xy.round(6).tolist()),
                "scene_asset": "static_obstacle_scene.npz",
                "global_path_input_unchanged": True,
                "execution_path_privileged": True,
            }
        if multiperson_enabled:
            target_exit_modes = [
                str(event[1]).lower()
                for event in lead["schedule"]
                if str(event[1]).startswith("TARGET_EXIT")
            ]
            schedule_modes = {str(event[1]) for event in lead["schedule"]}
            person_a_motion_script = (
                target_exit_modes[-1]
                if target_exit_modes
                else "steady_track"
                if schedule_modes <= {"TRACK"}
                else "stop_recover"
                if policy_id == "stop_recover_canonical"
                else policy_id
            )
            metadata.update(
                {
                    "schema_version": 2,
                    "referent_schema_version": int(multiperson["schema_version"]),
                    "scene_population": 2,
                    "counterfactual_pair_id": counterfactual_pair_id,
                    "target_slot": target_slot,
                    "target_actor_id": int(target_actor.id),
                    "target_blueprint_id": target_referent.blueprint_id,
                    "target_description_id": target_referent.description_index,
                    "target_description": target_referent.description,
                    "distractor_actor_ids": [int(distractor_actor.id)],
                    "distractor_blueprint_ids": [distractor_referent.blueprint_id],
                    "distractor_description_ids": [distractor_referent.description_index],
                    "target_only_expert": policy_runtime is None,
                    "distance_source_actor_id": int(target_actor.id),
                    "oracle_annotations_are_policy_inputs": False,
                    "debug_overlays_in_training_rgb": False,
                    "local_avoidance": "sfm_inspired_pairwise_v1",
                    "distractor_behavior_config": deepcopy(distractor_behavior_config),
                    "dynamic_lateral_formation": bool(
                        multiperson.get("dynamic_lateral_formation", False)
                    ),
                    "person_state_label_contract": "v1",
                    "target_loss_controller": (
                        deepcopy(target_loss_settings) if target_loss_enabled else None
                    ),
                    "initial_target_distractor_distance_m": initial_pair_distance,
                    "initial_target_slot": target_slot,
                    "target_switch": (
                        deepcopy(target_switch_settings) if target_switch_config.enabled else None
                    ),
                    "target_switch_schedule": (
                        deepcopy(target_switch_settings) if target_switch_config.enabled else None
                    ),
                    "target_switch_id": (
                        str(
                            target_switch_settings.get(
                                "id",
                                f"{target_slot}_to_{target_switch_config.requested_target_slot}",
                            )
                        )
                        if target_switch_config.enabled
                        else None
                    ),
                    "person_slots": {
                        "A": {
                            "actor_id": int(follower.id),
                            "blueprint_id": person_a_referent.blueprint_id,
                            "motion_script": person_a_motion_script,
                        },
                        "B": {
                            "actor_id": int(distractor.id),
                            "blueprint_id": person_b_referent.blueprint_id,
                            "motion_script": distractor_mode,
                        },
                    },
                    "initial_scene_poses_world": {
                        "robot": actor_pose(robot).round(6).tolist(),
                        "A": actor_pose(follower).round(6).tolist(),
                        "B": actor_pose(distractor).round(6).tolist(),
                    },
                }
            )
        recorder = EpisodeRecorder(
            output_root,
            episode_id,
            metadata,
            image_recording_mode=image_recording_mode,
            image_stride=image_stride,
        )
        if detour_plan is not None:
            np.savez_compressed(
                recorder.root / "static_obstacle_scene.npz",
                planning_grid=detour_plan.episode_grid.planning_grid.astype(np.uint8),
                obstacle_raw=detour_plan.obstacle_raw.astype(np.uint8),
                obstacle_inflated=detour_plan.obstacle_inflated.astype(np.uint8),
                world_min=np.asarray(grid.world_min, dtype=np.float64),
                resolution=np.asarray(grid.resolution, dtype=np.float64),
                global_path_xy=path.xy.astype(np.float32),
                execution_path_xy=execution_path.xy.astype(np.float32),
                progress_mapping=np.asarray(
                    [
                        [
                            segment.global_entry_progress_m,
                            segment.global_exit_progress_m,
                            segment.execution_entry_progress_m,
                            segment.execution_exit_progress_m,
                        ]
                        for segment in detour_plan.segments
                    ],
                    dtype=np.float64,
                ),
                crowd_centers_xy=np.asarray(
                    [member.center_xy for member in detour_plan.crowd_members],
                    dtype=np.float32,
                ).reshape(-1, 2),
                crowd_radii_m=np.asarray(
                    [member.radius_m for member in detour_plan.crowd_members],
                    dtype=np.float32,
                ),
                maximum_curvature_rad_m=np.asarray(
                    detour_plan.maximum_curvature_rad_m, dtype=np.float64
                ),
                maximum_yaw_step_deg=np.asarray(detour_plan.maximum_yaw_step_deg, dtype=np.float64),
            )
        debug_grid = (
            grid.planning_grid if detour_plan is None else detour_plan.episode_grid.planning_grid
        )
        if record_debug_video:
            debug = DebugRenderer(
                recorder.root / "debug.mp4",
                1.0 / dt,
                display,
                debug_grid,
                grid.world_min,
                grid.resolution,
            )
        camera_actors = {"front": rig.actors["front_rgb"], "back": rig.actors["back_rgb"]}
        intrinsics = {"front": front_spec.intrinsic, "back": back_spec.intrinsic}

        phase = "LEAD" if direct_lead_start else "SETUP"
        setup_elapsed = 0.0
        stable_time = 0.0
        setup_complete = direct_lead_start
        setup_motion_progress = setup_motion.transition_progress_m if direct_lead_start else 0.0
        lead_time = 0.0
        initial_person_a_behavior, initial_person_a_override = behavior_at(0.0, lead)
        initial_person_a_speed = (
            follower_target_speed(
                initial_person_a_behavior,
                lead,
                robot_s0 - person_a_s0,
                robot_s0 - person_a_s0,
                initial_person_a_override,
            )
            if direct_lead_start
            else 0.0
        )
        initial_person_b_speed = nominal_speed if direct_lead_start and multiperson_enabled else 0.0
        follower_command_speed = (
            initial_person_a_speed if target_slot == "A" else initial_person_b_speed
        )
        follower_target = follower_command_speed
        person_a_command_speed = initial_person_a_speed
        person_a_target_speed = initial_person_a_speed
        person_a_baseline_distance = None
        person_b_command_speed = initial_person_b_speed
        person_b_target_speed = initial_person_b_speed
        person_b_behavior = "SETUP_WAIT"
        target_exit_phase = "inactive"
        target_exit_anchor_s = None
        target_exit_started_lead_time = None
        target_exit_direction_sign = float(
            target_loss_settings.get("target_exit", {}).get("direction_sign", 1.0)
        )
        distractor_motion_phase = "setup_wait"
        distractor_sfm_repulsion_mps = 0.0
        reaction = (
            DistanceReactionController(
                baseline_distance=reaction_baseline_distance,
                nominal_speed=nominal_speed,
                ema_tau_s=float(reaction_config["ema_tau_s"]),
                keep_drift_m=float(reaction_config["keep_drift_m"]),
                stop_drift_m=float(reaction_config["stop_drift_m"]),
                persistence_s=float(reaction_config["persistence_s"]),
                acceleration_mps2=float(reaction_config["acceleration_mps2"]),
                deceleration_mps2=float(reaction_config["deceleration_mps2"]),
            )
            if direct_lead_start
            else None
        )
        target_switch_controller = None
        instruction_revision = 0
        switch_previous_slot = None
        switch_committed_lead_time = None
        previous_person_a_camera_observation = None
        previous_person_b_camera_observation = None
        target_switch_values = {
            "instruction_switch_event": False,
            "target_switch_gate_state": (
                "waiting_lead" if target_switch_config.enabled else "disabled"
            ),
            "target_switch_progress_m": None,
            "target_switch_trigger_progress_m": None,
            "target_switch_confirmation_s": 0.0,
        }
        target_loss_controller = (
            TargetLossController(
                TargetLossConfig.from_dict(target_loss_settings),
                nominal_speed_mps=nominal_speed,
            )
            if direct_lead_start and target_loss_enabled
            else None
        )
        previous_target_camera_observation = None
        target_edge_guard_active = False
        policy_decision = None
        policy_global = None
        policy_control_waypoint_index = None
        policy_route_lookahead_world = None
        policy_recovery_goal_world = None
        policy_scale_executed = 1.0
        policy_latency_values = []
        if policy_runtime is not None:
            policy_runtime.reset()
        target_loss_values = {
            "state": TRACKED,
            "control_override_active": False,
            "scale_target": 1.0,
            "scale_executed": 1.0,
            "speed_mps": nominal_speed,
            "missing_duration_s": 0.0,
            "blind_travel_m": 0.0,
            "reacquired_duration_s": 0.0,
            "last_seen_relative_pose": None,
        }
        robot_progress_hint = robot_s0
        person_a_progress_hint = person_a_s0
        person_b_progress_hint = person_b_s0
        robot_trail = None
        target_trail_anchor = None
        target_trail_progress_gap_m = None
        if robot_trail_enabled:
            robot_trail = RobotTrail(
                maximum_length_m=float(robot_trail_config.get("maximum_history_m", 120.0)),
                minimum_append_distance_m=float(
                    robot_trail_config.get("minimum_append_distance_m", 0.015)
                ),
            )
            seed_length_m = max(
                float(robot_trail_config.get("seed_history_m", 8.0)),
                float(target_gap) + 1.0,
            )
            seed_start = max(0.0, float(robot_s0) - seed_length_m)
            seed_count = max(2, int(math.ceil((robot_s0 - seed_start) / 0.1)) + 1)
            seed_progress = np.linspace(seed_start, robot_s0, seed_count)
            robot_trail.seed(
                execution_path.sample(
                    seed_progress,
                    np.full(seed_count, float(robot_spawn_lateral)),
                )
            )
        frame_index = 0
        termination_reason = None
        completion = lead_completion(lead, execution_path, robot_s0) if direct_lead_start else None
        target_terminal_global_progress = None
        target_terminal_execution_progress = None
        if completion is not None and completion["mode"] == "route_end":
            target_terminal_global_progress = max(
                0.0,
                float(path.length)
                - float(lead["completion"].get("end_margin_m", 1.0))
                - float(completion.get("target_goal_progress_offset_m", 0.0)),
            )
            target_terminal_execution_progress = (
                float(target_terminal_global_progress)
                if detour_plan is None
                else float(detour_plan.global_to_execution(target_terminal_global_progress))
            )
        lead_start_progress = float(robot_s0) if direct_lead_start else None
        stall_anchor_progress = float(robot_s0) if direct_lead_start else None
        stall_anchor_time = 0.0
        target_overtake_duration_s = 0.0
        overtake_fast_fail = (
            SustainedTargetOvertake(
                benchmark_failure_rules.get(
                    "target_overtake_margin_m", SustainedTargetOvertake.DEFAULT_MARGIN_M
                ),
                benchmark_failure_rules.get(
                    "target_overtake_timeout_s", SustainedTargetOvertake.DEFAULT_TIMEOUT_S
                ),
            )
            if episode_spec is not None
            and episode_spec.get("leadbench")
            and benchmark_failure_rules.get("terminate_on_target_overtake", False)
            else None
        )
        overtake_fast_fail_event = None
        follower_goal_fast_fail = (
            FollowerGoalBeforeRobot(
                hold_s=benchmark_failure_rules.get(
                    "follower_goal_before_robot_hold_s", FollowerGoalBeforeRobot.DEFAULT_HOLD_S
                ),
                max_speed_mps=benchmark_failure_rules.get(
                    "follower_goal_before_robot_max_speed_mps",
                    FollowerGoalBeforeRobot.DEFAULT_MAX_SPEED_MPS,
                ),
            )
            if episode_spec is not None
            and episode_spec.get("leadbench")
            and benchmark_failure_rules.get("terminate_on_follower_goal_before_robot", False)
            and not robot_trail_enabled
            else None
        )
        follower_goal_fast_fail_event = None
        maximum_target_forward_offset_m = 0.0
        geometry_collision_streak_frames = 0
        geometry_collision_longest_streak_frames = 0
        geometry_collision_events = []
        active_geometry_collision_event = None
        geometry_graze_frame_count = 0
        geometry_graze_maximum_penetration_m = 0.0
        terminal_contract_duration_s = 0.0
        terminal_contract_satisfied = False

        terminal_target_goal_world_xy_latched = None
        terminal_wait_controller = TerminalWaitController(
            timeout_s=float(lead.get("completion", {}).get("terminal_wait_timeout_s", 3.0))
        )
        terminal_wait_failure_reason = None
        behavior_failure_monitor.reset()
        behavior_failure_reason = None
        terminate_on_behavior_failure = bool(
            benchmark_failure_rules.get("terminate_on_behavior_failure", True)
        )
        behavior_failure_events = []
        behavior_failure_observed_reasons = set()
        behavior_failure_values = behavior_failure_monitor.snapshot()
        distance_ok = False
        bearing_ok = False
        heading_ok = True
        transition_reached = False
        route_yaw = float(execution_path.sample(robot_progress_hint, 0.0)[2])
        max_lead_s = float(lead.get("completion", {}).get("max_duration_s", lead["duration_s"]))
        max_total_s = (
            max_lead_s if direct_lead_start else float(setup["max_duration_s"]) + max_lead_s
        )
        if direct_lead_start:
            person_a_baseline_distance = float(robot_s0 - person_a_s0)
            if target_switch_config.enabled:
                switch_end_progress = completion["target_progress_m"]
                if switch_end_progress is None:
                    switch_end_progress = (
                        lead_start_progress + nominal_speed * completion["max_duration_s"]
                    )
                target_switch_controller = TargetSwitchController(
                    target_switch_config,
                    initial_target_slot=active_target_slot,
                    start_progress_m=lead_start_progress,
                    end_progress_m=float(switch_end_progress),
                    dt=dt,
                )
        while frame_index * dt < max_total_s:
            policy_controller_command = None
            robot_now = actor_pose(robot)
            person_a_now = actor_pose(follower)
            if robot_trail is not None:
                robot_trail.append(robot_now)
            robot_s, robot_lateral = project_progress(
                execution_path, robot_now, robot_progress_hint
            )
            person_a_s, person_a_lateral = project_progress(
                execution_path, person_a_now, person_a_progress_hint
            )
            robot_progress_hint, person_a_progress_hint = robot_s, person_a_s
            if multiperson_enabled:
                person_b_now = actor_pose(distractor)
                person_b_s, person_b_lateral = project_progress(
                    execution_path, person_b_now, person_b_progress_hint
                )
                person_b_progress_hint = person_b_s
                if active_target_slot == "A":
                    follower_now, follower_s, follower_lateral = (
                        person_a_now,
                        person_a_s,
                        person_a_lateral,
                    )
                    distractor_now, distractor_s, _distractor_lateral = (
                        person_b_now,
                        person_b_s,
                        person_b_lateral,
                    )
                else:
                    follower_now, follower_s, follower_lateral = (
                        person_b_now,
                        person_b_s,
                        person_b_lateral,
                    )
                    distractor_now, distractor_s, _distractor_lateral = (
                        person_a_now,
                        person_a_s,
                        person_a_lateral,
                    )
            else:
                follower_now, follower_s, follower_lateral = (
                    person_a_now,
                    person_a_s,
                    person_a_lateral,
                )
                person_b_now = person_b_s = person_b_lateral = None
                distractor_now = None
                distractor_s = _distractor_lateral = None
            gap = robot_s - follower_s
            static_planner_state = (
                "FOLLOW_PATH" if detour_plan is None else detour_plan.phase(robot_s)
            )
            static_obstacle_index = (
                None if detour_plan is None else detour_plan.active_obstacle_index(robot_s)
            )
            target_switch_values["instruction_switch_event"] = False
            if phase == "LEAD" and target_switch_controller is not None:
                requested_slot = target_switch_config.requested_target_slot
                if requested_slot == "A":
                    requested_s = person_a_s
                    requested_lateral = person_a_lateral
                    requested_observation = previous_person_a_camera_observation
                else:
                    requested_s = person_b_s
                    requested_lateral = person_b_lateral
                    requested_observation = previous_person_b_camera_observation
                requested_gap = robot_s - requested_s
                requested_bearing = math.degrees(
                    math.atan2(
                        requested_lateral - robot_lateral,
                        max(requested_gap, 1e-3),
                    )
                )
                requested_visible = bool(
                    requested_observation is not None and requested_observation["visible"]
                )
                if requested_visible and target_loss_enabled:
                    requested_visible = target_visible_for_control(
                        requested_observation,
                        float(target_loss_settings["minimum_bbox_visible_ratio"]),
                        back_spec.width,
                        int(target_loss_settings["horizontal_edge_margin_px"]),
                        int(target_loss_settings["minimum_edge_bbox_width_px"]),
                    )
                target_switch_values = target_switch_controller.step(
                    progress_m=robot_s,
                    new_target_visible=requested_visible,
                    new_target_gap_error_m=requested_gap - target_gap,
                    new_target_bearing_error_deg=requested_bearing - target_bearing,
                    observer_clear=target_loss_values["state"] == TRACKED,
                    detour_clear=static_planner_state == "FOLLOW_PATH",
                )
                if target_switch_values["instruction_switch_event"]:
                    previous_scale = reaction.scale
                    switch_previous_slot = active_target_slot
                    active_target_slot = requested_slot
                    target_actor, distractor_actor = (
                        (follower, distractor)
                        if active_target_slot == "A"
                        else (distractor, follower)
                    )
                    target_referent, distractor_referent = (
                        (person_a_referent, person_b_referent)
                        if active_target_slot == "A"
                        else (person_b_referent, person_a_referent)
                    )
                    reaction = DistanceReactionController(
                        baseline_distance=reaction_baseline_distance,
                        nominal_speed=nominal_speed,
                        ema_tau_s=float(reaction_config["ema_tau_s"]),
                        keep_drift_m=float(reaction_config["keep_drift_m"]),
                        stop_drift_m=float(reaction_config["stop_drift_m"]),
                        persistence_s=float(reaction_config["persistence_s"]),
                        acceleration_mps2=float(reaction_config["acceleration_mps2"]),
                        deceleration_mps2=float(reaction_config["deceleration_mps2"]),
                    )
                    reaction.scale = previous_scale
                    if target_loss_enabled:
                        target_loss_controller = TargetLossController(
                            TargetLossConfig.from_dict(target_loss_settings),
                            nominal_speed_mps=nominal_speed,
                        )
                    target_loss_values = {
                        "state": TRACKED,
                        "control_override_active": False,
                        "scale_target": previous_scale,
                        "scale_executed": previous_scale,
                        "speed_mps": previous_scale * nominal_speed,
                        "missing_duration_s": 0.0,
                        "blind_travel_m": 0.0,
                        "reacquired_duration_s": 0.0,
                        "last_seen_relative_pose": None,
                    }
                    previous_target_camera_observation = None
                    instruction_revision += 1
                    switch_committed_lead_time = lead_time
                    if active_target_slot == "A":
                        follower_now, follower_s, follower_lateral = (
                            person_a_now,
                            person_a_s,
                            person_a_lateral,
                        )
                        distractor_now, distractor_s, _distractor_lateral = (
                            person_b_now,
                            person_b_s,
                            person_b_lateral,
                        )
                    else:
                        follower_now, follower_s, follower_lateral = (
                            person_b_now,
                            person_b_s,
                            person_b_lateral,
                        )
                        distractor_now, distractor_s, _distractor_lateral = (
                            person_a_now,
                            person_a_s,
                            person_a_lateral,
                        )
            setup_target = setup_motion.target_pose
            start_signal = False
            behavior = "SETUP_WAIT"
            reaction_values = {
                "scale_target": 1.0,
                "scale_executed": 1.0,
                "speed_mps": 0.0,
                "filtered_distance": gap,
                "distance_drift": 0.0,
                "positive_duration_s": 0.0,
            }
            distance_reaction_values = dict(reaction_values)

            if phase == "SETUP":
                stop_walker(follower, carla)
                if distractor is not None:
                    stop_walker(distractor, carla)
                if transition_reached and distance_ok and bearing_ok and not heading_ok:
                    setup_goal = np.asarray(
                        [
                            robot_now[0] + 0.1 * math.cos(route_yaw),
                            robot_now[1] + 0.1 * math.sin(route_yaw),
                            route_yaw,
                        ]
                    )
                    setup_command_speed = 0.0
                else:
                    projected_motion, _ = setup_motion.setup_path.project(robot_now[:2])
                    setup_motion_progress = max(
                        setup_motion_progress,
                        min(float(projected_motion), setup_motion.path.length),
                    )
                    setup_goal = setup_motion.path.sample(
                        min(
                            setup_motion_progress + float(setup["path_lookahead_m"]),
                            setup_motion.path.length,
                        )
                    )
                    setup_command_speed = setup_motion.speed_limit(
                        setup_motion_progress,
                        float(setup["max_speed_mps"]),
                        float(setup["yaw_rate_deg_s"]),
                    )
                command_along_path(
                    robot,
                    setup_goal,
                    setup_command_speed,
                    carla,
                    dt,
                    float(setup["yaw_rate_deg_s"]),
                )
            else:
                person_a_lead = lead
                person_a_behavior_time = lead_time
                switch_schedule = target_switch_settings.get("new_target_schedule")
                if (
                    active_target_slot == "A"
                    and switch_committed_lead_time is not None
                    and switch_schedule
                ):
                    person_a_lead = dict(lead)
                    person_a_lead["schedule"] = switch_schedule
                    person_a_behavior_time = lead_time - switch_committed_lead_time
                person_a_behavior, speed_override = behavior_at(
                    person_a_behavior_time, person_a_lead
                )
                exit_behavior_time = person_a_behavior_time
                exit_behavior_lead = person_a_lead
                exit_trigger_progress = target_loss_settings.get("trigger_progress_m")
                if target_loss_enabled and exit_trigger_progress is not None:
                    if target_exit_started_lead_time is None and person_a_s >= float(
                        exit_trigger_progress
                    ):
                        target_exit_started_lead_time = float(lead_time)
                    if target_exit_started_lead_time is None:
                        person_a_behavior = "TRACK"
                        speed_override = None
                    else:
                        person_a_behavior = (
                            "TARGET_EXIT" if target_loss_variant == "exit" else "TARGET_EXIT_RETURN"
                        )
                        speed_override = None
                        exit_behavior_time = max(
                            0.0,
                            float(lead_time) - target_exit_started_lead_time,
                        )
                        exit_behavior_lead = dict(person_a_lead)
                        exit_behavior_lead["schedule"] = [[0.0, person_a_behavior]]
                if (
                    person_a_behavior in {"TARGET_EXIT", "TARGET_EXIT_RETURN"}
                    and target_exit_anchor_s is None
                    and not bool(
                        target_loss_settings.get("target_exit", {}).get(
                            "lock_direction_sign", False
                        )
                    )
                ):
                    exit_config = target_loss_settings["target_exit"]
                    peak_offset = min(
                        float(exit_config["max_lateral_offset_m"]),
                        float(exit_config["lateral_speed_mps"])
                        * float(exit_config["outward_duration_s"]),
                    )
                    offsets = np.linspace(0.25, peak_offset, 12)
                    direction_scores = {}
                    for candidate_sign in (-1.0, 1.0):
                        poses = execution_path.sample(
                            np.full(len(offsets), person_a_s),
                            candidate_sign * offsets,
                        )
                        walkable = grid.contains(poses[:, :2])
                        blocked = np.flatnonzero(~walkable)
                        direction_scores[candidate_sign] = int(
                            blocked[0] if len(blocked) else len(walkable)
                        )
                    target_exit_direction_sign = max(
                        direction_scores,
                        key=lambda sign: (direction_scores[sign], sign),
                    )
                    if direction_scores[target_exit_direction_sign] < len(offsets):
                        raise RuntimeError(
                            "target exit lacks lateral grid clearance: "
                            f"scores={direction_scores}, samples={len(offsets)}"
                        )
                    exit_config["direction_sign"] = target_exit_direction_sign
                exit_offset, target_exit_phase = target_exit_motion(
                    exit_behavior_time,
                    exit_behavior_lead,
                    target_loss_settings,
                    person_a_behavior,
                )
                if target_exit_phase == "outbound" and target_exit_anchor_s is None:
                    target_exit_anchor_s = float(person_a_s)
                person_a_distance_reference = (
                    person_a_baseline_distance
                    if benchmark_fixed_target_route
                    else robot_s - person_a_s
                )
                if robot_trail is not None and active_target_slot == "A":
                    person_a_trail_progress = robot_trail.project_progress(person_a_now[:2])
                    person_a_distance_reference = (
                        robot_trail.end_progress_m - person_a_trail_progress
                    )
                    target_trail_progress_gap_m = person_a_distance_reference
                person_a_target_speed = follower_target_speed(
                    person_a_behavior,
                    person_a_lead,
                    person_a_distance_reference,
                    person_a_baseline_distance,
                    speed_override,
                )
                if target_exit_phase == "outbound":
                    person_a_target_speed = float(
                        target_loss_settings["target_exit"]["lateral_speed_mps"]
                    )
                elif target_exit_phase == "hold":
                    person_a_target_speed = 0.0
                elif target_exit_phase == "return":
                    person_a_target_speed = float(
                        target_loss_settings["target_exit"]["return_speed_mps"]
                    )
                person_a_lateral_reference = (
                    float(multiperson.get("person_a_lateral_center_m", 0.0))
                    if multiperson_enabled
                    else 0.0
                )
                if multiperson_enabled:
                    if bool(multiperson.get("dynamic_lateral_formation", False)):
                        person_a_lateral_reference += float(
                            multiperson.get("person_a_lateral_amplitude_m", 0.0)
                        ) * math.sin(
                            2.0
                            * math.pi
                            * lead_time
                            / float(multiperson.get("person_a_lateral_period_s", 8.0))
                        )
                person_a_lateral_reference += exit_offset
                rejoin_active = target_rejoin_required(
                    target_exit_phase,
                    target_loss_values["state"],
                    robot_s - person_a_s,
                    person_a_baseline_distance,
                    float(
                        target_loss_settings.get("target_exit", {}).get(
                            "rejoin_gap_tolerance_m", 0.15
                        )
                    ),
                )
                if benchmark_fixed_target_route or robot_trail_enabled:
                    rejoin_active = False
                if robot_trail is not None and active_target_slot == "A":
                    target_trail_anchor = robot_trail.anchor(
                        distance_behind_m=target_gap,
                        lateral_offset_m=(
                            target_gap * math.tan(math.radians(target_bearing))
                            + person_a_lateral_reference
                        ),
                    )
                    person_a_goal = target_trail_anchor.pose
                    trail_goal_distance = float(
                        np.linalg.norm(person_a_goal[:2] - person_a_now[:2])
                    )
                    person_a_target_speed = min(person_a_target_speed, 1.2 * trail_goal_distance)
                elif rejoin_active:
                    robot_forward = np.asarray(
                        [math.cos(robot_now[2]), math.sin(robot_now[2])],
                        dtype=np.float64,
                    )
                    robot_left = np.asarray([-robot_forward[1], robot_forward[0]], dtype=np.float64)
                    desired_lateral = person_a_baseline_distance * math.tan(
                        math.radians(target_bearing)
                    )
                    rejoin_xy = (
                        robot_now[:2]
                        - person_a_baseline_distance * robot_forward
                        + desired_lateral * robot_left
                    )
                    person_a_goal = np.asarray(
                        [rejoin_xy[0], rejoin_xy[1], robot_now[2]], dtype=np.float64
                    )
                    rejoin_distance = float(np.linalg.norm(person_a_goal[:2] - person_a_now[:2]))
                    person_a_target_speed = min(
                        float(target_loss_settings["target_exit"]["return_speed_mps"]),
                        1.2 * rejoin_distance,
                    )
                else:
                    person_a_goal_progress = (
                        float(target_exit_anchor_s)
                        if target_exit_phase in {"outbound", "hold", "return"}
                        and target_exit_anchor_s is not None
                        else person_a_s + 0.8
                    )
                    if (
                        not multiperson_enabled or active_target_slot == "A"
                    ) and target_terminal_execution_progress is not None:
                        person_a_goal_progress = min(
                            person_a_goal_progress,
                            target_terminal_execution_progress,
                        )
                    person_a_goal = execution_path.sample(
                        person_a_goal_progress, person_a_lateral_reference
                    )
                    if (
                        not multiperson_enabled or active_target_slot == "A"
                    ) and target_terminal_execution_progress is not None:
                        terminal_distance = float(
                            np.linalg.norm(person_a_goal[:2] - person_a_now[:2])
                        )
                        person_a_target_speed = min(person_a_target_speed, 1.2 * terminal_distance)
                person_a_command_speed = update_follower_speed(
                    person_a_command_speed,
                    person_a_target_speed,
                    person_a_lead,
                    dt,
                )
                target_distance_before_control_m = physical_target_distance_m(
                    robot_now, follower_now
                )
                reaction_values = reaction.step(target_distance_before_control_m, dt)
                distance_reaction_values = dict(reaction_values)
                behavior = person_a_behavior
                follower_target = person_a_target_speed
                follower_command_speed = person_a_command_speed
                if multiperson_enabled:
                    person_b_path_lateral_by_formation = multiperson.get(
                        "path_lateral_offset_by_formation_m", {}
                    )
                    lateral = float(
                        person_b_path_lateral_by_formation.get(
                            formation_class,
                            multiperson.get("path_lateral_offset_m", person_b_lateral0),
                        )
                    )
                    if bool(multiperson.get("dynamic_lateral_formation", False)):
                        lateral += float(multiperson["distractor_lateral_amplitude_m"]) * math.sin(
                            2.0
                            * math.pi
                            * lead_time
                            / float(multiperson["distractor_lateral_period_s"])
                        )
                    person_b_active_target_track = person_b_is_steady_active_target(
                        active_target_slot=active_target_slot,
                        switch_committed=switch_committed_lead_time is not None,
                    )
                    script_active = person_a_behavior.startswith("TARGET_EXIT")
                    if distractor_mode == "steady_track" or person_b_active_target_track:
                        person_b_goal = execution_path.sample(
                            person_b_s + float(multiperson["path_lookahead_m"]),
                            lateral,
                        )
                        switch_schedule = target_switch_settings.get("new_target_schedule")
                        if (
                            active_target_slot == "B"
                            and switch_committed_lead_time is not None
                            and switch_schedule
                        ):
                            switched_lead = dict(lead)
                            switched_lead["schedule"] = switch_schedule
                            person_b_behavior, person_b_speed_override = behavior_at(
                                lead_time - switch_committed_lead_time,
                                switched_lead,
                            )
                            person_b_target_speed = follower_target_speed(
                                person_b_behavior,
                                switched_lead,
                                robot_s - person_b_s,
                                target_gap,
                                person_b_speed_override,
                            )
                            person_b_command_speed = update_follower_speed(
                                person_b_command_speed,
                                person_b_target_speed,
                                switched_lead,
                                dt,
                            )
                            distractor_motion_phase = f"active_target_{person_b_behavior.lower()}"
                        else:
                            person_b_behavior = "TRACK"
                            distractor_motion_phase = (
                                "active_target_track"
                                if person_b_active_target_track
                                else "steady_track"
                            )
                            if person_b_active_target_track and benchmark_fixed_target_route:
                                person_b_command_speed = float(person_a_lead["nominal_speed_mps"])
                            else:
                                person_b_progress_error = (
                                    robot_s
                                    - (
                                        target_gap
                                        if person_b_active_target_track
                                        else float(multiperson["distractor_follow_back_m"])
                                    )
                                    - person_b_s
                                )
                                person_b_command_speed = float(
                                    np.clip(
                                        (
                                            actor_speed(robot)
                                            if policy_runtime is not None
                                            else reaction_values["speed_mps"]
                                        )
                                        + float(multiperson["distractor_track_gain"])
                                        * person_b_progress_error
                                        + float(multiperson["distractor_speed_amplitude"])
                                        * math.sin(
                                            2.0
                                            * math.pi
                                            * lead_time
                                            / float(multiperson["distractor_speed_period_s"]),
                                        ),
                                        0.0,
                                        float(multiperson["distractor_max_speed_mps"]),
                                    )
                                )
                            person_b_target_speed = person_b_command_speed
                    else:
                        desired_person_b_s = (
                            person_a_s
                            - float(
                                distractor_behavior_config["accompany_target"][
                                    "longitudinal_separation_m"
                                ]
                            )
                            if distractor_mode == "accompany_target"
                            else person_a_s
                            - float(distractor_behavior_config["target_separation_m"])
                        )
                        separation_error = desired_person_b_s - person_b_s
                        separation_speed = float(
                            np.clip(
                                person_a_command_speed
                                + float(distractor_behavior_config["separation_gain"])
                                * separation_error,
                                0.0,
                                float(multiperson["distractor_max_speed_mps"]),
                            )
                        )
                        if not script_active:
                            distractor_motion_phase = "pre_script_follow"
                            person_b_goal = execution_path.sample(
                                person_b_s + float(multiperson["path_lookahead_m"]),
                                lateral,
                            )
                            person_b_command_speed = separation_speed
                        elif distractor_mode == "hold_position":
                            distractor_motion_phase = "hold_position"
                            person_b_goal = np.asarray(person_b_now, dtype=np.float64)
                            person_b_command_speed = 0.0
                        elif distractor_mode == "pass_forward_exit":
                            pass_config = distractor_behavior_config["pass_forward_exit"]
                            pass_lateral = float(pass_config["lane_lateral_m"])
                            if abs(person_b_lateral - pass_lateral) > float(
                                pass_config["lane_tolerance_m"]
                            ):
                                distractor_motion_phase = "shift_to_pass_lane"
                                person_b_goal = execution_path.sample(
                                    person_b_s + 0.08, pass_lateral
                                )
                                person_b_command_speed = float(pass_config["lane_shift_speed_mps"])
                            else:
                                ahead_distance = float(pass_config["ahead_distance_m"])
                                distractor_motion_phase = (
                                    "exit_forward"
                                    if person_b_s >= robot_s + ahead_distance
                                    else "pass_robot"
                                )
                                person_b_goal = execution_path.sample(
                                    person_b_s + float(multiperson["path_lookahead_m"]),
                                    pass_lateral,
                                )
                                person_b_command_speed = float(pass_config["pass_speed_mps"])
                        elif distractor_mode == "accompany_target":
                            distractor_motion_phase = f"accompany_{target_exit_phase}"
                            accompany_config = distractor_behavior_config["accompany_target"]
                            accompany_lateral = (
                                person_a_lateral_reference
                                + (float(accompany_config["exit_lateral_scale"]) - 1.0)
                                * exit_offset
                                + float(accompany_config["lateral_offset_m"])
                            )
                            person_b_goal = execution_path.sample(
                                person_b_s
                                + (
                                    0.08
                                    if target_exit_phase in {"outbound", "hold", "return"}
                                    else float(multiperson["path_lookahead_m"])
                                ),
                                accompany_lateral,
                            )
                            if target_exit_phase == "hold":
                                hold_lateral_error = abs(accompany_lateral - person_b_lateral)
                                distractor_motion_phase = (
                                    "accompany_hold"
                                    if hold_lateral_error <= 0.08
                                    else "accompany_hold_settle"
                                )
                                person_b_command_speed = min(
                                    float(multiperson["distractor_max_speed_mps"]),
                                    1.2 * hold_lateral_error,
                                )
                            elif target_exit_phase == "outbound":
                                person_b_command_speed = max(
                                    separation_speed,
                                    float(target_loss_settings["target_exit"]["lateral_speed_mps"])
                                    * abs(float(accompany_config["exit_lateral_scale"])),
                                )
                            elif target_exit_phase == "return":
                                person_b_command_speed = max(
                                    separation_speed,
                                    float(target_loss_settings["target_exit"]["return_speed_mps"])
                                    * abs(float(accompany_config["exit_lateral_scale"])),
                                )
                            else:
                                person_b_command_speed = separation_speed
                        else:
                            raise ValueError(f"unsupported distractor behavior {distractor_mode}")
                    if robot_trail is not None and person_b_active_target_track:
                        person_b_behavior = person_a_behavior
                        person_b_trail_progress = robot_trail.project_progress(person_b_now[:2])
                        target_trail_progress_gap_m = (
                            robot_trail.end_progress_m - person_b_trail_progress
                        )
                        person_b_target_speed = follower_target_speed(
                            person_b_behavior,
                            person_a_lead,
                            target_trail_progress_gap_m,
                            target_gap,
                            speed_override,
                        )
                        if target_exit_phase == "outbound":
                            person_b_target_speed = float(
                                target_loss_settings["target_exit"]["lateral_speed_mps"]
                            )
                        elif target_exit_phase == "hold":
                            person_b_target_speed = 0.0
                        elif target_exit_phase == "return":
                            person_b_target_speed = float(
                                target_loss_settings["target_exit"]["return_speed_mps"]
                            )
                        target_trail_anchor = robot_trail.anchor(
                            distance_behind_m=target_gap,
                            lateral_offset_m=(
                                target_gap * math.tan(math.radians(target_bearing)) + exit_offset
                            ),
                        )
                        person_b_goal = target_trail_anchor.pose
                        trail_goal_distance = float(
                            np.linalg.norm(person_b_goal[:2] - person_b_now[:2])
                        )
                        person_b_target_speed = min(
                            person_b_target_speed, 1.2 * trail_goal_distance
                        )
                        person_b_command_speed = update_follower_speed(
                            person_b_command_speed,
                            person_b_target_speed,
                            person_a_lead,
                            dt,
                        )
                        distractor_motion_phase = f"active_target_trail_{person_b_behavior.lower()}"
                    if (
                        person_b_active_target_track
                        and not robot_trail_enabled
                        and target_terminal_execution_progress is not None
                    ):
                        person_b_goal_progress = min(
                            person_b_s + float(multiperson["path_lookahead_m"]),
                            target_terminal_execution_progress,
                        )
                        person_b_goal = execution_path.sample(person_b_goal_progress, lateral)
                        terminal_distance = float(
                            np.linalg.norm(person_b_goal[:2] - person_b_now[:2])
                        )
                        person_b_target_speed = min(person_b_target_speed, 1.2 * terminal_distance)
                        person_b_command_speed = min(person_b_command_speed, person_b_target_speed)
                    scripted_distractor = (
                        distractor_mode != "steady_track" and not person_b_active_target_track
                    )
                    pedestrian_control = avoidance.step(
                        [
                            {
                                "role": "person_a",
                                "position": person_a_now[:2],
                                "goal": person_a_goal[:2],
                                "desired_speed": person_a_command_speed,
                                "ignore_roles": (["person_b"] if active_target_slot == "A" else []),
                                "avoid_robot": (
                                    active_target_slot != "A" and not scripted_distractor
                                )
                                or (
                                    robot_trail_enabled
                                    and active_target_slot == "A"
                                    and bool(robot_trail_config["active_target_avoids_robot"])
                                ),
                            },
                            {
                                "role": "person_b",
                                "position": person_b_now[:2],
                                "goal": person_b_goal[:2],
                                "desired_speed": person_b_command_speed,
                                "ignore_roles": (["person_a"] if active_target_slot == "B" else []),
                                "avoid_robot": (
                                    active_target_slot != "B" and not scripted_distractor
                                )
                                or (
                                    robot_trail_enabled
                                    and active_target_slot == "B"
                                    and bool(robot_trail_config["active_target_avoids_robot"])
                                ),
                            },
                        ],
                        robot_now[:2],
                        dt,
                    )

                    if active_target_slot == "A":
                        pedestrian_control["person_b"]["velocity"] = scripted_pair_yield_velocity(
                            person_a_now[:2],
                            person_b_now[:2],
                            pedestrian_control["person_a"]["velocity"],
                            pedestrian_control["person_b"]["velocity"],
                            minimum_distance_m=(avoidance.config.comfort_distance_m),
                            influence_distance_m=(avoidance.config.influence_distance_m),
                            time_horizon_s=0.5,
                            max_speed_mps=avoidance.config.max_speed_mps,
                        )
                    else:
                        pedestrian_control["person_a"]["velocity"] = scripted_pair_yield_velocity(
                            person_b_now[:2],
                            person_a_now[:2],
                            pedestrian_control["person_b"]["velocity"],
                            pedestrian_control["person_a"]["velocity"],
                            minimum_distance_m=(avoidance.config.comfort_distance_m),
                            influence_distance_m=(avoidance.config.influence_distance_m),
                            time_horizon_s=0.5,
                            max_speed_mps=avoidance.config.max_speed_mps,
                        )
                    if (
                        distractor_mode == "accompany_target"
                        and script_active
                        and not person_b_active_target_track
                    ):
                        pedestrian_control["person_b"]["velocity"] = scripted_pair_yield_velocity(
                            person_a_now[:2],
                            person_b_now[:2],
                            pedestrian_control["person_a"]["velocity"],
                            pedestrian_control["person_b"]["velocity"],
                            minimum_distance_m=(avoidance.config.comfort_distance_m),
                            influence_distance_m=(avoidance.config.influence_distance_m),
                            time_horizon_s=0.8,
                            max_speed_mps=avoidance.config.max_speed_mps,
                        )
                    if switch_committed_lead_time is not None:
                        (
                            pedestrian_control["person_a"]["velocity"],
                            pedestrian_control["person_b"]["velocity"],
                        ) = target_switch_pair_yield_velocities(
                            active_target_slot,
                            person_a_now[:2],
                            person_b_now[:2],
                            pedestrian_control["person_a"]["velocity"],
                            pedestrian_control["person_b"]["velocity"],
                            minimum_distance_m=avoidance.config.comfort_distance_m,
                            influence_distance_m=avoidance.config.influence_distance_m,
                            time_horizon_s=0.8,
                            max_speed_mps=avoidance.config.max_speed_mps,
                        )
                    apply_walker_velocity(
                        follower,
                        pedestrian_control["person_a"]["velocity"],
                        carla,
                    )
                    distractor_sfm_repulsion_mps = float(
                        np.linalg.norm(pedestrian_control["person_b"]["repulsion_velocity"])
                    )
                    apply_walker_velocity(
                        distractor,
                        pedestrian_control["person_b"]["velocity"],
                        carla,
                    )
                    if active_target_slot == "A":
                        behavior = person_a_behavior
                        follower_target = person_a_target_speed
                        follower_command_speed = person_a_command_speed
                    else:
                        behavior = person_b_behavior
                        follower_target = person_b_target_speed
                        follower_command_speed = person_b_command_speed
                elif person_a_command_speed <= 1e-3:
                    stop_walker(follower, carla)
                elif robot_trail_enabled and avoidance is not None:
                    behavior = person_a_behavior
                    follower_target = person_a_target_speed
                    follower_command_speed = person_a_command_speed
                    single_target_control = avoidance.step(
                        [
                            {
                                "role": "person_a",
                                "position": person_a_now[:2],
                                "goal": person_a_goal[:2],
                                "desired_speed": person_a_command_speed,
                                "avoid_robot": True,
                            }
                        ],
                        robot_now[:2],
                        dt,
                    )
                    apply_walker_velocity(
                        follower,
                        single_target_control["person_a"]["velocity"],
                        carla,
                    )
                else:
                    behavior = person_a_behavior
                    follower_target = person_a_target_speed
                    follower_command_speed = person_a_command_speed
                    command_toward(
                        follower,
                        person_a_goal[:2],
                        person_a_command_speed,
                        carla,
                        0.05,
                        float(person_a_goal[2]),
                    )
                if (
                    target_loss_controller is not None
                    and target_loss_values["control_override_active"]
                ):
                    reaction_values["scale_target"] = target_loss_values["scale_target"]
                    reaction_values["scale_executed"] = target_loss_values["scale_executed"]
                    reaction_values["speed_mps"] = target_loss_values["speed_mps"]
                target_edge_guard_active = target_loss_enabled and target_requires_heading_hold(
                    previous_target_camera_observation,
                    back_spec.width,
                    int(target_loss_settings["horizontal_edge_margin_px"]),
                    int(target_loss_settings["heading_hold_max_edge_bbox_width_px"]),
                )
                target_heading_hold_active = target_loss_enabled and (
                    target_edge_guard_active or target_loss_values["state"] != TRACKED
                )
                lead_target_lateral = follower_lateral - gap * math.tan(
                    math.radians(target_bearing)
                )
                if detour_plan is not None and static_planner_state != "FOLLOW_PATH":
                    lead_target_lateral = 0.0
                controller_yaw_rate = (
                    float(static_obstacle_settings["controller_yaw_rate_deg_s"])
                    if detour_plan is not None
                    else float(setup["yaw_rate_deg_s"])
                )
                if terminal_wait_controller.active:
                    stop_robot(robot, carla)
                    if policy_runtime is not None:
                        policy_controller_command = {
                            "mode": "terminal_hold",
                            "pace_scale": policy_scale_executed,
                            "commanded_speed_mps": 0.0,
                        }
                elif policy_runtime is not None:
                    pace_stop = policy_runtime.controller_stop_active(policy_scale_executed)
                    if policy_global is None or pace_stop:
                        stop_robot(robot, carla)
                        policy_controller_command = {
                            "mode": "pace_stop" if pace_stop else "startup_hold",
                            "pace_scale": policy_scale_executed,
                            "commanded_speed_mps": 0.0,
                        }
                    else:
                        target = policy_runtime.control_target_for_pose(
                            policy_global,
                            actor_pose(robot),
                            policy_control_waypoint_index,
                            policy_route_lookahead_world,
                            policy_recovery_goal_world,
                        )
                        recovering = target.waypoint_index is None
                        if recovering:
                            policy_recovery_goal_world = target.goal_world
                        else:
                            policy_recovery_goal_world = None
                            policy_control_waypoint_index = target.waypoint_index
                        pace_speed = policy_scale_executed * robot_controller_nominal_speed_mps
                        command = command_along_path(
                            robot,
                            target.goal_world,
                            0.0 if recovering else pace_speed,
                            carla,
                            dt,
                            controller_yaw_rate,
                            turn_speed_profile=controller_turn_speed_profile,
                        )
                        policy_controller_command = {
                            "mode": "heading_recovery" if recovering else "tracking",
                            "waypoint_index": target.waypoint_index,
                            "target_forward_m": target.forward_m,
                            "pace_scale": policy_scale_executed,
                            "pace_speed_mps": pace_speed,
                            **command,
                        }
                elif reaction_values["speed_mps"] <= 1e-3:
                    stop_robot(robot, carla)
                else:
                    if target_heading_hold_active and detour_plan is None:
                        robot_goal = np.asarray(
                            [
                                robot_now[0] + 0.8 * math.cos(robot_now[2]),
                                robot_now[1] + 0.8 * math.sin(robot_now[2]),
                                robot_now[2],
                            ],
                            dtype=np.float64,
                        )
                    else:
                        robot_lookahead_m = (
                            float(static_obstacle_settings["controller_lookahead_m"])
                            if detour_plan is not None
                            else 0.8
                        )
                        robot_goal = execution_path.sample(
                            robot_s + robot_lookahead_m, lead_target_lateral
                        )
                    command_along_path(
                        robot,
                        robot_goal,
                        reaction_values["speed_mps"],
                        carla,
                        dt,
                        controller_yaw_rate,
                        turn_speed_profile=controller_turn_speed_profile,
                    )

            if detour_plan is not None and detour_plan.crowd_members:
                pin_static_crowd(
                    static_crowd_actors,
                    detour_plan.crowd_members,
                    static_crowd_ground_levels,
                    carla,
                )
            frame = world.tick()
            capture = rig.capture(frame)
            robot_now = actor_pose(robot)
            person_a_now = actor_pose(follower)
            robot_s, robot_lateral = project_progress(
                execution_path, robot_now, robot_progress_hint
            )
            person_a_s, person_a_lateral = project_progress(
                execution_path, person_a_now, person_a_progress_hint
            )
            robot_progress_hint, person_a_progress_hint = robot_s, person_a_s
            if multiperson_enabled:
                person_b_now = actor_pose(distractor)
                person_b_s, person_b_lateral = project_progress(
                    execution_path, person_b_now, person_b_progress_hint
                )
                person_b_progress_hint = person_b_s
                if active_target_slot == "A":
                    follower_now, follower_s, follower_lateral = (
                        person_a_now,
                        person_a_s,
                        person_a_lateral,
                    )
                    distractor_now, distractor_s, _distractor_lateral = (
                        person_b_now,
                        person_b_s,
                        person_b_lateral,
                    )
                else:
                    follower_now, follower_s, follower_lateral = (
                        person_b_now,
                        person_b_s,
                        person_b_lateral,
                    )
                    distractor_now, distractor_s, _distractor_lateral = (
                        person_a_now,
                        person_a_s,
                        person_a_lateral,
                    )
            else:
                follower_now, follower_s, follower_lateral = (
                    person_a_now,
                    person_a_s,
                    person_a_lateral,
                )
            gap = robot_s - follower_s
            relative_lateral = follower_lateral - robot_lateral
            bearing_deg = math.degrees(math.atan2(relative_lateral, max(gap, 1e-3)))
            robot_v = actor_speed(robot)
            follower_v = actor_speed(target_actor)
            global_robot_s = (
                float(robot_s)
                if detour_plan is None
                else float(detour_plan.execution_to_global(robot_s))
            )
            global_person_a_s = (
                float(person_a_s)
                if detour_plan is None
                else float(detour_plan.execution_to_global(person_a_s))
            )
            global_person_b_s = (
                None
                if person_b_s is None
                else (
                    float(person_b_s)
                    if detour_plan is None
                    else float(detour_plan.execution_to_global(person_b_s))
                )
            )
            _, global_robot_lateral = path.project(robot_now[:2])
            _, global_person_a_lateral = path.project(person_a_now[:2])
            global_person_b_lateral = (
                None if person_b_now is None else float(path.project(person_b_now[:2])[1])
            )
            obstacle_corridor_mask = bool(
                obstacle_corridor_progress_intervals
                and any(
                    float(start_m) <= global_robot_s <= float(end_m)
                    for start_m, end_m in obstacle_corridor_progress_intervals
                )
            )
            static_planner_state = (
                "FOLLOW_PATH" if detour_plan is None else detour_plan.phase(robot_s)
            )
            static_obstacle_index = (
                None if detour_plan is None else detour_plan.active_obstacle_index(robot_s)
            )
            route_yaw = float(execution_path.sample(robot_s, robot_lateral)[2])
            heading_error_deg = abs(math.degrees(wrap_angle(robot_now[2] - route_yaw)))
            gap_tolerance = float(setup[f"{distance_class}_tolerance_m"])
            distance_ok = abs(gap - target_gap) <= gap_tolerance
            bearing_tolerance = (
                float(setup["center_target_tolerance_deg"])
                if formation_class == "center"
                else float(setup["side_bearing_tolerance_deg"])
            )
            target_bearing_ok = abs(bearing_deg - target_bearing) <= bearing_tolerance
            if formation_class == "center":
                class_bearing_ok = abs(bearing_deg) <= float(setup["center_max_bearing_deg"])
            else:
                physical_tolerance = float(setup["side_bearing_tolerance_deg"])
                class_bearing_ok = (
                    float(setup["side_min_bearing_deg"]) - physical_tolerance
                    <= abs(bearing_deg)
                    <= float(setup["side_max_bearing_deg"]) + physical_tolerance
                )
            bearing_ok = target_bearing_ok and class_bearing_ok
            heading_ok = heading_error_deg <= float(setup["transition_heading_tolerance_deg"])
            if phase == "SETUP":
                projected_motion, _ = setup_motion.setup_path.project(robot_now[:2])
                setup_motion_progress = max(
                    setup_motion_progress,
                    min(float(projected_motion), setup_motion.path.length),
                )
            transition_reached = (
                setup_motion_progress
                >= setup_motion.transition_progress_m - float(setup["goal_tolerance_m"])
            )
            if (
                phase == "SETUP"
                and transition_reached
                and distance_ok
                and bearing_ok
                and heading_error_deg <= float(setup["transition_heading_tolerance_deg"])
            ):
                setup_complete = True
                start_signal = True
            if phase == "SETUP" and setup_elapsed >= float(setup["max_duration_s"]):
                raise RuntimeError(
                    f"{formation} setup timeout: gap={gap:.2f}, bearing={bearing_deg:.1f}"
                )

            relative = relative_pose(robot_now, follower_now)

            target_distance_m = physical_target_distance_m(robot_now, follower_now)
            person_a_relative = relative_pose(robot_now, person_a_now)
            target_camera_observation = actor_bbox_observation(
                target_actor,
                camera_actors["back"],
                intrinsics["back"],
                (back_spec.height, back_spec.width, 3),
            )
            target_camera_observation_geometry = deepcopy(target_camera_observation)
            person_a_camera_observation = actor_bbox_observation(
                follower,
                camera_actors["back"],
                intrinsics["back"],
                (back_spec.height, back_spec.width, 3),
            )
            person_b_camera_observation = (
                actor_bbox_observation(
                    distractor,
                    camera_actors["back"],
                    intrinsics["back"],
                    (back_spec.height, back_spec.width, 3),
                )
                if multiperson_enabled
                else None
            )
            if detour_plan is not None and static_obstacle_settings["depth_visibility"]["enabled"]:
                depth_settings = static_obstacle_settings["depth_visibility"]

                def with_depth(observation, actor):
                    return depth_aware_observation(
                        observation,
                        capture["back_depth"],
                        actor_distance(camera_actors["back"], actor),
                        distance_tolerance_m=float(depth_settings["distance_tolerance_m"]),
                        minimum_depth_support_ratio=float(depth_settings["minimum_support_ratio"]),
                    )

                target_camera_observation = with_depth(target_camera_observation, target_actor)
                person_a_camera_observation = with_depth(person_a_camera_observation, follower)
                if person_b_camera_observation is not None:
                    person_b_camera_observation = with_depth(
                        person_b_camera_observation, distractor
                    )
            static_clearance = {
                "robot": None,
                "person_a": None,
                "person_b": None,
            }
            if static_obstacle_actors:
                obstacle_footprints = [
                    actor_footprint_corners(actor) for actor in static_obstacle_actors
                ]

                def obstacle_clearance(actor):
                    footprint = actor_footprint_corners(actor)
                    return min(
                        convex_polygon_clearance(footprint, obstacle_footprint)
                        for obstacle_footprint in obstacle_footprints
                    )

                static_clearance["robot"] = obstacle_clearance(robot)
                static_clearance["person_a"] = obstacle_clearance(follower)
                if distractor is not None:
                    static_clearance["person_b"] = obstacle_clearance(distractor)
            geometry_collision_contacts = []
            if phase == "LEAD":
                robot_footprint = actor_footprint_corners(robot)
                collision_candidates = [
                    (actor, "static_obstacle") for actor in static_obstacle_actors
                ] + [(follower, "target" if active_target_slot == "A" else "distractor")]
                if distractor is not None:
                    collision_candidates.append(
                        (
                            distractor,
                            "target" if active_target_slot == "B" else "distractor",
                        )
                    )
                for actor, role in collision_candidates:
                    clearance = convex_polygon_clearance(
                        robot_footprint, actor_footprint_corners(actor)
                    )
                    if clearance < 0.0:
                        geometry_collision_contacts.append(
                            {
                                "actor_id": int(actor.id),
                                "actor_type": str(actor.type_id),
                                "actor_role": role,
                                "penetration_m": float(-clearance),
                            }
                        )
            geometry_collision_contacts, geometry_graze_contacts = qualify_geometry_contacts(
                geometry_collision_contacts,
                minimum_geometry_collision_penetration_m,
            )
            if geometry_graze_contacts:
                geometry_graze_frame_count += 1
                geometry_graze_maximum_penetration_m = max(
                    geometry_graze_maximum_penetration_m,
                    max(contact["penetration_m"] for contact in geometry_graze_contacts),
                )
            geometry_collision_gt = bool(geometry_collision_contacts)
            if geometry_collision_gt:
                geometry_collision_streak_frames += 1
                geometry_collision_longest_streak_frames = max(
                    geometry_collision_longest_streak_frames,
                    geometry_collision_streak_frames,
                )
                if active_geometry_collision_event is None:
                    active_geometry_collision_event = {
                        "start_frame": frame_index,
                        "duration_frames": 0,
                        "maximum_penetration_m": 0.0,
                        "actor_ids": [],
                        "actor_types": [],
                    }
                active_geometry_collision_event["duration_frames"] += 1
                active_geometry_collision_event["maximum_penetration_m"] = max(
                    active_geometry_collision_event["maximum_penetration_m"],
                    max(contact["penetration_m"] for contact in geometry_collision_contacts),
                )
                active_geometry_collision_event["actor_ids"] = sorted(
                    set(active_geometry_collision_event["actor_ids"])
                    | {contact["actor_id"] for contact in geometry_collision_contacts}
                )
                active_geometry_collision_event["actor_types"] = sorted(
                    set(active_geometry_collision_event["actor_types"])
                    | {contact["actor_type"] for contact in geometry_collision_contacts}
                )
            else:
                geometry_collision_streak_frames = 0
                if active_geometry_collision_event is not None:
                    geometry_collision_events.append(active_geometry_collision_event)
                    active_geometry_collision_event = None

            terminal_robot_arrived = False
            terminal_target_arrived = False
            terminal_goal_world_xy = None
            terminal_target_goal_world_xy = None
            robot_goal_distance_m = None
            target_goal_distance_m = None
            terminal_formation_ok = False
            terminal_reasonable_distance_ok = False
            if (
                phase == "LEAD"
                and completion is not None
                and completion["mode"] == "route_end"
                and completion.get("terminal_hold_s") is not None
            ):
                global_goal = float(path.length) - float(
                    lead["completion"].get("end_margin_m", 1.0)
                )
                terminal_goal_world_xy = np.asarray(path.sample(global_goal)[:2], dtype=np.float64)
                terminal_target_goal_world_xy = np.asarray(
                    execution_path.sample(
                        target_terminal_execution_progress
                        if target_terminal_execution_progress is not None
                        else completion["target_progress_m"]
                    )[:2],
                    dtype=np.float64,
                )
                robot_goal_distance_m = float(
                    np.linalg.norm(robot_now[:2] - terminal_goal_world_xy)
                )
                target_goal_distance_m = float(
                    np.linalg.norm(follower_now[:2] - terminal_target_goal_world_xy)
                )
                terminal_robot_arrived_raw = robot_goal_distance_m <= float(
                    completion["robot_goal_tolerance_m"]
                )

                terminal_robot_arrived = terminal_wait_controller.observe_robot_arrival(
                    terminal_robot_arrived_raw
                )
                if (
                    robot_trail_enabled
                    and terminal_robot_arrived
                    and terminal_target_goal_world_xy_latched is None
                ):
                    terminal_target_goal_world_xy_latched = (
                        robot_trail.anchor(
                            distance_behind_m=target_gap,
                            lateral_offset_m=(target_gap * math.tan(math.radians(target_bearing))),
                        )
                        .pose[:2]
                        .copy()
                    )
                if terminal_target_goal_world_xy_latched is not None:
                    terminal_target_goal_world_xy = terminal_target_goal_world_xy_latched.copy()
                    target_goal_distance_m = float(
                        np.linalg.norm(follower_now[:2] - terminal_target_goal_world_xy)
                    )
                terminal_target_arrived = target_goal_distance_m <= float(
                    completion["target_goal_tolerance_m"]
                )
                terminal_distance_range = [
                    float(value) for value in completion["terminal_distance_range_m"]
                ]
                terminal_reasonable_distance_range = [
                    float(value) for value in completion["terminal_reasonable_distance_range_m"]
                ]
                terminal_formation_ok = bool(
                    terminal_distance_range[0] <= target_distance_m <= terminal_distance_range[1]
                    and abs(bearing_deg - target_bearing)
                    <= float(completion["terminal_bearing_tolerance_deg"])
                )
                terminal_reasonable_distance_ok = bool(
                    terminal_reasonable_distance_range[0]
                    <= target_distance_m
                    <= terminal_reasonable_distance_range[1]
                )
                if (
                    terminal_robot_arrived
                    and terminal_target_arrived
                    and terminal_reasonable_distance_ok
                ):
                    terminal_contract_duration_s += dt
                else:
                    terminal_contract_duration_s = 0.0
                terminal_contract_satisfied = bool(
                    terminal_contract_duration_s >= float(completion["terminal_hold_s"])
                )
                terminal_wait_failure_reason = terminal_wait_controller.step(
                    robot_arrived=terminal_robot_arrived_raw,
                    contract_satisfied=terminal_contract_satisfied,
                    dt=dt,
                )
            distance_scale_target = float(distance_reaction_values["scale_target"])
            distance_scale_executed = float(distance_reaction_values["scale_executed"])
            target_control_observation = target_camera_observation
            if (
                target_loss_enabled
                and bool(target_loss_settings.get("ignore_static_occlusion_for_control", False))
                and target_camera_observation.get("loss_cause_gt") == "static_occlusion"
            ):
                target_control_observation = target_camera_observation_geometry
            target_control_visible = bool(target_control_observation["visible"])
            if target_loss_enabled:
                target_control_visible = target_visible_for_control(
                    target_control_observation,
                    float(target_loss_settings["minimum_bbox_visible_ratio"]),
                    back_spec.width,
                    int(target_loss_settings["horizontal_edge_margin_px"]),
                    int(target_loss_settings["minimum_edge_bbox_width_px"]),
                )
                if (
                    phase == "LEAD"
                    and active_target_slot == "A"
                    and bool(target_loss_settings.get("scripted_exit_only_for_control", False))
                    and not str(behavior).startswith("TARGET_EXIT")
                ):
                    target_control_visible = True
            if phase == "LEAD" and target_loss_controller is not None:
                target_loss_values = target_loss_controller.step(
                    visible=target_control_visible,
                    robot_progress_m=robot_s,
                    relative_pose=relative,
                    base_scale_target=distance_scale_target,
                    base_scale_executed=distance_scale_executed,
                    dt=dt,
                )
                reaction_values["scale_target"] = target_loss_values["scale_target"]
                reaction_values["scale_executed"] = target_loss_values["scale_executed"]
                reaction_values["speed_mps"] = target_loss_values["speed_mps"]

            target_edge_guard_active = (
                phase == "LEAD"
                and target_loss_enabled
                and target_requires_heading_hold(
                    target_control_observation,
                    back_spec.width,
                    int(target_loss_settings["horizontal_edge_margin_px"]),
                    int(target_loss_settings["heading_hold_max_edge_bbox_width_px"]),
                )
            )
            target_heading_hold_active = (
                phase == "LEAD"
                and target_loss_enabled
                and (target_edge_guard_active or target_loss_values["state"] != TRACKED)
            )
            if episode_spec is not None and episode_spec.get("leadbench"):
                target_loss_allowed_now = target_loss_allowed_at(
                    lead_time,
                    target_loss_allowed_intervals_s,
                    target_loss_enabled=target_loss_enabled,
                )
                behavior_failure_reason = behavior_failure_monitor.step(
                    lead_active=phase == "LEAD",
                    target_visible=bool(target_camera_observation["visible"]),
                    target_loss_allowed=target_loss_allowed_now,
                    robot_yaw_rad=float(robot_now[2]),
                    route_progress_m=float(global_robot_s),
                    dt=dt,
                    target_distance_m=target_distance_m,
                    absolute_target_distance_m=target_distance_m,
                )
                behavior_failure_values = behavior_failure_monitor.snapshot()
                if (
                    behavior_failure_reason is not None
                    and behavior_failure_reason not in behavior_failure_observed_reasons
                ):
                    behavior_failure_observed_reasons.add(behavior_failure_reason)
                    behavior_failure_events.append(
                        {
                            "frame_index": int(frame_index),
                            "reason": str(behavior_failure_reason),
                            "monitor": deepcopy(behavior_failure_values),
                        }
                    )

            nominal_progress = global_robot_s + nominal_speed * plan_dt * np.arange(1, horizon + 1)
            path_origin_global = path.sample(np.asarray([global_robot_s]), 0.0)
            reference_global = path.sample(nominal_progress, 0.0)
            if phase == "SETUP":
                expert_progress = setup_motion.future_progress(
                    setup_motion_progress,
                    horizon,
                    plan_dt,
                    float(setup["max_speed_mps"]),
                    nominal_speed,
                    float(setup["yaw_rate_deg_s"]),
                )
                expert_global = setup_motion.path.sample(expert_progress)
                scale_profile = np.ones(horizon, dtype=np.float64)
                scaled_global = reference_global
                lateral_profile = np.asarray(
                    [path.project(pose[:2])[1] for pose in expert_global],
                    dtype=np.float64,
                )
                cot_state = "setup"
            else:
                if (
                    target_loss_controller is not None
                    and target_loss_values["control_override_active"]
                ):
                    scale_profile = target_loss_controller.plan_scale_profile(
                        reaction_values["scale_target"], horizon, plan_dt
                    )
                else:
                    scale_profile = reaction.plan_scale_profile(
                        reaction_values["scale_target"], horizon, plan_dt
                    )
                future_distance = np.cumsum(nominal_speed * scale_profile * plan_dt)
                future_global_progress = global_robot_s + future_distance
                future_execution_progress = robot_s + future_distance
                scaled_global = path.sample(future_global_progress, 0.0)
                if target_heading_hold_active and detour_plan is None:
                    heading = float(robot_now[2])
                    direction = np.asarray([math.cos(heading), math.sin(heading)], dtype=np.float64)
                    expert_xy = robot_now[:2] + future_distance[:, None] * direction
                    expert_global = np.column_stack(
                        [expert_xy, np.full(horizon, heading, dtype=np.float64)]
                    )
                    lateral_profile = np.asarray(
                        [path.project(pose[:2])[1] for pose in expert_global],
                        dtype=np.float64,
                    )
                else:
                    lead_target_lateral = follower_lateral - gap * math.tan(
                        math.radians(target_bearing)
                    )
                    expert_global = execution_path.sample(
                        future_execution_progress, lead_target_lateral
                    )
                    lateral_profile = np.asarray(
                        [path.project(pose[:2])[1] for pose in expert_global],
                        dtype=np.float64,
                    )
                cot_state = (
                    target_loss_values["state"].lower()
                    if target_loss_controller is not None and target_loss_values["state"] != TRACKED
                    else reaction_name(reaction_values["scale_executed"])
                )
            reference_local = poses_to_local(reference_global, robot_now)
            path_origin_local = poses_to_local(path_origin_global, robot_now)[0]
            expert_local = poses_to_local(expert_global, robot_now)
            scaled_local = poses_to_local(scaled_global, robot_now)
            residual = expert_local - scaled_local
            residual[:, 2] = (residual[:, 2] + np.pi) % (2 * np.pi) - np.pi
            expert_output = expert_local.round(6)
            scaled_output = scaled_local.round(6)
            residual_output = expert_output - scaled_output
            residual_output[:, 2] = (residual_output[:, 2] + np.pi) % (2 * np.pi) - np.pi
            residual_output = residual_output.round(6)
            prompt = (
                referent_prompt(
                    target_referent.description,
                    distance_class,
                    formation_class,
                    setup_required=not direct_lead_start,
                )
                if multiperson_enabled
                else referent_prompt(
                    str(single_target_description),
                    distance_class,
                    formation_class,
                    setup_required=not direct_lead_start,
                )
                if single_target_description
                else (
                    f"Lead the follower at {distance_class} distance in the "
                    f"{formation_class} formation."
                    if direct_lead_start
                    else (
                        f"Set up and lead the follower at {distance_class} "
                        f"distance in the {formation_class} formation."
                    )
                )
            )
            path_progress_values = nominal_speed * plan_dt * np.arange(1, horizon + 1)
            if policy_runtime is not None:
                policy_decision = policy_runtime.step(
                    front_bgr=capture["front_rgb"],
                    back_bgr=capture["back_rgb"],
                    path_reference=reference_local,
                    path_progress=path_progress_values,
                    path_origin=path_origin_local,
                    instruction_prompt=prompt,
                    scale_executed=policy_scale_executed,
                    reaction_enabled=(phase == "LEAD" and not terminal_wait_controller.active),
                )
                if policy_decision is not None and policy_decision.fresh_prediction:
                    policy_global = poses_to_global(
                        policy_decision.action.waypoints_local, robot_now
                    )
                    policy_control_waypoint_index = policy_runtime.control_waypoint_index(
                        policy_decision.action
                    )
                    recovery_index = min(
                        len(reference_global) - 1,
                        int(
                            np.searchsorted(
                                path_progress_values, policy_runtime.controller_lookahead_m
                            )
                        ),
                    )
                    policy_route_lookahead_world = reference_global[recovery_index]
                    policy_scale_executed = float(
                        np.clip(policy_decision.action.scale_profile[0], 0.0, 1.0)
                    )
                    policy_latency_values.append(float(policy_decision.action.latency_ms))
            sync_ok = len(set(capture["sensor_frames"].values())) == 1
            baseline = gap if reaction is None else reaction.baseline_distance
            context = {
                "task_phase": phase,
                "setup_complete": setup_complete,
                "setup_stable_s": stable_time,
                "robot_speed": robot_v,
                "follower_speed": follower_v,
                "bearing_deg": bearing_deg,
                "robot_route_lateral_m": global_robot_lateral,
                "target_route_lateral_m": (
                    global_person_a_lateral
                    if active_target_slot == "A"
                    else global_person_b_lateral
                ),
                "frame": frame,
                "sync_ok": sync_ok,
                "calibration_status": front_spec.calibration_status.split(":", 1)[0],
                "prompt": prompt,
                "coord_text": coord_text(reference_local),
                "gap": target_distance_m,
                "route_progress_gap_m": gap,
                "relative_pose": relative,
                "route_xy": path.xy,
                "robot_pose": robot_now,
                "follower_pose": follower_now,
                "reference_global": reference_global,
                "expert_global": expert_global,
                "target_robot": setup_target[:2],
                "ground_z": surface_z,
                "reaction_state": cot_state,
                "target_observation_state": target_loss_values["state"],
                "target_control_visible": bool(target_control_visible),
                "target_exit_phase": target_exit_phase,
                "target_exit_direction_sign_gt": target_exit_direction_sign,
                "target_edge_guard_active": bool(target_edge_guard_active),
                "target_heading_hold_active": bool(target_heading_hold_active),
                "target_missing_duration_s": target_loss_values["missing_duration_s"],
                "robot_blind_travel_m": target_loss_values["blind_travel_m"],
                "behavior": behavior,
                "policy_id": (policy_id if policy_runtime is None else policy_runtime.policy_id),
                "policy_global": policy_global,
                "policy_scale_pred": (
                    None if policy_decision is None else policy_decision.action.scale
                ),
                "policy_scale_executed": (
                    None if policy_runtime is None else policy_scale_executed
                ),
                "policy_controller_stop_active": bool(
                    policy_runtime is not None
                    and policy_runtime.controller_stop_active(policy_scale_executed)
                ),
                "policy_latency_ms": (
                    None if policy_decision is None else policy_decision.action.latency_ms
                ),
                "policy_fresh_prediction": bool(
                    policy_decision is not None and policy_decision.fresh_prediction
                ),
                "policy_control_waypoint_index": policy_control_waypoint_index,
                "active_target_slot": active_target_slot,
                "instruction_revision": instruction_revision,
                "instruction_switch_event": bool(target_switch_values["instruction_switch_event"]),
                "time_since_target_switch_s": (
                    None
                    if switch_committed_lead_time is None or phase != "LEAD"
                    else max(0.0, lead_time - switch_committed_lead_time)
                ),
                "target_switch_gate_state": target_switch_values["target_switch_gate_state"],
                "distance_baseline": baseline,
                "distance_drift": reaction_values["distance_drift"],
                "scale_target": reaction_values["scale_target"],
                "scale_executed": reaction_values["scale_executed"],
                "static_planner_state": static_planner_state,
                "static_obstacle_index": static_obstacle_index,
                "static_clearance_m": static_clearance,
                "distractor_poses": ([] if distractor_now is None else [distractor_now]),
                "distractor_speeds": (
                    [] if distractor_actor is None else [actor_speed(distractor_actor)]
                ),
            }
            if debug is not None:
                if not debug.render(
                    capture,
                    context,
                    camera_actors,
                    intrinsics,
                    target_actor,
                    () if distractor_actor is None else (distractor_actor,),
                ):
                    break
            sample = {
                "bbox_contract_version": BBOX_CONTRACT_VERSION,
                "episode_id": episode_id,
                "frame_id": frame_index,
                "carla_frame": int(frame),
                "timestamp": frame_index * dt,
                "task_phase": phase,
                "lead_time": None if phase == "SETUP" else lead_time,
                "setup_complete_gt": bool(setup_complete),
                "setup_complete_event": bool(start_signal),
                "setup_stable_duration": stable_time,
                "setup_distance_valid": bool(distance_ok),
                "setup_bearing_valid": bool(bearing_ok),
                "setup_heading_valid": bool(heading_ok),
                "observer_armed": phase == "LEAD",
                "trajectory_loss_mask": 1,
                "reaction_loss_mask": int(phase == "LEAD"),
                "target_distance_class": distance_class,
                "target_formation": formation_class,
                "target_gap_m": target_gap,
                "target_bearing_deg": target_bearing,
                "formation_tracking_error_deg": bearing_deg - target_bearing,
                "side_sign": side_sign,
                "distance_bin": None if episode_spec is None else episode_spec["distance_bin"],
                "bearing_bin": None if episode_spec is None else episode_spec["bearing_bin"],
                "policy_id": (policy_id if policy_runtime is None else policy_runtime.policy_id),
                "scenario_policy_id": policy_id,
                "action_source": (
                    "expert"
                    if policy_runtime is None
                    else "human"
                    if policy_runtime.policy_id.startswith("human_teleop:")
                    else "model"
                ),
                "seed": seed,
                "distance_m": target_distance_m,
                "target_distance_m": target_distance_m,
                "target_forward_offset_m": float(relative[0]),
                "route_progress_gap_m": gap,
                "distance_baseline_m": baseline,
                "filtered_distance_m": reaction_values["filtered_distance"],
                "distance_drift_m": reaction_values["distance_drift"],
                "drift_persistence_s": reaction_values["positive_duration_s"],
                "bearing_deg": bearing_deg,
                "robot_route_lateral_m": float(global_robot_lateral),
                "target_route_lateral_m": float(
                    global_person_a_lateral
                    if active_target_slot == "A"
                    else global_person_b_lateral
                ),
                "target_route_progress_unwrapped_m": float(
                    global_person_a_s if active_target_slot == "A" else global_person_b_s
                ),
                "target_execution_progress_unwrapped_m": float(follower_s),
                "scale_target": reaction_values["scale_target"],
                "scale_executed": (
                    reaction_values["scale_executed"]
                    if policy_runtime is None
                    else policy_scale_executed
                ),
                "oracle_expert_scale_executed": reaction_values["scale_executed"],
                "policy_scale_pred": (
                    None if policy_decision is None else policy_decision.action.scale
                ),
                "policy_controller_stop_scale_threshold": (
                    None
                    if policy_runtime is None
                    else policy_runtime.controller_stop_scale_threshold
                ),
                "policy_controller_stop_active": bool(
                    policy_runtime is not None
                    and policy_runtime.controller_stop_active(policy_scale_executed)
                ),
                "policy_latency_ms": (
                    None if policy_decision is None else policy_decision.action.latency_ms
                ),
                "policy_fresh_prediction": bool(
                    policy_decision is not None and policy_decision.fresh_prediction
                ),
                "policy_input_frame_index": (
                    None if policy_decision is None else policy_decision.input_frame_index
                ),
                "policy_history_indices": (
                    [] if policy_decision is None else list(policy_decision.history_indices)
                ),
                "policy_waypoint_plan": (
                    None
                    if policy_decision is None
                    else policy_decision.action.waypoints_local.round(6).tolist()
                ),
                "policy_control_waypoint_index": policy_control_waypoint_index,
                "policy_predictions": (
                    None
                    if policy_decision is None
                    else jsonable(policy_decision.action.predictions)
                ),
                "expert_scale_profile": scale_profile.round(6).tolist(),
                "expert_lateral_profile": np.asarray(lateral_profile).round(6).tolist(),
                "reaction_state": cot_state,
                "cot_class": cot_state,
                "cot_phrase": cot_phrase(cot_state),
                "follower_behavior": behavior,
                "follower_reference_mode": follower_reference_mode,
                "target_trail_anchor_world": (
                    None
                    if target_trail_anchor is None
                    else target_trail_anchor.pose.round(6).tolist()
                ),
                "target_trail_anchor_progress_m": (
                    None
                    if target_trail_anchor is None
                    else float(target_trail_anchor.trail_progress_m)
                ),
                "target_trail_progress_gap_m": target_trail_progress_gap_m,
                "robot_trail_state": (None if robot_trail is None else robot_trail.snapshot()),
                "follower_target_speed_mps": follower_target,
                "follower_command_speed_mps": follower_command_speed,
                "robot_policy_input_whitelist": policy_input_whitelist,
                "robot_speed_mps": robot_v,
                "follower_speed_mps": follower_v,
                "robot_pose_world": robot_now.round(6).tolist(),
                "follower_pose_world": follower_now.round(6).tolist(),
                "follower_relative_pose": relative.round(6).tolist(),
                "route_hint": reference_local[:10].round(6).tolist(),
                "route_progress_unwrapped_m": float(global_robot_s),
                "execution_progress_unwrapped_m": float(robot_s),
                "route_lap": (int(math.floor(global_robot_s / path.length)) if path.closed else 0),
                "global_path_tensor": reference_local.round(6).tolist(),
                "path_origin": path_origin_local.round(6).tolist(),
                "path_reference": reference_local.round(6).tolist(),
                "path_progress": path_progress_values.round(6).tolist(),
                "coord_text": context["coord_text"],
                "expert_plan": expert_output.tolist(),
                "scaled_path": scaled_output.tolist(),
                "residual_gt": residual_output.tolist(),
                "sensor_frames": capture["sensor_frames"],
                "sync_ok": bool(sync_ok),
                "collision_events": capture.get("collision_events", []),
                "geometry_collision_gt": geometry_collision_gt,
                "geometry_collision_contacts": geometry_collision_contacts,
                "geometry_graze_contacts": geometry_graze_contacts,
                "geometry_collision_minimum_penetration_m": (
                    minimum_geometry_collision_penetration_m
                ),
                "geometry_collision_consecutive_frames": (geometry_collision_streak_frames),
                "obstacle_corridor_mask": obstacle_corridor_mask,
                "terminal_robot_arrived": terminal_robot_arrived,
                "terminal_target_arrived": terminal_target_arrived,
                "terminal_goal_world_xy": (
                    None
                    if terminal_goal_world_xy is None
                    else terminal_goal_world_xy.round(6).tolist()
                ),
                "terminal_target_goal_world_xy": (
                    None
                    if terminal_target_goal_world_xy is None
                    else terminal_target_goal_world_xy.round(6).tolist()
                ),
                "robot_goal_distance_m": robot_goal_distance_m,
                "target_goal_distance_m": target_goal_distance_m,
                "terminal_formation_ok": terminal_formation_ok,
                "terminal_reasonable_distance_ok": (terminal_reasonable_distance_ok),
                "terminal_contract_duration_s": terminal_contract_duration_s,
                "terminal_contract_satisfied": terminal_contract_satisfied,
                "terminal_wait_active": bool(terminal_wait_controller.active),
                "terminal_wait_elapsed_s": float(terminal_wait_controller.elapsed_s),
                "prompt": prompt,
                "instruction_revision": instruction_revision,
                "instruction_switch_event": bool(target_switch_values["instruction_switch_event"]),
                "previous_target_slot": switch_previous_slot,
                "requested_target_slot": (
                    target_switch_config.requested_target_slot
                    if target_switch_config.enabled
                    else None
                ),
                "active_target_slot": active_target_slot,
                "target_switch_progress_m": target_switch_values["target_switch_progress_m"],
                "time_since_target_switch_s": (
                    None
                    if switch_committed_lead_time is None or phase != "LEAD"
                    else max(0.0, lead_time - switch_committed_lead_time)
                ),
                "target_switch_valid_mask": int(target_switch_config.enabled),
                "target_switch_gate_state": target_switch_values["target_switch_gate_state"],
                "distance_reaction_scale_target": distance_scale_target,
                "distance_reaction_scale_executed": distance_scale_executed,
                "target_observation_state": target_loss_values["state"],
                "target_control_visible": bool(target_control_visible),
                "target_exit_phase": target_exit_phase,
                "target_edge_guard_active": bool(target_edge_guard_active),
                "target_heading_hold_active": bool(target_heading_hold_active),
                "target_missing_duration_s": target_loss_values["missing_duration_s"],
                "robot_blind_travel_m": target_loss_values["blind_travel_m"],
                "target_reacquired_duration_s": target_loss_values["reacquired_duration_s"],
                "target_last_seen_relative_pose": target_loss_values["last_seen_relative_pose"],
                "unexpected_target_loss_duration_s": behavior_failure_values[
                    "unexpected_target_loss_s"
                ],
                "target_loss_allowed_gt": bool(
                    target_loss_allowed_at(
                        lead_time,
                        target_loss_allowed_intervals_s,
                        target_loss_enabled=target_loss_enabled,
                    )
                ),
                "rotation_window_deg": behavior_failure_values["rotation_window_deg"],
                "reverse_route_progress_m": behavior_failure_values["reverse_progress_m"],
                "target_separation_limit_m": maximum_target_distance_m,
                "maximum_target_distance_observed_m": behavior_failure_values[
                    "maximum_target_distance_observed_m"
                ],
                "absolute_target_separation_limit_m": (absolute_maximum_target_distance_m),
                "maximum_absolute_target_distance_observed_m": (
                    behavior_failure_values["maximum_absolute_target_distance_observed_m"]
                ),
                "static_planner_state": static_planner_state,
                "static_obstacle_index": static_obstacle_index,
                "static_obstacle_mode": static_obstacle_mode,
                "static_obstacle_actor_id": (
                    None if not static_obstacle_actors else int(static_obstacle_actors[0].id)
                ),
                "static_obstacle_actor_ids": [int(actor.id) for actor in static_obstacle_actors],
                "static_obstacle_actor_poses_world": [
                    actor_pose(actor).round(6).tolist() for actor in static_obstacle_actors
                ],
                "static_crowd_actor_poses_world": [
                    actor_pose(actor).round(6).tolist() for actor in static_crowd_actors
                ],
                "static_obstacle_clearance_m": static_clearance,
                "static_collision_gt": bool(
                    any(value is not None and value < 0.0 for value in static_clearance.values())
                ),
            }
            if policy_runtime is not None:
                sample["policy_controller_command"] = policy_controller_command
            if multiperson_enabled:
                distractor_relative = relative_pose(robot_now, distractor_now)
                person_b_relative = relative_pose(robot_now, person_b_now)
                person_a_gap = robot_s - person_a_s
                person_b_gap = robot_s - person_b_s
                person_a_bearing = math.degrees(
                    math.atan2(person_a_lateral - robot_lateral, max(person_a_gap, 1e-3))
                )
                person_b_bearing = math.degrees(
                    math.atan2(person_b_lateral - robot_lateral, max(person_b_gap, 1e-3))
                )
                people_gt = [
                    {
                        "actor_id": int(follower.id),
                        "slot": "A",
                        "role": "target" if active_target_slot == "A" else "distractor",
                        "blueprint_id": person_a_referent.blueprint_id,
                        "description_id": person_a_referent.description_index,
                        "pose_world": person_a_now.round(6).tolist(),
                        "relative_pose": person_a_relative.round(6).tolist(),
                        "route_lateral_m": float(global_person_a_lateral),
                        "execution_route_lateral_m": float(person_a_lateral),
                        "distance_m": float(np.linalg.norm(person_a_relative[:2])),
                        "bearing_deg": person_a_bearing,
                        "speed_mps": actor_speed(follower),
                        "motion_state_gt": (
                            "SETUP_WAIT" if phase == "SETUP" else person_a_behavior
                        ),
                        "motion_script_phase_gt": target_exit_phase,
                        "camera_observation": person_a_camera_observation,
                    },
                    {
                        "actor_id": int(distractor.id),
                        "slot": "B",
                        "role": "target" if active_target_slot == "B" else "distractor",
                        "blueprint_id": person_b_referent.blueprint_id,
                        "description_id": person_b_referent.description_index,
                        "pose_world": person_b_now.round(6).tolist(),
                        "relative_pose": person_b_relative.round(6).tolist(),
                        "route_lateral_m": float(global_person_b_lateral),
                        "execution_route_lateral_m": float(person_b_lateral),
                        "route_progress_unwrapped_m": float(global_person_b_s),
                        "execution_progress_unwrapped_m": float(person_b_s),
                        "distance_m": float(np.linalg.norm(person_b_relative[:2])),
                        "bearing_deg": person_b_bearing,
                        "speed_mps": actor_speed(distractor),
                        "motion_state_gt": (
                            "SETUP_WAIT" if phase == "SETUP" else distractor_motion_phase
                        ),
                        "camera_observation": person_b_camera_observation,
                    },
                ]
                sample.update(
                    {
                        "referent_schema_version": int(multiperson["schema_version"]),
                        "counterfactual_pair_id": counterfactual_pair_id,
                        "target_slot": active_target_slot,
                        "target_actor_id": int(target_actor.id),
                        "target_blueprint_id": target_referent.blueprint_id,
                        "target_description_id": target_referent.description_index,
                        "target_description": target_referent.description,
                        "target_visible_debug": bool(target_camera_observation["visible"]),
                        "target_camera_observation": target_camera_observation,
                        "target_relative_pose": relative.round(6).tolist(),
                        "distractor_actor_ids": [int(distractor_actor.id)],
                        "distractor_blueprint_ids": [distractor_referent.blueprint_id],
                        "distractor_relative_poses": [distractor_relative.round(6).tolist()],
                        "distractor_poses_world": [distractor_now.round(6).tolist()],
                        "distractor_speeds_mps": [actor_speed(distractor_actor)],
                        "distractor_motion_phase": distractor_motion_phase,
                        "distractor_sfm_repulsion_mps": (distractor_sfm_repulsion_mps),
                        "distractor_robot_distance_m": pair_distance(distractor_actor, robot),
                        "distractor_route_progress_unwrapped_m": float(
                            global_person_a_s if active_target_slot == "B" else global_person_b_s
                        ),
                        "distractor_execution_progress_unwrapped_m": float(distractor_s),
                        "distractor_visible_debug": [
                            bool(
                                (
                                    person_a_camera_observation
                                    if active_target_slot == "B"
                                    else person_b_camera_observation
                                )["visible"]
                            )
                        ],
                        "target_distractor_distance_m": pair_distance(
                            target_actor, distractor_actor
                        ),
                        "target_only_expert": policy_runtime is None,
                        "control_attribution_source": (
                            f"person_{active_target_slot.lower()}"
                            if policy_runtime is None
                            else "human_rgb_path_language"
                            if policy_runtime.policy_id.startswith("human_teleop:")
                            else "model_rgb_path_language"
                        ),
                        "dynamic_lateral_formation": bool(
                            multiperson.get("dynamic_lateral_formation", False)
                        ),
                        "people_gt": people_gt,
                        "person_slot_states": {
                            "A": {
                                "actor_id": int(follower.id),
                                "pose_world": person_a_now.round(6).tolist(),
                                "speed_mps": actor_speed(follower),
                                "route_lateral_m": global_person_a_lateral,
                                "execution_route_lateral_m": person_a_lateral,
                                "motion_state": (
                                    "SETUP_WAIT" if phase == "SETUP" else person_a_behavior
                                ),
                                "motion_script_phase": target_exit_phase,
                            },
                            "B": {
                                "actor_id": int(distractor.id),
                                "pose_world": person_b_now.round(6).tolist(),
                                "speed_mps": actor_speed(distractor),
                                "route_lateral_m": global_person_b_lateral,
                                "execution_route_lateral_m": person_b_lateral,
                                "route_progress_unwrapped_m": float(global_person_b_s),
                                "execution_progress_unwrapped_m": float(person_b_s),
                                "motion_state": (
                                    "SETUP_WAIT" if phase == "SETUP" else distractor_motion_phase
                                ),
                            },
                        },
                    }
                )
            recorder.write(frame_index, capture, sample)
            previous_target_camera_observation = target_camera_observation
            previous_person_a_camera_observation = person_a_camera_observation
            previous_person_b_camera_observation = person_b_camera_observation
            if frame_index % 25 == 0:
                print(
                    f"[{policy_id}/{formation}] frame={frame_index} phase={phase} follower={behavior} "
                    f"gap={gap:.2f} drift={reaction_values['distance_drift']:+.2f} "
                    f"scale={reaction_values['scale_executed']:.2f}",
                    flush=True,
                )
            frame_index += 1
            maximum_collision_frames = int(
                benchmark_failure_rules.get("maximum_consecutive_geometry_collision_frames", 20)
            )
            if geometry_collision_streak_frames > maximum_collision_frames:
                termination_reason = "sustained_geometry_collision"
                print(
                    "[benchmark-failure] geometry collision persisted for "
                    f"{geometry_collision_streak_frames} frames "
                    f"(allowed={maximum_collision_frames})",
                    flush=True,
                )
                break
            if terminate_on_behavior_failure and behavior_failure_reason is not None:
                termination_reason = behavior_failure_reason
                print(
                    "[benchmark-failure] lead behavior monitor triggered "
                    f"{behavior_failure_reason}: {behavior_failure_values}",
                    flush=True,
                )
                break
            if terminal_wait_failure_reason is not None:
                termination_reason = terminal_wait_failure_reason
                print(
                    "[benchmark-failure] robot reached the route goal but the "
                    "joint terminal contract was not established within "
                    f"{terminal_wait_controller.timeout_s:.1f}s",
                    flush=True,
                )
                break
            if terminal_contract_satisfied:
                print(
                    "[benchmark-success] robot and target jointly held the "
                    "terminal reasonable-distance contract for "
                    f"{terminal_contract_duration_s:.1f}s",
                    flush=True,
                )
                break
            if (
                follower_goal_fast_fail is not None
                and phase == "LEAD"
                and target_goal_distance_m is not None
            ):
                route_lead_m = float(follower_s - robot_s)
                if follower_goal_fast_fail.step(
                    target=active_target_slot,
                    target_in_goal=terminal_target_arrived,
                    robot_arrived=terminal_robot_arrived,
                    target_speed_mps=follower_v,
                    route_lead_m=route_lead_m,
                    dt=dt,
                ):
                    termination_reason = FollowerGoalBeforeRobot.REASON
                    follower_goal_fast_fail_event = {
                        "frame_id": frame_index - 1,
                        "lead_time_s": lead_time,
                        "target_slot": active_target_slot,
                        "target_actor_id": int(target_actor.id),
                        "route_lead_m": route_lead_m,
                        "robot_goal_distance_m": robot_goal_distance_m,
                        "target_goal_distance_m": target_goal_distance_m,
                        "target_speed_mps": follower_v,
                        "duration_s": follower_goal_fast_fail.duration_s,
                        "hold_s": follower_goal_fast_fail.hold_s,
                        "max_speed_mps": follower_goal_fast_fail.max_speed_mps,
                    }
                    print(
                        f"[benchmark-failure] {termination_reason}: {follower_goal_fast_fail_event}",
                        flush=True,
                    )
                    break
            if overtake_fast_fail is not None and phase == "LEAD":
                route_lead_m = float(follower_s - robot_s)
                forward_m = target_forward_offset_m(robot_now, follower_now)
                if overtake_fast_fail.step(
                    target=active_target_slot,
                    route_lead_m=route_lead_m,
                    forward_m=forward_m,
                    dt=dt,
                    terminal=terminal_robot_arrived or terminal_wait_controller.active,
                ):
                    termination_reason = SustainedTargetOvertake.REASON
                    overtake_fast_fail_event = {
                        "frame_id": frame_index - 1,
                        "lead_time_s": lead_time,
                        "target_slot": active_target_slot,
                        "route_lead_m": route_lead_m,
                        "forward_m": forward_m,
                        "duration_s": overtake_fast_fail.duration_s,
                        "margin_m": overtake_fast_fail.margin_m,
                        "timeout_s": overtake_fast_fail.timeout_s,
                    }
                    print(
                        f"[benchmark-failure] {termination_reason}: {overtake_fast_fail_event}",
                        flush=True,
                    )
                    break
            if start_signal:
                person_a_baseline_distance = (
                    target_gap
                    if multiperson.get("switch_candidate_slot") == "A"
                    else robot_s - person_a_s
                )
                reaction = DistanceReactionController(
                    baseline_distance=reaction_baseline_distance,
                    nominal_speed=nominal_speed,
                    ema_tau_s=float(reaction_config["ema_tau_s"]),
                    keep_drift_m=float(reaction_config["keep_drift_m"]),
                    stop_drift_m=float(reaction_config["stop_drift_m"]),
                    persistence_s=float(reaction_config["persistence_s"]),
                    acceleration_mps2=float(reaction_config["acceleration_mps2"]),
                    deceleration_mps2=float(reaction_config["deceleration_mps2"]),
                )
                if target_loss_enabled:
                    target_loss_controller = TargetLossController(
                        TargetLossConfig.from_dict(target_loss_settings),
                        nominal_speed_mps=nominal_speed,
                    )
                phase = "LEAD"
                lead_time = 0.0
                lead_start_progress = float(robot_s)
                completion = lead_completion(lead, execution_path, lead_start_progress)
                if target_switch_config.enabled:
                    switch_end_progress = completion["target_progress_m"]
                    if switch_end_progress is None:
                        switch_end_progress = (
                            lead_start_progress + nominal_speed * completion["max_duration_s"]
                        )
                    target_switch_controller = TargetSwitchController(
                        target_switch_config,
                        initial_target_slot=active_target_slot,
                        start_progress_m=lead_start_progress,
                        end_progress_m=float(switch_end_progress),
                        dt=dt,
                    )
                stall_anchor_progress = float(robot_s)
                stall_anchor_time = 0.0
            elif phase == "SETUP":
                setup_elapsed += dt
            else:
                lead_time += dt
                if (
                    policy_runtime is not None
                    and episode_spec is not None
                    and episode_spec.get("leadbench")
                    and "target_overtake_margin_m" in benchmark_failure_rules
                ):
                    overtake_margin = float(
                        benchmark_failure_rules.get("target_overtake_margin_m", 1.0)
                    )
                    target_forward_m = target_forward_offset_m(robot_now, follower_now)
                    maximum_target_forward_offset_m = max(
                        maximum_target_forward_offset_m,
                        target_forward_m,
                    )
                    if target_forward_m >= overtake_margin:
                        target_overtake_duration_s += dt
                    else:
                        target_overtake_duration_s = 0.0

                if completion["mode"] == "duration":
                    if lead_time >= completion["max_duration_s"]:
                        break
                else:
                    if (
                        robot_s >= completion["target_progress_m"]
                        and completion.get("terminal_hold_s") is None
                    ):
                        break
                    expected_target_wait = target_wait_expected(
                        distance_scale_target=float(
                            distance_reaction_values.get("scale_target", 1.0)
                        ),
                        target_loss_override_active=bool(
                            target_loss_values.get("control_override_active", False)
                        ),
                        target_loss_state=str(target_loss_values.get("state", TRACKED)),
                        tracked_state=TRACKED,
                    )
                    if expected_target_wait:
                        stall_anchor_progress = float(robot_s)
                        stall_anchor_time = lead_time
                    elif robot_s - stall_anchor_progress >= completion["stall_progress_m"]:
                        stall_anchor_progress = float(robot_s)
                        stall_anchor_time = lead_time
                    elif lead_time - stall_anchor_time >= completion["stall_timeout_s"]:
                        message = (
                            f"{route_id} stalled before route completion: "
                            f"progress={robot_s - lead_start_progress:.2f}/"
                            f"{execution_path.length:.2f}m"
                        )
                        if episode_spec is not None and episode_spec.get("leadbench"):
                            termination_reason = "route_stall"
                            print(f"[benchmark-failure] {message}", flush=True)
                            break
                        raise RuntimeError(message)
                    if lead_time >= completion["max_duration_s"]:
                        message = (
                            f"{route_id} route completion timeout: "
                            f"progress={robot_s - lead_start_progress:.2f}/"
                            f"{execution_path.length:.2f}m"
                        )
                        if episode_spec is not None and episode_spec.get("leadbench"):
                            termination_reason = "route_timeout"
                            print(f"[benchmark-failure] {message}", flush=True)
                            break
                        raise RuntimeError(message)

        elapsed = time.time() - start_wall
        route_progress = (
            None
            if lead_start_progress is None
            else float(robot_progress_hint - lead_start_progress)
        )
        terminal_completion_enabled = bool(
            completion is not None
            and completion["mode"] == "route_end"
            and completion.get("terminal_hold_s") is not None
        )
        route_complete = bool(
            terminal_contract_satisfied
            if terminal_completion_enabled
            else (
                completion is not None
                and (
                    completion["mode"] == "duration"
                    or robot_progress_hint >= completion["target_progress_m"]
                )
            )
        )
        termination_reason = finalize_route_termination_reason(
            current_reason=termination_reason,
            benchmark_episode=bool(episode_spec is not None and episode_spec.get("leadbench")),
            route_end_completion=bool(completion is not None and completion["mode"] == "route_end"),
            route_complete=route_complete,
        )
        recorder.close(
            {
                "complete": route_complete,
                "setup_complete": setup_complete,
                "final_phase": phase,
                "completion_mode": None if completion is None else completion["mode"],
                "route_progress_m": route_progress,
                "lead_start_progress_m": lead_start_progress,
                "completion_target_progress_m": (
                    None if completion is None else completion["target_progress_m"]
                ),
                "route_length_m": float(path.length),
                "execution_route_length_m": float(execution_path.length),
                "route_complete": route_complete,
                "benchmark_failure": termination_reason is not None,
                "termination_reason": termination_reason,
                "target_overtake_duration_s": target_overtake_duration_s,
                "target_overtake_fast_fail": overtake_fast_fail_event,
                **(
                    {FollowerGoalBeforeRobot.REASON: follower_goal_fast_fail_event}
                    if follower_goal_fast_fail is not None
                    else {}
                ),
                "maximum_target_forward_offset_m": (maximum_target_forward_offset_m),
                "terminal_contract_version": (
                    "joint_physical_goal_reasonable_distance_v3"
                    if terminal_completion_enabled
                    else None
                ),
                "terminal_contract_satisfied": terminal_contract_satisfied,
                "terminal_contract_duration_s": terminal_contract_duration_s,
                "terminal_robot_goal_tolerance_m": (
                    None
                    if not terminal_completion_enabled
                    else completion["robot_goal_tolerance_m"]
                ),
                "terminal_target_goal_tolerance_m": (
                    None
                    if not terminal_completion_enabled
                    else completion["target_goal_tolerance_m"]
                ),
                "terminal_required_hold_s": (
                    None if not terminal_completion_enabled else completion["terminal_hold_s"]
                ),
                "terminal_instructed_distance_range_m": (
                    None
                    if not terminal_completion_enabled
                    else completion["terminal_distance_range_m"]
                ),
                "terminal_reasonable_distance_range_m": (
                    None
                    if not terminal_completion_enabled
                    else completion["terminal_reasonable_distance_range_m"]
                ),
                "terminal_bearing_required_for_lsr": False,
                "terminal_wait": terminal_wait_controller.snapshot(),
                "geometry_collision_longest_streak_frames": (
                    geometry_collision_longest_streak_frames
                ),
                "geometry_collision_minimum_penetration_m": (
                    minimum_geometry_collision_penetration_m
                ),
                "geometry_graze_frame_count": geometry_graze_frame_count,
                "geometry_graze_maximum_penetration_m": (geometry_graze_maximum_penetration_m),
                "robot_controller_nominal_speed_mps": (robot_controller_nominal_speed_mps),
                "controller_turn_speed_profile": controller_turn_speed_profile,
                **(
                    {"policy_waypoint_tracking_version": policy_runtime.waypoint_tracking_version}
                    if policy_runtime is not None
                    else {}
                ),
                "geometry_collision_events": geometry_collision_events
                + (
                    []
                    if active_geometry_collision_event is None
                    else [active_geometry_collision_event]
                ),
                "behavior_failure_monitor": behavior_failure_monitor.snapshot(),
                "behavior_failures_terminate_episode": (terminate_on_behavior_failure),
                "behavior_failure_events": behavior_failure_events,
                "follower_reference_mode": follower_reference_mode,
                "robot_trail_state": (None if robot_trail is None else robot_trail.snapshot()),
                "behavior_failure_contract": behavior_failure_monitor.contract(
                    target_loss_allowed=bool(
                        target_loss_enabled and target_loss_allowed_intervals_s
                    )
                ),
                "wall_seconds": elapsed,
                "all_sensor_frames_synchronized": True,
                "rollout_policy_id": (
                    policy_id if policy_runtime is None else policy_runtime.policy_id
                ),
                "policy_inference_count": len(policy_latency_values),
                "policy_mean_inference_ms": (
                    None if not policy_latency_values else float(np.mean(policy_latency_values))
                ),
                "policy_p95_inference_ms": (
                    None
                    if not policy_latency_values
                    else float(np.percentile(policy_latency_values, 95))
                ),
            }
        )
        finalize_realized_futures(recorder.root, dt, plan_dt, horizon)
        print(f"[done] {formation}: {frame_index} frames -> {recorder.root}", flush=True)
    except Exception:
        if recorder is not None:
            recorder.abort()
        raise
    finally:
        if debug is not None:
            debug.close()
        if rig is not None:
            rig.destroy()
        for actor in (*static_obstacle_actors, distractor, follower, robot):
            if actor is not None:
                try:
                    actor.destroy()
                except RuntimeError:
                    pass


def main(
    argv=None,
    policy_runtime=None,
    record_debug_video=True,
    benchmark_failure_rules=None,
    image_recording_mode="full",
    image_stride=1,
):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=INFRA_ROOT / "configs" / "episode.json"
    )
    parser.add_argument("--output", type=Path, default=INFRA_ROOT / "assets" / "episode")
    parser.add_argument(
        "--formation",
        choices=(
            "near-center",
            "far-center",
            "near-side",
            "far-side",
            "near-left",
            "far-left",
            "near-right",
            "far-right",
        ),
    )
    parser.add_argument("--episode-spec", type=Path)
    parser.add_argument("--target-slot", choices=("A", "B", "both"))
    parser.add_argument("--target-loss-mode", choices=("exit", "exit_return"))
    parser.add_argument(
        "--distractor-mode",
        choices=("hold_position", "pass_forward_exit", "accompany_target"),
    )
    parser.add_argument(
        "--static-obstacle-mode",
        choices=(
            "left_detour",
            "right_detour",
            "occlusion_recovery",
            "bench_left",
            "bin_right",
            "crowd_2",
            "crowd_3",
            "crowd_5",
            "mixed_3",
            "sequential_3_far",
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--display", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if args.static_obstacle_mode is not None:
        if args.target_loss_mode is not None or args.distractor_mode is not None:
            parser.error("static obstacles cannot combine scripted target/distractor exit")
        obstacle_config = config.get("static_obstacles")
        if obstacle_config is None:
            parser.error("config has no static_obstacles contract")
        obstacle_config["enabled"] = True
        obstacle_config["mode"] = args.static_obstacle_mode
        config["target_loss"].update(obstacle_config["temporary_occlusion_policy"])
        config["lead"]["schedule"] = [[0.6, "TRACK"]]
        mode_config = obstacle_config["modes"][args.static_obstacle_mode]
        if "distractor_follow_back_m" in mode_config:
            config["multiperson"]["distractor_follow_back_m"] = float(
                mode_config["distractor_follow_back_m"]
            )
        config["lead"]["duration_s"] = max(
            float(mode_config.get("lead_duration_s", 32.0)),
            float(config["lead"]["duration_s"]),
        )
        config["multiperson"]["distractor_behavior"]["mode"] = "steady_track"
        config["multiperson"]["counterfactual"]["pair_id"] = "static_obstacle"
        config["multiperson"]["counterfactual"]["target_slot"] = "A"
    if args.target_loss_mode is not None:
        if not config.get("target_loss", {}).get("enabled"):
            parser.error("--target-loss-mode requires target_loss.enabled=true")
        behavior = "TARGET_EXIT_RETURN" if args.target_loss_mode == "exit_return" else "TARGET_EXIT"
        schedule = config["lead"]["schedule"]
        replaced = False
        for event in schedule:
            if str(event[1]).startswith("TARGET_EXIT"):
                event[1] = behavior
                replaced = True
        if not replaced:
            parser.error("target-loss config has no TARGET_EXIT schedule event")
        config["target_loss"]["behavior_variant"] = args.target_loss_mode
        if args.target_loss_mode == "exit_return":
            config["lead"]["duration_s"] = max(28.0, float(config["lead"]["duration_s"]))
    if args.distractor_mode is not None:
        if args.target_loss_mode != "exit_return":
            parser.error("--distractor-mode requires --target-loss-mode exit_return")
        if args.target_slot not in {None, "A"}:
            parser.error("scripted distractors require target slot A")
        multiperson_config = config.get("multiperson", {})
        if not multiperson_config.get("enabled"):
            parser.error("--distractor-mode requires multiperson.enabled=true")
        behavior_config = multiperson_config.get("distractor_behavior")
        if behavior_config is None:
            parser.error("config has no multiperson.distractor_behavior contract")
        behavior_config["mode"] = args.distractor_mode
        script_separation = abs(
            float(
                behavior_config["accompany_target"].get(
                    "longitudinal_separation_m",
                    behavior_config["script_initial_longitudinal_offset_m"],
                )
                if args.distractor_mode == "accompany_target"
                else behavior_config["script_initial_longitudinal_offset_m"]
            )
        )
        multiperson_config["initial_longitudinal_offset_m"] = -script_separation
        multiperson_config["minimum_spawn_distance_m"] = max(
            float(multiperson_config["minimum_spawn_distance_m"]), 1.5
        )
    if (args.formation is None) == (args.episode_spec is None):
        parser.error("provide exactly one of --formation or --episode-spec")
    episode_spec = None if args.episode_spec is None else json.loads(args.episode_spec.read_text())
    formation = args.formation if episode_spec is None else episode_spec["formation"]
    args.output.mkdir(parents=True, exist_ok=True)
    import carla

    client = carla.Client(args.host, args.port)

    client.set_timeout(20.0)
    world = client.get_world()
    desired_map = config["map"] if episode_spec is None else episode_spec.get("map", config["map"])
    resolved_map = resolve_map_name(client, desired_map)
    if world.get_map().name.split("/")[-1] != resolved_map:
        world = client.load_world(resolved_map)
    original = configure_world(world, float(config["fixed_delta_seconds"]))
    try:
        target_slots = (
            ("A", "B")
            if args.target_slot == "both"
            else (args.target_slot,)
            if args.target_slot is not None
            else (None,)
        )
        for target_slot in target_slots:
            collection_config = deepcopy(config)
            if target_slot is not None:
                if not collection_config.get("multiperson", {}).get("enabled"):
                    parser.error("--target-slot requires multiperson.enabled=true")
                counterfactual = collection_config["multiperson"].setdefault("counterfactual", {})
                counterfactual["target_slot"] = target_slot
                if len(target_slots) > 1 and not counterfactual.get("pair_id"):
                    parser.error("--target-slot both requires counterfactual.pair_id")
            collect(
                world,
                carla,
                collection_config,
                formation,
                args.output,
                args.display,
                episode_spec,
                policy_runtime,
                record_debug_video,
                benchmark_failure_rules,
                image_recording_mode,
                image_stride,
            )
    finally:
        world.apply_settings(original)


if __name__ == "__main__":
    main()
