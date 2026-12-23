from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INFRA_ROOT = HERE.parent
sys.path.insert(0, str(INFRA_ROOT))

from rendering.sensors import CameraSpec


def wrap_angle(angle):
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def actor_pose(actor):
    transform = actor.get_transform()
    return np.asarray(
        [transform.location.x, transform.location.y, math.radians(transform.rotation.yaw)],
        dtype=np.float64,
    )


def actor_speed(actor):
    velocity = actor.get_velocity()
    return float(math.hypot(velocity.x, velocity.y))


def spawn_walker(world, carla, blueprint_ids, pose, z_m):
    library = world.get_blueprint_library()
    errors = []
    for blueprint_id in blueprint_ids:
        matches = library.filter(blueprint_id)
        if not matches:
            errors.append(f"{blueprint_id}: unavailable")
            continue
        blueprint = matches[0]
        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "true")
        transform = carla.Transform(
            carla.Location(x=float(pose[0]), y=float(pose[1]), z=float(z_m)),
            carla.Rotation(yaw=math.degrees(float(pose[2]))),
        )
        actor = world.try_spawn_actor(blueprint, transform)
        if actor is None:
            errors.append(f"{blueprint_id}: spawn rejected")
            continue
        actor.set_simulate_physics(True)
        return actor, blueprint.id
    raise RuntimeError("unable to spawn physics walker: " + "; ".join(errors))


def stop_walker(actor, carla):
    actor.apply_control(carla.WalkerControl(direction=carla.Vector3D(), speed=0.0, jump=False))


def command_toward(actor, target_xy, max_speed, carla, goal_tolerance, target_yaw=None):
    transform = actor.get_transform()
    position = np.asarray([transform.location.x, transform.location.y], dtype=np.float64)
    delta = np.asarray(target_xy, dtype=np.float64) - position
    distance = float(np.linalg.norm(delta))
    if distance <= goal_tolerance:
        stop_walker(actor, carla)
        if target_yaw is not None:
            transform.rotation.yaw = math.degrees(float(target_yaw))
            actor.set_transform(transform)
        return 0.0, distance
    direction_xy = delta / max(distance, 1e-9)
    speed = min(float(max_speed), 1.2 * distance)
    direction = carla.Vector3D(x=float(direction_xy[0]), y=float(direction_xy[1]), z=0.0)
    actor.apply_control(carla.WalkerControl(direction=direction, speed=speed, jump=False))

    transform.rotation.yaw = math.degrees(math.atan2(direction_xy[1], direction_xy[0]))
    actor.set_transform(transform)
    return speed, distance


def camera_specs(config):
    camera = config["camera"]
    status = camera["calibration_status"]
    if "front" in camera and "back" in camera:

        def build(view):
            spec = camera[view]
            return CameraSpec(
                width=int(spec["width"]),
                height=int(spec["height"]),
                fov_deg=float(spec["fov_deg"]),
                x_m=float(spec["x_m"]),
                y_m=float(spec["y_m"]),
                z_m=float(spec["z_m"]),
                pitch_deg=float(spec["pitch_deg"]),
                yaw_deg=float(spec["yaw_deg"]),
                roll_deg=float(spec.get("roll_deg", 0.0)),
                calibration_status=status,
            )

        front, back = build("front"), build("back")
    else:
        common = dict(
            width=int(camera["width"]),
            height=int(camera["height"]),
            fov_deg=float(camera["fov_deg"]),
            y_m=float(camera["y_m"]),
            z_m=float(camera["z_m"]),
            calibration_status=status,
        )
        front = CameraSpec(
            x_m=float(camera["front_x_m"]),
            pitch_deg=float(camera["front_pitch_deg"]),
            yaw_deg=0.0,
            **common,
        )
        back = CameraSpec(
            x_m=float(camera["back_x_m"]),
            pitch_deg=float(camera["back_pitch_deg"]),
            yaw_deg=180.0,
            **common,
        )
    third_cfg = config["third_camera"]
    third = CameraSpec(
        width=int(third_cfg["width"]),
        height=int(third_cfg["height"]),
        fov_deg=float(third_cfg["fov_deg"]),
        x_m=float(third_cfg["x_m"]),
        y_m=float(third_cfg["y_m"]),
        z_m=float(third_cfg["z_m"]),
        pitch_deg=float(third_cfg["pitch_deg"]),
        yaw_deg=float(third_cfg["yaw_deg"]),
        roll_deg=float(third_cfg.get("roll_deg", 0.0)),
        calibration_status="debug_only",
    )
    return front, back, third


def local_to_global(local_poses, origin):
    c, s = math.cos(origin[2]), math.sin(origin[2])
    x = origin[0] + c * local_poses[:, 0] - s * local_poses[:, 1]
    y = origin[1] + s * local_poses[:, 0] + c * local_poses[:, 1]
    yaw = (origin[2] + local_poses[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return np.stack([x, y, yaw], axis=1)


def relative_pose(robot_pose, follower_pose):
    delta = follower_pose[:2] - robot_pose[:2]
    c, s = math.cos(robot_pose[2]), math.sin(robot_pose[2])
    return np.asarray(
        [
            c * delta[0] + s * delta[1],
            -s * delta[0] + c * delta[1],
            wrap_angle(follower_pose[2] - robot_pose[2]),
        ],
        dtype=np.float64,
    )


def coord_text(path_reference):
    points = " ".join(f"({x:.2f},{y:.2f})" for x, y in path_reference[:, :2])
    return f"Route waypoints (meters, forward,left): {points}."
