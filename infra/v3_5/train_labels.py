from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np


LABEL_CONTRACT_VERSION = "leadvla_v3_5_train_data_v1"
BBOX_CONTRACT_VERSION = "half_open_xyxy_v1"
OBSERVATION_STATES = {
    "TRACKED",
    "TEMPORARILY_MISSING",
    "LOST_WAIT",
    "REACQUIRING",
}


def half_open_bbox(observation: dict | None, width: int, height: int) -> dict:
    result = {
        "bbox_xyxy": None,
        "bbox_area_px": 0,
        "bbox_valid_mask": 0,
        "legacy_converted": False,
    }
    if not observation or not observation.get("visible"):
        return result
    bbox = observation.get("bbox_xyxy")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return result
    try:
        x0, y0, x1, y1 = [int(value) for value in bbox]
    except (TypeError, ValueError, OverflowError):
        return result
    version = observation.get("bbox_contract_version")
    if version is None:
        x1 += 1
        y1 += 1
        result["legacy_converted"] = True
    elif version != BBOX_CONTRACT_VERSION:
        raise ValueError(f"unsupported bbox contract {version}")
    x0, x1 = int(np.clip(x0, 0, width)), int(np.clip(x1, 0, width))
    y0, y1 = int(np.clip(y0, 0, height)), int(np.clip(y1, 0, height))
    if x1 <= x0 or y1 <= y0:
        return result
    result.update(
        bbox_xyxy=[x0, y0, x1, y1],
        bbox_area_px=(x1 - x0) * (y1 - y0),
        bbox_valid_mask=1,
    )
    return result


def lateral_label(bearing_deg: float, center_half_width_deg: float) -> str:
    if float(bearing_deg) < -float(center_half_width_deg):
        return "RIGHT"
    if float(bearing_deg) > float(center_half_width_deg):
        return "LEFT"
    return "CENTER"


def distance_label(distance_m: float, target_gap_m: float, tolerance_m: float) -> str:
    error = float(distance_m) - float(target_gap_m)
    if error < -float(tolerance_m):
        return "TOO_CLOSE"
    if error > float(tolerance_m):
        return "TOO_FAR"
    return "IN_RANGE"


@dataclass
class MotionLabeler:
    config: dict
    dt: float

    def __post_init__(self):
        self.reset()

    def reset(self) -> None:
        self.state = "MOVING"
        self.ema = None
        self.history: list[float] = []
        self.valid_duration = 0.0
        self.slow_enter = 0.0
        self.slow_exit = 0.0
        self.stop_enter = 0.0
        self.stop_exit = 0.0
        self.segment_key = None

    def step(self, speed_mps: float, valid: bool, segment_key) -> dict:
        if not valid or (self.segment_key is not None and segment_key != self.segment_key):
            self.reset()
        self.segment_key = segment_key
        if not valid:
            return self._result(0, 0.0)

        speed = float(speed_mps)
        if self.ema is None:
            self.ema = speed
        else:
            alpha = 1.0 - math.exp(-self.dt / float(self.config["ema_tau_s"]))
            self.ema += alpha * (speed - self.ema)
        self.history.append(float(self.ema))
        history_steps = int(round(float(self.config["history_s"]) / self.dt))
        slope = 0.0
        if len(self.history) > history_steps:
            slope = (self.history[-1] - self.history[-1 - history_steps]) / (
                history_steps * self.dt
            )
        self.valid_duration += self.dt

        self.stop_enter = (
            self.stop_enter + self.dt
            if self.ema <= float(self.config["stopped_enter_mps"])
            else 0.0
        )
        self.stop_exit = (
            self.stop_exit + self.dt if self.ema > float(self.config["stopped_exit_mps"]) else 0.0
        )
        self.slow_enter = (
            self.slow_enter + self.dt
            if slope <= float(self.config["slowing_enter_mps2"])
            and len(self.history) > history_steps
            else 0.0
        )
        self.slow_exit = (
            self.slow_exit + self.dt
            if slope > float(self.config["slowing_exit_mps2"]) and len(self.history) > history_steps
            else 0.0
        )

        if self.state in {"MOVING", "SLOWING"} and self.stop_enter + 1e-9 >= float(
            self.config["stopped_enter_s"]
        ):
            self.state = "STOPPED"
            self.slow_enter = self.slow_exit = 0.0
        elif self.state == "STOPPED":
            if self.stop_exit + 1e-9 >= float(self.config["stopped_exit_s"]):
                self.state = "MOVING"
                self.stop_enter = self.stop_exit = 0.0
        elif self.state == "MOVING":
            if self.slow_enter + 1e-9 >= float(self.config["slowing_enter_s"]):
                self.state = "SLOWING"
                self.slow_exit = 0.0
        elif self.state == "SLOWING" and self.slow_exit + 1e-9 >= float(
            self.config["slowing_exit_s"]
        ):
            self.state = "MOVING"
            self.slow_enter = self.slow_exit = 0.0

        mask = int(
            self.valid_duration + 1e-9 >= float(self.config["history_s"])
            and len(self.history) > history_steps
        )
        return self._result(mask, slope)

    def _result(self, mask: int, slope: float) -> dict:
        return {
            "target_motion_state_gt": self.state,
            "motion_valid_mask": int(mask),
            "target_speed_filtered_mps": (None if self.ema is None else round(float(self.ema), 6)),
            "target_accel_filtered_mps2": round(float(slope), 6),
        }


@dataclass
class FormationLabeler:
    config: dict
    dt: float

    def __post_init__(self):
        self.reset(None)

    def reset(self, segment_key) -> None:
        self.state = "ACQUIRING"
        self.segment_key = segment_key
        self.strict_duration = 0.0
        self.outer_duration = 0.0

    def step(
        self,
        *,
        distance_error_m: float,
        bearing_error_deg: float,
        distance_tolerance_m: float,
        bearing_tolerance_deg: float,
        feasible: bool,
        valid: bool,
        segment_key,
    ) -> dict:
        if segment_key != self.segment_key:
            self.reset(segment_key)
        strict = abs(float(distance_error_m)) <= float(distance_tolerance_m) and abs(
            float(bearing_error_deg)
        ) <= float(bearing_tolerance_deg)
        outer = abs(float(distance_error_m)) > float(self.config["outer_tolerance_scale"]) * float(
            distance_tolerance_m
        ) or abs(float(bearing_error_deg)) > float(self.config["outer_tolerance_scale"]) * float(
            bearing_tolerance_deg
        )
        if valid and feasible:
            self.strict_duration = self.strict_duration + self.dt if strict else 0.0
            self.outer_duration = self.outer_duration + self.dt if outer else 0.0
            if self.state in {"ACQUIRING", "CORRECTING"} and (
                self.strict_duration + 1e-9 >= float(self.config["establish_s"])
            ):
                self.state = "MAINTAINING"
                self.outer_duration = 0.0
            elif self.state == "MAINTAINING" and (
                self.outer_duration + 1e-9 >= float(self.config["correcting_enter_s"])
            ):
                self.state = "CORRECTING"
                self.strict_duration = 0.0
        else:
            self.strict_duration = self.outer_duration = 0.0
        return {
            "formation_state_gt": self.state,
            "formation_valid_mask": int(valid and feasible),
            "formation_feasible_gt": int(feasible),
            "formation_satisfied_gt": int(strict),
        }


def target_person(row: dict) -> dict:
    targets = [person for person in row.get("people_gt", []) if person.get("role") == "target"]
    if len(targets) != 1:
        raise ValueError(f"frame {row.get('frame_id')}: expected one active target")
    return targets[0]


def episode_static_grid(episode_root: Path) -> dict | None:
    path = episode_root / "static_obstacle_scene.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    return {
        "planning_grid": np.asarray(data["planning_grid"], dtype=bool),
        "world_min": np.asarray(data["world_min"], dtype=np.float64),
        "resolution": float(data["resolution"]),
    }


def plan_is_collision_free(row: dict, static_grid: dict | None) -> bool:
    if static_grid is None:
        return True
    robot = np.asarray(row["robot_pose_world"], dtype=np.float64)
    local = np.asarray(row["expert_plan"], dtype=np.float64)
    cosine, sine = math.cos(float(robot[2])), math.sin(float(robot[2]))
    world_xy = np.column_stack(
        [
            robot[0] + cosine * local[:, 0] - sine * local[:, 1],
            robot[1] + sine * local[:, 0] + cosine * local[:, 1],
        ]
    )
    cells = np.floor((world_xy - static_grid["world_min"][:2]) / static_grid["resolution"]).astype(
        np.int64
    )
    cols, rows = cells[:, 0], cells[:, 1]
    grid = static_grid["planning_grid"]
    inside = (rows >= 0) & (rows < grid.shape[0]) & (cols >= 0) & (cols < grid.shape[1])
    return bool(inside.all() and grid[rows, cols].all())
