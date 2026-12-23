from __future__ import annotations

from dataclasses import dataclass

import numpy as np


TRACKED = "TRACKED"
TEMPORARILY_MISSING = "TEMPORARILY_MISSING"
LOST_WAIT = "LOST_WAIT"
REACQUIRING = "REACQUIRING"


def target_near_horizontal_edge(observation: dict | None, width: int, margin_px: int) -> bool:
    if not observation or not observation.get("visible"):
        return False
    bbox = observation.get("bbox_xyxy")
    if bbox is None:
        return False
    x0, _, x1, _ = bbox
    margin = max(0, int(margin_px))
    return int(x0) <= margin or int(x1) >= int(width) - margin


def target_requires_heading_hold(
    observation: dict | None,
    image_width: int,
    edge_margin_px: int,
    maximum_edge_bbox_width_px: int,
) -> bool:
    if not target_near_horizontal_edge(observation, image_width, edge_margin_px):
        return False
    x0, _, x1, _ = observation["bbox_xyxy"]
    return int(x1) - int(x0) <= int(maximum_edge_bbox_width_px)


def target_visible_for_control(
    observation: dict | None,
    minimum_visible_ratio: float,
    image_width: int,
    edge_margin_px: int,
    minimum_edge_bbox_width_px: int,
) -> bool:
    if not (
        observation
        and observation.get("visible")
        and float(observation.get("bbox_visible_ratio", 0.0)) >= float(minimum_visible_ratio)
    ):
        return False
    bbox = observation.get("bbox_xyxy")
    if bbox is None:
        return False
    bbox_width = int(bbox[2]) - int(bbox[0])
    if target_near_horizontal_edge(observation, image_width, edge_margin_px):
        return bbox_width >= int(minimum_edge_bbox_width_px)
    return True


def target_rejoin_required(
    exit_phase: str,
    observation_state: str,
    gap_m: float,
    target_gap_m: float,
    tolerance_m: float,
) -> bool:
    if exit_phase != "complete":
        return False
    return observation_state in {LOST_WAIT, REACQUIRING} or abs(
        float(gap_m) - float(target_gap_m)
    ) > float(tolerance_m)


@dataclass(frozen=True)
class TargetLossConfig:
    missing_grace_s: float
    max_blind_travel_m: float
    temporary_scale_cap: float
    braking_duration_s: float
    reacquisition_confirmation_s: float

    @classmethod
    def from_dict(cls, value: dict) -> "TargetLossConfig":
        return cls(**{field: float(value[field]) for field in cls.__dataclass_fields__})


class TargetLossController:
    def __init__(self, config: TargetLossConfig, nominal_speed_mps: float):
        self.config = config
        self.nominal_speed_mps = float(nominal_speed_mps)
        self.state = TRACKED
        self.missing_duration_s = 0.0
        self.blind_start_progress_m: float | None = None
        self.blind_travel_m = 0.0
        self.reacquired_duration_s = 0.0
        self.last_seen_relative_pose: list[float] | None = None
        self.scale = 1.0
        self.resume_active = False

    def _move_scale(self, target: float, dt: float) -> float:
        max_delta = float(dt) / max(self.config.braking_duration_s, 1e-6)
        self.scale += float(np.clip(target - self.scale, -max_delta, max_delta))
        self.scale = float(np.clip(self.scale, 0.0, 1.0))
        return self.scale

    def step(
        self,
        *,
        visible: bool,
        robot_progress_m: float,
        relative_pose: np.ndarray,
        base_scale_target: float,
        base_scale_executed: float,
        dt: float,
    ) -> dict:
        progress = float(robot_progress_m)
        visible = bool(visible)
        entered_tracked_from_reacquisition = False
        if visible:
            self.last_seen_relative_pose = (
                np.asarray(relative_pose, dtype=np.float64).round(6).tolist()
            )

        if self.state == TRACKED:
            if visible:
                self.missing_duration_s = 0.0
                self.blind_start_progress_m = None
                self.blind_travel_m = 0.0
            else:
                self.state = TEMPORARILY_MISSING
                self.missing_duration_s = float(dt)
                self.blind_start_progress_m = progress
        elif self.state == TEMPORARILY_MISSING:
            if visible:
                self.state = TRACKED
                self.missing_duration_s = 0.0
                self.blind_start_progress_m = None
                self.blind_travel_m = 0.0
            else:
                self.missing_duration_s += float(dt)
                self.blind_travel_m = max(0.0, progress - float(self.blind_start_progress_m))
                if (
                    self.missing_duration_s >= self.config.missing_grace_s
                    or self.blind_travel_m >= self.config.max_blind_travel_m
                ):
                    self.state = LOST_WAIT
        elif self.state == LOST_WAIT:
            if visible:
                self.state = REACQUIRING
                self.reacquired_duration_s = float(dt)
            else:
                self.missing_duration_s += float(dt)
                self.blind_travel_m = max(0.0, progress - float(self.blind_start_progress_m))
        elif self.state == REACQUIRING:
            if visible:
                self.reacquired_duration_s += float(dt)
                if self.reacquired_duration_s >= self.config.reacquisition_confirmation_s:
                    self.state = TRACKED
                    self.resume_active = True
                    entered_tracked_from_reacquisition = True
                    self.missing_duration_s = 0.0
                    self.blind_start_progress_m = None
                    self.blind_travel_m = 0.0
                    self.reacquired_duration_s = 0.0
            else:
                self.state = LOST_WAIT
                self.reacquired_duration_s = 0.0

        if self.state == TRACKED:
            scale_target = float(base_scale_target)
            if self.resume_active:
                self._move_scale(float(base_scale_executed), dt)
                if (
                    not entered_tracked_from_reacquisition
                    and float(base_scale_executed) > 1e-6
                    and abs(self.scale - float(base_scale_executed)) <= 1e-6
                ):
                    self.resume_active = False
            else:
                self.scale = float(base_scale_executed)
        elif self.state == TEMPORARILY_MISSING:
            scale_target = min(float(base_scale_target), self.config.temporary_scale_cap)
            self._move_scale(scale_target, dt)
        else:
            scale_target = 0.0
            self._move_scale(0.0, dt)

        return {
            "state": self.state,
            "control_override_active": self.state != TRACKED or self.resume_active,
            "scale_target": scale_target,
            "scale_executed": self.scale,
            "speed_mps": self.scale * self.nominal_speed_mps,
            "missing_duration_s": self.missing_duration_s,
            "blind_travel_m": self.blind_travel_m,
            "reacquired_duration_s": self.reacquired_duration_s,
            "last_seen_relative_pose": self.last_seen_relative_pose,
        }

    def plan_scale_profile(self, scale_target: float, horizon: int, dt: float) -> np.ndarray:
        scale = float(self.scale)
        profile = np.empty(int(horizon), dtype=np.float64)
        max_delta = float(dt) / max(self.config.braking_duration_s, 1e-6)
        for index in range(int(horizon)):
            scale += float(np.clip(float(scale_target) - scale, -max_delta, max_delta))
            scale = float(np.clip(scale, 0.0, 1.0))
            profile[index] = scale
        return profile
