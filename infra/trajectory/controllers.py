from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .path import ArcLengthPath


BEHAVIOR_IDS = {"TRACK": 0, "LAG": 1, "STOP": 2, "CATCH_UP": 3, "HESITATE": 4}


def move_toward(value: float, target: float, max_delta: float) -> float:
    return float(value + np.clip(target - value, -max_delta, max_delta))


@dataclass
class FollowerController:
    nominal_speed: float
    lag_speed: float
    catch_up_speed: float
    acceleration: float
    deceleration: float
    speed: float = 0.0

    def target_speed(self, mode: str, gap: float, target_gap: float, robot_speed: float) -> float:
        if mode == "TRACK":
            return self.nominal_speed
        if mode == "LAG":
            return self.lag_speed
        if mode == "STOP":
            return 0.0
        if mode == "CATCH_UP":
            return float(np.clip(robot_speed + 0.7 * (gap - target_gap), 0.0, self.catch_up_speed))
        if mode == "HESITATE":
            return 0.35 * self.nominal_speed
        raise ValueError(f"unknown follower mode {mode}")

    def step(
        self, mode: str, gap: float, target_gap: float, robot_speed: float, dt: float
    ) -> float:
        target = self.target_speed(mode, gap, target_gap, robot_speed)
        rate = self.acceleration if target >= self.speed else self.deceleration
        self.speed = move_toward(self.speed, target, rate * dt)
        return self.speed


@dataclass
class RobotExpertController:
    nominal_speed: float
    gap_gain: float
    acceleration: float
    deceleration: float
    lateral_speed: float
    scale: float = 1.0
    lateral: float = 0.0

    def targets(self, follower_speed: float, gap: float, target_gap: float, lateral_target: float):
        speed_target = np.clip(
            follower_speed + self.gap_gain * (target_gap - gap),
            0.0,
            self.nominal_speed,
        )
        return float(speed_target / self.nominal_speed), float(lateral_target)

    def step(self, scale_target: float, lateral_target: float, dt: float):
        speed_target = scale_target * self.nominal_speed
        speed = self.scale * self.nominal_speed
        rate = self.acceleration if speed_target >= speed else self.deceleration
        speed = move_toward(speed, speed_target, rate * dt)
        self.scale = float(speed / self.nominal_speed)
        self.lateral = move_toward(self.lateral, lateral_target, self.lateral_speed * dt)
        return speed, self.lateral

    def plan(
        self,
        path: ArcLengthPath,
        current_s: float,
        current_pose: np.ndarray,
        scale_target: float,
        lateral_target: float,
        horizon: int,
        dt: float,
    ):
        scale = self.scale
        lateral = self.lateral
        progress = float(current_s)
        poses = np.empty((horizon, 3), dtype=np.float64)
        scale_profile = np.empty(horizon, dtype=np.float64)
        lateral_profile = np.empty(horizon, dtype=np.float64)
        for i in range(horizon):
            speed_target = scale_target * self.nominal_speed
            speed = scale * self.nominal_speed
            rate = self.acceleration if speed_target >= speed else self.deceleration
            speed = move_toward(speed, speed_target, rate * dt)
            scale = speed / self.nominal_speed
            lateral = move_toward(lateral, lateral_target, self.lateral_speed * dt)
            progress = min(path.length, progress + speed * dt)
            poses[i] = path.sample(progress, lateral)
            scale_profile[i] = scale
            lateral_profile[i] = lateral
        local = poses_to_local(poses, current_pose)
        return local, scale_profile, lateral_profile


@dataclass
class DistanceReactionController:
    baseline_distance: float
    nominal_speed: float
    ema_tau_s: float
    keep_drift_m: float
    stop_drift_m: float
    persistence_s: float
    acceleration_mps2: float
    deceleration_mps2: float
    filtered_distance: float | None = None
    scale: float = 1.0
    positive_duration_s: float = 0.0

    def __post_init__(self):
        if self.stop_drift_m <= self.keep_drift_m:
            raise ValueError("stop_drift_m must be greater than keep_drift_m")
        if self.nominal_speed <= 0.0:
            raise ValueError("nominal_speed must be positive")
        if self.filtered_distance is None:
            self.filtered_distance = float(self.baseline_distance)

    def observe(self, distance: float, dt: float):
        alpha = 1.0 - np.exp(-float(dt) / max(float(self.ema_tau_s), 1e-6))
        self.filtered_distance += alpha * (float(distance) - self.filtered_distance)
        drift = float(self.filtered_distance - self.baseline_distance)
        if drift > self.keep_drift_m:
            self.positive_duration_s += float(dt)
        else:
            self.positive_duration_s = 0.0
        if self.positive_duration_s < self.persistence_s:
            scale_target = 1.0
        else:
            z = float(
                np.clip(
                    (drift - self.keep_drift_m) / (self.stop_drift_m - self.keep_drift_m), 0.0, 1.0
                )
            )
            smooth = z * z * (3.0 - 2.0 * z)
            scale_target = 1.0 - smooth
        return scale_target, drift

    def step(self, distance: float, dt: float):
        scale_target, drift = self.observe(distance, dt)
        target_speed = scale_target * self.nominal_speed
        speed = self.scale * self.nominal_speed
        rate = self.acceleration_mps2 if target_speed >= speed else self.deceleration_mps2
        speed = move_toward(speed, target_speed, rate * float(dt))
        self.scale = float(speed / self.nominal_speed)
        return {
            "scale_target": float(scale_target),
            "scale_executed": self.scale,
            "speed_mps": float(speed),
            "filtered_distance": float(self.filtered_distance),
            "distance_drift": float(drift),
            "positive_duration_s": float(self.positive_duration_s),
        }

    def plan_scale_profile(self, scale_target: float, horizon: int, dt: float):
        scale = self.scale
        profile = np.empty(int(horizon), dtype=np.float64)
        for index in range(int(horizon)):
            target_speed = float(scale_target) * self.nominal_speed
            speed = scale * self.nominal_speed
            rate = self.acceleration_mps2 if target_speed >= speed else self.deceleration_mps2
            speed = move_toward(speed, target_speed, rate * float(dt))
            scale = speed / self.nominal_speed
            profile[index] = scale
        return profile


def poses_to_local(poses: np.ndarray, origin: np.ndarray) -> np.ndarray:
    delta = poses[:, :2] - origin[:2]
    c, s = np.cos(origin[2]), np.sin(origin[2])
    x = c * delta[:, 0] + s * delta[:, 1]
    y = -s * delta[:, 0] + c * delta[:, 1]
    yaw = (poses[:, 2] - origin[2] + np.pi) % (2.0 * np.pi) - np.pi
    return np.stack([x, y, yaw], axis=1)
