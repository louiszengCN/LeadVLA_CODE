from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .path import ArcLengthPath


@dataclass(frozen=True)
class SetupMotionPath:
    path: ArcLengthPath
    setup_path: ArcLengthPath
    transition_progress_m: float
    target_pose: np.ndarray

    def speed_limit(
        self,
        progress_m: float,
        max_speed_mps: float,
        yaw_rate_deg_s: float,
    ) -> float:
        remaining = max(0.0, self.transition_progress_m - float(progress_m))
        arrival_speed = float(np.clip(0.08 + 0.8 * remaining, 0.08, max_speed_mps))
        ds = 0.03
        before = self.path.sample(max(0.0, float(progress_m) - ds))
        after = self.path.sample(min(self.path.length, float(progress_m) + ds))
        yaw_delta = (after[2] - before[2] + np.pi) % (2.0 * np.pi) - np.pi
        sample_span = min(self.path.length, float(progress_m) + ds) - max(
            0.0, float(progress_m) - ds
        )
        curvature = abs(float(yaw_delta)) / max(sample_span, 1e-6)
        curvature_speed = np.deg2rad(float(yaw_rate_deg_s)) / max(curvature, 1e-3)
        return min(
            arrival_speed,
            float(np.clip(curvature_speed, 0.08, float(max_speed_mps))),
        )

    def future_progress(
        self,
        current_progress_m: float,
        horizon: int,
        dt: float,
        setup_speed_mps: float,
        lead_speed_mps: float,
        yaw_rate_deg_s: float,
    ) -> np.ndarray:
        progress = float(current_progress_m)
        result = np.empty(int(horizon), dtype=np.float64)
        for index in range(int(horizon)):
            if progress < self.transition_progress_m:
                speed = self.speed_limit(progress, setup_speed_mps, yaw_rate_deg_s)
            else:
                speed = float(lead_speed_mps)
            progress = min(self.path.length, progress + speed * float(dt))
            result[index] = progress
        return result


def resolve_direct_formation_pose(
    route: ArcLengthPath,
    target_progress_m: float,
    target_lateral_m: float,
    robot_lateral_m: float,
    longitudinal_gap_m: float,
    bearing_deg: float,
    *,
    search_step_m: float = 0.02,
) -> tuple[float, np.ndarray]:
    target_progress = float(target_progress_m)
    longitudinal_gap = float(longitudinal_gap_m)
    if longitudinal_gap <= 0.0 or search_step_m <= 0.0:
        raise ValueError("direct formation gaps and search steps must be positive")
    cosine = abs(float(np.cos(np.radians(float(bearing_deg)))))
    if cosine < 1e-3:
        raise ValueError("direct formation bearing is too close to 90 degrees")
    required_distance = longitudinal_gap / cosine
    target_pose = route.sample(target_progress, float(target_lateral_m))
    start_progress = target_progress + longitudinal_gap
    if start_progress > float(route.length):
        raise ValueError("direct formation start exceeds the route")

    progress = start_progress
    pose = route.sample(progress, float(robot_lateral_m))
    if float(np.linalg.norm(pose[:2] - target_pose[:2])) + 1e-6 >= required_distance:
        return float(progress), np.asarray(pose, dtype=np.float64)

    previous = progress
    while progress < float(route.length):
        previous = progress
        progress = min(float(route.length), progress + float(search_step_m))
        pose = route.sample(progress, float(robot_lateral_m))
        if float(np.linalg.norm(pose[:2] - target_pose[:2])) + 1e-6 >= required_distance:
            low, high = previous, progress
            for _ in range(24):
                middle = 0.5 * (low + high)
                middle_pose = route.sample(middle, float(robot_lateral_m))
                if float(np.linalg.norm(middle_pose[:2] - target_pose[:2])) >= required_distance:
                    high = middle
                else:
                    low = middle
            return float(high), np.asarray(
                route.sample(high, float(robot_lateral_m)), dtype=np.float64
            )
    raise ValueError("route cannot realize the requested physical direct formation")


def build_setup_motion_path(
    route: ArcLengthPath,
    follower_progress_m: float,
    initial_gap_m: float,
    initial_lateral_m: float,
    target_gap_m: float,
    target_lateral_m: float,
    *,
    curve_samples: int = 81,
    lead_extension_m: float = 5.0,
) -> SetupMotionPath:
    if curve_samples < 5:
        raise ValueError("curve_samples must be at least 5")
    if target_gap_m <= initial_gap_m:
        raise ValueError("setup target must remain ahead of the canonical spawn")
    if lead_extension_m <= 0.0:
        raise ValueError("lead_extension_m must be positive")

    start = route.sample(float(follower_progress_m) + float(initial_gap_m), initial_lateral_m)
    target_s = float(follower_progress_m) + float(target_gap_m)
    target = route.sample(target_s, target_lateral_m)
    chord = float(np.linalg.norm(target[:2] - start[:2]))
    handle = float(np.clip(0.38 * chord, 0.12, 1.25))
    start_tangent = np.asarray([np.cos(start[2]), np.sin(start[2])])
    target_tangent = np.asarray([np.cos(target[2]), np.sin(target[2])])
    p0 = start[:2]
    p1 = p0 + handle * start_tangent
    p3 = target[:2]
    p2 = p3 - handle * target_tangent

    u = np.linspace(0.0, 1.0, int(curve_samples))
    one_minus = 1.0 - u
    curve = (
        one_minus[:, None] ** 3 * p0
        + 3.0 * one_minus[:, None] ** 2 * u[:, None] * p1
        + 3.0 * one_minus[:, None] * u[:, None] ** 2 * p2
        + u[:, None] ** 3 * p3
    )
    curve_path = ArcLengthPath(curve)
    extension_s = target_s + np.linspace(0.05, float(lead_extension_m), 100)
    extension = route.sample(extension_s, target_lateral_m)[:, :2]
    motion_path = ArcLengthPath(np.vstack((curve, extension)))
    return SetupMotionPath(
        path=motion_path,
        setup_path=curve_path,
        transition_progress_m=curve_path.length,
        target_pose=np.asarray(target, dtype=np.float64),
    )
