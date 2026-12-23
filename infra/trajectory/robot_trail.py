from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class TrailAnchor:
    pose: np.ndarray
    trail_progress_m: float


class RobotTrail:
    def __init__(
        self,
        *,
        maximum_length_m: float = 120.0,
        minimum_append_distance_m: float = 0.015,
    ) -> None:
        if maximum_length_m <= 0.0 or minimum_append_distance_m <= 0.0:
            raise ValueError("trail length and append distance must be positive")
        self.maximum_length_m = float(maximum_length_m)
        self.minimum_append_distance_m = float(minimum_append_distance_m)
        self._points: deque[tuple[float, np.ndarray]] = deque()

    @property
    def end_progress_m(self) -> float:
        return 0.0 if not self._points else float(self._points[-1][0])

    @property
    def point_count(self) -> int:
        return len(self._points)

    def append(self, pose: np.ndarray) -> None:
        value = np.asarray(pose, dtype=np.float64).reshape(3).copy()
        if not self._points:
            self._points.append((0.0, value))
            return
        previous_s, previous = self._points[-1]
        distance = float(np.linalg.norm(value[:2] - previous[:2]))
        if distance < self.minimum_append_distance_m:
            return
        self._points.append((float(previous_s) + distance, value))
        cutoff = self.end_progress_m - self.maximum_length_m
        while len(self._points) > 2 and self._points[1][0] < cutoff:
            self._points.popleft()

    def seed(self, poses: np.ndarray) -> None:
        for pose in np.asarray(poses, dtype=np.float64):
            self.append(pose)
        if self.point_count < 2:
            raise ValueError("robot trail seed must contain two distinct poses")

    def _interpolate(self, progress_m: float) -> np.ndarray:
        if not self._points:
            raise RuntimeError("cannot sample an empty robot trail")
        points = list(self._points)
        query = float(np.clip(progress_m, points[0][0], points[-1][0]))
        upper = next(
            (index for index, (s, _) in enumerate(points) if s >= query),
            len(points) - 1,
        )
        if upper == 0:
            return points[0][1].copy()
        s1, pose1 = points[upper]
        s0, pose0 = points[upper - 1]
        alpha = 0.0 if s1 <= s0 else (query - s0) / (s1 - s0)
        xy = (1.0 - alpha) * pose0[:2] + alpha * pose1[:2]
        yaw_delta = (pose1[2] - pose0[2] + math.pi) % (2.0 * math.pi) - math.pi
        yaw = pose0[2] + alpha * yaw_delta
        return np.asarray([xy[0], xy[1], yaw], dtype=np.float64)

    def anchor(
        self,
        *,
        distance_behind_m: float,
        lateral_offset_m: float = 0.0,
    ) -> TrailAnchor:
        progress = max(
            float(self._points[0][0]),
            self.end_progress_m - max(0.0, float(distance_behind_m)),
        )
        pose = self._interpolate(progress)
        left = np.asarray([-math.sin(pose[2]), math.cos(pose[2])])
        pose[:2] += float(lateral_offset_m) * left
        return TrailAnchor(pose=pose, trail_progress_m=progress)

    def project_progress(
        self,
        xy: np.ndarray,
        *,
        recent_length_m: float = 20.0,
    ) -> float:
        if self.point_count < 2:
            return self.end_progress_m
        query = np.asarray(xy, dtype=np.float64).reshape(2)
        points = list(self._points)
        cutoff = self.end_progress_m - float(recent_length_m)
        best = None
        for (s0, pose0), (s1, pose1) in zip(points[:-1], points[1:]):
            if s1 < cutoff:
                continue
            segment = pose1[:2] - pose0[:2]
            denominator = float(np.dot(segment, segment))
            alpha = (
                0.0
                if denominator <= 1e-12
                else float(np.clip(np.dot(query - pose0[:2], segment) / denominator, 0.0, 1.0))
            )
            projected = pose0[:2] + alpha * segment
            distance = float(np.linalg.norm(query - projected))
            progress = float(s0 + alpha * (s1 - s0))
            candidate = (distance, -progress, progress)
            if best is None or candidate < best:
                best = candidate
        return self.end_progress_m if best is None else float(best[2])

    def snapshot(self) -> dict[str, float | int]:
        return {
            "point_count": self.point_count,
            "start_progress_m": (0.0 if not self._points else float(self._points[0][0])),
            "end_progress_m": self.end_progress_m,
            "retained_length_m": (
                0.0 if not self._points else self.end_progress_m - float(self._points[0][0])
            ),
        }
