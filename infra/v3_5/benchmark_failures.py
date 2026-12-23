from __future__ import annotations

from collections import deque
import math


class SustainedTargetOvertake:
    DEFAULT_MARGIN_M = 2.0
    DEFAULT_TIMEOUT_S = 5.0
    REASON = "target_overtake_fast_fail"

    def __init__(self, margin_m=DEFAULT_MARGIN_M, timeout_s=DEFAULT_TIMEOUT_S):
        self.margin_m, self.timeout_s = float(margin_m), float(timeout_s)
        if not all(math.isfinite(x) and x > 0 for x in (self.margin_m, self.timeout_s)):
            raise ValueError("target overtake margin and timeout must be finite and positive")
        self.duration_s = 0.0
        self.target = None

    def step(self, *, target, route_lead_m, forward_m, dt, terminal=False):
        if target != self.target or terminal:
            self.duration_s = 0.0
        self.target = target
        if terminal or not (route_lead_m >= self.margin_m and forward_m >= self.margin_m):
            self.duration_s = 0.0
        else:
            self.duration_s += dt
        return self.duration_s >= self.timeout_s - 1e-9


class FollowerGoalBeforeRobot:
    DEFAULT_HOLD_S = 0.5
    DEFAULT_MAX_SPEED_MPS = 0.15
    REASON = "follower_arrived_before_robot"

    def __init__(self, hold_s=DEFAULT_HOLD_S, max_speed_mps=DEFAULT_MAX_SPEED_MPS):
        self.hold_s = float(hold_s)
        self.max_speed_mps = float(max_speed_mps)
        if not all(math.isfinite(x) and x > 0 for x in (self.hold_s, self.max_speed_mps)):
            raise ValueError("follower goal hold and maximum speed must be finite and positive")
        self.duration_s = 0.0
        self.target = None

    def step(self, *, target, target_in_goal, robot_arrived, target_speed_mps, route_lead_m, dt):
        if target != self.target:
            self.duration_s = 0.0
        self.target = target
        if (
            target is None
            or not target_in_goal
            or robot_arrived
            or not (0.0 <= target_speed_mps <= self.max_speed_mps)
            or not (math.isfinite(route_lead_m) and route_lead_m > 0.0)
        ):
            self.duration_s = 0.0
        else:
            self.duration_s += dt
        return self.duration_s >= self.hold_s - 1e-9


def qualify_geometry_contacts(
    contacts: list[dict], minimum_penetration_m: float
) -> tuple[list[dict], list[dict]]:
    threshold = float(minimum_penetration_m)
    if threshold < 0.0:
        raise ValueError("minimum geometry collision penetration must be nonnegative")
    qualified = [contact for contact in contacts if float(contact["penetration_m"]) >= threshold]
    grazes = [contact for contact in contacts if float(contact["penetration_m"]) < threshold]
    return qualified, grazes


def physical_target_distance_m(robot_pose, target_pose) -> float:
    return math.hypot(
        float(robot_pose[0]) - float(target_pose[0]),
        float(robot_pose[1]) - float(target_pose[1]),
    )


def target_forward_offset_m(robot_pose, target_pose) -> float:
    dx = float(target_pose[0]) - float(robot_pose[0])
    dy = float(target_pose[1]) - float(robot_pose[1])
    yaw = float(robot_pose[2])
    return math.cos(yaw) * dx + math.sin(yaw) * dy


def target_wait_expected(
    *,
    distance_scale_target: float,
    target_loss_override_active: bool,
    target_loss_state: str,
    tracked_state: str = "TRACKED",
    wait_scale_maximum: float = 0.15,
) -> bool:
    return bool(
        (target_loss_override_active and str(target_loss_state) != str(tracked_state))
        or float(distance_scale_target) <= float(wait_scale_maximum)
    )


def target_loss_allowed_at(
    lead_time_s: float,
    intervals_s: list[list[float]] | tuple[tuple[float, float], ...],
    *,
    target_loss_enabled: bool,
) -> bool:
    if not target_loss_enabled:
        return False
    time_s = float(lead_time_s)
    return any(float(start) <= time_s < float(end) for start, end in intervals_s)


def finalize_route_termination_reason(
    *,
    current_reason: str | None,
    benchmark_episode: bool,
    route_end_completion: bool,
    route_complete: bool,
) -> str | None:
    if current_reason is None and benchmark_episode and route_end_completion and not route_complete:
        return "route_timeout"
    return current_reason


class LeadBehaviorFailureMonitor:
    def __init__(
        self,
        *,
        unexpected_target_loss_s: float = 3.0,
        target_loss_maximum_distance_m: float | None = None,
        maximum_rotation_deg: float = 330.0,
        rotation_window_s: float = 10.0,
        maximum_reverse_progress_m: float = 0.75,
        maximum_target_distance_m: float | None = None,
        maximum_target_distance_duration_s: float = 0.0,
        absolute_maximum_target_distance_m: float | None = None,
        absolute_maximum_target_distance_duration_s: float = 0.0,
        catastrophic_target_distance_m: float | None = None,
    ) -> None:
        self.unexpected_target_loss_s = float(unexpected_target_loss_s)
        self.target_loss_maximum_distance_m = (
            None
            if target_loss_maximum_distance_m is None
            else float(target_loss_maximum_distance_m)
        )
        self.maximum_rotation_deg = float(maximum_rotation_deg)
        self.rotation_window_s = float(rotation_window_s)
        self.maximum_reverse_progress_m = float(maximum_reverse_progress_m)
        self.maximum_target_distance_m = (
            None if maximum_target_distance_m is None else float(maximum_target_distance_m)
        )
        self.maximum_target_distance_duration_s = float(maximum_target_distance_duration_s)
        self.absolute_maximum_target_distance_m = (
            None
            if absolute_maximum_target_distance_m is None
            else float(absolute_maximum_target_distance_m)
        )
        self.absolute_maximum_target_distance_duration_s = float(
            absolute_maximum_target_distance_duration_s
        )
        self.catastrophic_target_distance_m = (
            None
            if catastrophic_target_distance_m is None
            else float(catastrophic_target_distance_m)
        )
        if (
            min(
                self.unexpected_target_loss_s,
                self.maximum_rotation_deg,
                self.rotation_window_s,
                self.maximum_reverse_progress_m,
            )
            <= 0.0
        ):
            raise ValueError("LeadBench behavior-failure thresholds must be positive")
        if (
            self.target_loss_maximum_distance_m is not None
            and self.target_loss_maximum_distance_m <= 0.0
        ):
            raise ValueError("target-loss maximum distance must be positive")
        if self.maximum_target_distance_m is not None and self.maximum_target_distance_m <= 0.0:
            raise ValueError("maximum target distance must be positive")
        if (
            self.absolute_maximum_target_distance_m is not None
            and self.absolute_maximum_target_distance_m <= 0.0
        ):
            raise ValueError("absolute maximum target distance must be positive")
        if (
            min(
                self.maximum_target_distance_duration_s,
                self.absolute_maximum_target_distance_duration_s,
            )
            < 0.0
        ):
            raise ValueError("target distance durations must be non-negative")
        if (
            self.catastrophic_target_distance_m is not None
            and self.catastrophic_target_distance_m <= 0.0
        ):
            raise ValueError("catastrophic target distance must be positive")
        self._rotation_steps: deque[tuple[float, float]] = deque()
        self.reset()

    def reset(self) -> None:
        self.lead_clock_s = 0.0
        self.target_missing_s = 0.0
        self.last_yaw_rad: float | None = None
        self._rotation_steps.clear()
        self.rotation_window_deg = 0.0
        self.peak_route_progress_m: float | None = None
        self.reverse_progress_m = 0.0
        self.maximum_target_missing_s = 0.0
        self.maximum_rotation_window_deg = 0.0
        self.maximum_reverse_progress_observed_m = 0.0
        self.target_distance_m: float | None = None
        self.maximum_target_distance_observed_m = 0.0
        self.target_distance_violation_s = 0.0
        self.maximum_target_distance_violation_s = 0.0
        self.absolute_target_distance_m: float | None = None
        self.maximum_absolute_target_distance_observed_m = 0.0
        self.absolute_target_distance_violation_s = 0.0
        self.maximum_absolute_target_distance_violation_s = 0.0

    def step(
        self,
        *,
        lead_active: bool,
        target_visible: bool,
        target_loss_allowed: bool,
        robot_yaw_rad: float,
        route_progress_m: float,
        dt: float,
        target_distance_m: float | None = None,
        absolute_target_distance_m: float | None = None,
    ) -> str | None:
        if not lead_active:
            self.reset()
            return None

        dt = float(dt)
        self.lead_clock_s += dt

        if target_visible or target_loss_allowed:
            self.target_missing_s = 0.0
        else:
            self.target_missing_s += dt
        self.maximum_target_missing_s = max(self.maximum_target_missing_s, self.target_missing_s)

        yaw = float(robot_yaw_rad)
        if self.last_yaw_rad is not None:
            delta = (yaw - self.last_yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
            delta_deg = abs(math.degrees(delta))
            self._rotation_steps.append((self.lead_clock_s, delta_deg))
            self.rotation_window_deg += delta_deg
        self.last_yaw_rad = yaw
        cutoff = self.lead_clock_s - self.rotation_window_s
        while self._rotation_steps and self._rotation_steps[0][0] <= cutoff:
            _, expired = self._rotation_steps.popleft()
            self.rotation_window_deg -= expired
        self.maximum_rotation_window_deg = max(
            self.maximum_rotation_window_deg, self.rotation_window_deg
        )

        progress = float(route_progress_m)
        if self.peak_route_progress_m is None:
            self.peak_route_progress_m = progress
        else:
            self.peak_route_progress_m = max(self.peak_route_progress_m, progress)
        self.reverse_progress_m = max(0.0, self.peak_route_progress_m - progress)
        self.maximum_reverse_progress_observed_m = max(
            self.maximum_reverse_progress_observed_m, self.reverse_progress_m
        )

        self.target_distance_m = None if target_distance_m is None else float(target_distance_m)
        if self.target_distance_m is not None:
            self.maximum_target_distance_observed_m = max(
                self.maximum_target_distance_observed_m,
                self.target_distance_m,
            )
        if (
            self.maximum_target_distance_m is not None
            and self.target_distance_m is not None
            and self.target_distance_m > self.maximum_target_distance_m
        ):
            self.target_distance_violation_s += dt
        else:
            self.target_distance_violation_s = 0.0
        self.maximum_target_distance_violation_s = max(
            self.maximum_target_distance_violation_s,
            self.target_distance_violation_s,
        )
        self.absolute_target_distance_m = (
            None if absolute_target_distance_m is None else float(absolute_target_distance_m)
        )
        if self.absolute_target_distance_m is not None:
            self.maximum_absolute_target_distance_observed_m = max(
                self.maximum_absolute_target_distance_observed_m,
                self.absolute_target_distance_m,
            )
        if (
            self.absolute_maximum_target_distance_m is not None
            and self.absolute_target_distance_m is not None
            and self.absolute_target_distance_m > self.absolute_maximum_target_distance_m
        ):
            self.absolute_target_distance_violation_s += dt
        else:
            self.absolute_target_distance_violation_s = 0.0
        self.maximum_absolute_target_distance_violation_s = max(
            self.maximum_absolute_target_distance_violation_s,
            self.absolute_target_distance_violation_s,
        )

        if (
            self.catastrophic_target_distance_m is not None
            and self.absolute_target_distance_m is not None
            and self.absolute_target_distance_m > self.catastrophic_target_distance_m
        ):
            return "catastrophic_target_separation"
        if (
            self.maximum_target_distance_m is not None
            and self.target_distance_m is not None
            and self.target_distance_m > self.maximum_target_distance_m
            and self.target_distance_violation_s >= self.maximum_target_distance_duration_s
        ):
            return "target_separation_exceeded"
        if (
            self.absolute_maximum_target_distance_m is not None
            and self.absolute_target_distance_m is not None
            and self.absolute_target_distance_m > self.absolute_maximum_target_distance_m
            and self.absolute_target_distance_violation_s
            >= self.absolute_maximum_target_distance_duration_s
        ):
            return "absolute_target_separation_exceeded"
        target_loss_distance_exceeded = bool(
            self.target_loss_maximum_distance_m is None
            or self.absolute_target_distance_m is None
            or self.absolute_target_distance_m > self.target_loss_maximum_distance_m
        )
        if self.target_missing_s >= self.unexpected_target_loss_s and target_loss_distance_exceeded:
            return "unexpected_target_loss"
        if self.rotation_window_deg >= self.maximum_rotation_deg:
            return "excessive_rotation"
        if self.reverse_progress_m >= self.maximum_reverse_progress_m:
            return "reverse_route_motion"
        return None

    def snapshot(self) -> dict[str, float | None]:
        return {
            "unexpected_target_loss_s": self.target_missing_s,
            "rotation_window_deg": self.rotation_window_deg,
            "reverse_progress_m": self.reverse_progress_m,
            "maximum_target_missing_s": self.maximum_target_missing_s,
            "maximum_rotation_window_deg": self.maximum_rotation_window_deg,
            "maximum_reverse_progress_observed_m": (self.maximum_reverse_progress_observed_m),
            "target_distance_m": self.target_distance_m,
            "maximum_target_distance_observed_m": (self.maximum_target_distance_observed_m),
            "target_distance_violation_s": self.target_distance_violation_s,
            "maximum_target_distance_violation_s": (self.maximum_target_distance_violation_s),
            "absolute_target_distance_m": self.absolute_target_distance_m,
            "maximum_absolute_target_distance_observed_m": (
                self.maximum_absolute_target_distance_observed_m
            ),
            "absolute_target_distance_violation_s": (self.absolute_target_distance_violation_s),
            "maximum_absolute_target_distance_violation_s": (
                self.maximum_absolute_target_distance_violation_s
            ),
        }

    def contract(self, *, target_loss_allowed: bool) -> dict[str, float | bool]:
        return {
            "target_loss_allowed": bool(target_loss_allowed),
            "unexpected_target_loss_s": self.unexpected_target_loss_s,
            "target_loss_maximum_distance_m": (self.target_loss_maximum_distance_m),
            "maximum_rotation_deg": self.maximum_rotation_deg,
            "rotation_window_s": self.rotation_window_s,
            "maximum_reverse_progress_m": self.maximum_reverse_progress_m,
            "maximum_target_distance_m": self.maximum_target_distance_m,
            "maximum_target_distance_duration_s": (self.maximum_target_distance_duration_s),
            "absolute_maximum_target_distance_m": (self.absolute_maximum_target_distance_m),
            "absolute_maximum_target_distance_duration_s": (
                self.absolute_maximum_target_distance_duration_s
            ),
            "catastrophic_target_distance_m": (self.catastrophic_target_distance_m),
        }
