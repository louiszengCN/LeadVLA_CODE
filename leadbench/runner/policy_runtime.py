from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from leadbench.policies import OnlineInputBuilder, PolicyAction, PolicyAdapter


WAYPOINT_TRACKING_VERSION = "forward_only_v1"
_FORWARD_EPS_M = 0.03
_RECOVERY_ALIGN_RAD = math.radians(30.0)


@dataclass(frozen=True)
class ControlTarget:
    goal_world: np.ndarray
    waypoint_index: int | None
    forward_m: float


@dataclass(frozen=True)
class RuntimeDecision:
    action: PolicyAction
    fresh_prediction: bool
    input_frame_index: int
    history_indices: tuple[int, ...]


class ClosedLoopPolicyRuntime:
    def __init__(
        self,
        policy: PolicyAdapter,
        input_builder: OnlineInputBuilder,
        *,
        decision_interval_frames: int = 2,
        controller_lookahead_m: float = 0.8,
        controller_stop_scale_threshold: float = 1e-3,
    ) -> None:
        if decision_interval_frames <= 0:
            raise ValueError("decision_interval_frames must be positive")
        if controller_lookahead_m <= 0.0:
            raise ValueError("controller_lookahead_m must be positive")
        if not 0.0 <= controller_stop_scale_threshold <= 1.0:
            raise ValueError("controller_stop_scale_threshold must be in [0, 1]")
        self.policy = policy
        self.input_builder = input_builder
        self.decision_interval_frames = int(decision_interval_frames)
        self.controller_lookahead_m = float(controller_lookahead_m)
        self.controller_stop_scale_threshold = float(controller_stop_scale_threshold)
        self._last_action: PolicyAction | None = None
        self._last_input_frame = -1
        self._last_history: tuple[int, ...] = ()

    @property
    def policy_id(self) -> str:
        return self.policy.policy_id

    def reset(self) -> None:
        self.input_builder.reset()
        self.policy.reset()
        self._last_action = None
        self._last_input_frame = -1
        self._last_history = ()

    def step(
        self,
        *,
        front_bgr: np.ndarray,
        back_bgr: np.ndarray,
        path_reference: np.ndarray,
        path_progress: np.ndarray,
        path_origin: np.ndarray,
        instruction_prompt: str,
        scale_executed: float,
        reaction_enabled: bool,
    ) -> RuntimeDecision | None:
        frame = self.input_builder.observe(front_bgr, back_bgr)
        should_predict = reaction_enabled and (
            self._last_action is None or frame % self.decision_interval_frames == 0
        )
        if should_predict:
            sample = self.input_builder.build(
                path_reference=path_reference,
                path_progress=path_progress,
                path_origin=path_origin,
                instruction_prompt=instruction_prompt,
                scale_executed=scale_executed,
                reaction_enabled=True,
            )
            self._last_action = self.policy.predict(sample)
            self._last_input_frame = int(sample["online_frame_index"])
            self._last_history = tuple(int(i) for i in sample["online_history_indices"])
        if self._last_action is None:
            return None
        return RuntimeDecision(
            action=self._last_action,
            fresh_prediction=should_predict,
            input_frame_index=self._last_input_frame,
            history_indices=self._last_history,
        )

    def close(self) -> None:
        self.policy.close()

    @property
    def waypoint_tracking_version(self) -> str:
        return WAYPOINT_TRACKING_VERSION

    def _forward_waypoint_index(
        self, forward: np.ndarray, distances: np.ndarray, start: int = 0
    ) -> int | None:
        valid = (
            np.flatnonzero((forward[start:] > _FORWARD_EPS_M) & np.isfinite(distances[start:]))
            + start
        )
        if not valid.size:
            return None
        candidates = valid[distances[valid] >= self.controller_lookahead_m]
        return int(candidates[0] if candidates.size else valid[-1])

    def control_waypoint_index(self, action: PolicyAction) -> int | None:
        xy = action.waypoints_local[:, :2]
        return self._forward_waypoint_index(xy[:, 0], np.linalg.norm(xy, axis=1))

    def control_target_for_pose(
        self,
        waypoints_world: np.ndarray,
        robot_pose_world: np.ndarray,
        previous_index: int | None,
        route_lookahead_world: np.ndarray,
        active_recovery_goal_world: np.ndarray | None,
    ) -> ControlTarget:
        xy, yaw = robot_pose_world[:2], float(robot_pose_world[2])
        heading = np.asarray([math.cos(yaw), math.sin(yaw)])

        def recovery(goal: np.ndarray) -> ControlTarget:
            return ControlTarget(goal, None, float((goal[:2] - xy) @ heading))

        if active_recovery_goal_world is not None:
            dx, dy = active_recovery_goal_world[:2] - xy
            desired = (
                math.atan2(dy, dx)
                if math.hypot(dx, dy) > 1e-6
                else float(active_recovery_goal_world[2])
            )
            if abs(math.remainder(desired - yaw, math.tau)) > _RECOVERY_ALIGN_RAD:
                return recovery(active_recovery_goal_world)

        delta = waypoints_world[:, :2] - xy
        forward = delta @ heading
        distances = np.linalg.norm(delta, axis=1)
        if (
            previous_index is not None
            and forward[previous_index] > _FORWARD_EPS_M
            and np.isfinite(distances[previous_index])
        ):
            index = previous_index
        else:
            index = self._forward_waypoint_index(
                forward, distances, 0 if previous_index is None else previous_index + 1
            )
        if index is not None:
            return ControlTarget(waypoints_world[index], index, float(forward[index]))

        return recovery(route_lookahead_world)

    def controller_stop_active(self, scale: float) -> bool:
        return float(scale) <= self.controller_stop_scale_threshold
