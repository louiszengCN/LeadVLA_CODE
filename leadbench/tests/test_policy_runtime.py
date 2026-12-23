from __future__ import annotations

import unittest

import numpy as np

from leadbench.policies import OnlineInputBuilder, OnlineInputConfig, PolicyAction
from leadbench.runner.policy_runtime import ClosedLoopPolicyRuntime


def _action(*waypoints: tuple[float, float]) -> PolicyAction:
    return PolicyAction(
        waypoints_local=np.asarray([(x, y, 0.0) for x, y in waypoints]),
        scale=1.0,
        scale_profile=np.ones(len(waypoints)),
        latency_ms=0.0,
    )


class _FakePolicy:
    policy_id = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def reset(self) -> None:
        self.calls = 0

    def predict(self, sample):
        self.calls += 1
        horizon = len(sample["path_reference"])
        return PolicyAction(
            waypoints_local=sample["path_reference"],
            scale=0.5,
            scale_profile=np.full(horizon, 0.5, dtype=np.float32),
            latency_ms=2.0,
        )

    def close(self) -> None:
        return None


class PolicyRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runtime = ClosedLoopPolicyRuntime(
            _FakePolicy(), OnlineInputBuilder(OnlineInputConfig())
        )

    def test_buffers_setup_but_only_predicts_during_lead(self) -> None:
        policy = _FakePolicy()
        runtime = ClosedLoopPolicyRuntime(
            policy,
            OnlineInputBuilder(
                OnlineInputConfig(
                    horizon=2,
                    num_history_frames=1,
                    history_window=3,
                    image_size=None,
                )
            ),
            decision_interval_frames=2,
            controller_stop_scale_threshold=0.2,
        )
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        common = {
            "front_bgr": image,
            "back_bgr": image,
            "path_reference": np.zeros((2, 3), dtype=np.float32),
            "path_progress": np.ones(2, dtype=np.float32),
            "path_origin": np.zeros(3, dtype=np.float32),
            "instruction_prompt": "lead",
            "scale_executed": 1.0,
        }
        self.assertIsNone(runtime.step(**common, reaction_enabled=False))
        first = runtime.step(**common, reaction_enabled=True)
        self.assertIsNotNone(first)
        self.assertTrue(first.fresh_prediction)
        reused = runtime.step(**common, reaction_enabled=True)
        self.assertTrue(reused.fresh_prediction)
        held = runtime.step(**common, reaction_enabled=True)
        self.assertFalse(held.fresh_prediction)
        self.assertEqual(policy.calls, 2)
        action = first.action
        action.waypoints_local[:, 0] = np.asarray([0.2, 0.9], dtype=np.float32)
        self.assertEqual(runtime.control_waypoint_index(action), 1)
        self.assertTrue(runtime.controller_stop_active(0.2))
        self.assertFalse(runtime.controller_stop_active(0.2001))

    def test_lookahead_skips_behind_and_keeps_short_forward_fallback(self) -> None:
        action = _action((-1.5, 0.0), (0.2, 0.0), (0.7, 0.5), (1.0, 0.0))
        self.assertEqual(self.runtime.control_waypoint_index(action), 2)
        action = _action((-1.5, 0.0), (0.2, 0.1), (-2.0, 0.0))
        self.assertEqual(self.runtime.control_waypoint_index(action), 1)
        self.assertIsNone(self.runtime.control_waypoint_index(_action((-0.8, 0.0), (0.0, 1.0))))

    def test_held_world_plan_is_rechecked_after_robot_moves(self) -> None:
        plan = _action((0.4, 0.0), (0.9, 0.0), (1.8, 0.0)).waypoints_local
        nominal_goal = np.asarray([2.0, 0.0, 0.0])
        target = self.runtime.control_target_for_pose(
            plan, np.asarray([1.0, 0.0, 0.0]), 1, nominal_goal, None
        )
        self.assertEqual(target.waypoint_index, 2)
        self.assertAlmostEqual(target.forward_m, 0.8)

    def test_recovery_turns_toward_nominal_route_and_rechecks_learned_plan(self) -> None:
        plan = _action((-1.5, -0.2), (-2.0, 0.0)).waypoints_local
        nominal_goal = np.asarray([-2.0, 0.0, np.pi])
        target = self.runtime.control_target_for_pose(plan, np.zeros(3), None, nominal_goal, None)
        self.assertIsNone(target.waypoint_index)
        np.testing.assert_array_equal(target.goal_world, nominal_goal)

        target = self.runtime.control_target_for_pose(
            plan, np.asarray([0.0, 0.0, np.pi * 2 / 3]), 0, nominal_goal, target.goal_world
        )
        self.assertIsNone(target.waypoint_index)
        target = self.runtime.control_target_for_pose(
            plan, np.asarray([0.0, 0.0, np.pi]), 0, nominal_goal, target.goal_world
        )
        self.assertEqual(target.waypoint_index, 0)
        self.assertGreater(target.forward_m, 0)


if __name__ == "__main__":
    unittest.main()
