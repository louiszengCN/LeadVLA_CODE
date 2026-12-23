from __future__ import annotations

import math
import unittest

from infra.v3_5.benchmark_failures import (
    finalize_route_termination_reason,
    FollowerGoalBeforeRobot,
    LeadBehaviorFailureMonitor,
    SustainedTargetOvertake,
    qualify_geometry_contacts,
    target_forward_offset_m,
    physical_target_distance_m,
    target_loss_allowed_at,
    target_wait_expected,
)


class SustainedTargetOvertakeTests(unittest.TestCase):
    def step(self, monitor, route=2.1, forward=2.1, target="A", terminal=False):
        return monitor.step(
            target=target, route_lead_m=route, forward_m=forward, dt=0.1, terminal=terminal
        )

    def test_requires_both_axes_for_five_continuous_seconds(self):
        monitor = SustainedTargetOvertake()
        for _ in range(55):
            self.assertFalse(self.step(monitor, route=1.9))
            self.assertFalse(self.step(monitor, forward=1.9))
        for _ in range(49):
            self.assertFalse(self.step(monitor))
        self.assertTrue(self.step(monitor))

    def test_target_switch_terminal_and_recovery_break_streak(self):
        monitor = SustainedTargetOvertake()
        for _ in range(49):
            self.step(monitor)
        self.assertFalse(self.step(monitor, target="B"))
        self.assertAlmostEqual(monitor.duration_s, 0.1)
        self.assertFalse(self.step(monitor, target="B", terminal=True))
        self.assertEqual(monitor.duration_s, 0)
        for _ in range(49):
            self.step(monitor, target="B")
        self.assertFalse(self.step(monitor, target="B", route=-0.1))
        self.assertEqual(monitor.duration_s, 0)

    def test_bad_thresholds_are_rejected(self):
        for margin, timeout in ((0, 5), (2, -1), (float("nan"), 5), (2, float("inf"))):
            with self.assertRaises(ValueError):
                SustainedTargetOvertake(margin, timeout)


class FollowerGoalBeforeRobotTests(unittest.TestCase):
    @staticmethod
    def step(monitor, target="A", goal=True, robot=False, speed=0.12, route_lead=1.5):
        return monitor.step(
            target=target,
            target_in_goal=goal,
            robot_arrived=robot,
            target_speed_mps=speed,
            route_lead_m=route_lead,
            dt=0.1,
        )

    def test_active_target_must_settle_at_its_physical_goal_for_half_a_second(self):
        monitor = FollowerGoalBeforeRobot()
        for _ in range(10):
            self.assertFalse(self.step(monitor, goal=False))
            self.assertFalse(self.step(monitor, speed=0.3))
            self.assertFalse(self.step(monitor, target=None))
        for _ in range(4):
            self.assertFalse(self.step(monitor, speed=0.15))
        self.assertTrue(self.step(monitor, speed=0.15))

    def test_earlier_follower_endpoint_does_not_fail_a_robot_that_still_leads(self):
        monitor = FollowerGoalBeforeRobot()
        for _ in range(10):
            self.assertFalse(self.step(monitor, route_lead=-2.2, speed=0.0))
            self.assertFalse(self.step(monitor, route_lead=0.0, speed=0.0))
        self.assertEqual(monitor.duration_s, 0.0)

    def test_joint_arrival_and_robot_first_terminal_wait_never_trigger(self):
        monitor = FollowerGoalBeforeRobot()
        for _ in range(4):
            self.step(monitor)
        self.assertFalse(self.step(monitor, robot=True))
        for _ in range(10):
            self.assertFalse(self.step(monitor, robot=True, goal=False))
            self.assertFalse(self.step(monitor, robot=True, goal=True))
        self.assertEqual(monitor.duration_s, 0.0)

    def test_active_target_switch_and_condition_break_clear_streak(self):
        monitor = FollowerGoalBeforeRobot()
        for _ in range(4):
            self.step(monitor, target="A")
        self.assertFalse(self.step(monitor, target="B"))
        self.assertAlmostEqual(monitor.duration_s, 0.1)
        self.assertFalse(self.step(monitor, target="B", goal=False))
        self.assertEqual(monitor.duration_s, 0.0)
        for _ in range(4):
            self.assertFalse(self.step(monitor, target="B"))
        self.assertTrue(self.step(monitor, target="B"))

    def test_bad_thresholds_are_rejected(self):
        for hold, speed in ((0, 0.15), (0.5, -1), (float("nan"), 0.15), (0.5, float("inf"))):
            with self.assertRaises(ValueError):
                FollowerGoalBeforeRobot(hold, speed)


class GeometryCollisionQualificationTests(unittest.TestCase):
    def test_shallow_graze_is_separate_from_qualified_collision(self) -> None:
        qualified, grazes = qualify_geometry_contacts(
            [
                {"penetration_m": 0.093},
                {"penetration_m": 0.12},
                {"penetration_m": 0.18},
            ],
            0.12,
        )
        self.assertEqual([row["penetration_m"] for row in qualified], [0.12, 0.18])
        self.assertEqual([row["penetration_m"] for row in grazes], [0.093])

    def test_negative_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            qualify_geometry_contacts([], -0.01)


class TargetForwardOffsetTests(unittest.TestCase):
    def test_uses_physical_robot_frame_not_route_progress(self) -> None:
        self.assertAlmostEqual(
            target_forward_offset_m((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
            2.0,
        )
        self.assertAlmostEqual(
            target_forward_offset_m((0.0, 0.0, math.pi / 2.0), (0.0, 2.0, 0.0)),
            2.0,
        )
        self.assertLess(
            target_forward_offset_m((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),
            0.0,
        )


class LeadBehaviorFailureMonitorTests(unittest.TestCase):
    def test_physical_target_distance_ignores_pose_heading(self) -> None:
        self.assertAlmostEqual(
            physical_target_distance_m([1.0, 2.0, 99.0], [4.0, 6.0, -99.0]),
            5.0,
        )

    def test_loop_boundary_incomplete_route_is_a_timeout(self) -> None:
        self.assertEqual(
            finalize_route_termination_reason(
                current_reason=None,
                benchmark_episode=True,
                route_end_completion=True,
                route_complete=False,
            ),
            "route_timeout",
        )

    def test_existing_failure_reason_is_preserved(self) -> None:
        self.assertEqual(
            finalize_route_termination_reason(
                current_reason="sustained_geometry_collision",
                benchmark_episode=True,
                route_end_completion=True,
                route_complete=False,
            ),
            "sustained_geometry_collision",
        )

    def test_route_stall_is_suspended_for_gt_distance_wait(self) -> None:
        self.assertTrue(
            target_wait_expected(
                distance_scale_target=0.0,
                target_loss_override_active=False,
                target_loss_state="TRACKED",
            )
        )

    def test_route_stall_is_not_suspended_by_policy_stop(self) -> None:
        self.assertFalse(
            target_wait_expected(
                distance_scale_target=1.0,
                target_loss_override_active=False,
                target_loss_state="TRACKED",
            )
        )

    def test_route_stall_is_suspended_for_target_loss_wait(self) -> None:
        self.assertTrue(
            target_wait_expected(
                distance_scale_target=1.0,
                target_loss_override_active=True,
                target_loss_state="WAITING",
            )
        )

    def test_target_loss_exemption_is_limited_to_frozen_intervals(self) -> None:
        intervals = [[21.0, 30.0], [35.0, 44.0]]
        self.assertFalse(target_loss_allowed_at(20.9, intervals, target_loss_enabled=True))
        self.assertTrue(target_loss_allowed_at(21.0, intervals, target_loss_enabled=True))
        self.assertFalse(target_loss_allowed_at(30.0, intervals, target_loss_enabled=True))
        self.assertFalse(target_loss_allowed_at(25.0, intervals, target_loss_enabled=False))

    def test_unexpected_target_loss_terminates_at_three_seconds(self) -> None:
        monitor = LeadBehaviorFailureMonitor()
        reason = None
        for index in range(30):
            reason = monitor.step(
                lead_active=True,
                target_visible=False,
                target_loss_allowed=False,
                robot_yaw_rad=0.0,
                route_progress_m=index * 0.01,
                dt=0.1,
            )
        self.assertEqual(reason, "unexpected_target_loss")

    def test_target_loss_requires_formation_aware_physical_separation(self) -> None:
        monitor = LeadBehaviorFailureMonitor(
            unexpected_target_loss_s=5.0,
            target_loss_maximum_distance_m=2.75,
        )
        reason = None
        for _ in range(60):
            reason = monitor.step(
                lead_active=True,
                target_visible=False,
                target_loss_allowed=False,
                robot_yaw_rad=0.0,
                route_progress_m=1.0,
                dt=0.1,
                absolute_target_distance_m=2.0,
            )
        self.assertIsNone(reason)
        self.assertGreaterEqual(monitor.target_missing_s, 5.0)
        reason = monitor.step(
            lead_active=True,
            target_visible=False,
            target_loss_allowed=False,
            robot_yaw_rad=0.0,
            route_progress_m=1.0,
            dt=0.1,
            absolute_target_distance_m=3.0,
        )
        self.assertEqual(reason, "unexpected_target_loss")

    def test_expected_target_loss_is_exempt_but_rotation_is_not(self) -> None:
        monitor = LeadBehaviorFailureMonitor()
        reason = None
        for index in range(35):
            reason = monitor.step(
                lead_active=True,
                target_visible=False,
                target_loss_allowed=True,
                robot_yaw_rad=math.radians(index * 10.0),
                route_progress_m=1.0,
                dt=0.1,
            )
            if reason is not None:
                break
        self.assertEqual(reason, "excessive_rotation")

    def test_reverse_progress_is_a_hard_failure(self) -> None:
        monitor = LeadBehaviorFailureMonitor()
        self.assertIsNone(
            monitor.step(
                lead_active=True,
                target_visible=True,
                target_loss_allowed=False,
                robot_yaw_rad=0.0,
                route_progress_m=5.0,
                dt=0.1,
            )
        )
        self.assertEqual(
            monitor.step(
                lead_active=True,
                target_visible=True,
                target_loss_allowed=False,
                robot_yaw_rad=0.0,
                route_progress_m=4.24,
                dt=0.1,
            ),
            "reverse_route_motion",
        )

    def test_setup_motion_does_not_count(self) -> None:
        monitor = LeadBehaviorFailureMonitor()
        for index in range(100):
            self.assertIsNone(
                monitor.step(
                    lead_active=False,
                    target_visible=False,
                    target_loss_allowed=False,
                    robot_yaw_rad=math.radians(index * 20.0),
                    route_progress_m=-index,
                    dt=0.1,
                )
            )

    def test_target_separation_is_an_immediate_hard_failure(self) -> None:
        monitor = LeadBehaviorFailureMonitor(maximum_target_distance_m=2.75)
        self.assertIsNone(
            monitor.step(
                lead_active=True,
                target_visible=True,
                target_loss_allowed=False,
                robot_yaw_rad=0.0,
                route_progress_m=1.0,
                target_distance_m=2.75,
                dt=0.1,
            )
        )
        self.assertEqual(
            monitor.step(
                lead_active=True,
                target_visible=True,
                target_loss_allowed=False,
                robot_yaw_rad=0.0,
                route_progress_m=1.1,
                target_distance_m=2.751,
                dt=0.1,
            ),
            "target_separation_exceeded",
        )

    def test_absolute_target_separation_is_independent(self) -> None:
        monitor = LeadBehaviorFailureMonitor(
            maximum_target_distance_m=4.45,
            absolute_maximum_target_distance_m=4.0,
        )
        self.assertEqual(
            monitor.step(
                lead_active=True,
                target_visible=True,
                target_loss_allowed=False,
                robot_yaw_rad=0.0,
                route_progress_m=1.0,
                target_distance_m=3.8,
                absolute_target_distance_m=4.01,
                dt=0.1,
            ),
            "absolute_target_separation_exceeded",
        )

    def test_sustained_absolute_separation_allows_recovery(self) -> None:
        monitor = LeadBehaviorFailureMonitor(
            absolute_maximum_target_distance_m=5.0,
            absolute_maximum_target_distance_duration_s=2.0,
            catastrophic_target_distance_m=6.0,
        )
        for index in range(19):
            self.assertIsNone(
                monitor.step(
                    lead_active=True,
                    target_visible=True,
                    target_loss_allowed=False,
                    robot_yaw_rad=0.0,
                    route_progress_m=index * 0.1,
                    absolute_target_distance_m=5.1,
                    dt=0.1,
                )
            )
        self.assertIsNone(
            monitor.step(
                lead_active=True,
                target_visible=True,
                target_loss_allowed=False,
                robot_yaw_rad=0.0,
                route_progress_m=2.0,
                absolute_target_distance_m=4.9,
                dt=0.1,
            )
        )
        for index in range(19):
            self.assertIsNone(
                monitor.step(
                    lead_active=True,
                    target_visible=True,
                    target_loss_allowed=False,
                    robot_yaw_rad=0.0,
                    route_progress_m=2.1 + index * 0.1,
                    absolute_target_distance_m=5.1,
                    dt=0.1,
                )
            )
        self.assertEqual(
            monitor.step(
                lead_active=True,
                target_visible=True,
                target_loss_allowed=False,
                robot_yaw_rad=0.0,
                route_progress_m=4.0,
                absolute_target_distance_m=5.1,
                dt=0.1,
            ),
            "absolute_target_separation_exceeded",
        )

    def test_catastrophic_separation_remains_immediate(self) -> None:
        monitor = LeadBehaviorFailureMonitor(
            absolute_maximum_target_distance_m=5.0,
            absolute_maximum_target_distance_duration_s=2.0,
            catastrophic_target_distance_m=6.0,
        )
        self.assertEqual(
            monitor.step(
                lead_active=True,
                target_visible=True,
                target_loss_allowed=False,
                robot_yaw_rad=0.0,
                route_progress_m=1.0,
                absolute_target_distance_m=6.01,
                dt=0.1,
            ),
            "catastrophic_target_separation",
        )


if __name__ == "__main__":
    unittest.main()
