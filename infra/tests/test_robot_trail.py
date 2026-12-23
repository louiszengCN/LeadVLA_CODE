from __future__ import annotations

import unittest

import numpy as np

from infra.trajectory.robot_trail import RobotTrail


class RobotTrailTest(unittest.TestCase):
    def test_anchor_follows_realized_detour_and_lateral_offset(self):
        trail = RobotTrail(minimum_append_distance_m=0.01)
        trail.seed(
            np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [2.0, 1.0, np.pi / 4.0],
                    [3.0, 2.0, np.pi / 4.0],
                ]
            )
        )
        anchor = trail.anchor(distance_behind_m=1.0, lateral_offset_m=0.5)
        self.assertGreater(anchor.pose[1], 1.0)
        self.assertAlmostEqual(anchor.trail_progress_m, trail.end_progress_m - 1.0)

    def test_stationary_robot_does_not_advance_anchor(self):
        trail = RobotTrail(minimum_append_distance_m=0.05)
        trail.seed(np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        before = trail.anchor(distance_behind_m=0.5).pose.copy()
        for _ in range(20):
            trail.append(np.asarray([1.01, 0.0, 0.0]))
        np.testing.assert_allclose(
            trail.anchor(distance_behind_m=0.5).pose,
            before,
        )

    def test_projection_uses_recent_realized_path(self):
        trail = RobotTrail(minimum_append_distance_m=0.01)
        trail.seed(
            np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [2.0, 1.0, np.pi / 2.0],
                ]
            )
        )
        progress = trail.project_progress(np.asarray([2.0, 0.6]))
        self.assertAlmostEqual(progress, 2.6, places=5)


if __name__ == "__main__":
    unittest.main()
