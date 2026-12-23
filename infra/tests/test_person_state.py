from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


INFRA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INFRA_ROOT))

from v3_5.person_state import (
    LOST_WAIT,
    REACQUIRING,
    TEMPORARILY_MISSING,
    TRACKED,
    TargetLossConfig,
    TargetLossController,
    target_near_horizontal_edge,
    target_rejoin_required,
    target_requires_heading_hold,
    target_visible_for_control,
)


class TargetLossControllerTest(unittest.TestCase):
    def test_returned_target_rejoins_formation_before_tracking(self):
        self.assertTrue(target_rejoin_required("complete", "TRACKED", 4.9, 3.8, 0.15))
        self.assertTrue(target_rejoin_required("complete", "REACQUIRING", 3.8, 3.8, 0.15))
        self.assertFalse(target_rejoin_required("complete", "TRACKED", 3.9, 3.8, 0.15))
        self.assertFalse(target_rejoin_required("return", "LOST_WAIT", 4.9, 3.8, 0.15))

    def make_controller(self):
        return TargetLossController(
            TargetLossConfig(0.8, 0.6, 0.65, 1.0, 0.5),
            nominal_speed_mps=0.75,
        )

    def step(self, controller, visible, progress, dt=0.1, base_scale=1.0):
        return controller.step(
            visible=visible,
            robot_progress_m=progress,
            relative_pose=np.asarray([-1.5, 0.0, 0.0]),
            base_scale_target=base_scale,
            base_scale_executed=base_scale,
            dt=dt,
        )

    def test_transient_loss_does_not_stop(self):
        controller = self.make_controller()
        result = self.step(controller, False, 0.0)
        self.assertEqual(result["state"], TEMPORARILY_MISSING)
        self.assertGreater(result["scale_executed"], 0.0)
        result = self.step(controller, True, 0.1)
        self.assertEqual(result["state"], TRACKED)

    def test_persistent_loss_stops_and_requires_stable_reacquisition(self):
        controller = self.make_controller()
        result = None
        for index in range(18):
            result = self.step(controller, False, index * 0.05)
        self.assertEqual(result["state"], LOST_WAIT)
        self.assertAlmostEqual(result["scale_executed"], 0.0)
        result = self.step(controller, True, 0.9)
        self.assertEqual(result["state"], REACQUIRING)
        for _ in range(4):
            result = self.step(controller, True, 0.9)
        self.assertEqual(result["state"], TRACKED)
        self.assertLess(result["scale_executed"], 1.0)
        self.assertTrue(result["control_override_active"])
        for _ in range(10):
            result = self.step(controller, True, 0.9)
        self.assertAlmostEqual(result["scale_executed"], 1.0)
        self.assertFalse(result["control_override_active"])

    def test_horizontal_edge_guard_uses_visible_bbox(self):
        centered = {
            "visible": True,
            "bbox_xyxy": [100, 20, 300, 470],
            "bbox_visible_ratio": 1.0,
        }
        clipped = {
            "visible": True,
            "bbox_xyxy": [8, 20, 80, 470],
            "bbox_visible_ratio": 0.05,
        }
        missing = {"visible": False, "bbox_xyxy": None}
        self.assertFalse(target_near_horizontal_edge(centered, 640, 16))
        self.assertTrue(target_near_horizontal_edge(clipped, 640, 16))
        self.assertFalse(target_near_horizontal_edge(missing, 640, 16))
        wide_edge = {
            "visible": True,
            "bbox_xyxy": [0, 20, 240, 470],
            "bbox_visible_ratio": 0.5,
        }
        self.assertFalse(target_requires_heading_hold(wide_edge, 640, 16, 200))
        self.assertTrue(target_requires_heading_hold(clipped, 640, 16, 200))
        args = (0.1, 640, 16, 96)
        self.assertTrue(target_visible_for_control(centered, *args))
        self.assertFalse(target_visible_for_control(clipped, *args))
        self.assertFalse(target_visible_for_control(missing, *args))

    def test_blind_travel_can_trigger_before_timeout(self):
        controller = self.make_controller()
        self.step(controller, False, 0.0)
        result = self.step(controller, False, 0.7)
        self.assertEqual(result["state"], LOST_WAIT)

    def test_resume_waits_for_nonzero_base_scale_and_then_ramps(self):
        controller = self.make_controller()
        for index in range(18):
            self.step(controller, False, index * 0.05)
        for _ in range(5):
            result = self.step(controller, True, 0.9, base_scale=0.0)
        self.assertEqual(result["state"], TRACKED)
        self.assertTrue(result["control_override_active"])
        self.assertAlmostEqual(result["scale_executed"], 0.0)
        result = self.step(controller, True, 0.9, base_scale=1.0)
        self.assertAlmostEqual(result["scale_executed"], 0.1)
        self.assertTrue(result["control_override_active"])


if __name__ == "__main__":
    unittest.main()
