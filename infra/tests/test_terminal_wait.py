from __future__ import annotations

from pathlib import Path
import sys
import unittest


INFRA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INFRA_ROOT))

from v3_5.terminal_wait import TerminalWaitController


class TerminalWaitControllerTests(unittest.TestCase):
    def test_arrival_is_latched_until_joint_contract_succeeds(self):
        controller = TerminalWaitController(timeout_s=3.0)
        self.assertIsNone(controller.step(robot_arrived=True, contract_satisfied=False, dt=0.1))
        self.assertTrue(controller.active)
        self.assertIsNone(controller.step(robot_arrived=False, contract_satisfied=True, dt=0.1))
        self.assertTrue(controller.active)

    def test_terminal_wait_has_a_bounded_failure(self):
        controller = TerminalWaitController(timeout_s=0.3)
        reason = None
        for _ in range(3):
            reason = controller.step(robot_arrived=True, contract_satisfied=False, dt=0.1)
        self.assertEqual(reason, "terminal_sync_timeout")


if __name__ == "__main__":
    unittest.main()
