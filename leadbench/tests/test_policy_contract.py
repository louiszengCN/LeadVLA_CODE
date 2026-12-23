from __future__ import annotations

import unittest

import numpy as np

from leadbench.policies.base import PolicyAction
from leadbench.policies.online_input import OnlineInputBuilder, OnlineInputConfig


class PolicyContractTests(unittest.TestCase):
    def test_online_builder_matches_causal_history_indices_and_rgb_order(self) -> None:
        builder = OnlineInputBuilder(
            OnlineInputConfig(
                horizon=4,
                num_history_frames=2,
                history_window=3,
                image_size=None,
            )
        )
        for value in range(5):
            frame = np.asarray([[[value, 10, 20]]], dtype=np.uint8)
            builder.observe(frame, frame)
        sample = builder.build(
            path_reference=np.zeros((4, 3), dtype=np.float32),
            path_progress=np.arange(1, 5, dtype=np.float32),
            path_origin=np.zeros(3, dtype=np.float32),
            instruction_prompt="Lead the described person.",
            scale_executed=0.5,
            reaction_enabled=True,
        )
        self.assertEqual(sample["online_history_indices"], [1, 3, 4])
        self.assertEqual(len(sample["image"]), 6)
        self.assertEqual(sample["image"][0].getpixel((0, 0)), (20, 10, 1))
        self.assertIn("The first 3 images are the FRONT", sample["lang"])
        self.assertEqual(float(sample["reaction_loss_mask"]), 1.0)

    def test_policy_action_rejects_invalid_contract(self) -> None:
        with self.assertRaises(ValueError):
            PolicyAction(
                waypoints_local=np.zeros((4, 2), dtype=np.float32),
                scale=1.0,
                scale_profile=np.ones(4, dtype=np.float32),
                latency_ms=1.0,
            )


if __name__ == "__main__":
    unittest.main()
