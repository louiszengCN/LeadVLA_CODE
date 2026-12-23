import unittest

import numpy as np

from train.data.balanced_state_sampler import BalancedStateSampler


class _Dataset:
    state_pools = {
        "setup": np.arange(0, 5),
        "keep": np.arange(5, 10),
        "slow": np.arange(10, 15),
        "stop": np.arange(15, 20),
    }

    def __len__(self):
        return 20


class BalancedStateSamplerTest(unittest.TestCase):
    def test_counts_preserve_setup_and_balance_lead(self):
        sampler = BalancedStateSampler(_Dataset(), setup_fraction=0.25, num_samples=40, seed=7)
        counts = sampler.class_counts()
        self.assertEqual(counts, {"setup": 10, "keep": 10, "slow": 10, "stop": 10})
        samples = list(sampler)
        self.assertEqual(len(samples), 40)

    def test_epoch_is_deterministic_but_changes_order(self):
        sampler = BalancedStateSampler(_Dataset(), num_samples=20, seed=3)
        first = list(sampler)
        self.assertEqual(first, list(sampler))
        sampler.set_epoch(1)
        self.assertNotEqual(first, list(sampler))


if __name__ == "__main__":
    unittest.main()
