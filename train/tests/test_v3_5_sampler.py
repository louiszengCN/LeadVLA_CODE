import unittest

import numpy as np

from train.data.v3_5_sampler import V35BalancedSampler


class _Dataset:
    def __init__(self):
        self.sampling_attributes = {
            "decision": np.asarray(["keep"] * 70 + ["slow"] * 20 + ["stop"] * 10),
            "observation": np.asarray(["TRACKED"] * 95 + ["REACQUIRING"] * 5),
            "motion": np.asarray(["MOVING"] * 80 + ["SLOWING"] * 5 + ["STOPPED"] * 15),
            "formation": np.asarray(
                ["CORRECTING"] * 70 + ["MAINTAINING"] * 20 + ["ACQUIRING"] * 10
            ),
            "target_slot": np.asarray(["A"] * 90 + ["B"] * 10),
            "feature": np.asarray(["baseline"] * 80 + ["target_loss"] * 20),
            "target_presence": np.asarray(
                ["TARGET_VISIBLE"] * 85
                + ["TARGET_ABSENT_DISTRACTOR_VISIBLE"] * 10
                + ["EMPTY_REAR"] * 5
            ),
            "history_presence": np.asarray(
                ["TARGET_VISIBLE_IN_HISTORY"] * 90
                + ["TARGET_ABSENT_FULL_HISTORY"] * 7
                + ["EMPTY_REAR_FULL_HISTORY"] * 3
            ),
            "stop_cause": np.asarray(
                ["NOT_STOP"] * 80 + ["VISIBLE_FOLLOWER_STATE"] * 15 + ["TARGET_LOST_WAIT"] * 5
            ),
            "lateral": np.asarray(["CENTER"] * 70 + ["LEFT"] * 15 + ["RIGHT"] * 15),
            "distance": np.asarray(["TOO_FAR"] * 60 + ["IN_RANGE"] * 30 + ["TOO_CLOSE"] * 10),
            "bbox_area": np.asarray(
                ["large_ge_12pct"] * 70
                + ["medium_4_12pct"] * 20
                + ["small_1_4pct"] * 8
                + ["tiny_lt_1pct"] * 2
            ),
        }

    def __len__(self):
        return 100


class V35BalancedSamplerTest(unittest.TestCase):
    def test_is_deterministic_per_epoch(self):
        sampler = V35BalancedSampler(_Dataset(), num_samples=1000, seed=7)
        first = list(sampler)
        self.assertEqual(first, list(sampler))
        sampler.set_epoch(1)
        self.assertNotEqual(first, list(sampler))

    def test_increases_rare_state_exposure_with_bounded_weights(self):
        dataset = _Dataset()
        sampler = V35BalancedSampler(dataset, num_samples=10000, seed=3, max_weight_ratio=10.0)
        indices = np.asarray(list(sampler))
        reacquiring_rate = np.mean(
            dataset.sampling_attributes["observation"][indices] == "REACQUIRING"
        )
        target_b_rate = np.mean(dataset.sampling_attributes["target_slot"][indices] == "B")
        self.assertGreater(reacquiring_rate, 0.05)
        self.assertGreater(target_b_rate, 0.10)
        self.assertLessEqual(
            float(sampler.weights.max()),
            float(np.median(sampler.weights)) * 10.0 + 1e-12,
        )

    def test_invalid_masked_labels_are_not_balanced(self):
        dataset = _Dataset()
        dataset.sampling_attributes["motion"] = np.asarray(
            [None] * 90 + ["MOVING"] * 5 + ["STOPPED"] * 5, dtype=object
        )
        sampler = V35BalancedSampler(dataset, num_samples=100, seed=1)
        self.assertNotIn("None", sampler.raw_counts["motion"])

    def test_full_coverage_keeps_every_frame_and_adds_weighted_samples(self):
        dataset = _Dataset()
        sampler = V35BalancedSampler(
            dataset,
            seed=11,
            ensure_full_coverage=True,
            extra_sample_fraction=0.5,
        )
        indices = list(sampler)
        self.assertEqual(len(indices), 150)
        self.assertEqual(set(indices), set(range(len(dataset))))
        self.assertTrue(sampler.sampling_report()["ensure_full_coverage"])

    def test_rejects_excluded_features_in_resampling_pool(self):
        with self.assertRaisesRegex(ValueError, "reached the sampler candidate pool"):
            V35BalancedSampler(
                _Dataset(),
                excluded_feature_recipes=["target_loss"],
            )

        dataset = _Dataset()
        dataset.sampling_attributes["feature"] = np.asarray(["baseline"] * 100)
        sampler = V35BalancedSampler(
            dataset,
            num_samples=150,
            ensure_full_coverage=True,
            excluded_feature_recipes=["target_loss"],
        )
        report = sampler.sampling_report()
        self.assertEqual(report["excluded_feature_recipes"], ["target_loss"])
        self.assertNotIn("target_loss", report["raw_counts"]["feature"])
        self.assertNotIn("target_loss", report["expected_counts"]["feature"])
        self.assertEqual(report["actual_extra_sample_fraction"], 0.5)

    def test_scale2m_dimensions_raise_expected_rare_case_exposure(self):
        dataset = _Dataset()
        sampler = V35BalancedSampler(
            dataset,
            seed=13,
            ensure_full_coverage=True,
            extra_sample_fraction=0.5,
            dimension_strengths={
                "target_presence": 0.5,
                "history_presence": 0.5,
                "stop_cause": 0.5,
                "lateral": 0.25,
                "distance": 0.25,
                "bbox_area": 0.4,
            },
            ignored_labels={
                "decision": ["setup"],
                "target_presence": ["TARGET_VISIBLE"],
                "history_presence": ["TARGET_VISIBLE_IN_HISTORY"],
                "stop_cause": ["NOT_STOP"],
            },
        )
        report = sampler.sampling_report()
        self.assertEqual(report["ignored_labels"]["decision"], ["setup"])
        self.assertNotIn("setup", report["balance_counts"]["decision"])
        self.assertGreater(
            report["expected_rates"]["history_presence"]["EMPTY_REAR_FULL_HISTORY"],
            0.03,
        )
        self.assertGreater(
            report["expected_rates"]["stop_cause"]["TARGET_LOST_WAIT"],
            0.05,
        )
        self.assertGreater(
            report["expected_rates"]["bbox_area"]["tiny_lt_1pct"],
            0.02,
        )


if __name__ == "__main__":
    unittest.main()
