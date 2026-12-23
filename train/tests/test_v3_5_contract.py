import unittest

import numpy as np

from train.data.v3_5_contract import (
    BBOX_CONTRACT_VERSION,
    LABEL_CONTRACT_VERSION,
    V35ContractError,
    bbox_to_normalized_cxcywh,
    build_v3_5_targets,
    distance_relation,
    lateral_from_bearing,
)


def metadata():
    return {
        "label_contract_version": LABEL_CONTRACT_VERSION,
        "bbox_contract_version": BBOX_CONTRACT_VERSION,
        "camera_meta": {"back": {"width": 640, "height": 480}},
    }


def strict_row():
    return {
        "target_camera_observation": {"visible": True, "bbox_xyxy": [10, 20, 110, 220]},
        "bbox_valid_mask": 1,
        "target_lateral_gt": "LEFT",
        "target_distance_relation_gt": "IN_RANGE",
        "spatial_valid_mask": 1,
        "target_observation_state": "TRACKED",
        "observation_valid_mask": 1,
        "target_motion_state_gt": "SLOWING",
        "motion_valid_mask": 1,
        "formation_state_gt": "MAINTAINING",
        "formation_valid_mask": 1,
        "formation_feasible_gt": 1,
        "instruction_revision": 0,
    }


class V35ContractTest(unittest.TestCase):
    def test_half_open_bbox_normalization(self):
        result = bbox_to_normalized_cxcywh([0, 0, 640, 480], 640, 480)
        np.testing.assert_allclose(result, [0.5, 0.5, 1.0, 1.0])

    def test_legacy_endpoint_conversion(self):
        result = bbox_to_normalized_cxcywh(
            [0, 0, 639, 479], 640, 480, legacy_inclusive_endpoint=True
        )
        np.testing.assert_allclose(result, [0.5, 0.5, 1.0, 1.0])

    def test_frozen_spatial_boundaries(self):
        self.assertEqual(lateral_from_bearing(-5.01), "RIGHT")
        self.assertEqual(lateral_from_bearing(-5.0), "CENTER")
        self.assertEqual(lateral_from_bearing(5.0), "CENTER")
        self.assertEqual(lateral_from_bearing(5.01), "LEFT")
        self.assertEqual(distance_relation(0.79, 1.0, "near"), "TOO_CLOSE")
        self.assertEqual(distance_relation(0.8, 1.0, "near"), "IN_RANGE")
        self.assertEqual(distance_relation(1.31, 1.0, "far"), "TOO_FAR")

    def test_strict_targets(self):
        targets = build_v3_5_targets(strict_row(), metadata(), mode="strict")
        self.assertEqual(int(targets.target_lateral_gt), 0)
        self.assertEqual(int(targets.target_motion_gt), 1)
        self.assertEqual(int(targets.formation_state_gt), 1)
        self.assertEqual(float(targets.bbox_valid_mask), 1.0)

    def test_strict_rejects_missing_motion(self):
        row = strict_row()
        del row["target_motion_state_gt"]
        with self.assertRaisesRegex(V35ContractError, "target_motion_state_gt"):
            build_v3_5_targets(row, metadata(), mode="strict")

    def test_pilot_masks_unsupported_heads(self):
        row = {
            "target_camera_observation": {"visible": True, "bbox_xyxy": [10, 20, 109, 219]},
            "target_observation_state": "TRACKED",
            "bearing_deg": 8.0,
            "distance_m": 1.0,
            "target_gap_m": 1.0,
            "target_distance_class": "near",
        }
        targets = build_v3_5_targets(row, metadata(), mode="pilot_compat")
        self.assertEqual(float(targets.motion_valid_mask), 0.0)
        self.assertEqual(float(targets.formation_valid_mask), 0.0)
        self.assertEqual(int(targets.target_lateral_gt), 0)


if __name__ == "__main__":
    unittest.main()
