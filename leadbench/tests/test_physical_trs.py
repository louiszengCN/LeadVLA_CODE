from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import unittest

from leadbench.metrics.core import target_response_score
from leadbench.metrics.physical_trs import (
    LEGACY_TRS,
    PHYSICAL_TRS,
    automatic_report_path,
    score_physical_events,
)
from leadbench.metrics.report import _aggregate_physical_trs


def rows(stop=4, distance=lambda t: 1.3, progress=lambda t: 0.5 * t, masked=lambda t: False):
    return [
        {
            "task_phase": "LEAD",
            "lead_time": t / 10,
            "target_distance_m": distance(t / 10),
            "route_progress_unwrapped_m": progress(t / 10),
            "obstacle_corridor_mask": masked(t / 10),
            "policy_scale_pred": 0.0,
            "scale_executed": 0.0,
        }
        for t in range(round(10 * stop) + 1)
    ]


def spec(response, *, source="target", onset=0.0, formation="near-center"):
    return {
        "formation": formation,
        "events": [
            {
                "event_id": "frozen-1",
                "start_s": onset,
                "end_s": onset + 0.6,
                "grace_s": 0.5,
                "source_role": source,
                "expected_response": response,
            }
        ],
    }


class PhysicalTrsTest(unittest.TestCase):
    def event(self, trace, schedule):
        return score_physical_events(trace, schedule, 0.5)[0]

    def test_distractor_lead_uses_fixed_window_and_needs_no_pre_context(self):
        event = self.event(rows(), spec("lead", source="distractor"))
        self.assertAlmostEqual(event["score"], 1.0)
        self.assertIsNone(event["before_distance_error_m"])
        self.assertAlmostEqual(event["valid_duration_s"], 2.0)
        self.assertEqual(event["response_end_s"], 2.5)

    def test_paper_distance_contract_and_containment_apply_to_realized_motion(self):
        trace = rows(distance=lambda t: 2.35 if t > 2.0 else 1.30)
        event = self.event(trace, spec("slow", onset=1.0))
        self.assertAlmostEqual(event["after_distance_error_m"], 0.75)
        self.assertAlmostEqual(event["score"], math.exp(-1.0))
        event = self.event(rows(distance=lambda t: 3.8), spec("resume", formation="far-left"))
        self.assertAlmostEqual(event["score"], 1.0)

    def test_wait_uses_nonnegative_net_progress_and_distance(self):
        trace = rows(progress=lambda t: 0.25 * t)
        self.assertAlmostEqual(
            self.event(trace, spec("wait", onset=1.0))["score"], math.exp(-1.0 / 3)
        )
        trace = rows(progress=lambda t: -0.25 * t)
        self.assertAlmostEqual(self.event(trace, spec("wait", onset=1.0))["score"], 1.0)

    def test_early_termination_and_mask_zeros_stay_in_schedule(self):
        short = self.event(rows(stop=2.4), spec("lead"))
        self.assertEqual(
            (short["score"], short["reason"]), (0.0, "rollout_ended_before_response_window")
        )
        all_masked = self.event(rows(masked=lambda t: True), spec("lead"))
        self.assertEqual(
            (all_masked["score"], all_masked["reason"]), (0.0, "no_unmasked_response_support")
        )
        no_pre = self.event(rows(), spec("slow"))
        self.assertEqual(
            (no_pre["score"], no_pre["reason"]), (0.0, "no_unmasked_pre_event_support")
        )

    def test_progress_does_not_bridge_masked_intervals(self):
        trace = rows(progress=lambda t: float(t >= 1.1), masked=lambda t: 1.0 <= t <= 1.2)
        event = self.event(trace, spec("lead"))
        self.assertEqual(event["score"], 0.0)
        self.assertAlmostEqual(event["valid_duration_s"], 1.6)

    def test_invalid_trace_unavailable_rather_than_legacy_fallback(self):
        trace = rows()
        trace.pop(10)
        config = {"trs": {"default_grace_s": 0.5}}
        bad = target_response_score(trace, spec("lead"), config)
        self.assertIsNone(bad["value"])
        self.assertFalse(bad["official_ready"])
        self.assertIn("contiguous", bad["reason_unavailable"])

    def test_clis_preserve_previous_mode_when_default_report_exists(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "metrics_fast_fail.json"
            self.assertEqual(
                automatic_report_path(root, fast_fail=True, trs_mode=PHYSICAL_TRS), original
            )
            original.write_text(json.dumps({"historical": True}))
            self.assertEqual(
                automatic_report_path(root, fast_fail=True, trs_mode=PHYSICAL_TRS),
                root / "metrics_fast_fail_paper_trs_v1.json",
            )
            original.write_text(json.dumps({"trs_semantics": PHYSICAL_TRS}))
            self.assertEqual(
                automatic_report_path(root, fast_fail=True, trs_mode=LEGACY_TRS),
                root / "metrics_fast_fail_legacy_action_scale.json",
            )


class PhysicalTrsAggregationTest(unittest.TestCase):
    def rollout(self, group, slot, responses, *, cell="M-N", missing=False):
        return {
            "evaluation_group_id": group,
            "target_slot": slot,
            "difficulty_cell": cell,
            "people_condition": cell[0],
            "metrics": {
                "TRS": {
                    "value": None if missing else 1.0,
                    "official_ready": not missing,
                    "diagnostics": {
                        "events": [
                            {"expected_response": response, "score": score}
                            for response, score in responses
                        ]
                    },
                }
            },
        }

    def test_confirmed_pair_pools_event_classes_then_equal_weights_cases(self):
        a = self.rollout("pair", "A", [("lead", 1.0)] * 3 + [("wait", 0.0)])
        b = self.rollout("pair", "B", [("lead", 0.0)])
        c = self.rollout("singleton", "B", [("resume", 1.0)])
        result = _aggregate_physical_trs([a, b, c], official_enabled=True)
        self.assertAlmostEqual(result["mean"], ((0.75 + 0.0) / 2 + 1.0) / 2)
        self.assertEqual((result["verified_ab_pair_count"], result["unpaired_multi_count"]), (1, 1))
        self.assertEqual(result["scored_event_count"], 6)

    def test_incomplete_cell_does_not_report_a_partial_score(self):
        a = self.rollout("pair", "A", [("lead", 1.0)])
        b = self.rollout("pair", "B", [], missing=True)
        result = _aggregate_physical_trs([a, b], official_enabled=True)
        self.assertIsNone(result["mean"])
        self.assertEqual(result["available_count"], 0)

    def test_same_target_slot_is_not_a_confirmed_pair(self):
        a = self.rollout("group", "A", [("lead", 1.0)])
        another_a = self.rollout("group", "A", [("slow", 0.5)])
        result = _aggregate_physical_trs([a, another_a], official_enabled=True)
        self.assertEqual(
            (result["verified_ab_pair_count"], result["unverified_multi_group_count"]), (0, 1)
        )
        self.assertAlmostEqual(result["mean"], 0.75)
