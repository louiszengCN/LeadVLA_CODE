from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from leadbench.metrics.report import (
    _aggregate_counterfactual_pairs,
    _equal_weight_cell_aggregate,
    evaluate_manifest,
)


ROOT = Path(__file__).resolve().parents[2]


class ReportContractTests(unittest.TestCase):
    @staticmethod
    def _result(group, cell, people, lsr):
        metrics = {
            name: {"value": lsr, "official_ready": True}
            for name in ("LSR", "RF", "TRS", "SCS", "CFR")
        }
        return {
            "evaluation_group_id": group,
            "difficulty_cell": cell,
            "people_condition": people,
            "metrics": metrics,
        }

    def test_counterfactual_ab_pair_is_one_logical_case(self):
        values = [
            self._result("g1", "S-E", "S", 1.0),
            self._result("g2", "M-E", "M", 0.0),
            self._result("g2", "M-E", "M", 1.0),
        ]
        result = _aggregate_counterfactual_pairs(values, official_enabled=True)
        self.assertEqual(result["LSR"]["available_count"], 2)
        self.assertEqual(result["LSR"]["mean"], 0.75)

    def test_overall_average_weights_cells_equally(self):
        cells = {
            "S-E": {
                "metrics": _aggregate_counterfactual_pairs(
                    [self._result("g1", "S-E", "S", 1.0)],
                    official_enabled=True,
                )
            },
            "M-E": {
                "metrics": _aggregate_counterfactual_pairs(
                    [
                        self._result("g2", "M-E", "M", 0.0),
                        self._result("g2", "M-E", "M", 0.0),
                    ],
                    official_enabled=True,
                )
            },
        }
        result = _equal_weight_cell_aggregate(cells, ["S-E", "M-E"])
        self.assertEqual(result["LSR"]["mean"], 0.5)
        self.assertEqual(result["LSR"]["cell_count"], 2)

    def test_core_manifest_accepts_no_obstacle_cells(self):
        from leadbench.metrics.schema import validate_manifest

        episodes = []
        for people in ("S", "M"):
            episodes.append(
                {
                    "benchmark_episode_id": f"core-{people}",
                    "level": "L2",
                    "people_condition": people,
                    "route_condition": "N",
                    "evaluation_group_id": f"group-{people}",
                    "route_corridor_half_width_m": 1.0,
                    "completion": {
                        "required": True,
                        "goal_progress_delta_m": 10.0,
                    },
                    "formation_valid_intervals_s": [[0.0, 1.0]],
                    "formation_excluded_planner_states": [],
                    "events": [],
                }
            )
        validate_manifest(
            {
                "schema_version": 1,
                "benchmark_id": "core-test",
                "official": True,
                "aggregation": {
                    "required_cells": ["S-N", "M-N"],
                    "equal_weight_cells": ["S-N", "M-N"],
                },
                "episodes": episodes,
            }
        )

    def test_rejects_artifact_from_stale_physical_spec(self):
        manifest = {
            "schema_version": 1,
            "benchmark_id": "hash-contract-test",
            "official": False,
            "episodes": [
                {
                    "benchmark_episode_id": "episode-1",
                    "match": {"episode_id": "episode-1"},
                    "spec_sha256": "current-hash",
                    "level": "L2",
                    "people_condition": "S",
                    "route_condition": "E",
                    "evaluation_group_id": "group-1",
                    "route_corridor_half_width_m": 1.0,
                    "completion": {"required": False},
                    "formation_valid_intervals_s": [[0.0, 1.0]],
                    "formation_excluded_planner_states": [],
                    "events": [],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            artifact = root / "artifact"
            artifact.mkdir()
            (artifact / "episode.json").write_text(
                json.dumps(
                    {
                        "episode_id": "episode-1",
                        "episode_spec": {"spec_sha256": "stale-hash"},
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "artifact spec hash mismatch"):
                evaluate_manifest(
                    manifest_path,
                    ROOT / "leadbench/configs/metrics_v1.json",
                    [artifact],
                )


if __name__ == "__main__":
    unittest.main()
