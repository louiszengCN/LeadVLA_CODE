from __future__ import annotations

from pathlib import Path
import unittest

from leadbench.metrics.core import (
    collision_free,
    lead_success,
    load_metric_config,
    route_fidelity,
    social_contract_score,
    legacy_target_response_score,
)
from leadbench.metrics.schema import validate_manifest


ROOT = Path(__file__).resolve().parents[1]


class CoreMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_metric_config(ROOT / "configs" / "metrics_v1.json")

    def _rows(self):
        rows = []
        for index in range(20):
            time_s = index * 0.1
            rows.append(
                {
                    "task_phase": "LEAD",
                    "lead_time": time_s,
                    "scale_executed": 1.0 if time_s < 1.0 else 0.0,
                    "robot_pose_world": [time_s, 0.5, 0.0],
                    "route_progress_unwrapped_m": time_s,
                    "robot_route_lateral_m": 0.5,
                    "target_control_visible": True,
                    "target_distance_class": "near",
                    "target_formation": "center",
                    "distance_m": 1.5,
                    "target_gap_m": 1.5,
                    "bearing_deg": 0.0,
                    "target_bearing_deg": 0.0,
                    "collision_events": [],
                }
            )
        return rows

    def test_metrics_follow_frozen_windows_ranges_and_corridor(self) -> None:
        rows = self._rows()
        spec = {
            "completion": {"required": True, "goal_progress_delta_m": 1.9},
            "route_corridor_half_width_m": 0.75,
            "formation_valid_intervals_s": [[0.0, 2.0]],
            "events": [
                {
                    "event_id": "lead",
                    "source_role": "target",
                    "expected_response": "lead",
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "grace_s": 0.0,
                },
                {
                    "event_id": "wait",
                    "source_role": "target",
                    "expected_response": "wait",
                    "start_s": 1.0,
                    "end_s": 2.0,
                    "grace_s": 0.0,
                },
            ],
        }
        self.assertGreater(route_fidelity(rows, spec, self.config)["value"], 0.95)
        self.assertEqual(legacy_target_response_score(rows, spec, self.config)["value"], 1.0)
        self.assertEqual(social_contract_score(rows, spec, self.config)["value"], 1.0)
        collision = collision_free(rows, self.config)
        self.assertEqual(collision["value"], 1.0)
        self.assertTrue(collision["official_ready"])

    def test_collision_monitor_filters_road_but_counts_person(self) -> None:
        rows = self._rows()
        rows[0]["collision_events"] = [
            {"other_actor_type": "static.road", "normal_impulse": 20.0},
            {"other_actor_type": "walker.pedestrian.0001", "normal_impulse": 2.0},
        ]
        result = collision_free(rows, self.config)
        self.assertEqual(result["value"], 0.0)
        self.assertEqual(result["diagnostics"]["valid_collision_count"], 1)

    def test_geometry_collision_requires_more_than_twenty_consecutive_frames(self) -> None:
        rows = self._rows() + self._rows()[:2]
        for index, row in enumerate(rows):
            row["geometry_collision_gt"] = index < 20
            row["geometry_collision_contacts"] = []
        self.assertEqual(collision_free(rows, self.config)["value"], 1.0)
        for index in range(21):
            rows[index]["geometry_collision_gt"] = True
        result = collision_free(rows, self.config)
        self.assertEqual(result["value"], 0.0)
        self.assertEqual(
            result["diagnostics"]["longest_consecutive_geometry_collision_frames"],
            21,
        )

    def test_lsr_is_joint_terminal_outcome_not_quality_metric_gate(self) -> None:
        rows = self._rows() + self._rows()[:5]
        for index, row in enumerate(rows):
            time_s = index * 0.1
            row.update(
                lead_time=time_s,
                route_progress_unwrapped_m=10.0,
                target_route_progress_unwrapped_m=9.0,
                distance_m=1.5,
                bearing_deg=0.0,
                target_bearing_deg=0.0,
                geometry_collision_gt=False,
                geometry_collision_contacts=[],
            )
        spec = {
            "level": "L2",
            "match": {"target_slot": "A"},
            "completion": {
                "required": True,
                "goal_route_progress_m": 10.0,
                "robot_goal_tolerance_m": 0.5,
                "target_goal_tolerance_m": 1.5,
                "terminal_hold_s": 2.0,
                "terminal_distance_range_m": [0.9, 2.0],
                "terminal_bearing_tolerance_deg": 12.0,
            },
        }
        metrics = {
            "RF": {"value": 0.0, "official_ready": True},
            "TRS": {"value": 0.0, "official_ready": True},
            "SCS": {"value": 0.0, "official_ready": True},
            "CFR": collision_free(rows, self.config),
        }
        result = lead_success(rows, {"benchmark_failure": False}, spec, self.config, metrics)
        self.assertEqual(result["value"], 1.0)
        self.assertTrue(result["diagnostics"]["joint_terminal_completed"])

    def test_lsr_uses_reasonable_distance_and_leaves_bearing_to_scs(self) -> None:
        rows = self._rows() + self._rows()[:5]
        for index, row in enumerate(rows):
            row.update(
                lead_time=index * 0.1,
                route_progress_unwrapped_m=10.0,
                target_route_progress_unwrapped_m=9.0,
                distance_m=2.6,
                bearing_deg=-35.0,
                target_bearing_deg=20.0,
                geometry_collision_gt=False,
                geometry_collision_contacts=[],
            )
        spec = {
            "level": "L2",
            "match": {"target_slot": "A"},
            "completion": {
                "required": True,
                "goal_route_progress_m": 10.0,
                "robot_goal_tolerance_m": 0.5,
                "target_goal_tolerance_m": 1.5,
                "terminal_hold_s": 0.5,
                "terminal_distance_range_m": [0.9, 2.0],
                "terminal_bearing_tolerance_deg": 10.0,
            },
        }
        metrics = {
            "RF": {"value": 0.0, "official_ready": True},
            "TRS": {"value": 0.0, "official_ready": True},
            "SCS": {"value": 0.0, "official_ready": True},
            "CFR": collision_free(rows, self.config),
        }
        summary = {
            "benchmark_failure": True,
            "termination_reason": "terminal_sync_timeout",
        }
        result = lead_success(rows, summary, spec, self.config, metrics)
        self.assertEqual(result["value"], 1.0)
        self.assertEqual(
            result["diagnostics"]["terminal_reasonable_distance_range_m"],
            [0.8, 2.75],
        )
        self.assertFalse(result["diagnostics"]["terminal_instructed_formation_satisfied"])
        self.assertTrue(result["diagnostics"]["historical_terminal_timeout_recovered"])

        route_timeout_result = lead_success(
            rows,
            {"benchmark_failure": True, "termination_reason": "route_timeout"},
            spec,
            self.config,
            metrics,
        )
        self.assertEqual(route_timeout_result["value"], 1.0)
        self.assertTrue(
            route_timeout_result["diagnostics"]["historical_terminal_timeout_recovered"]
        )
        for termination_reason in ("target_overtake_fast_fail", "follower_arrived_before_robot"):
            with self.subTest(termination_reason=termination_reason):
                fast_fail_result = lead_success(
                    rows,
                    {"benchmark_failure": True, "termination_reason": termination_reason},
                    spec,
                    self.config,
                    metrics,
                )
                self.assertEqual(fast_fail_result["value"], 0.0)

        for row in rows:
            row["distance_m"] = 2.8
        result = lead_success(rows, summary, spec, self.config, metrics)
        self.assertEqual(result["value"], 0.0)
        self.assertFalse(result["diagnostics"]["joint_terminal_completed"])

    def test_lsr_latches_robot_arrival_across_projection_noise(self) -> None:
        rows = self._rows()[:8]
        for index, row in enumerate(rows):
            row.update(
                lead_time=index * 0.1,
                route_progress_unwrapped_m=10.0 if index == 0 else 9.4,
                target_route_progress_unwrapped_m=8.0 if index == 0 else 9.0,
                distance_m=1.5,
                bearing_deg=0.0,
                target_bearing_deg=0.0,
                geometry_collision_gt=False,
                geometry_collision_contacts=[],
            )
        spec = {
            "level": "L2",
            "match": {"target_slot": "A"},
            "completion": {
                "required": True,
                "goal_route_progress_m": 10.0,
                "robot_goal_tolerance_m": 0.5,
                "target_goal_tolerance_m": 1.5,
                "terminal_hold_s": 0.5,
                "terminal_distance_range_m": [0.9, 2.0],
                "terminal_bearing_tolerance_deg": 12.0,
            },
        }
        metrics = {
            "RF": {"value": 0.0, "official_ready": True},
            "TRS": {"value": 0.0, "official_ready": True},
            "SCS": {"value": 0.0, "official_ready": True},
            "CFR": collision_free(rows, self.config),
        }
        result = lead_success(
            rows,
            {
                "benchmark_failure": True,
                "termination_reason": "terminal_sync_timeout",
            },
            spec,
            self.config,
            metrics,
        )
        self.assertEqual(result["value"], 1.0)
        self.assertTrue(result["diagnostics"]["robot_reached"])

    def test_lsr_prefers_physical_goal_distance_over_ambiguous_projection(self) -> None:
        rows = self._rows()[:8]
        for index, row in enumerate(rows):
            row.update(
                lead_time=index * 0.1,
                route_progress_unwrapped_m=5.0,
                target_route_progress_unwrapped_m=4.0,
                robot_goal_distance_m=0.2,
                target_goal_distance_m=1.4,
                distance_m=1.5,
                bearing_deg=0.0,
                target_bearing_deg=0.0,
                geometry_collision_gt=False,
                geometry_collision_contacts=[],
            )
        spec = {
            "level": "L2",
            "match": {"target_slot": "A"},
            "completion": {
                "required": True,
                "goal_route_progress_m": 10.0,
                "robot_goal_tolerance_m": 0.5,
                "target_goal_tolerance_m": 2.1,
                "terminal_hold_s": 0.5,
                "terminal_distance_range_m": [0.9, 2.0],
                "terminal_bearing_tolerance_deg": 12.0,
            },
        }
        metrics = {
            "RF": {"value": 0.0, "official_ready": True},
            "TRS": {"value": 0.0, "official_ready": True},
            "SCS": {"value": 0.0, "official_ready": True},
            "CFR": collision_free(rows, self.config),
        }
        result = lead_success(rows, {"benchmark_failure": False}, spec, self.config, metrics)
        self.assertEqual(result["value"], 1.0)
        self.assertEqual(
            result["diagnostics"]["goal_arrival_source"],
            "physical_world_distance",
        )

    def test_lsr_reuses_effective_runtime_terminal_contract(self) -> None:
        rows = self._rows()[:8]
        for index, row in enumerate(rows):
            arrived = index >= 3
            row.update(
                lead_time=index * 0.1,
                route_progress_unwrapped_m=10.0,
                target_route_progress_unwrapped_m=9.1,
                robot_goal_distance_m=0.8,
                target_goal_distance_m=0.9,
                distance_m=1.5,
                bearing_deg=0.0,
                target_bearing_deg=0.0,
                terminal_robot_arrived=arrived,
                terminal_target_arrived=arrived,
                terminal_reasonable_distance_ok=True,
                geometry_collision_gt=False,
                geometry_collision_contacts=[],
            )
        spec = {
            "level": "L2",
            "match": {"target_slot": "A"},
            "completion": {
                "required": True,
                "goal_route_progress_m": 10.0,
                "robot_goal_tolerance_m": 0.75,
                "target_goal_tolerance_m": 0.75,
                "terminal_hold_s": 0.5,
                "terminal_distance_range_m": [0.9, 2.0],
            },
        }
        metadata = {
            "leadbench_evaluation_rules": {
                "terminal_completion_overrides": {
                    "robot_goal_tolerance_m": 1.0,
                    "target_goal_tolerance_m": 1.0,
                }
            }
        }
        metrics = {
            "RF": {"value": 0.0, "official_ready": True},
            "TRS": {"value": 0.0, "official_ready": True},
            "SCS": {"value": 0.0, "official_ready": True},
            "CFR": collision_free(rows, self.config),
        }
        result = lead_success(
            rows,
            {"benchmark_failure": False},
            spec,
            self.config,
            metrics,
            metadata=metadata,
        )
        self.assertEqual(result["value"], 1.0)
        self.assertEqual(result["diagnostics"]["robot_goal_tolerance_m"], 1.0)
        self.assertEqual(result["diagnostics"]["target_goal_tolerance_m"], 1.0)
        self.assertEqual(
            result["diagnostics"]["goal_arrival_source"],
            "recorded_runtime_terminal_state",
        )

    def test_obstacle_corridor_masks_rf_and_scs(self) -> None:
        rows = self._rows()
        rows[8]["robot_route_lateral_m"] = 9.0
        rows[8]["distance_m"] = 9.0
        rows[8]["obstacle_corridor_mask"] = True
        for index, row in enumerate(rows):
            row.setdefault("obstacle_corridor_mask", False)
            row["robot_speed_mps"] = 1.0
            row["route_progress_unwrapped_m"] = index * 0.1
        spec = {
            "completion": {"required": True, "goal_progress_delta_m": 1.9},
            "route_corridor_half_width_m": 0.75,
            "formation_valid_intervals_s": [[0.0, 2.0]],
        }
        rf = route_fidelity(rows, spec, self.config)
        scs = social_contract_score(rows, spec, self.config)
        self.assertEqual(rf["value"], 1.0)
        self.assertEqual(scs["value"], 1.0)
        self.assertEqual(rf["diagnostics"]["masked_frame_count"], 1)
        self.assertEqual(scs["diagnostics"]["mask_source"], "frozen_spatial_corridor")

    def test_scs_reconstructs_physical_distance_for_legacy_trace(self) -> None:
        rows = self._rows()
        for row in rows:
            row["distance_m"] = 9.0
            row["robot_pose_world"] = [0.0, 0.0, 0.0]
            row["follower_pose_world"] = [1.5, 0.0, 0.0]
        spec = {
            "formation_valid_intervals_s": [[0.0, 2.0]],
            "formation_excluded_planner_states": [],
        }
        result = social_contract_score(rows, spec, self.config)
        self.assertEqual(result["value"], 1.0)
        self.assertEqual(result["diagnostics"]["distance_success_rate"], 1.0)

    def test_scs_does_not_reward_policy_induced_target_loss(self) -> None:
        rows = self._rows()
        rows[5]["target_control_visible"] = False
        spec = {
            "formation_valid_intervals_s": [[0.0, 2.0]],
            "formation_excluded_planner_states": [],
        }
        result = social_contract_score(rows, spec, self.config)
        self.assertEqual(result["value"], 19.0 / 20.0)
        self.assertEqual(result["diagnostics"]["target_visibility_rate"], 19.0 / 20.0)

    def test_early_benchmark_failure_is_zero_not_unavailable(self) -> None:
        rows = self._rows()[:5]
        for row in rows:
            row["static_planner_state"] = "DETOUR"
            row["target_route_progress_unwrapped_m"] = row["route_progress_unwrapped_m"]
        spec = {
            "level": "L2",
            "match": {"target_slot": "A"},
            "completion": {"required": True, "goal_progress_delta_m": 10.0},
            "formation_valid_intervals_s": [[0.0, 10.0]],
            "formation_excluded_planner_states": ["DETOUR"],
        }
        summary = {"benchmark_failure": True, "termination_reason": "route_stall"}
        scs = social_contract_score(rows, spec, self.config, summary)
        self.assertEqual(scs["value"], 0.0)
        self.assertTrue(scs["official_ready"])

        metrics = {
            "RF": {"value": 0.1, "official_ready": True},
            "TRS": {"value": None, "official_ready": False},
            "SCS": scs,
            "CFR": {"value": 1.0, "official_ready": True},
        }
        lsr = lead_success(rows, summary, spec, self.config, metrics)
        self.assertEqual(lsr["value"], 0.0)
        self.assertTrue(lsr["official_ready"])

    def test_trs_uses_scale_and_first_five_fresh_inferences(self) -> None:
        config = load_metric_config(ROOT / "configs" / "metrics_diversity.json")
        spec = {
            "events": [
                {
                    "event_id": "wait",
                    "source_role": "target",
                    "expected_response": "wait",
                    "start_s": 0.0,
                    "end_s": 6.0,
                    "grace_s": 0.0,
                }
            ]
        }

        def rows(correct_from_s: float):
            return [
                {
                    "task_phase": "LEAD",
                    "lead_time": index * 0.1,
                    "scale_executed": (1.0 if index * 0.1 >= correct_from_s else 0.0),
                    "policy_scale_pred": (0.0 if index * 0.1 >= correct_from_s else 1.0),
                    "robot_speed_mps": 99.0,
                    "policy_fresh_prediction": index % 4 == 0,
                }
                for index in range(60)
            ]

        fifth = legacy_target_response_score(rows(1.6), spec, config)
        self.assertEqual(fifth["value"], 1.0)
        self.assertEqual(fifth["diagnostics"]["events"][0]["first_correct_inference"], 5)
        self.assertEqual(
            fifth["diagnostics"]["events"][0]["scale_source"],
            "policy_scale_pred",
        )

        sixth = legacy_target_response_score(rows(2.0), spec, config)
        self.assertEqual(sixth["value"], 0.0)
        self.assertIsNone(sixth["diagnostics"]["events"][0]["first_correct_inference"])

    def test_official_manifest_requires_all_four_cells(self) -> None:
        manifest = {
            "schema_version": 1,
            "official": True,
            "episodes": [
                {
                    "benchmark_episode_id": "only_me",
                    "level": "L1",
                    "people_condition": "S",
                    "route_condition": "E",
                    "evaluation_group_id": "group",
                    "route_corridor_half_width_m": 0.5,
                    "completion": {"required": True, "goal_progress_delta_m": 10.0},
                    "events": [],
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "missing cells"):
            validate_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
