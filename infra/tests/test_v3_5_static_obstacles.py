from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


INFRA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INFRA_ROOT))

from trajectory import ArcLengthPath, GridMap
from v3_5.static_obstacles import (
    build_crowd_detour_plan,
    build_detour_plan,
    build_mixed_detour_plan,
    build_person_detour_plan,
    combine_sequential_detour_plans,
    convex_polygon_clearance,
    depth_aware_observation,
    load_obstacle_catalog,
)


class StaticObstacleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = GridMap.load(INFRA_ROOT / "assets" / "maps" / "Town02" / "planning_grid.npz")
        routes = np.load(INFRA_ROOT / "assets" / "example_routes" / "routes.npz")
        cls.path = ArcLengthPath(routes["route_a_one_turn"])
        cls.catalog = load_obstacle_catalog(
            INFRA_ROOT / "assets" / "static_obstacle_catalog_v1.json"
        )

    def test_left_and_right_detours_preserve_global_path(self):
        plans = [
            build_detour_plan(
                self.grid,
                self.path,
                self.catalog["street_barrier"],
                center_progress_m=20.0,
                detour_side=side,
            )
            for side in (-1, 1)
        ]
        for side, plan in zip((-1, 1), plans):
            np.testing.assert_allclose(plan.global_path.xy, self.path.xy)
            lateral = np.asarray([self.path.project(point)[1] for point in plan.execution_path.xy])
            self.assertGreater(np.max(side * lateral), 1.3)
            self.assertGreater(plan.minimum_planned_clearance_m, 0.0)

    def test_progress_mapping_round_trip(self):
        plan = build_detour_plan(
            self.grid,
            self.path,
            self.catalog["shopping_cart"],
            center_progress_m=20.0,
            detour_side=1,
        )
        progress = np.linspace(0.0, self.path.length, 100)
        recovered = plan.execution_to_global(plan.global_to_execution(progress))
        np.testing.assert_allclose(recovered, progress, atol=1e-3)

    def test_detour_is_smooth_and_tangent_to_global_path(self):
        plan = build_detour_plan(
            self.grid,
            self.path,
            self.catalog["shopping_cart"],
            center_progress_m=20.0,
            detour_side=1,
        )
        self.assertLessEqual(plan.maximum_curvature_rad_m, 0.8)
        self.assertLess(plan.maximum_yaw_step_deg, 5.0)
        entry_yaw = self.path.sample(plan.global_entry_progress_m)[2]
        execution_yaw = plan.execution_path.sample(plan.execution_entry_progress_m)[2]
        yaw_error = (execution_yaw - entry_yaw + np.pi) % (2 * np.pi) - np.pi
        self.assertLess(abs(yaw_error), np.deg2rad(2.0))

    def test_static_crowd_is_rasterized_and_planned_as_one_obstacle(self):
        plan = build_crowd_detour_plan(
            self.grid,
            self.path,
            [f"walker.pedestrian.{index:04d}" for index in (1, 2, 3, 15, 16)],
            center_progress_m=20.0,
            detour_side=1,
            obstacle_opposite_lateral_m=0.85,
            bypass_lateral_m=1.8,
            detour_half_span_m=5.0,
        )
        self.assertEqual(len(plan.crowd_members), 5)
        self.assertGreater(int(np.count_nonzero(plan.obstacle_raw)), 5)
        self.assertLessEqual(plan.maximum_curvature_rad_m, 0.8)
        self.assertTrue(np.all(plan.episode_grid.contains(plan.execution_path.xy)))

    def test_fixed_single_person_preserves_exact_route_relative_position(self):
        plan = build_person_detour_plan(
            self.grid,
            self.path,
            "walker.pedestrian.0002",
            center_progress_m=20.0,
            crowd_lateral_offset_m=0.55,
            detour_side=-1,
            bypass_lateral_m=1.0,
            detour_half_span_m=3.0,
        )
        self.assertEqual(len(plan.crowd_members), 1)
        expected = self.path.sample(20.0, 0.55)[:2]
        np.testing.assert_allclose(plan.crowd_members[0].center_xy, expected, atol=1e-6)
        self.assertTrue(np.all(plan.episode_grid.contains(plan.execution_path.xy)))

    def test_mixed_scene_plans_two_props_and_one_crowd_together(self):
        plan = build_mixed_detour_plan(
            self.grid,
            self.path,
            [self.catalog["bench"], self.catalog["bin"]],
            [f"walker.pedestrian.{index:04d}" for index in (1, 2, 3)],
            center_progress_m=21.0,
            detour_side=1,
        )
        self.assertEqual(len(plan.prop_obstacles), 2)
        self.assertEqual(len(plan.crowd_members), 3)
        self.assertLessEqual(plan.maximum_curvature_rad_m, 0.8)
        self.assertTrue(np.all(plan.episode_grid.contains(plan.execution_path.xy)))

    def test_prop_cluster_supports_more_than_two_props_without_crowd(self):
        assets = [
            self.catalog["shopping_cart"],
            self.catalog["bin"],
            self.catalog["ood_construction_cone"],
            self.catalog["ood_box"],
            self.catalog["ood_barrel"],
        ]
        plan = build_mixed_detour_plan(
            self.grid,
            self.path,
            assets,
            [],
            center_progress_m=21.0,
            detour_side=1,
            prop_progress_offsets_m=(-2.4, -1.2, 0.0, 1.2, 2.4),
            prop_opposite_lateral_m=(0.3, 0.6, 0.4, 0.65, 0.35),
        )
        self.assertEqual(len(plan.prop_obstacles), 5)
        self.assertEqual(len(plan.crowd_members), 0)
        self.assertLessEqual(plan.maximum_curvature_rad_m, 0.8)
        self.assertTrue(np.all(plan.episode_grid.contains(plan.execution_path.xy)))

    def test_mixed_scene_accepts_explicit_cross_route_prop_offsets(self):
        plan = build_mixed_detour_plan(
            self.grid,
            self.path,
            [self.catalog["ood_construction_cone"], self.catalog["bin"]],
            [],
            center_progress_m=21.0,
            detour_side=1,
            prop_progress_offsets_m=(-1.5, 1.5),
            prop_opposite_lateral_m=(0.3, 0.3),
            prop_lateral_offsets_m=(-0.3, 0.3),
        )
        lateral_offsets = [
            self.path.project(placement.center_xy)[1] for placement in plan.prop_obstacles
        ]
        np.testing.assert_allclose(lateral_offsets, [-0.3, 0.3], atol=1e-6)
        self.assertLessEqual(plan.maximum_curvature_rad_m, 0.8)

    def test_prop_cluster_rejects_physical_bbox_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlap or are too close"):
            build_mixed_detour_plan(
                self.grid,
                self.path,
                [self.catalog["vending_machine"], self.catalog["ood_plastic_chair"]],
                [],
                center_progress_m=21.0,
                detour_side=1,
                prop_progress_offsets_m=(-0.1, 0.1),
                prop_opposite_lateral_m=(0.4, 0.4),
            )

    def test_sequential_scene_rejoins_between_three_detours(self):
        plans = [
            build_detour_plan(
                self.grid,
                self.path,
                self.catalog["bench"],
                center_progress_m=18.0,
                detour_side=1,
                detour_half_span_m=5.0,
                bypass_lateral_m=1.6,
            ),
            build_crowd_detour_plan(
                self.grid,
                self.path,
                [f"walker.pedestrian.{index:04d}" for index in (1, 2, 3)],
                center_progress_m=31.2,
                detour_side=-1,
                obstacle_opposite_lateral_m=0.7,
                detour_half_span_m=4.5,
                bypass_lateral_m=1.7,
            ),
            build_detour_plan(
                self.grid,
                self.path,
                self.catalog["bin"],
                center_progress_m=45.0,
                detour_side=1,
                obstacle_opposite_lateral_m=0.4,
                detour_half_span_m=5.5,
                bypass_lateral_m=1.6,
            ),
        ]
        plan = combine_sequential_detour_plans(self.grid, self.path, plans)
        self.assertEqual(len(plan.segments), 3)
        self.assertLessEqual(plan.maximum_curvature_rad_m, 0.8)
        progress = np.linspace(0.0, self.path.length, 200)
        recovered = plan.execution_to_global(plan.global_to_execution(progress))
        np.testing.assert_allclose(recovered, progress, atol=1e-3)
        for first, second in zip(plan.segments[:-1], plan.segments[1:]):
            middle = 0.5 * (first.execution_exit_progress_m + second.execution_entry_progress_m)
            self.assertEqual(plan.phase(middle), "FOLLOW_PATH")

    def test_depth_observation_marks_full_occlusion(self):
        observation = {
            "visible": True,
            "bbox_xyxy": [10, 10, 30, 40],
            "occluded": False,
            "loss_cause_gt": "visible",
        }
        depth = np.full((64, 64), 2000, dtype=np.uint16)
        result = depth_aware_observation(observation, depth, 5.0)
        self.assertFalse(result["visible"])
        self.assertTrue(result["occluded"])
        self.assertEqual(result["loss_cause_gt"], "static_occlusion")

    def test_depth_observation_retains_target_support(self):
        observation = {
            "visible": True,
            "bbox_xyxy": [10, 10, 30, 40],
            "occluded": False,
            "loss_cause_gt": "visible",
        }
        depth = np.full((64, 64), 5000, dtype=np.uint16)
        result = depth_aware_observation(observation, depth, 5.0)
        self.assertTrue(result["visible"])
        self.assertGreater(result["depth_support_ratio"], 0.9)

    def test_polygon_clearance_distinguishes_separation_and_overlap(self):
        square = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        separated = square + np.asarray([2.0, 0.0])
        overlapping = square + np.asarray([0.5, 0.0])
        self.assertAlmostEqual(convex_polygon_clearance(square, separated), 1.0)
        self.assertLess(convex_polygon_clearance(square, overlapping), 0.0)


if __name__ == "__main__":
    unittest.main()
