from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicHermiteSpline

from trajectory import ArcLengthPath, GridMap, plan_route


@dataclass(frozen=True)
class StaticObstacleAsset:
    asset_id: str
    blueprint_id: str
    half_extents_m: np.ndarray
    bbox_location_m: np.ndarray
    everyday_context: str


@dataclass(frozen=True)
class StaticObstaclePlacement:
    asset: StaticObstacleAsset
    center_progress_m: float
    center_xy: np.ndarray
    actor_origin_xy: np.ndarray
    yaw_rad: float
    corners_xy: np.ndarray
    detour_side: int


@dataclass(frozen=True)
class StaticCrowdMember:
    blueprint_id: str
    center_xy: np.ndarray
    yaw_rad: float
    radius_m: float


@dataclass(frozen=True)
class DetourSegment:
    index: int
    detour_side: int
    global_entry_progress_m: float
    global_exit_progress_m: float
    execution_entry_progress_m: float
    execution_exit_progress_m: float


@dataclass(frozen=True)
class DetourPlan:
    global_path: ArcLengthPath
    execution_path: ArcLengthPath
    obstacle: StaticObstaclePlacement
    episode_grid: GridMap
    obstacle_raw: np.ndarray
    obstacle_inflated: np.ndarray
    global_entry_progress_m: float
    global_exit_progress_m: float
    execution_entry_progress_m: float
    execution_exit_progress_m: float
    minimum_planned_clearance_m: float
    prop_obstacles: tuple[StaticObstaclePlacement, ...] = ()
    crowd_members: tuple[StaticCrowdMember, ...] = ()
    maximum_curvature_rad_m: float = 0.0
    maximum_yaw_step_deg: float = 0.0
    smoothing_method: str = "cubic_hermite_v1"
    segments: tuple[DetourSegment, ...] = ()

    def global_to_execution(self, progress):
        values = np.asarray(progress, dtype=np.float64)
        if len(self.segments) > 1:
            global_knots = [0.0]
            execution_knots = [0.0]
            for segment in self.segments:
                global_knots.extend(
                    [segment.global_entry_progress_m, segment.global_exit_progress_m]
                )
                execution_knots.extend(
                    [
                        segment.execution_entry_progress_m,
                        segment.execution_exit_progress_m,
                    ]
                )
            global_knots.append(self.global_path.length)
            execution_knots.append(self.execution_path.length)
            return np.interp(values, global_knots, execution_knots)
        entry_g = self.global_entry_progress_m
        exit_g = self.global_exit_progress_m
        entry_e = self.execution_entry_progress_m
        exit_e = self.execution_exit_progress_m
        middle_scale = (exit_e - entry_e) / max(exit_g - entry_g, 1e-9)
        result = np.where(
            values <= entry_g,
            entry_e - (entry_g - values),
            np.where(
                values < exit_g,
                entry_e + (values - entry_g) * middle_scale,
                exit_e + (values - exit_g),
            ),
        )
        return np.clip(result, 0.0, self.execution_path.length)

    def execution_to_global(self, progress):
        values = np.asarray(progress, dtype=np.float64)
        if len(self.segments) > 1:
            execution_knots = [0.0]
            global_knots = [0.0]
            for segment in self.segments:
                execution_knots.extend(
                    [
                        segment.execution_entry_progress_m,
                        segment.execution_exit_progress_m,
                    ]
                )
                global_knots.extend(
                    [segment.global_entry_progress_m, segment.global_exit_progress_m]
                )
            execution_knots.append(self.execution_path.length)
            global_knots.append(self.global_path.length)
            return np.interp(values, execution_knots, global_knots)
        entry_g = self.global_entry_progress_m
        exit_g = self.global_exit_progress_m
        entry_e = self.execution_entry_progress_m
        exit_e = self.execution_exit_progress_m
        middle_scale = (exit_g - entry_g) / max(exit_e - entry_e, 1e-9)
        result = np.where(
            values <= entry_e,
            entry_g - (entry_e - values),
            np.where(
                values < exit_e,
                entry_g + (values - entry_e) * middle_scale,
                exit_g + (values - exit_e),
            ),
        )
        return np.clip(result, 0.0, self.global_path.length)

    def phase(self, execution_progress_m: float, rejoin_margin_m: float = 1.0) -> str:
        progress = float(execution_progress_m)
        if len(self.segments) > 1:
            for segment in self.segments:
                if (
                    segment.execution_entry_progress_m
                    <= progress
                    <= segment.execution_exit_progress_m
                ):
                    return "DETOUR"
                if (
                    segment.execution_exit_progress_m
                    < progress
                    <= segment.execution_exit_progress_m + float(rejoin_margin_m)
                ):
                    return "REJOIN_PATH"
                if (
                    segment.execution_entry_progress_m - 1.0
                    <= progress
                    < segment.execution_entry_progress_m
                ):
                    return "APPROACH_OBSTACLE"
            return "FOLLOW_PATH"
        if progress < self.execution_entry_progress_m:
            return "APPROACH_OBSTACLE"
        if progress <= self.execution_exit_progress_m:
            return "DETOUR"
        if progress <= self.execution_exit_progress_m + float(rejoin_margin_m):
            return "REJOIN_PATH"
        return "FOLLOW_PATH"

    def active_obstacle_index(self, execution_progress_m: float) -> int | None:
        if len(self.segments) <= 1:
            return 1 if self.phase(execution_progress_m) != "FOLLOW_PATH" else None
        progress = float(execution_progress_m)
        for segment in self.segments:
            if (
                segment.execution_entry_progress_m - 1.0
                <= progress
                <= segment.execution_exit_progress_m + 1.0
            ):
                return segment.index
        return None


def load_obstacle_catalog(path: Path) -> dict[str, StaticObstacleAsset]:
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported static obstacle catalog schema")
    result = {}
    for asset_id, item in payload["assets"].items():
        result[asset_id] = StaticObstacleAsset(
            asset_id=str(asset_id),
            blueprint_id=str(item["blueprint_id"]),
            half_extents_m=np.asarray(item["half_extents_m"], dtype=np.float64),
            bbox_location_m=np.asarray(item["bbox_location_m"], dtype=np.float64),
            everyday_context=str(item["everyday_context"]),
        )
    return result


def oriented_box_corners(center_xy, half_extents_xy, yaw_rad) -> np.ndarray:
    center = np.asarray(center_xy, dtype=np.float64).reshape(2)
    extents = np.asarray(half_extents_xy, dtype=np.float64).reshape(2)
    local = np.asarray(
        [
            [-extents[0], -extents[1]],
            [extents[0], -extents[1]],
            [extents[0], extents[1]],
            [-extents[0], extents[1]],
        ],
        dtype=np.float64,
    )
    cosine, sine = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    rotation = np.asarray([[cosine, -sine], [sine, cosine]])
    return local @ rotation.T + center


def _polygon_clearance_m(first: np.ndarray, second: np.ndarray) -> float:
    first32 = np.asarray(first, dtype=np.float32)
    second32 = np.asarray(second, dtype=np.float32)
    intersection_area, _ = cv2.intersectConvexConvex(first32, second32)
    if float(intersection_area) > 1e-6:
        return -math.sqrt(float(intersection_area))
    distances = [
        abs(float(cv2.pointPolygonTest(second32, tuple(point), True))) for point in first32
    ]
    distances.extend(
        abs(float(cv2.pointPolygonTest(first32, tuple(point), True))) for point in second32
    )
    return min(distances)


def validate_actor_separation(
    prop_obstacles: tuple[StaticObstaclePlacement, ...],
    crowd_members: tuple[StaticCrowdMember, ...] = (),
    *,
    minimum_clearance_m: float = 0.10,
) -> float:
    minimum = math.inf
    for index, first in enumerate(prop_obstacles):
        for second in prop_obstacles[index + 1 :]:
            clearance = _polygon_clearance_m(first.corners_xy, second.corners_xy)
            minimum = min(minimum, clearance)
            if clearance < float(minimum_clearance_m):
                raise ValueError(
                    "static props overlap or are too close: "
                    f"{first.asset.asset_id} vs {second.asset.asset_id} "
                    f"({clearance:.3f} m)"
                )
        polygon = np.asarray(first.corners_xy, dtype=np.float32)
        for member in crowd_members:
            signed_distance = float(cv2.pointPolygonTest(polygon, tuple(member.center_xy), True))
            clearance = -signed_distance - float(member.radius_m)
            minimum = min(minimum, clearance)
            if clearance < float(minimum_clearance_m):
                raise ValueError(
                    f"static prop overlaps crowd member: {first.asset.asset_id} ({clearance:.3f} m)"
                )
    return float(minimum)


def rasterize_obstacle(grid: GridMap, corners_xy) -> np.ndarray:
    mask = np.zeros_like(grid.planning_grid, dtype=np.uint8)
    cells = grid.world_to_cell(np.asarray(corners_xy, dtype=np.float64))
    cv2.fillConvexPoly(mask, cells.astype(np.int32), 1)
    return mask.astype(bool)


def _inflate(mask: np.ndarray, resolution: float, radius_m: float) -> np.ndarray:
    if radius_m <= 0.0:
        return mask.copy()
    distance = ndimage.distance_transform_edt(~mask) * float(resolution)
    return mask | (distance <= float(radius_m) + 1e-9)


def _corridor_mask(
    grid: GridMap,
    path: ArcLengthPath,
    start_progress_m: float,
    end_progress_m: float,
    half_width_m: float,
) -> np.ndarray:
    sample_progress = np.arange(float(start_progress_m), float(end_progress_m) + 0.125, 0.25)
    pixels = grid.world_to_cell(path.sample(sample_progress)[:, :2]).astype(np.int32)
    mask = np.zeros_like(grid.planning_grid, dtype=np.uint8)
    thickness = max(3, int(math.ceil(2.0 * half_width_m / grid.resolution)) + 1)
    cv2.polylines(mask, [pixels], False, 1, thickness=thickness)
    return mask.astype(bool)


def _sample_original(path: ArcLengthPath, start: float, end: float, spacing: float):
    if end <= start + 1e-9:
        return np.empty((0, 2), dtype=np.float64)
    count = max(1, int(math.ceil((end - start) / float(spacing))))
    progress = np.linspace(start, end, count + 1)
    return path.sample(progress)[:, :2]


def _path_smoothness(path: ArcLengthPath) -> tuple[float, float]:
    if len(path.s) < 3:
        return 0.0, 0.0
    curvature = np.abs(np.gradient(path.yaw_unwrapped, path.s))
    yaw_step = np.abs(np.diff(path.yaw_unwrapped))
    return float(np.max(curvature)), float(np.degrees(np.max(yaw_step)))


def _smooth_local_path(
    local_path: ArcLengthPath,
    global_path: ArcLengthPath,
    entry_progress_m: float,
    exit_progress_m: float,
    traversable_grid: GridMap,
    spacing_m: float,
    maximum_curvature_rad_m: float,
) -> ArcLengthPath:
    entry_pose = global_path.sample(entry_progress_m)
    exit_pose = global_path.sample(exit_progress_m)
    best = None

    for anchor_count in (5, 7, 9, 13, 17, 25, 33):
        anchor_s = np.linspace(0.0, local_path.length, anchor_count)
        anchors = local_path.sample(anchor_s)[:, :2]
        anchors[0] = entry_pose[:2]
        anchors[-1] = exit_pose[:2]
        derivative = np.gradient(anchors, anchor_s, axis=0)
        norms = np.maximum(np.linalg.norm(derivative, axis=1, keepdims=True), 1e-9)
        derivative = derivative / norms
        derivative[0] = [math.cos(entry_pose[2]), math.sin(entry_pose[2])]
        derivative[-1] = [math.cos(exit_pose[2]), math.sin(exit_pose[2])]
        spline = CubicHermiteSpline(anchor_s, anchors, derivative, axis=0)
        sample_count = max(2, int(math.ceil(local_path.length / spacing_m)) + 1)
        xy = spline(np.linspace(0.0, local_path.length, sample_count))
        candidate = ArcLengthPath(xy)
        if not np.all(traversable_grid.contains(candidate.xy)):
            continue
        curvature, _ = _path_smoothness(candidate)
        if best is None or curvature < best[0]:
            best = (curvature, candidate)
        if curvature <= float(maximum_curvature_rad_m):
            return candidate
    if best is None:
        raise RuntimeError("no collision-free smooth detour")
    return best[1]


def _smooth_route_offset_path(
    global_path: ArcLengthPath,
    entry_progress_m: float,
    exit_progress_m: float,
    detour_side: int,
    bypass_lateral_m: float,
    traversable_grid: GridMap,
    spacing_m: float,
    maximum_curvature_rad_m: float,
) -> ArcLengthPath | None:
    span = float(exit_progress_m) - float(entry_progress_m)
    if span <= 1.0:
        return None
    count = max(2, int(math.ceil(span / float(spacing_m))) + 1)
    progress = np.linspace(entry_progress_m, exit_progress_m, count)
    ramp_m = min(3.0, 0.25 * span)
    distance_from_edge = np.minimum(
        progress - float(entry_progress_m),
        float(exit_progress_m) - progress,
    )
    phase = np.clip(distance_from_edge / max(ramp_m, 1e-9), 0.0, 1.0)

    blend = phase**3 * (10.0 - 15.0 * phase + 6.0 * phase**2)
    lateral = int(detour_side) * float(bypass_lateral_m) * blend
    candidate = ArcLengthPath(global_path.sample(progress, lateral)[:, :2])
    if not np.all(traversable_grid.contains(candidate.xy)):
        return None
    curvature, _ = _path_smoothness(candidate)
    if curvature > float(maximum_curvature_rad_m) + 1e-9:
        return None
    return candidate


def _plan_route_relative_lattice(
    global_path: ArcLengthPath,
    entry_progress_m: float,
    exit_progress_m: float,
    traversable_grid: GridMap,
    corridor_half_width_m: float,
    spacing_m: float,
    maximum_curvature_rad_m: float,
) -> ArcLengthPath | None:
    progress_step = min(0.20, max(0.10, float(spacing_m)))
    progress_count = max(
        2,
        int(math.ceil((float(exit_progress_m) - float(entry_progress_m)) / progress_step)),
    )
    progress = np.linspace(entry_progress_m, exit_progress_m, progress_count + 1)
    lateral_step = min(0.20, max(0.10, float(traversable_grid.resolution)))
    lateral_limit = max(0.5, float(corridor_half_width_m) - 0.20)
    lateral = np.arange(
        -lateral_limit,
        lateral_limit + 0.5 * lateral_step,
        lateral_step,
        dtype=np.float64,
    )
    zero_index = int(np.argmin(np.abs(lateral)))
    lateral[zero_index] = 0.0
    free = np.empty((len(progress), len(lateral)), dtype=bool)
    for index, station in enumerate(progress):
        xy = global_path.sample(np.full(lateral.shape, station, dtype=np.float64), lateral)[:, :2]
        free[index] = traversable_grid.contains(xy)

    free[0] = False
    free[-1] = False
    free[0, zero_index] = traversable_grid.contains(
        global_path.sample(progress[0])[:2].reshape(1, 2)
    )[0]
    free[-1, zero_index] = traversable_grid.contains(
        global_path.sample(progress[-1])[:2].reshape(1, 2)
    )[0]
    if not free[0, zero_index] or not free[-1, zero_index]:
        return None

    maximum_delta = lateral_step + 1e-9
    lateral_count = len(lateral)
    state = np.full((lateral_count, lateral_count), np.inf, dtype=np.float64)
    parents = np.full((len(progress), lateral_count, lateral_count), -1, dtype=np.int16)
    for current in np.flatnonzero(free[1]):
        delta = lateral[current] - lateral[zero_index]
        if abs(delta) <= maximum_delta:
            state[zero_index, current] = (
                5.0 * delta**2 + 160.0 * delta**2 + 0.015 * lateral[current] ** 2
            )
    for station_index in range(2, len(progress)):
        next_state = np.full_like(state, np.inf)
        previous_pairs = np.argwhere(np.isfinite(state))
        if not len(previous_pairs):
            return None
        current_free = np.flatnonzero(free[station_index])
        for previous_previous, previous in previous_pairs:
            candidates = current_free[
                np.abs(lateral[current_free] - lateral[previous]) <= maximum_delta
            ]
            if not len(candidates):
                continue
            delta = lateral[candidates] - lateral[previous]
            previous_delta = lateral[previous] - lateral[previous_previous]
            values = (
                state[previous_previous, previous]
                + 5.0 * np.square(delta)
                + 160.0 * np.square(delta - previous_delta)
                + 0.015 * np.square(lateral[candidates])
            )
            for candidate, value in zip(candidates, values):
                if value < next_state[previous, candidate]:
                    next_state[previous, candidate] = value
                    parents[station_index, previous, candidate] = previous_previous
        state = next_state
    terminal_costs = state[:, zero_index]
    if not np.any(np.isfinite(terminal_costs)):
        return None
    indices = np.empty(len(progress), dtype=np.int32)
    indices[-1] = zero_index
    indices[-2] = int(np.argmin(terminal_costs))
    for station_index in range(len(progress) - 1, 1, -1):
        previous_previous = parents[
            station_index, indices[station_index - 1], indices[station_index]
        ]
        if previous_previous < 0:
            return None
        indices[station_index - 2] = int(previous_previous)
    raw_lateral = lateral[indices]
    best = None
    for sigma in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0):
        candidate_lateral = (
            raw_lateral.copy()
            if sigma == 0.0
            else ndimage.gaussian_filter1d(raw_lateral, sigma, mode="nearest")
        )
        candidate_lateral[0] = 0.0
        candidate_lateral[-1] = 0.0
        xy = global_path.sample(progress, candidate_lateral)[:, :2]
        candidate = ArcLengthPath(xy)
        if not np.all(traversable_grid.contains(candidate.xy)):
            continue
        curvature, _ = _path_smoothness(candidate)
        if best is None or curvature < best[0]:
            best = (curvature, candidate)
        if curvature <= float(maximum_curvature_rad_m) + 1e-9:
            return candidate
    if best is None or best[0] > max(4.0, float(maximum_curvature_rad_m)):
        return None
    return best[1]


def _crowd_layout(count: int) -> np.ndarray:
    layouts = {
        2: [(-0.25, -0.45), (0.25, 0.45)],
        3: [(-0.35, -0.50), (0.35, -0.50), (0.0, 0.45)],
        5: [
            (-0.50, 0.0),
            (-0.15, -0.50),
            (0.40, -0.30),
            (0.40, 0.30),
            (-0.15, 0.50),
        ],
    }
    if int(count) not in layouts:
        raise ValueError("static crowd count must be 2, 3, or 5")
    return np.asarray(layouts[int(count)], dtype=np.float64)


def _crowd_raw_mask(grid: GridMap, members: tuple[StaticCrowdMember, ...]) -> np.ndarray:
    mask = np.zeros_like(grid.planning_grid, dtype=np.uint8)
    for member in members:
        cell = grid.world_to_cell(member.center_xy.reshape(1, 2))[0]
        radius_cells = max(1, int(math.ceil(member.radius_m / grid.resolution)))
        cv2.circle(mask, tuple(cell.astype(int)), radius_cells, 1, thickness=-1)
    return mask.astype(bool)


def _place_prop(
    global_path: ArcLengthPath,
    asset: StaticObstacleAsset,
    center_progress_m: float,
    detour_side: int,
    obstacle_opposite_lateral_m: float,
    obstacle_yaw_offset_deg: float,
) -> StaticObstaclePlacement:
    lateral_offset_m = -int(detour_side) * float(obstacle_opposite_lateral_m)
    return _place_prop_at_lateral(
        global_path,
        asset,
        center_progress_m,
        detour_side,
        lateral_offset_m,
        obstacle_yaw_offset_deg,
    )


def _place_prop_at_lateral(
    global_path: ArcLengthPath,
    asset: StaticObstacleAsset,
    center_progress_m: float,
    detour_side: int,
    lateral_offset_m: float,
    obstacle_yaw_offset_deg: float,
) -> StaticObstaclePlacement:
    center_pose = global_path.sample(center_progress_m, float(lateral_offset_m))
    yaw = float(center_pose[2]) + math.radians(float(obstacle_yaw_offset_deg))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    bbox_offset = asset.bbox_location_m[:2]
    rotated_offset = np.asarray(
        [
            cosine * bbox_offset[0] - sine * bbox_offset[1],
            sine * bbox_offset[0] + cosine * bbox_offset[1],
        ]
    )
    actor_origin = center_pose[:2] - rotated_offset
    corners = oriented_box_corners(center_pose[:2], asset.half_extents_m[:2], yaw)
    return StaticObstaclePlacement(
        asset=asset,
        center_progress_m=float(center_progress_m),
        center_xy=np.asarray(center_pose[:2], dtype=np.float64),
        actor_origin_xy=actor_origin,
        yaw_rad=yaw,
        corners_xy=corners,
        detour_side=int(detour_side),
    )


def _make_crowd_members(
    global_path: ArcLengthPath,
    blueprint_ids: list[str],
    center_progress_m: float,
    center_lateral_m: float,
    person_radius_m: float,
) -> tuple[StaticCrowdMember, ...]:
    layout = _crowd_layout(len(blueprint_ids))
    group_center = global_path.sample(center_progress_m, center_lateral_m)[:2]
    members = []
    for blueprint_id, (longitudinal, lateral) in zip(blueprint_ids, layout):
        pose = global_path.sample(
            center_progress_m + float(longitudinal),
            center_lateral_m + float(lateral),
        )
        yaw = math.atan2(
            float(group_center[1] - pose[1]),
            float(group_center[0] - pose[0]),
        )
        members.append(
            StaticCrowdMember(
                blueprint_id=str(blueprint_id),
                center_xy=np.asarray(pose[:2], dtype=np.float64),
                yaw_rad=yaw,
                radius_m=float(person_radius_m),
            )
        )
    return tuple(members)


def _footprint_hull(
    prop_obstacles: tuple[StaticObstaclePlacement, ...],
    crowd_members: tuple[StaticCrowdMember, ...],
) -> np.ndarray:
    points = [corner for placement in prop_obstacles for corner in placement.corners_xy]
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    unit_circle = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    for member in crowd_members:
        points.extend(member.center_xy + member.radius_m * unit_circle)
    return cv2.convexHull(np.asarray(points, dtype=np.float32)).reshape(-1, 2)


def _finish_detour_plan(
    grid: GridMap,
    global_path: ArcLengthPath,
    placement: StaticObstaclePlacement,
    raw: np.ndarray,
    *,
    obstacle_inflate_m: float,
    detour_half_span_m: float,
    bypass_lateral_m: float,
    corridor_half_width_m: float,
    path_spacing_m: float,
    smooth_sigma_cells: float,
    curve_maximum_curvature_rad_m: float,
    prop_obstacles: tuple[StaticObstaclePlacement, ...] = (),
    crowd_members: tuple[StaticCrowdMember, ...] = (),
    route_wide_search: bool = False,
) -> DetourPlan:
    center_progress = placement.center_progress_m
    entry = center_progress - float(detour_half_span_m)
    exit_progress = center_progress + float(detour_half_span_m)
    inflated = _inflate(raw, grid.resolution, obstacle_inflate_m)
    planning_inflated = inflated
    corridor = _corridor_mask(
        grid,
        global_path,
        entry - 2.0,
        exit_progress + 2.0,
        corridor_half_width_m,
    )
    local_grid = GridMap(
        planning_grid=grid.planning_grid & ~planning_inflated & corridor,
        world_min=grid.world_min,
        resolution=grid.resolution,
    )
    local_path = None
    if route_wide_search:
        local_path = _plan_route_relative_lattice(
            global_path,
            entry,
            exit_progress,
            local_grid,
            corridor_half_width_m,
            path_spacing_m,
            curve_maximum_curvature_rad_m,
        )
    if local_path is None:
        local_path = _smooth_route_offset_path(
            global_path,
            entry,
            exit_progress,
            placement.detour_side,
            bypass_lateral_m,
            local_grid,
            path_spacing_m,
            curve_maximum_curvature_rad_m,
        )
    if local_path is None:
        if route_wide_search:
            anchor_xy = np.asarray(
                [
                    global_path.sample(entry)[:2],
                    global_path.sample(exit_progress)[:2],
                ]
            )
        else:
            anchor_xy = np.asarray(
                [
                    global_path.sample(entry)[:2],
                    global_path.sample(
                        center_progress,
                        placement.detour_side * float(bypass_lateral_m),
                    )[:2],
                    global_path.sample(exit_progress)[:2],
                ]
            )
        if route_wide_search:
            candidates = []
            errors = []

            sigma_candidates = dict.fromkeys(
                [float(smooth_sigma_cells), 0.0, 0.8, 1.2, 2.0, 3.0, 4.0]
            )
            for sigma in sigma_candidates:
                try:
                    discrete_path = plan_route(
                        local_grid,
                        grid.world_to_cell(anchor_xy),
                        min_clearance=0.0,
                        spacing=path_spacing_m,
                        smooth_sigma_cells=sigma,
                    )
                    candidate = _smooth_local_path(
                        discrete_path,
                        global_path,
                        entry,
                        exit_progress,
                        local_grid,
                        path_spacing_m,
                        curve_maximum_curvature_rad_m,
                    )
                    curvature, _ = _path_smoothness(candidate)
                    candidates.append((curvature, candidate))
                except (RuntimeError, ValueError) as exc:
                    errors.append(str(exc))
            if not candidates:
                raise RuntimeError("no collision-free smooth detour: " + " | ".join(errors))
            _, local_path = min(candidates, key=lambda value: value[0])
        else:
            discrete_path = plan_route(
                local_grid,
                grid.world_to_cell(anchor_xy),
                min_clearance=0.0,
                spacing=path_spacing_m,
                smooth_sigma_cells=smooth_sigma_cells,
            )
            local_path = _smooth_local_path(
                discrete_path,
                global_path,
                entry,
                exit_progress,
                local_grid,
                path_spacing_m,
                curve_maximum_curvature_rad_m,
            )
    before = _sample_original(global_path, 0.0, entry, path_spacing_m)
    after = _sample_original(global_path, exit_progress, global_path.length, path_spacing_m)
    combined = np.vstack((before[:-1], local_path.xy, after[1:]))
    execution_path = ArcLengthPath(combined)
    execution_entry, _ = execution_path.project(global_path.sample(entry)[:2])
    execution_exit, _ = execution_path.project(global_path.sample(exit_progress)[:2])
    if execution_exit <= execution_entry:
        raise RuntimeError("detour progress mapping is not monotonic")

    episode_grid = GridMap(
        planning_grid=grid.planning_grid & ~inflated,
        world_min=grid.world_min,
        resolution=grid.resolution,
    )
    clearance = episode_grid.clearance
    cells = episode_grid.world_to_cell(execution_path.xy)
    rows, cols = cells[:, 1], cells[:, 0]
    valid = (rows >= 0) & (cols >= 0) & (rows < clearance.shape[0]) & (cols < clearance.shape[1])
    if not np.all(valid):
        raise RuntimeError("detour leaves the episode grid")
    minimum_clearance = float(np.min(clearance[rows, cols]))
    if minimum_clearance <= 0.0:
        raise RuntimeError("detour intersects static occupancy")
    maximum_curvature, maximum_yaw_step = _path_smoothness(local_path)

    return DetourPlan(
        global_path=global_path,
        execution_path=execution_path,
        obstacle=placement,
        episode_grid=episode_grid,
        obstacle_raw=raw,
        obstacle_inflated=inflated,
        global_entry_progress_m=entry,
        global_exit_progress_m=exit_progress,
        execution_entry_progress_m=float(execution_entry),
        execution_exit_progress_m=float(execution_exit),
        minimum_planned_clearance_m=minimum_clearance,
        prop_obstacles=prop_obstacles,
        crowd_members=crowd_members,
        maximum_curvature_rad_m=maximum_curvature,
        maximum_yaw_step_deg=maximum_yaw_step,
        segments=(
            DetourSegment(
                index=1,
                detour_side=int(placement.detour_side),
                global_entry_progress_m=entry,
                global_exit_progress_m=exit_progress,
                execution_entry_progress_m=float(execution_entry),
                execution_exit_progress_m=float(execution_exit),
            ),
        ),
    )


def build_detour_plan(
    grid: GridMap,
    global_path: ArcLengthPath,
    asset: StaticObstacleAsset,
    *,
    center_progress_m: float,
    detour_side: int,
    obstacle_yaw_offset_deg: float = 90.0,
    obstacle_opposite_lateral_m: float = 0.25,
    obstacle_inflate_m: float = 0.65,
    detour_half_span_m: float = 4.0,
    bypass_lateral_m: float = 1.5,
    corridor_half_width_m: float = 3.0,
    path_spacing_m: float = 0.1,
    smooth_sigma_cells: float = 0.4,
    curve_maximum_curvature_rad_m: float = 0.8,
) -> DetourPlan:
    if global_path.closed:
        raise ValueError("static obstacle V1 supports open routes only")
    if int(detour_side) not in {-1, 1}:
        raise ValueError("detour_side must be -1 or 1")
    center_progress = float(center_progress_m)
    entry = center_progress - float(detour_half_span_m)
    exit_progress = center_progress + float(detour_half_span_m)
    if entry <= 0.5 or exit_progress >= global_path.length - 0.5:
        raise ValueError("obstacle does not have enough route margin")

    placement = _place_prop(
        global_path,
        asset,
        center_progress,
        int(detour_side),
        obstacle_opposite_lateral_m,
        obstacle_yaw_offset_deg,
    )
    raw = rasterize_obstacle(grid, placement.corners_xy)
    return _finish_detour_plan(
        grid,
        global_path,
        placement,
        raw,
        obstacle_inflate_m=obstacle_inflate_m,
        detour_half_span_m=detour_half_span_m,
        bypass_lateral_m=bypass_lateral_m,
        corridor_half_width_m=corridor_half_width_m,
        path_spacing_m=path_spacing_m,
        smooth_sigma_cells=smooth_sigma_cells,
        curve_maximum_curvature_rad_m=curve_maximum_curvature_rad_m,
        prop_obstacles=(placement,),
    )


def build_crowd_detour_plan(
    grid: GridMap,
    global_path: ArcLengthPath,
    blueprint_ids: list[str],
    *,
    center_progress_m: float,
    detour_side: int,
    obstacle_opposite_lateral_m: float = 0.7,
    crowd_lateral_offset_m: float | None = None,
    person_radius_m: float = 0.34,
    obstacle_inflate_m: float = 0.7,
    detour_half_span_m: float = 4.5,
    bypass_lateral_m: float = 1.8,
    corridor_half_width_m: float = 3.5,
    path_spacing_m: float = 0.1,
    smooth_sigma_cells: float = 0.4,
    curve_maximum_curvature_rad_m: float = 0.8,
) -> DetourPlan:
    if global_path.closed:
        raise ValueError("static obstacle V1 supports open routes only")
    if int(detour_side) not in {-1, 1}:
        raise ValueError("detour_side must be -1 or 1")
    center_progress = float(center_progress_m)
    entry = center_progress - float(detour_half_span_m)
    exit_progress = center_progress + float(detour_half_span_m)
    if entry <= 0.5 or exit_progress >= global_path.length - 0.5:
        raise ValueError("crowd obstacle does not have enough route margin")
    center_lateral = (
        -int(detour_side) * float(obstacle_opposite_lateral_m)
        if crowd_lateral_offset_m is None
        else float(crowd_lateral_offset_m)
    )
    group_center = global_path.sample(center_progress, center_lateral)[:2]
    members_tuple = _make_crowd_members(
        global_path,
        blueprint_ids,
        center_progress,
        center_lateral,
        person_radius_m,
    )
    raw = _crowd_raw_mask(grid, members_tuple)
    corners = _footprint_hull((), members_tuple)
    asset = StaticObstacleAsset(
        asset_id=f"discussion_crowd_{len(members_tuple)}",
        blueprint_id="static.crowd.discussion",
        half_extents_m=np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
        bbox_location_m=np.zeros(3, dtype=np.float64),
        everyday_context=f"{len(members_tuple)} people standing in discussion",
    )
    placement = StaticObstaclePlacement(
        asset=asset,
        center_progress_m=center_progress,
        center_xy=np.asarray(group_center, dtype=np.float64),
        actor_origin_xy=np.asarray(group_center, dtype=np.float64),
        yaw_rad=float(global_path.sample(center_progress)[2]),
        corners_xy=np.asarray(corners, dtype=np.float64),
        detour_side=int(detour_side),
    )
    return _finish_detour_plan(
        grid,
        global_path,
        placement,
        raw,
        obstacle_inflate_m=obstacle_inflate_m,
        detour_half_span_m=detour_half_span_m,
        bypass_lateral_m=bypass_lateral_m,
        corridor_half_width_m=corridor_half_width_m,
        path_spacing_m=path_spacing_m,
        smooth_sigma_cells=smooth_sigma_cells,
        curve_maximum_curvature_rad_m=curve_maximum_curvature_rad_m,
        crowd_members=members_tuple,
    )


def build_person_detour_plan(
    grid: GridMap,
    global_path: ArcLengthPath,
    blueprint_id: str,
    *,
    center_progress_m: float,
    crowd_lateral_offset_m: float,
    detour_side: int,
    person_radius_m: float = 0.34,
    obstacle_inflate_m: float = 0.7,
    detour_half_span_m: float = 3.0,
    bypass_lateral_m: float = 1.0,
    corridor_half_width_m: float = 3.5,
    path_spacing_m: float = 0.1,
    smooth_sigma_cells: float = 0.4,
    curve_maximum_curvature_rad_m: float = 0.8,
) -> DetourPlan:
    if global_path.closed:
        raise ValueError("static obstacle V1 supports open routes only")
    if int(detour_side) not in {-1, 1}:
        raise ValueError("detour_side must be -1 or 1")
    center_progress = float(center_progress_m)
    entry = center_progress - float(detour_half_span_m)
    exit_progress = center_progress + float(detour_half_span_m)
    if entry <= 0.5 or exit_progress >= global_path.length - 0.5:
        raise ValueError("person obstacle does not have enough route margin")
    pose = global_path.sample(center_progress, float(crowd_lateral_offset_m))
    member = StaticCrowdMember(
        blueprint_id=str(blueprint_id),
        center_xy=np.asarray(pose[:2], dtype=np.float64),
        yaw_rad=float(pose[2]) + math.pi,
        radius_m=float(person_radius_m),
    )
    members = (member,)
    raw = _crowd_raw_mask(grid, members)
    corners = _footprint_hull((), members)
    asset = StaticObstacleAsset(
        asset_id=f"fixed_person_{blueprint_id}",
        blueprint_id="static.crowd.fixed_person",
        half_extents_m=np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
        bbox_location_m=np.zeros(3, dtype=np.float64),
        everyday_context="static person",
    )
    placement = StaticObstaclePlacement(
        asset=asset,
        center_progress_m=center_progress,
        center_xy=np.asarray(pose[:2], dtype=np.float64),
        actor_origin_xy=np.asarray(pose[:2], dtype=np.float64),
        yaw_rad=float(pose[2]),
        corners_xy=np.asarray(corners, dtype=np.float64),
        detour_side=int(detour_side),
    )
    return _finish_detour_plan(
        grid,
        global_path,
        placement,
        raw,
        obstacle_inflate_m=obstacle_inflate_m,
        detour_half_span_m=detour_half_span_m,
        bypass_lateral_m=bypass_lateral_m,
        corridor_half_width_m=corridor_half_width_m,
        path_spacing_m=path_spacing_m,
        smooth_sigma_cells=smooth_sigma_cells,
        curve_maximum_curvature_rad_m=curve_maximum_curvature_rad_m,
        crowd_members=members,
    )


def build_fixed_scene_detour_plan(
    grid: GridMap,
    global_path: ArcLengthPath,
    prop_assets: list[StaticObstacleAsset],
    crowd_blueprint_ids: list[str],
    *,
    center_progress_m: float,
    detour_side: int,
    prop_progress_offsets_m: tuple[float, ...],
    prop_lateral_offsets_m: tuple[float, ...],
    crowd_progress_offsets_m: tuple[float, ...] = (),
    crowd_lateral_offsets_m: tuple[float, ...] = (),
    obstacle_yaw_offset_deg: float = 0.0,
    person_radius_m: float = 0.34,
    obstacle_inflate_m: float = 0.35,
    detour_half_span_m: float = 12.0,
    bypass_lateral_m: float = 1.2,
    corridor_half_width_m: float = 3.0,
    path_spacing_m: float = 0.1,
    smooth_sigma_cells: float = 0.4,
    curve_maximum_curvature_rad_m: float = 1.25,
) -> DetourPlan:
    if global_path.closed:
        raise ValueError("fixed obstacle scenes support open routes only")
    if len(prop_assets) != len(prop_progress_offsets_m) or len(prop_assets) != len(
        prop_lateral_offsets_m
    ):
        raise ValueError("prop arrays must have equal length")
    if len(crowd_blueprint_ids) != len(crowd_progress_offsets_m) or len(crowd_blueprint_ids) != len(
        crowd_lateral_offsets_m
    ):
        raise ValueError("person arrays must have equal length")
    center_progress = float(center_progress_m)
    entry = center_progress - float(detour_half_span_m)
    exit_progress = center_progress + float(detour_half_span_m)
    if entry <= 0.5 or exit_progress >= global_path.length - 0.5:
        raise ValueError("fixed obstacle scene does not have enough route margin")
    props = tuple(
        _place_prop_at_lateral(
            global_path,
            asset,
            center_progress + float(progress_offset),
            int(detour_side),
            float(lateral_offset),
            obstacle_yaw_offset_deg,
        )
        for asset, progress_offset, lateral_offset in zip(
            prop_assets, prop_progress_offsets_m, prop_lateral_offsets_m
        )
    )
    crowd_members = tuple(
        StaticCrowdMember(
            blueprint_id=str(blueprint_id),
            center_xy=np.asarray(
                global_path.sample(
                    center_progress + float(progress_offset),
                    float(lateral_offset),
                )[:2],
                dtype=np.float64,
            ),
            yaw_rad=float(global_path.sample(center_progress + float(progress_offset))[2])
            + math.pi,
            radius_m=float(person_radius_m),
        )
        for blueprint_id, progress_offset, lateral_offset in zip(
            crowd_blueprint_ids,
            crowd_progress_offsets_m,
            crowd_lateral_offsets_m,
        )
    )
    validate_actor_separation(props, crowd_members)
    raw = _crowd_raw_mask(grid, crowd_members)
    for prop in props:
        raw |= rasterize_obstacle(grid, prop.corners_xy)
    corners = _footprint_hull(props, crowd_members)
    center_pose = global_path.sample(center_progress)
    asset = StaticObstacleAsset(
        asset_id=f"fixed_scene_{len(props)}_props_{len(crowd_members)}_people",
        blueprint_id="static.scene.fixed_obstacles",
        half_extents_m=np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
        bbox_location_m=np.zeros(3, dtype=np.float64),
        everyday_context="human-authored distributed obstacle scene",
    )
    placement = StaticObstaclePlacement(
        asset=asset,
        center_progress_m=center_progress,
        center_xy=np.asarray(center_pose[:2], dtype=np.float64),
        actor_origin_xy=np.asarray(center_pose[:2], dtype=np.float64),
        yaw_rad=float(center_pose[2]),
        corners_xy=np.asarray(corners, dtype=np.float64),
        detour_side=int(detour_side),
    )
    return _finish_detour_plan(
        grid,
        global_path,
        placement,
        raw,
        obstacle_inflate_m=obstacle_inflate_m,
        detour_half_span_m=detour_half_span_m,
        bypass_lateral_m=bypass_lateral_m,
        corridor_half_width_m=corridor_half_width_m,
        path_spacing_m=path_spacing_m,
        smooth_sigma_cells=smooth_sigma_cells,
        curve_maximum_curvature_rad_m=curve_maximum_curvature_rad_m,
        prop_obstacles=props,
        crowd_members=crowd_members,
        route_wide_search=True,
    )


def build_mixed_detour_plan(
    grid: GridMap,
    global_path: ArcLengthPath,
    prop_assets: list[StaticObstacleAsset],
    crowd_blueprint_ids: list[str],
    *,
    center_progress_m: float,
    detour_side: int,
    prop_progress_offsets_m: tuple[float, ...] = (-3.0, 3.0),
    prop_opposite_lateral_m: tuple[float, ...] = (0.5, 0.4),
    prop_lateral_offsets_m: tuple[float, ...] | None = None,
    crowd_opposite_lateral_m: float = 0.75,
    crowd_lateral_offset_m: float | None = None,
    obstacle_yaw_offset_deg: float = 90.0,
    person_radius_m: float = 0.34,
    obstacle_inflate_m: float = 0.7,
    detour_half_span_m: float = 7.0,
    bypass_lateral_m: float = 1.8,
    corridor_half_width_m: float = 3.5,
    path_spacing_m: float = 0.1,
    smooth_sigma_cells: float = 0.4,
    curve_maximum_curvature_rad_m: float = 0.8,
) -> DetourPlan:
    if not prop_assets and not crowd_blueprint_ids:
        raise ValueError("obstacle cluster must contain at least one actor")
    if len(prop_assets) != len(prop_progress_offsets_m):
        raise ValueError("prop assets and progress offsets must have equal length")
    if prop_lateral_offsets_m is None and len(prop_assets) != len(prop_opposite_lateral_m):
        raise ValueError("prop assets and lateral offsets must have equal length")
    if prop_lateral_offsets_m is not None and len(prop_assets) != len(prop_lateral_offsets_m):
        raise ValueError("prop assets and direct lateral offsets must have equal length")
    if crowd_blueprint_ids and len(crowd_blueprint_ids) not in {2, 3, 5}:
        raise ValueError("mixed detour crowd must contain 0, 2, 3, or 5 people")
    center_progress = float(center_progress_m)
    entry = center_progress - float(detour_half_span_m)
    exit_progress = center_progress + float(detour_half_span_m)
    if entry <= 0.5 or exit_progress >= global_path.length - 0.5:
        raise ValueError("mixed obstacle scene does not have enough route margin")
    if prop_lateral_offsets_m is None:
        props = tuple(
            _place_prop(
                global_path,
                asset,
                center_progress + float(progress_offset),
                int(detour_side),
                float(opposite_lateral),
                obstacle_yaw_offset_deg,
            )
            for asset, progress_offset, opposite_lateral in zip(
                prop_assets,
                prop_progress_offsets_m,
                prop_opposite_lateral_m,
            )
        )
    else:
        props = tuple(
            _place_prop_at_lateral(
                global_path,
                asset,
                center_progress + float(progress_offset),
                int(detour_side),
                float(lateral_offset),
                obstacle_yaw_offset_deg,
            )
            for asset, progress_offset, lateral_offset in zip(
                prop_assets,
                prop_progress_offsets_m,
                prop_lateral_offsets_m,
            )
        )
    crowd_lateral = (
        -int(detour_side) * float(crowd_opposite_lateral_m)
        if crowd_lateral_offset_m is None
        else float(crowd_lateral_offset_m)
    )
    crowd_members = (
        _make_crowd_members(
            global_path,
            crowd_blueprint_ids,
            center_progress,
            crowd_lateral,
            person_radius_m,
        )
        if crowd_blueprint_ids
        else ()
    )
    validate_actor_separation(props, crowd_members)
    raw = _crowd_raw_mask(grid, crowd_members)
    for prop in props:
        raw |= rasterize_obstacle(grid, prop.corners_xy)
    corners = _footprint_hull(props, crowd_members)
    group_center = (
        global_path.sample(center_progress, crowd_lateral)[:2]
        if crowd_members
        else np.mean([prop.center_xy for prop in props], axis=0)
    )
    asset = StaticObstacleAsset(
        asset_id=f"mixed_{len(props)}_props_crowd_{len(crowd_members)}",
        blueprint_id="static.scene.mixed_obstacles",
        half_extents_m=np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
        bbox_location_m=np.zeros(3, dtype=np.float64),
        everyday_context=(f"{len(props)} everyday props and {len(crowd_members)} people"),
    )
    placement = StaticObstaclePlacement(
        asset=asset,
        center_progress_m=center_progress,
        center_xy=np.asarray(group_center, dtype=np.float64),
        actor_origin_xy=np.asarray(group_center, dtype=np.float64),
        yaw_rad=float(global_path.sample(center_progress)[2]),
        corners_xy=np.asarray(corners, dtype=np.float64),
        detour_side=int(detour_side),
    )
    return _finish_detour_plan(
        grid,
        global_path,
        placement,
        raw,
        obstacle_inflate_m=obstacle_inflate_m,
        detour_half_span_m=detour_half_span_m,
        bypass_lateral_m=bypass_lateral_m,
        corridor_half_width_m=corridor_half_width_m,
        path_spacing_m=path_spacing_m,
        smooth_sigma_cells=smooth_sigma_cells,
        curve_maximum_curvature_rad_m=curve_maximum_curvature_rad_m,
        prop_obstacles=props,
        crowd_members=crowd_members,
    )


def combine_sequential_detour_plans(
    grid: GridMap,
    global_path: ArcLengthPath,
    plans: list[DetourPlan],
    *,
    scene_id: str = "sequential_detours",
    path_spacing_m: float = 0.1,
) -> DetourPlan:
    if len(plans) < 2:
        raise ValueError("sequential detours require at least two plans")
    plans = sorted(plans, key=lambda plan: plan.global_entry_progress_m)
    for first, second in zip(plans[:-1], plans[1:]):
        if first.global_exit_progress_m >= second.global_entry_progress_m:
            raise ValueError("sequential detour windows must not overlap")

    pieces = []
    cursor = 0.0
    for plan in plans:
        pieces.append(
            _sample_original(
                global_path,
                cursor,
                plan.global_entry_progress_m,
                path_spacing_m,
            )
        )
        pieces.append(
            _sample_original(
                plan.execution_path,
                plan.execution_entry_progress_m,
                plan.execution_exit_progress_m,
                path_spacing_m,
            )[1:]
        )
        cursor = plan.global_exit_progress_m
    pieces.append(_sample_original(global_path, cursor, global_path.length, path_spacing_m)[1:])
    execution_path = ArcLengthPath(np.vstack(pieces))
    segments = []
    for index, plan in enumerate(plans, start=1):
        execution_entry, _ = execution_path.project(
            global_path.sample(plan.global_entry_progress_m)[:2]
        )
        execution_exit, _ = execution_path.project(
            global_path.sample(plan.global_exit_progress_m)[:2]
        )
        if execution_exit <= execution_entry:
            raise RuntimeError("sequential progress mapping is not monotonic")
        segments.append(
            DetourSegment(
                index=index,
                detour_side=int(plan.obstacle.detour_side),
                global_entry_progress_m=plan.global_entry_progress_m,
                global_exit_progress_m=plan.global_exit_progress_m,
                execution_entry_progress_m=float(execution_entry),
                execution_exit_progress_m=float(execution_exit),
            )
        )

    raw = np.logical_or.reduce([plan.obstacle_raw for plan in plans])
    inflated = np.logical_or.reduce([plan.obstacle_inflated for plan in plans])
    episode_grid = GridMap(
        planning_grid=grid.planning_grid & ~inflated,
        world_min=grid.world_min,
        resolution=grid.resolution,
    )
    if not np.all(episode_grid.contains(execution_path.xy)):
        raise RuntimeError("sequential execution path intersects combined occupancy")
    cells = episode_grid.world_to_cell(execution_path.xy)
    minimum_clearance = float(np.min(episode_grid.clearance[cells[:, 1], cells[:, 0]]))
    props = tuple(prop for plan in plans for prop in plan.prop_obstacles)
    crowd_members = tuple(member for plan in plans for member in plan.crowd_members)
    validate_actor_separation(props, crowd_members)
    corners = _footprint_hull(props, crowd_members)
    center_progress = float(np.mean([plan.obstacle.center_progress_m for plan in plans]))
    center_pose = global_path.sample(center_progress)
    asset = StaticObstacleAsset(
        asset_id=scene_id,
        blueprint_id="static.scene.sequential_obstacles",
        half_extents_m=np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
        bbox_location_m=np.zeros(3, dtype=np.float64),
        everyday_context="spaced obstacles requiring repeated detour and rejoin",
    )
    placement = StaticObstaclePlacement(
        asset=asset,
        center_progress_m=center_progress,
        center_xy=np.asarray(center_pose[:2], dtype=np.float64),
        actor_origin_xy=np.asarray(center_pose[:2], dtype=np.float64),
        yaw_rad=float(center_pose[2]),
        corners_xy=np.asarray(corners, dtype=np.float64),
        detour_side=int(plans[0].obstacle.detour_side),
    )
    return DetourPlan(
        global_path=global_path,
        execution_path=execution_path,
        obstacle=placement,
        episode_grid=episode_grid,
        obstacle_raw=raw,
        obstacle_inflated=inflated,
        global_entry_progress_m=segments[0].global_entry_progress_m,
        global_exit_progress_m=segments[-1].global_exit_progress_m,
        execution_entry_progress_m=segments[0].execution_entry_progress_m,
        execution_exit_progress_m=segments[-1].execution_exit_progress_m,
        minimum_planned_clearance_m=minimum_clearance,
        prop_obstacles=props,
        crowd_members=crowd_members,
        maximum_curvature_rad_m=max(plan.maximum_curvature_rad_m for plan in plans),
        maximum_yaw_step_deg=max(plan.maximum_yaw_step_deg for plan in plans),
        smoothing_method="sequential_cubic_hermite_v1",
        segments=tuple(segments),
    )


def depth_aware_observation(
    observation: dict,
    depth_mm: np.ndarray,
    expected_distance_m: float,
    *,
    distance_tolerance_m: float = 0.8,
    minimum_depth_support_ratio: float = 0.04,
) -> dict:
    result = dict(observation)
    if not result.get("visible") or result.get("bbox_xyxy") is None:
        result["depth_support_ratio"] = 0.0
        return result
    x0, y0, x1, y1 = result["bbox_xyxy"]
    roi = np.asarray(depth_mm[y0:y1, x0:x1], dtype=np.float64) / 1000.0
    if roi.size == 0:
        result.update(
            visible=False,
            occluded=True,
            loss_cause_gt="static_occlusion",
            depth_support_ratio=0.0,
        )
        return result
    expected = float(expected_distance_m)
    support = (roi >= max(0.0, expected - distance_tolerance_m)) & (
        roi <= expected + distance_tolerance_m
    )
    ratio = float(np.mean(support))
    result["depth_support_ratio"] = ratio
    if ratio < float(minimum_depth_support_ratio):
        result.update(
            visible=False,
            occluded=True,
            loss_cause_gt="static_occlusion",
        )
    return result


def convex_polygon_clearance(first, second) -> float:
    first = cv2.convexHull(np.asarray(first, dtype=np.float32)).reshape(-1, 2)
    second = cv2.convexHull(np.asarray(second, dtype=np.float32)).reshape(-1, 2)
    overlap, _ = cv2.intersectConvexConvex(first, second)
    if overlap > 1e-8:
        return -math.sqrt(float(overlap))
    distances = [
        abs(float(cv2.pointPolygonTest(second, tuple(map(float, point)), True))) for point in first
    ]
    distances.extend(
        abs(float(cv2.pointPolygonTest(first, tuple(map(float, point)), True))) for point in second
    )
    return min(distances)
