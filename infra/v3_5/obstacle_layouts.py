from __future__ import annotations

from pathlib import Path
import random

from trajectory import ArcLengthPath, GridMap

from .static_obstacles import (
    DetourPlan,
    build_crowd_detour_plan,
    build_detour_plan,
    build_mixed_detour_plan,
    build_fixed_scene_detour_plan,
    build_person_detour_plan,
    combine_sequential_detour_plans,
    load_obstacle_catalog,
)


SINGLE_LAYOUT_CANDIDATES = tuple(
    (shift, side) for side in (1, -1) for shift in (0.0, -2.0, 2.0, -4.0, 4.0, -6.0, 6.0)
)
SEQUENTIAL_PROGRESS_SHIFTS = (
    0.0,
    -2.0,
    2.0,
    -4.0,
    4.0,
    -6.0,
    6.0,
    -8.0,
    8.0,
    -10.0,
    10.0,
)


def _sequential_side_patterns(count: int) -> tuple[tuple[int, ...], ...]:
    if count < 2:
        raise ValueError("sequential layouts require at least two obstacle stations")
    candidates = [
        (1,) * count,
        (-1,) * count,
        tuple(1 if index % 2 == 0 else -1 for index in range(count)),
        tuple(-1 if index % 2 == 0 else 1 for index in range(count)),
    ]
    candidates.extend(
        tuple(-1 if index == flipped else 1 for index in range(count)) for flipped in range(count)
    )
    candidates.extend(
        tuple(1 if index == flipped else -1 for index in range(count)) for flipped in range(count)
    )
    return tuple(dict.fromkeys(candidates))


def _obstacle_progress_m(obstacle: dict, path: ArcLengthPath) -> float:
    if "center_progress_fraction" in obstacle:
        fraction = float(obstacle["center_progress_fraction"])
        if not 0.0 < fraction < 1.0:
            raise ValueError("obstacle center_progress_fraction must be in (0, 1)")
        return fraction * float(path.length)
    return float(obstacle["center_progress_m"])


def _common(settings: dict, mode: dict) -> dict:
    return {
        "center_progress_m": float(settings["center_progress_m"]),
        "detour_side": int(mode["detour_side"]),
        "obstacle_opposite_lateral_m": float(
            mode.get("opposite_lateral_m", settings["obstacle_opposite_lateral_m"])
        ),
        "obstacle_inflate_m": float(settings["obstacle_inflate_m"]),
        "detour_half_span_m": float(mode.get("detour_half_span_m", settings["detour_half_span_m"])),
        "bypass_lateral_m": float(mode.get("bypass_lateral_m", settings["bypass_lateral_m"])),
        "corridor_half_width_m": float(settings["corridor_half_width_m"]),
        "path_spacing_m": float(settings["path_spacing_m"]),
        "smooth_sigma_cells": float(settings["smooth_sigma_cells"]),
        "curve_maximum_curvature_rad_m": float(settings["curve_maximum_curvature_rad_m"]),
    }


def _sequential_layout(
    grid: GridMap,
    path: ArcLengthPath,
    settings: dict,
    mode: dict,
    catalog: dict,
) -> tuple[DetourPlan, dict]:
    errors = []
    obstacles = list(mode["obstacles"])
    layout_seed = int(settings.get("layout_seed", 0))
    frozen = settings.get("layout_parameters")
    rng = random.Random(layout_seed)
    side_patterns = list(_sequential_side_patterns(len(obstacles)))

    mixed_side_patterns = [pattern for pattern in side_patterns if len(set(pattern)) > 1]
    homogeneous_patterns = [pattern for pattern in side_patterns if len(set(pattern)) == 1]
    rng.shuffle(mixed_side_patterns)
    rng.shuffle(homogeneous_patterns)
    side_patterns = mixed_side_patterns + homogeneous_patterns
    scatter_across_route = bool(mode.get("scatter_across_route", False))
    if scatter_across_route:
        layout_side_pairs = [
            (obstacle_pattern, detour_pattern, "cross_route")
            for obstacle_pattern in mixed_side_patterns
            for detour_pattern in side_patterns
        ]

        layout_side_pairs.extend(
            (pattern, pattern, "one_side_fallback") for pattern in homogeneous_patterns
        )
    else:
        layout_side_pairs = [
            ((1,) * len(obstacles), pattern, "legacy") for pattern in side_patterns
        ]
    scatter_lateral_max_m = float(mode.get("scatter_lateral_max_m", 0.45))
    jitter_limit_m = float(mode.get("station_progress_jitter_m", 0.0))
    seeded_jitter = tuple(rng.uniform(-jitter_limit_m, jitter_limit_m) for _ in obstacles)
    jitter_patterns = (seeded_jitter, (0.0,) * len(obstacles))
    if frozen is not None:
        if int(frozen.get("layout_seed", layout_seed)) != layout_seed:
            raise ValueError("frozen obstacle layout seed does not match the scene seed")
        expected_version = str(settings.get("layout_algorithm_version", "sequential_v1"))
        if str(frozen.get("algorithm_version", expected_version)) != expected_version:
            raise ValueError("frozen obstacle layout algorithm version mismatch")
        station_jitter_m = tuple(float(value) for value in frozen["station_progress_jitter_m"])
        obstacle_side_pattern = tuple(int(value) for value in frozen["obstacle_side_multipliers"])
        side_pattern = tuple(int(value) for value in frozen["side_multipliers"])
        if not all(
            len(values) == len(obstacles)
            for values in (
                station_jitter_m,
                obstacle_side_pattern,
                side_pattern,
            )
        ):
            raise ValueError("frozen obstacle layout has the wrong station count")
        layout_candidates = [
            (
                station_jitter_m,
                float(frozen["progress_shift_m"]),
                obstacle_side_pattern,
                side_pattern,
                str(frozen["layout_kind"]),
            )
        ]
    else:
        layout_candidates = []
        for station_jitter_m in dict.fromkeys(jitter_patterns):
            for progress_shift_m in SEQUENTIAL_PROGRESS_SHIFTS:
                for (
                    obstacle_side_pattern,
                    side_pattern,
                    layout_kind,
                ) in layout_side_pairs:
                    layout_candidates.append(
                        (
                            station_jitter_m,
                            progress_shift_m,
                            obstacle_side_pattern,
                            side_pattern,
                            layout_kind,
                        )
                    )

    for candidate_group in (layout_candidates,):
        for (
            station_jitter_m,
            progress_shift_m,
            obstacle_side_pattern,
            side_pattern,
            layout_kind,
        ) in candidate_group:
            try:
                subplans = []
                for index, obstacle in enumerate(obstacles):
                    asset_ids = list(obstacle.get("prop_asset_ids", []))
                    common = {
                        "center_progress_m": _obstacle_progress_m(obstacle, path)
                        + progress_shift_m
                        + station_jitter_m[index],
                        "detour_side": int(obstacle["detour_side"]) * side_pattern[index],
                        "obstacle_opposite_lateral_m": float(
                            obstacle.get(
                                "opposite_lateral_m",
                                settings["obstacle_opposite_lateral_m"],
                            )
                        ),
                        "obstacle_inflate_m": float(settings["obstacle_inflate_m"]),
                        "detour_half_span_m": float(obstacle["detour_half_span_m"]),
                        "bypass_lateral_m": float(obstacle["bypass_lateral_m"]),
                        "corridor_half_width_m": float(settings["corridor_half_width_m"]),
                        "path_spacing_m": float(settings["path_spacing_m"]),
                        "smooth_sigma_cells": float(settings["smooth_sigma_cells"]),
                        "curve_maximum_curvature_rad_m": float(
                            settings["curve_maximum_curvature_rad_m"]
                        ),
                    }
                    if obstacle["type"] == "person":
                        person_common = dict(common)
                        person_common.pop("obstacle_opposite_lateral_m")
                        subplans.append(
                            build_person_detour_plan(
                                grid,
                                path,
                                str(obstacle["blueprint_id"]),
                                crowd_lateral_offset_m=float(obstacle["crowd_lateral_offset_m"]),
                                person_radius_m=float(settings["crowd_person_radius_m"]),
                                **person_common,
                            )
                        )
                    elif obstacle["type"] == "crowd":
                        crowd_options = {}
                        if "crowd_lateral_offset_m" in obstacle:
                            crowd_options["crowd_lateral_offset_m"] = float(
                                obstacle["crowd_lateral_offset_m"]
                            )
                        elif scatter_across_route and layout_kind == "cross_route":
                            crowd_options["crowd_lateral_offset_m"] = float(
                                obstacle_side_pattern[index]
                            ) * min(
                                scatter_lateral_max_m,
                                float(
                                    obstacle.get(
                                        "opposite_lateral_m",
                                        settings["obstacle_opposite_lateral_m"],
                                    )
                                ),
                            )
                        subplans.append(
                            build_crowd_detour_plan(
                                grid,
                                path,
                                list(settings["crowd_blueprint_ids"])[: int(obstacle["count"])],
                                person_radius_m=float(settings["crowd_person_radius_m"]),
                                **crowd_options,
                                **common,
                            )
                        )
                    elif obstacle["type"] == "mixed":
                        crowd_count = int(obstacle.get("crowd_count", 0))
                        mixed_common = dict(common)
                        mixed_common.pop("obstacle_opposite_lateral_m")
                        scatter_options = {}
                        if "prop_lateral_offsets_m" in obstacle:
                            scatter_options["prop_lateral_offsets_m"] = tuple(
                                obstacle["prop_lateral_offsets_m"]
                            )
                        elif scatter_across_route and layout_kind == "cross_route":
                            scatter_options["prop_lateral_offsets_m"] = tuple(
                                float(obstacle_side_pattern[index])
                                * min(scatter_lateral_max_m, abs(float(value)))
                                for value in obstacle["prop_opposite_lateral_m"]
                            )
                        if "crowd_lateral_offset_m" in obstacle:
                            scatter_options["crowd_lateral_offset_m"] = float(
                                obstacle["crowd_lateral_offset_m"]
                            )
                        elif scatter_across_route and layout_kind == "cross_route" and crowd_count:
                            scatter_options["crowd_lateral_offset_m"] = float(
                                obstacle_side_pattern[index]
                            ) * min(
                                scatter_lateral_max_m,
                                float(obstacle.get("crowd_opposite_lateral_m", 0.75)),
                            )
                        subplans.append(
                            build_mixed_detour_plan(
                                grid,
                                path,
                                [catalog[asset_id] for asset_id in asset_ids],
                                list(settings["crowd_blueprint_ids"])[:crowd_count],
                                prop_progress_offsets_m=tuple(obstacle["prop_progress_offsets_m"]),
                                prop_opposite_lateral_m=tuple(obstacle["prop_opposite_lateral_m"]),
                                crowd_opposite_lateral_m=float(
                                    obstacle.get("crowd_opposite_lateral_m", 0.75)
                                ),
                                obstacle_yaw_offset_deg=float(settings["obstacle_yaw_offset_deg"]),
                                person_radius_m=float(settings["crowd_person_radius_m"]),
                                **scatter_options,
                                **mixed_common,
                            )
                        )
                    else:
                        subplans.append(
                            build_detour_plan(
                                grid,
                                path,
                                catalog[str(obstacle["asset_id"])],
                                obstacle_yaw_offset_deg=float(settings["obstacle_yaw_offset_deg"]),
                                **common,
                            )
                        )
                plan = combine_sequential_detour_plans(
                    grid,
                    path,
                    subplans,
                    scene_id=str(settings["mode"]),
                    path_spacing_m=float(settings["path_spacing_m"]),
                )
                maximum_curvature = float(settings["curve_maximum_curvature_rad_m"])
                if plan.maximum_curvature_rad_m > maximum_curvature + 1e-9:
                    raise ValueError(
                        f"curvature {plan.maximum_curvature_rad_m:.4f} exceeds "
                        f"{maximum_curvature:.4f} rad/m"
                    )
                selection = {
                    "algorithm_version": str(
                        settings.get("layout_algorithm_version", "sequential_v1")
                    ),
                    "layout_seed": layout_seed,
                    "layout_kind": layout_kind,
                    "progress_shift_m": progress_shift_m,
                    "station_progress_jitter_m": list(station_jitter_m),
                    "obstacle_side_multipliers": list(obstacle_side_pattern),
                    "side_multipliers": list(side_pattern),
                    "attempt": len(errors) + 1,
                }
                if frozen is not None:
                    selection["attempt"] = int(frozen.get("attempt", 1))
                return plan, selection
            except (RuntimeError, ValueError) as exc:
                errors.append(str(exc))
    prefix = (
        "frozen sequential obstacle layout is no longer feasible: "
        if frozen is not None
        else "no feasible sequential obstacle layout: "
    )
    raise RuntimeError(prefix + " | ".join(errors))


def select_static_obstacle_layout(
    grid: GridMap,
    path: ArcLengthPath,
    settings: dict,
    infra_root: Path,
) -> tuple[DetourPlan, dict | None]:
    mode_name = str(settings["mode"])
    mode = settings["modes"][mode_name]
    obstacle_type = mode.get("type", "prop")
    catalog = None
    if obstacle_type in {"prop", "mixed", "sequential", "fixed_scene"}:
        catalog = load_obstacle_catalog(Path(infra_root) / settings["catalog"])

    if obstacle_type == "sequential":
        return _sequential_layout(grid, path, settings, mode, catalog)

    if obstacle_type == "fixed_scene":
        frozen = settings.get("layout_parameters", {})
        expected_version = str(settings.get("layout_algorithm_version", "fixed_v1"))
        if str(frozen.get("algorithm_version", expected_version)) != expected_version:
            raise ValueError("fixed obstacle layout version mismatch")
        plan = build_fixed_scene_detour_plan(
            grid,
            path,
            [catalog[asset_id] for asset_id in mode["prop_asset_ids"]],
            list(mode.get("crowd_blueprint_ids", [])),
            center_progress_m=float(settings["center_progress_m"]),
            detour_side=int(mode["detour_side"]),
            prop_progress_offsets_m=tuple(mode["prop_progress_offsets_m"]),
            prop_lateral_offsets_m=tuple(mode["prop_lateral_offsets_m"]),
            crowd_progress_offsets_m=tuple(mode.get("crowd_progress_offsets_m", [])),
            crowd_lateral_offsets_m=tuple(mode.get("crowd_lateral_offsets_m", [])),
            obstacle_yaw_offset_deg=float(settings["obstacle_yaw_offset_deg"]),
            person_radius_m=min(float(settings["crowd_person_radius_m"]), 0.26),
            obstacle_inflate_m=float(settings["obstacle_inflate_m"]),
            detour_half_span_m=float(mode["detour_half_span_m"]),
            bypass_lateral_m=float(mode["bypass_lateral_m"]),
            corridor_half_width_m=float(settings["corridor_half_width_m"]),
            path_spacing_m=float(settings["path_spacing_m"]),
            smooth_sigma_cells=float(settings["smooth_sigma_cells"]),
            curve_maximum_curvature_rad_m=float(settings["curve_maximum_curvature_rad_m"]),
        )
        return plan, {
            "algorithm_version": expected_version,
            "layout_kind": "fixed_layout",
            "attempt": int(frozen.get("attempt", 1)),
        }

    common = _common(settings, mode)

    if obstacle_type == "mixed":
        errors = []
        frozen = settings.get("layout_parameters")
        if frozen is not None:
            expected_version = str(settings.get("layout_algorithm_version", "mixed_v1"))
            if str(frozen.get("algorithm_version", expected_version)) != expected_version:
                raise ValueError("frozen mixed obstacle layout algorithm version mismatch")
            side_multipliers = (int(frozen["side_multiplier"]),)
        else:
            side_multipliers = (1, -1)
        for side_multiplier in side_multipliers:
            if side_multiplier not in {-1, 1}:
                raise ValueError("frozen mixed obstacle side multiplier must be +/-1")
            mixed = dict(common)
            mixed.pop("obstacle_opposite_lateral_m")
            mixed["detour_side"] *= side_multiplier
            count = int(mode.get("crowd_count", 0))
            scatter_options = {}
            if "prop_lateral_offsets_m" in mode:
                direct_offset_multiplier = (
                    side_multiplier
                    if bool(mode.get("mirror_direct_offsets_with_detour_side", False))
                    else 1
                )
                scatter_options["prop_lateral_offsets_m"] = tuple(
                    direct_offset_multiplier * float(value)
                    for value in mode["prop_lateral_offsets_m"]
                )
            if "crowd_lateral_offset_m" in mode:
                scatter_options["crowd_lateral_offset_m"] = float(
                    mode["crowd_lateral_offset_m"]
                ) * (
                    side_multiplier
                    if bool(mode.get("mirror_direct_offsets_with_detour_side", False))
                    else 1
                )
            try:
                plan = build_mixed_detour_plan(
                    grid,
                    path,
                    [catalog[asset_id] for asset_id in mode["prop_asset_ids"]],
                    list(settings["crowd_blueprint_ids"])[:count],
                    prop_progress_offsets_m=tuple(mode["prop_progress_offsets_m"]),
                    prop_opposite_lateral_m=tuple(mode["prop_opposite_lateral_m"]),
                    crowd_opposite_lateral_m=float(mode["crowd_opposite_lateral_m"]),
                    obstacle_yaw_offset_deg=float(settings["obstacle_yaw_offset_deg"]),
                    person_radius_m=float(settings["crowd_person_radius_m"]),
                    **scatter_options,
                    **mixed,
                )
                maximum_curvature = float(settings["curve_maximum_curvature_rad_m"])
                if plan.maximum_curvature_rad_m > maximum_curvature + 1e-9:
                    raise ValueError(
                        f"curvature {plan.maximum_curvature_rad_m:.4f} exceeds "
                        f"{maximum_curvature:.4f} rad/m"
                    )
                return plan, {
                    "algorithm_version": str(settings.get("layout_algorithm_version", "mixed_v1")),
                    "side_multiplier": side_multiplier,
                    "attempt": (
                        int(frozen.get("attempt", 1)) if frozen is not None else len(errors) + 1
                    ),
                }
            except (RuntimeError, ValueError) as exc:
                errors.append(str(exc))
        prefix = "frozen " if frozen is not None else ""
        raise RuntimeError(f"no feasible {prefix}mixed obstacle layout: " + " | ".join(errors))

    errors = []
    frozen = settings.get("layout_parameters")
    candidates = (
        ((float(frozen["progress_shift_m"]), int(frozen["side_multiplier"])),)
        if frozen is not None
        else SINGLE_LAYOUT_CANDIDATES
    )
    for progress_shift_m, side_multiplier in candidates:
        candidate = dict(common)
        candidate["center_progress_m"] += progress_shift_m
        candidate["detour_side"] *= side_multiplier
        try:
            if obstacle_type == "crowd":
                plan = build_crowd_detour_plan(
                    grid,
                    path,
                    list(settings["crowd_blueprint_ids"])[: int(mode["count"])],
                    person_radius_m=float(settings["crowd_person_radius_m"]),
                    **candidate,
                )
            else:
                plan = build_detour_plan(
                    grid,
                    path,
                    catalog[str(mode["asset_id"])],
                    obstacle_yaw_offset_deg=float(settings["obstacle_yaw_offset_deg"]),
                    **candidate,
                )
            selection = {
                "progress_shift_m": progress_shift_m,
                "side_multiplier": side_multiplier,
                "attempt": len(errors) + 1,
            }
            if frozen is not None:
                selection["attempt"] = int(frozen.get("attempt", 1))
            return plan, selection
        except (RuntimeError, ValueError) as exc:
            errors.append(str(exc))
    prefix = "frozen " if frozen is not None else ""
    raise RuntimeError(
        f"{prefix}{obstacle_type} obstacle layout is not feasible: " + " | ".join(errors)
    )
