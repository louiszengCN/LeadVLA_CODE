from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from .core import evaluate_episode, load_metric_config
from .physical_trs import PHYSICAL_TRS, TRS_MODES, macro_event_scores
from .schema import validate_manifest


CELLS = ("S-E", "S-C", "M-E", "M-C")
METRICS = ("LSR", "RF", "TRS", "SCS", "CFR")
NON_SCORING_ARTIFACT_DIRS = {"failed_attempts", "logs"}


def _discover(roots: list[Path]) -> list[Path]:
    found = []
    for root in roots:
        root = Path(root)
        if (root / "episode.json").is_file():
            found.append(root)
        else:
            found.extend(
                path
                for path in root.rglob("episode.json")
                if (path.parent / "summary.json").is_file()
                and not any(
                    part in NON_SCORING_ARTIFACT_DIRS for part in path.relative_to(root).parts
                )
            )
    return sorted(
        {path.parent.resolve() if path.name == "episode.json" else path.resolve() for path in found}
    )


def _matches(metadata: dict, match: dict) -> bool:
    return all(metadata.get(key) == value for key, value in match.items())


def _aggregate(values: list[dict], *, official_enabled: bool) -> dict:
    result = {}
    for metric in METRICS:
        available = [
            item["metrics"][metric]["value"]
            for item in values
            if item["metrics"][metric]["value"] is not None
        ]
        official = [
            item["metrics"][metric]["value"]
            for item in values
            if official_enabled and item["metrics"][metric]["official_ready"]
        ]
        result[metric] = {
            "mean": float(np.mean(available)) if available else None,
            "available_count": len(available),
            "official_mean": float(np.mean(official)) if official else None,
            "official_count": len(official),
        }
    return result


def _aggregate_counterfactual_pairs(values: list[dict], *, official_enabled: bool) -> dict:
    groups: dict[tuple[str, str], list[dict]] = {}
    for item in values:
        key = (str(item["evaluation_group_id"]), str(item["difficulty_cell"]))
        groups.setdefault(key, []).append(item)

    result = {}
    for metric in METRICS:
        available = []
        official = []
        for members in groups.values():
            expected_count = 2 if members[0]["people_condition"] == "M" else 1
            member_metrics = [member["metrics"][metric] for member in members]
            if len(members) == expected_count and all(
                value["value"] is not None for value in member_metrics
            ):
                pair_value = float(np.mean([value["value"] for value in member_metrics]))
                available.append(pair_value)
                if official_enabled and all(value["official_ready"] for value in member_metrics):
                    official.append(pair_value)
        result[metric] = {
            "mean": float(np.mean(available)) if available else None,
            "available_count": len(available),
            "official_mean": float(np.mean(official)) if official else None,
            "official_count": len(official),
        }
    return result


def _aggregate_physical_trs(values: list[dict], *, official_enabled: bool) -> dict:
    groups: dict[tuple[str, str], list[dict]] = {}
    for item in values:
        key = (str(item["evaluation_group_id"]), str(item["difficulty_cell"]))
        groups.setdefault(key, []).append(item)
    cases = []
    paired, singleton, unverified = 0, 0, 0
    for members in groups.values():
        if (
            len(members) == 2
            and all(item["people_condition"] == "M" for item in members)
            and {item.get("target_slot") for item in members} == {"A", "B"}
        ):
            cases.append(members)
            paired += 1
        else:
            cases.extend([item] for item in members)
            m = sum(item["people_condition"] == "M" for item in members)
            singleton += m
            unverified += int(m > 0 and len(members) > 1)

    available, official, event_count = [], [], 0
    for members in cases:
        entries = [item["metrics"]["TRS"] for item in members]
        events = [event for entry in entries for event in entry["diagnostics"].get("events", [])]
        event_count += len(events)
        if not events or any(entry["value"] is None for entry in entries):
            continue
        value = mean(macro_event_scores(events).values())
        available.append(value)
        if all(entry["official_ready"] for entry in entries):
            official.append(value)

    full = bool(cases) and len(available) == len(cases)
    return {
        "mean": mean(available) if full else None,
        "available_count": len(available),
        "official_mean": mean(official)
        if full and official_enabled and len(official) == len(cases)
        else None,
        "official_count": len(official) if official_enabled else 0,
        "case_count": len(cases),
        "verified_ab_pair_count": paired,
        "unpaired_multi_count": singleton,
        "unverified_multi_group_count": unverified,
        "scored_event_count": event_count,
    }


def _cell_aggregate(
    values: list[dict], *, official_enabled: bool, pair_first: bool, trs_mode: str
) -> dict:
    aggregate = _aggregate_counterfactual_pairs if pair_first else _aggregate
    metrics = aggregate(values, official_enabled=official_enabled)
    if trs_mode == PHYSICAL_TRS:
        metrics["TRS"] = _aggregate_physical_trs(values, official_enabled=official_enabled)
    return metrics


def _equal_weight_cell_aggregate(
    cells: dict[str, dict],
    cell_names: list[str],
    *,
    trs_mode: str | None = None,
) -> dict:
    result = {}
    for metric in METRICS:
        available = [
            cells[cell]["metrics"][metric]
            for cell in cell_names
            if cell in cells and cells[cell]["metrics"][metric]["mean"] is not None
        ]
        official = [
            cells[cell]["metrics"][metric]
            for cell in cell_names
            if cell in cells and cells[cell]["metrics"][metric]["official_mean"] is not None
        ]
        result[metric] = {
            "mean": (float(np.mean([value["mean"] for value in available])) if available else None),
            "available_count": sum(value["available_count"] for value in available),
            "official_mean": (
                float(np.mean([value["official_mean"] for value in official])) if official else None
            ),
            "official_count": sum(value["official_count"] for value in official),
            "cell_count": len(available),
        }
        if metric == "TRS" and trs_mode == PHYSICAL_TRS:
            if len(available) != len(cell_names):
                result[metric]["mean"] = None
            if len(official) != len(cell_names):
                result[metric]["official_mean"] = None
            for name in (
                "case_count",
                "verified_ab_pair_count",
                "unpaired_multi_count",
                "unverified_multi_group_count",
                "scored_event_count",
            ):
                result[metric][name] = sum(
                    cells[cell]["metrics"][metric][name] for cell in cell_names if cell in cells
                )
    return result


def _breakdown(
    values: list[dict], key: str, *, official_enabled: bool, pair_first: bool, trs_mode: str
) -> dict:
    names = sorted({str(item[key]) for item in values if item.get(key) is not None})
    return {
        name: {
            "episode_count": len(
                members := [item for item in values if str(item.get(key)) == name]
            ),
            "metrics": _cell_aggregate(
                members, official_enabled=official_enabled, pair_first=pair_first, trs_mode=trs_mode
            ),
        }
        for name in names
    }


def evaluate_manifest(
    manifest_path: Path,
    metric_config_path: Path,
    artifact_roots: list[Path],
    *,
    trs_mode: str = PHYSICAL_TRS,
) -> dict[str, Any]:
    if trs_mode not in TRS_MODES:
        raise ValueError(f"unsupported TRS mode {trs_mode!r}")
    manifest = json.loads(Path(manifest_path).read_text())
    validate_manifest(manifest)
    manifest_official = bool(manifest.get("official", False))
    aggregation = manifest.get("aggregation", {})
    pair_first = bool(aggregation.get("counterfactual_pair_first", False))
    equal_weight_cells = [str(value) for value in aggregation.get("equal_weight_cells", [])]
    report_cells = [
        str(value) for value in aggregation.get("required_cells", equal_weight_cells or list(CELLS))
    ]
    config = load_metric_config(metric_config_path)
    artifacts = _discover(artifact_roots)
    metadata = {path: json.loads((path / "episode.json").read_text()) for path in artifacts}
    episodes = []
    controller_profiles = set()
    for spec in manifest["episodes"]:
        candidates = [path for path, value in metadata.items() if _matches(value, spec["match"])]
        expected_hash = spec.get("spec_sha256")
        matches = candidates
        if expected_hash is not None:
            matches = [
                path
                for path in candidates
                if metadata[path].get("episode_spec", {}).get("spec_sha256") == expected_hash
            ]
            if candidates and not matches:
                observed = sorted(
                    {
                        str(metadata[path].get("episode_spec", {}).get("spec_sha256"))
                        for path in candidates
                    }
                )
                raise ValueError(
                    f"{spec['benchmark_episode_id']}: artifact spec hash mismatch; "
                    f"expected {expected_hash}, found {observed}"
                )
        if len(matches) != 1:
            raise ValueError(
                f"{spec['benchmark_episode_id']}: expected one artifact, found {len(matches)}"
            )
        controller_profiles.add(
            metadata[matches[0]].get("controller_turn_speed_profile", "legacy_v1")
        )
        episodes.append(evaluate_episode(matches[0], spec, config, trs_mode=trs_mode))
    if len(controller_profiles) != 1:
        raise ValueError("cannot score mixed LEAD turn-speed controller profiles")
    by_level = {}
    for level in sorted({item["level"] for item in episodes}):
        selected = [item for item in episodes if item["level"] == level]
        cells = {}
        for cell in report_cells:
            members = [item for item in selected if item["difficulty_cell"] == cell]
            cells[cell] = {
                "episode_count": len(members),
                "logical_case_count": len(
                    {(item["evaluation_group_id"], item["difficulty_cell"]) for item in members}
                ),
                "metrics": _cell_aggregate(
                    members,
                    official_enabled=manifest_official,
                    pair_first=pair_first,
                    trs_mode=trs_mode,
                ),
            }
        overall_metrics = (
            _equal_weight_cell_aggregate(cells, equal_weight_cells, trs_mode=trs_mode)
            if equal_weight_cells
            else _cell_aggregate(
                selected,
                official_enabled=manifest_official,
                pair_first=pair_first,
                trs_mode=trs_mode,
            )
        )
        by_level[level] = {
            "overall": {
                "episode_count": len(selected),
                "logical_case_count": len(
                    {(item["evaluation_group_id"], item["difficulty_cell"]) for item in selected}
                ),
                "metrics": overall_metrics,
            },
            "cells": cells,
            "by_behavior_pack": _breakdown(
                selected,
                "behavior_pack_id",
                official_enabled=manifest_official,
                pair_first=pair_first,
                trs_mode=trs_mode,
            ),
            "by_formation": _breakdown(
                selected,
                "formation",
                official_enabled=manifest_official,
                pair_first=pair_first,
                trs_mode=trs_mode,
            ),
            "coverage_complete": all(cells[cell]["episode_count"] > 0 for cell in report_cells),
            "missing_cells": [cell for cell in report_cells if cells[cell]["episode_count"] == 0],
        }
    return {
        "schema_version": 1,
        "benchmark_id": manifest["benchmark_id"],
        "manifest_official": manifest_official,
        "metric_config": str(Path(metric_config_path).resolve()),
        "trs_semantics": trs_mode,
        "controller_turn_speed_profile": next(iter(controller_profiles)),
        "episode_count": len(episodes),
        "aggregation": {
            "counterfactual_pair_first": pair_first,
            "equal_weight_cells": equal_weight_cells,
            "required_cells": report_cells,
            **(
                {"trs_unit": "logical_case_confirmed_ab_first_keep_singletons"}
                if trs_mode == PHYSICAL_TRS
                else {}
            ),
        },
        "episodes": episodes,
        "by_level": by_level,
    }
