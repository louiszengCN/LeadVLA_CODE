from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from .schema import discover_episode_dirs
from .v3_5_contract import (
    DISTANCE_CLASSES,
    FORMATION_CLASSES,
    LABEL_CONTRACT_VERSION,
    LATERAL_CLASSES,
    MOTION_CLASSES,
    OBSERVATION_CLASSES,
    V35ContractError,
    build_v3_5_targets,
    distance_relation,
    lateral_from_bearing,
)


@dataclass
class V35ContractIssue:
    location: str
    message: str


@dataclass
class V35ContractReport:
    episodes: int = 0
    frames: int = 0
    class_counts: dict[str, Counter] = field(
        default_factory=lambda: {
            "lateral": Counter(),
            "distance": Counter(),
            "observation": Counter(),
            "motion": Counter(),
            "formation": Counter(),
        }
    )
    mask_counts: dict[str, Counter] = field(
        default_factory=lambda: {
            key: Counter()
            for key in (
                "bbox_valid_mask",
                "spatial_valid_mask",
                "observation_valid_mask",
                "motion_valid_mask",
                "formation_valid_mask",
            )
        }
    )
    issues: list[V35ContractIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "label_contract_version": LABEL_CONTRACT_VERSION,
            "episodes": self.episodes,
            "frames": self.frames,
            "class_counts": {key: dict(value) for key, value in self.class_counts.items()},
            "mask_counts": {key: dict(value) for key, value in self.mask_counts.items()},
            "errors": [asdict(issue) for issue in self.issues],
        }


def _error(report: V35ContractReport, location: str, message: str) -> None:
    report.issues.append(V35ContractIssue(location=location, message=message))


def validate_v3_5_roots(
    roots: Iterable[str | Path],
    *,
    mode: str = "strict",
    max_frames_per_episode: int | None = None,
) -> V35ContractReport:
    report = V35ContractReport()
    episode_dirs = discover_episode_dirs(roots)
    if not episode_dirs:
        _error(report, ",".join(map(str, roots)), "no episode directories found")
        return report

    for episode_dir in episode_dirs:
        report.episodes += 1
        try:
            metadata = json.loads((episode_dir / "episode.json").read_text())
        except (OSError, json.JSONDecodeError) as exc:
            _error(report, str(episode_dir), f"invalid episode metadata: {exc}")
            continue
        previous_formation = None
        previous_revision = None
        labels_path = episode_dir / f"labels.{LABEL_CONTRACT_VERSION}.jsonl"
        labels_by_frame = {}
        if labels_path.is_file():
            try:
                for label_line in labels_path.read_text().splitlines():
                    label = json.loads(label_line)
                    labels_by_frame[int(label["frame_id"])] = label
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                _error(report, str(labels_path), f"invalid label sidecar: {exc}")
        with (episode_dir / "frames.jsonl").open() as handle:
            for line_number, line in enumerate(handle, start=1):
                if max_frames_per_episode is not None and line_number > max_frames_per_episode:
                    break
                location = f"{episode_dir.name}:line{line_number}"
                report.frames += 1
                try:
                    row = json.loads(line)
                    label = labels_by_frame.get(int(row.get("frame_id", -1)))
                    if label is not None:
                        if label.get("episode_id") != row.get("episode_id"):
                            raise V35ContractError("label sidecar episode/frame identity mismatch")
                        row.update(label)
                    targets = build_v3_5_targets(row, metadata, mode=mode)
                except (json.JSONDecodeError, KeyError, TypeError, V35ContractError) as exc:
                    _error(report, location, str(exc))
                    continue
                lateral_name = LATERAL_CLASSES[int(targets.target_lateral_gt)]
                distance_name = DISTANCE_CLASSES[int(targets.target_distance_relation_gt)]
                observation_name = OBSERVATION_CLASSES[int(targets.target_observation_gt)]
                motion_name = MOTION_CLASSES[int(targets.target_motion_gt)]
                formation_name = FORMATION_CLASSES[int(targets.formation_state_gt)]
                for key, value in (
                    ("lateral", lateral_name),
                    ("distance", distance_name),
                    ("observation", observation_name),
                    ("motion", motion_name),
                    ("formation", formation_name),
                ):
                    report.class_counts[key][value] += 1
                for key in report.mask_counts:
                    report.mask_counts[key][str(int(getattr(targets, key)))] += 1

                if lateral_name != lateral_from_bearing(row["bearing_deg"]):
                    _error(report, location, "target_lateral_gt disagrees with frozen bearing rule")
                expected_distance = distance_relation(
                    row["distance_m"], row["target_gap_m"], row["target_distance_class"]
                )
                if distance_name != expected_distance:
                    _error(
                        report,
                        location,
                        "target_distance_relation_gt disagrees with frozen distance rule",
                    )
                expected_spatial = (
                    bool(targets.bbox_valid_mask)
                    and bool(row.get("target_control_visible", False))
                    and observation_name in {"TRACKED", "REACQUIRING"}
                )
                if bool(targets.spatial_valid_mask) != expected_spatial:
                    _error(report, location, "spatial_valid_mask disagrees with frozen mask rule")
                if targets.formation_valid_mask and not targets.formation_feasible_gt:
                    _error(
                        report, location, "formation_valid_mask=1 requires formation_feasible_gt=1"
                    )
                if (
                    previous_revision == int(targets.instruction_revision)
                    and previous_formation == "CORRECTING"
                    and formation_name == "ACQUIRING"
                ):
                    _error(
                        report,
                        location,
                        "CORRECTING -> ACQUIRING requires a new instruction_revision",
                    )
                previous_formation = formation_name
                previous_revision = int(targets.instruction_revision)
    return report
