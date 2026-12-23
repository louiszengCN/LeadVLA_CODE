from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


FRAME_FIELDS = (
    "episode_id",
    "frame_id",
    "task_phase",
    "trajectory_loss_mask",
    "reaction_loss_mask",
    "target_distance_class",
    "target_formation",
    "scale_target",
    "scale_executed",
    "expert_scale_profile",
    "cot_class",
    "route_hint",
    "path_reference",
    "path_progress",
    "expert_plan",
    "scaled_path",
    "residual_gt",
    "target_valid_mask",
    "images",
)
POSE_FIELDS = ("path_reference", "expert_plan", "scaled_path", "residual_gt")
VALID_PHASES = {"SETUP", "LEAD"}
VALID_COT = {
    "setup",
    "keep",
    "slow",
    "stop",
    "temporarily_missing",
    "lost_wait",
    "reacquiring",
}


def wrap_angle(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class ContractIssue:
    level: str
    location: str
    message: str


@dataclass
class ContractReport:
    episodes: int = 0
    frames: int = 0
    phases: Counter = field(default_factory=Counter)
    cot_classes: Counter = field(default_factory=Counter)
    issues: list[ContractIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ContractIssue]:
        return [issue for issue in self.issues if issue.level == "error"]

    @property
    def warnings(self) -> list[ContractIssue]:
        return [issue for issue in self.issues if issue.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def merge(self, other: "ContractReport") -> None:
        self.episodes += other.episodes
        self.frames += other.frames
        self.phases.update(other.phases)
        self.cot_classes.update(other.cot_classes)
        self.issues.extend(other.issues)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "episodes": self.episodes,
            "frames": self.frames,
            "phases": dict(self.phases),
            "cot_classes": dict(self.cot_classes),
            "errors": [asdict(issue) for issue in self.errors],
            "warnings": [asdict(issue) for issue in self.warnings],
        }


def discover_episode_dirs(roots: Iterable[str | Path]) -> list[Path]:
    episodes: set[Path] = set()
    for raw_root in roots:
        root = Path(raw_root).expanduser().resolve()
        if (root / "frames.jsonl").is_file():
            episodes.add(root)
            continue
        if root.is_dir():
            episodes.update(path.parent for path in root.rglob("frames.jsonl"))
    return sorted(episodes)


def _issue(report: ContractReport, level: str, location: str, message: str) -> None:
    report.issues.append(ContractIssue(level=level, location=location, message=message))


def _is_pose_sequence(value, horizon: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == horizon
        and all(isinstance(row, list) and len(row) == 3 for row in value)
    )


def _validate_frame(
    row: dict,
    episode_dir: Path,
    line_number: int,
    report: ContractReport,
    horizon: int,
    formula_tolerance: float,
    allow_pilot: bool,
) -> None:
    location = f"{episode_dir.name}:line{line_number}"
    missing = [key for key in FRAME_FIELDS if key not in row]
    if missing:
        _issue(report, "error", location, f"missing fields: {missing}")
        return

    if row.get("path_origin") is None:
        if line_number == 1:
            _issue(
                report,
                "warning" if allow_pilot else "error",
                location,
                "missing path_origin[3]; pilot dataset will extrapolate it, formal training data must provide exact P(0)",
            )
    elif not isinstance(row["path_origin"], list) or len(row["path_origin"]) != 3:
        _issue(report, "error", location, "path_origin must be [3]")

    phase = str(row["task_phase"])
    cot_class = str(row["cot_class"])
    report.phases[phase] += 1
    report.cot_classes[cot_class] += 1
    if phase not in VALID_PHASES:
        _issue(report, "error", location, f"invalid task_phase={phase!r}")
    if cot_class not in VALID_COT:
        _issue(report, "error", location, f"invalid cot_class={cot_class!r}")
    if phase == "SETUP" and int(row["reaction_loss_mask"]) != 0:
        _issue(report, "error", location, "SETUP must have reaction_loss_mask=0")
    if phase == "LEAD" and int(row["reaction_loss_mask"]) != 1:
        _issue(report, "error", location, "LEAD must have reaction_loss_mask=1")

    for key in POSE_FIELDS:
        if not _is_pose_sequence(row[key], horizon):
            _issue(report, "error", location, f"{key} must be [{horizon},3]")
    for key in ("path_progress", "expert_scale_profile", "target_valid_mask"):
        value = row[key]
        if not isinstance(value, list) or len(value) != horizon:
            _issue(report, "error", location, f"{key} must be [{horizon}]")

    progress = row["path_progress"]
    if isinstance(progress, list) and len(progress) == horizon:
        if any(float(b) <= float(a) for a, b in zip(progress, progress[1:])):
            _issue(report, "error", location, "path_progress must be strictly increasing")
        if float(progress[0]) <= 0.0:
            _issue(report, "error", location, "path_progress must start after P(0)")

    if all(_is_pose_sequence(row[key], horizon) for key in POSE_FIELDS):
        max_error = 0.0
        for expert, scaled, residual in zip(
            row["expert_plan"], row["scaled_path"], row["residual_gt"]
        ):
            max_error = max(
                max_error, abs(float(expert[0]) - float(scaled[0]) - float(residual[0]))
            )
            max_error = max(
                max_error, abs(float(expert[1]) - float(scaled[1]) - float(residual[1]))
            )
            yaw_error = wrap_angle(float(expert[2]) - float(scaled[2]) - float(residual[2]))
            max_error = max(max_error, abs(yaw_error))
        if max_error > formula_tolerance:
            _issue(
                report,
                "error",
                location,
                f"expert_plan != scaled_path + residual_gt; max_error={max_error:.6g}",
            )

    for key in ("scale_target", "scale_executed"):
        value = float(row[key])
        if not 0.0 <= value <= 1.0:
            _issue(report, "error", location, f"{key} outside [0,1]: {value}")
    profile = row["expert_scale_profile"]
    if isinstance(profile, list) and any(not 0.0 <= float(value) <= 1.0 for value in profile):
        _issue(report, "error", location, "expert_scale_profile contains value outside [0,1]")

    images = row["images"]
    if not isinstance(images, dict):
        _issue(report, "error", location, "images must be an object")
    else:
        for view in ("front_rgb", "back_rgb"):
            rel_path = images.get(view)
            if not rel_path:
                _issue(report, "error", location, f"missing images.{view}")
            elif not (episode_dir / rel_path).is_file():
                _issue(report, "error", location, f"missing image file: {rel_path}")


def validate_episode_dir(
    episode_dir: str | Path,
    *,
    allow_pilot: bool = False,
    horizon: int = 24,
    max_frames: int | None = None,
    formula_tolerance: float = 2e-4,
) -> ContractReport:
    episode_dir = Path(episode_dir).expanduser().resolve()
    report = ContractReport(episodes=1)
    metadata_path = episode_dir / "episode.json"
    frames_path = episode_dir / "frames.jsonl"
    if not metadata_path.is_file():
        _issue(report, "error", str(episode_dir), "missing episode.json")
        return report
    if not frames_path.is_file():
        _issue(report, "error", str(episode_dir), "missing frames.jsonl")
        return report

    try:
        metadata = json.loads(metadata_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        _issue(report, "error", str(metadata_path), f"invalid metadata: {exc}")
        return report
    for key in (
        "schema_version",
        "episode_id",
        "map",
        "route_id",
        "camera_meta",
        "trajectory_dt",
        "trajectory_horizon",
    ):
        if key not in metadata:
            _issue(report, "error", str(metadata_path), f"missing metadata field {key}")
    if int(metadata.get("trajectory_horizon", -1)) != horizon:
        _issue(report, "error", str(metadata_path), f"trajectory_horizon must be {horizon}")
    if not bool(metadata.get("training_ready", False)):
        level = "warning" if allow_pilot else "error"
        blockers = metadata.get("training_ready_blockers", [])
        _issue(report, level, str(metadata_path), f"training_ready=false; blockers={blockers}")

    with frames_path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            if max_frames is not None and report.frames >= max_frames:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                _issue(report, "error", f"{frames_path}:line{line_number}", f"invalid JSON: {exc}")
                continue
            report.frames += 1
            _validate_frame(
                row,
                episode_dir,
                line_number,
                report,
                horizon,
                formula_tolerance,
                allow_pilot,
            )
    if report.frames == 0:
        _issue(report, "error", str(frames_path), "episode contains no frames")
    return report


def validate_roots(
    roots: Iterable[str | Path],
    *,
    allow_pilot: bool = False,
    horizon: int = 24,
    max_frames_per_episode: int | None = None,
) -> ContractReport:
    report = ContractReport()
    episodes = discover_episode_dirs(roots)
    if not episodes:
        _issue(report, "error", ",".join(map(str, roots)), "no episode directories found")
        return report
    for episode_dir in episodes:
        report.merge(
            validate_episode_dir(
                episode_dir,
                allow_pilot=allow_pilot,
                horizon=horizon,
                max_frames=max_frames_per_episode,
            )
        )
    return report
