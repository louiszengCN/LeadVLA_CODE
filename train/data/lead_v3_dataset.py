from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .schema import discover_episode_dirs
from .v3_5_contract import LABEL_CONTRACT_VERSION, build_v3_5_targets


def coord_prompt(route_hint: list[list[float]]) -> str:
    if not route_hint:
        raise ValueError("route_hint cannot be empty")
    points = " ".join(f"({float(point[0]):.2f},{float(point[1]):.2f})" for point in route_hint)
    return (
        "Route waypoints are in robot-local coordinates, in meters: "
        f"x is forward and y is left. {points}."
    )


def extrapolate_path_origin(path_reference, path_progress) -> np.ndarray:
    path = np.asarray(path_reference, dtype=np.float64)
    progress = np.asarray(path_progress, dtype=np.float64)
    if path.shape[0] < 2 or progress.shape[0] < 2:
        raise ValueError("at least two path knots are required to extrapolate P(0)")
    delta_s = float(progress[1] - progress[0])
    if delta_s <= 0.0:
        raise ValueError("path_progress must be strictly increasing")
    ratio = float(progress[0]) / delta_s
    origin_xy = path[0, :2] - ratio * (path[1, :2] - path[0, :2])
    yaw_delta = (float(path[1, 2]) - float(path[0, 2]) + np.pi) % (2.0 * np.pi) - np.pi
    origin_yaw = (float(path[0, 2]) - ratio * yaw_delta + np.pi) % (2.0 * np.pi) - np.pi
    return np.asarray([origin_xy[0], origin_xy[1], origin_yaw], dtype=np.float32)


@dataclass
class EpisodeIndex:
    root: Path
    metadata: dict
    offsets: np.ndarray
    label_offsets: np.ndarray | None
    eligible_frames: np.ndarray
    phases: list[str]
    cot_classes: list[str]
    decision_classes: list[str]

    @property
    def size(self) -> int:
        return int(self.eligible_frames.size)


def _decision_class(scale: float, stop_max: float, slow_max: float) -> str:
    return "stop" if scale <= stop_max else ("slow" if scale < slow_max else "keep")


def _scan_episode(
    root: Path,
    allow_pilot: bool,
    stop_scale_max: float,
    slow_scale_max: float,
) -> EpisodeIndex:
    metadata = json.loads((root / "episode.json").read_text())
    if not metadata.get("training_ready", False) and not allow_pilot:
        raise ValueError(
            f"{root}: training_ready=false; use allow_pilot=True only for framework smoke tests"
        )
    offsets: list[int] = []
    eligible: list[int] = []
    phases: list[str] = []
    cot_classes: list[str] = []
    decision_classes: list[str] = []
    with (root / "frames.jsonl").open("rb") as handle:
        frame_index = 0
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            row = json.loads(line)
            offsets.append(offset)
            if int(row.get("trajectory_loss_mask", 0)) == 1:
                eligible.append(frame_index)
                phases.append(str(row["task_phase"]))
                cot_classes.append(str(row["cot_class"]))
                scale_target = float(row["scale_target"])
                decision_classes.append(
                    "setup"
                    if row["task_phase"] == "SETUP"
                    else _decision_class(scale_target, stop_scale_max, slow_scale_max)
                )
            frame_index += 1
    labels_path = root / f"labels.{LABEL_CONTRACT_VERSION}.jsonl"
    label_offsets = None
    if labels_path.is_file():
        values = []
        with labels_path.open("rb") as handle:
            frame_index = 0
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                label = json.loads(line)
                if int(label.get("frame_id", -1)) != frame_index:
                    raise ValueError(f"{labels_path}: non-contiguous label frame IDs")
                values.append(offset)
                frame_index += 1
        if len(values) != len(offsets):
            raise ValueError(
                f"{labels_path}: label/frame count mismatch {len(values)}/{len(offsets)}"
            )
        label_offsets = np.asarray(values, dtype=np.int64)
    if not eligible:
        raise ValueError(f"{root}: no frames with trajectory_loss_mask=1")
    return EpisodeIndex(
        root=root,
        metadata=metadata,
        offsets=np.asarray(offsets, dtype=np.int64),
        label_offsets=label_offsets,
        eligible_frames=np.asarray(eligible, dtype=np.int64),
        phases=phases,
        cot_classes=cot_classes,
        decision_classes=decision_classes,
    )


class LeadV3Dataset(Dataset):
    def __init__(
        self,
        roots: Iterable[str | Path],
        *,
        allow_pilot: bool = False,
        horizon: int = 24,
        num_history_frames: int = 5,
        history_window: int = 31,
        image_size: int | tuple[int, int] | None = 384,
        stop_scale_max: float = 0.15,
        slow_scale_max: float = 0.75,
        v3_5_enabled: bool = False,
        v3_5_contract_mode: str = "strict",
    ) -> None:
        episode_dirs = discover_episode_dirs(roots)
        if not episode_dirs:
            raise ValueError(f"no Infra episodes found under {list(roots)}")
        self.stop_scale_max = float(stop_scale_max)
        self.slow_scale_max = float(slow_scale_max)
        self.episodes = [
            _scan_episode(root, allow_pilot, self.stop_scale_max, self.slow_scale_max)
            for root in episode_dirs
        ]
        self.horizon = int(horizon)
        self.num_history_frames = int(num_history_frames)
        self.history_window = int(history_window)
        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        self.image_size = image_size
        self.v3_5_enabled = bool(v3_5_enabled)
        self.v3_5_contract_mode = str(v3_5_contract_mode)
        self._cumulative = np.cumsum([episode.size for episode in self.episodes], dtype=np.int64)
        self._handles: dict[Path, Any] = {}
        self._label_handles: dict[Path, Any] = {}
        self.state_pools = self._build_state_pools()

    def __len__(self) -> int:
        return int(self._cumulative[-1])

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_handles"] = {}
        state["_label_handles"] = {}
        return state

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
        for handle in self._label_handles.values():
            handle.close()
        self._label_handles.clear()

    def _resolve(self, index: int) -> tuple[EpisodeIndex, int, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect.bisect_right(self._cumulative, index)
        previous = 0 if episode_index == 0 else int(self._cumulative[episode_index - 1])
        eligible_index = index - previous
        episode = self.episodes[episode_index]
        frame_index = int(episode.eligible_frames[eligible_index])
        return episode, eligible_index, frame_index

    def _read_frame(self, episode: EpisodeIndex, frame_index: int) -> dict:
        handle = self._handles.get(episode.root)
        if handle is None or handle.closed:
            handle = (episode.root / "frames.jsonl").open("rb")
            self._handles[episode.root] = handle
        handle.seek(int(episode.offsets[frame_index]))
        row = json.loads(handle.readline())
        if episode.label_offsets is not None:
            label_handle = self._label_handles.get(episode.root)
            if label_handle is None or label_handle.closed:
                label_handle = (episode.root / f"labels.{LABEL_CONTRACT_VERSION}.jsonl").open("rb")
                self._label_handles[episode.root] = label_handle
            label_handle.seek(int(episode.label_offsets[frame_index]))
            label = json.loads(label_handle.readline())
            if label.get("episode_id") != row.get("episode_id") or int(
                label.get("frame_id", -1)
            ) != int(row.get("frame_id", -2)):
                raise ValueError("label sidecar episode/frame identity mismatch")
            row.update(label)
        return row

    def _history_indices(self, frame_index: int) -> list[int]:
        if self.num_history_frames <= 0:
            return []
        if frame_index == 0:
            return [0] * self.num_history_frames
        first = max(0, frame_index - self.history_window)
        values = np.linspace(first, frame_index - 1, self.num_history_frames)
        return np.rint(values).astype(np.int64).tolist()

    def _load_image(self, episode: EpisodeIndex, relative_path: str) -> Image.Image:
        with Image.open(episode.root / relative_path) as image:
            image = image.convert("RGB")
            if self.image_size is not None:
                image = image.resize(self.image_size, Image.Resampling.BILINEAR)
            return image.copy()

    def _build_state_pools(self) -> dict[str, np.ndarray]:
        pools: dict[str, list[int]] = {"setup": [], "keep": [], "slow": [], "stop": []}
        start = 0
        for episode in self.episodes:
            for local_index, decision_class in enumerate(episode.decision_classes):
                key = decision_class
                if key in pools:
                    pools[key].append(start + local_index)
            start += episode.size
        return {key: np.asarray(value, dtype=np.int64) for key, value in pools.items()}

    def sample_metadata(self, index: int) -> dict[str, str]:
        episode, eligible_index, _ = self._resolve(index)
        return {
            "task_phase": episode.phases[eligible_index],
            "cot_class": episode.cot_classes[eligible_index],
            "decision_class": episode.decision_classes[eligible_index],
            "episode_id": str(episode.metadata["episode_id"]),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode, _, frame_index = self._resolve(index)
        row = self._read_frame(episode, frame_index)
        history_rows = [self._read_frame(episode, i) for i in self._history_indices(frame_index)]
        image_rows = history_rows + [row]
        front_images = [
            self._load_image(episode, item["images"]["front_rgb"]) for item in image_rows
        ]
        back_images = [self._load_image(episode, item["images"]["back_rgb"]) for item in image_rows]

        distance = str(row["target_distance_class"])
        formation = str(row["target_formation"])
        formation_prompt = str(
            row.get("prompt")
            or f"Set up and lead the follower at {distance} distance in the {formation} formation."
        )
        view_prompt = (
            f"The first {len(front_images)} images are the FRONT history and current view; "
            f"the next {len(back_images)} images are the REAR history and current view."
        )
        language = (
            f"You are a guiding robot. {view_prompt} {formation_prompt} "
            f"{coord_prompt(row['route_hint'])} Predict the next {self.horizon} robot waypoints."
        )

        def array(key: str, dtype=np.float32):
            value = np.asarray(row[key], dtype=dtype)
            return value[: self.horizon]

        example = {
            "image": front_images + back_images,
            "lang": language,
            "action": array("expert_plan").astype(np.float32),
            "path_reference": array("path_reference").astype(np.float32),
            "path_progress": array("path_progress").astype(np.float32),
            "path_origin": np.asarray(
                row.get("path_origin")
                if row.get("path_origin") is not None
                else extrapolate_path_origin(row["path_reference"], row["path_progress"]),
                dtype=np.float32,
            ),
            "path_origin_source": "infra"
            if row.get("path_origin") is not None
            else "extrapolated_pilot",
            "expert_plan": array("expert_plan").astype(np.float32),
            "scaled_path": array("scaled_path").astype(np.float32),
            "residual_gt": array("residual_gt").astype(np.float32),
            "expert_scale_profile": array("expert_scale_profile").astype(np.float32),
            "target_valid_mask": array("target_valid_mask", np.float32).astype(np.float32),
            "scale_target": np.float32(row["scale_target"]),
            "scale_executed": np.float32(row["scale_executed"]),
            "trajectory_loss_mask": np.float32(row["trajectory_loss_mask"]),
            "reaction_loss_mask": np.float32(row["reaction_loss_mask"]),
            "task_phase": str(row["task_phase"]),
            "cot_class": str(row["cot_class"]),
            "decision_class": (
                "setup"
                if row["task_phase"] == "SETUP"
                else (
                    _decision_class(
                        float(row["scale_target"]), self.stop_scale_max, self.slow_scale_max
                    )
                )
            ),
            "cot_phrase": str(row.get("cot_phrase", "")),
            "episode_id": str(row["episode_id"]),
            "frame_id": int(row["frame_id"]),
            "policy_id": str(row.get("policy_id", "")),
            "target_distance_class": distance,
            "target_formation": formation,
            "instruction_prompt": formation_prompt,
            "side_sign": int(row.get("side_sign", 0)),
            "camera_meta": episode.metadata.get("camera_meta", {}),
        }
        if self.v3_5_enabled:
            example.update(
                build_v3_5_targets(
                    row,
                    episode.metadata,
                    mode=self.v3_5_contract_mode,
                ).as_dict()
            )
        return example


class LeadV35Dataset(LeadV3Dataset):
    def __init__(self, roots: Iterable[str | Path], **kwargs) -> None:
        kwargs["v3_5_enabled"] = True
        super().__init__(roots, **kwargs)


def lead_v3_collate(batch: list[dict]) -> list[dict]:
    return batch
