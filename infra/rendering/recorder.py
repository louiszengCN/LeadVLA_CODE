from __future__ import annotations

import json
from pathlib import Path

import cv2


class EpisodeRecorder:
    def __init__(
        self,
        root: Path,
        episode_id: str,
        metadata: dict,
        *,
        image_recording_mode: str = "full",
        image_stride: int = 1,
    ):
        if image_recording_mode not in {"full", "metrics_only", "state_only"}:
            raise ValueError("image_recording_mode must be full, metrics_only, or state_only")
        if int(image_stride) < 1:
            raise ValueError("image_stride must be at least one")
        self.root = Path(root) / episode_id
        self.root.mkdir(parents=True, exist_ok=False)
        for name in ("front_rgb", "back_rgb", "front_depth", "back_depth"):
            (self.root / name).mkdir()
        (self.root / "episode.json").write_text(json.dumps(metadata, indent=2) + "\n")
        self.frames_file = (self.root / "frames.jsonl").open("w")
        self.count = 0
        self.saved_image_frames = 0
        self.image_recording_mode = image_recording_mode
        self.image_stride = int(image_stride)

    def _should_save_images(self, index: int, sample: dict) -> bool:
        if self.image_recording_mode == "full":
            return True
        if self.image_recording_mode == "state_only":
            return False

        return bool(
            index % self.image_stride == 0
            or sample.get("policy_fresh_prediction", False)
            or sample.get("geometry_collision_gt", False)
            or sample.get("terminal_wait_active", False)
            or sample.get("behavior_failure_reason") is not None
        )

    def write(self, index: int, capture: dict, sample: dict):
        stem = f"{index:06d}"
        paths = {
            "front_rgb": f"front_rgb/{stem}.jpg",
            "back_rgb": f"back_rgb/{stem}.jpg",
            "front_depth": f"front_depth/{stem}.png",
            "back_depth": f"back_depth/{stem}.png",
        }
        sample = dict(sample)
        if self._should_save_images(index, sample):
            if not cv2.imwrite(
                str(self.root / paths["front_rgb"]),
                capture["front_rgb"],
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            ):
                raise IOError("failed to write front RGB")
            if not cv2.imwrite(
                str(self.root / paths["back_rgb"]),
                capture["back_rgb"],
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            ):
                raise IOError("failed to write back RGB")
            if not cv2.imwrite(str(self.root / paths["front_depth"]), capture["front_depth"]):
                raise IOError("failed to write front depth")
            if not cv2.imwrite(str(self.root / paths["back_depth"]), capture["back_depth"]):
                raise IOError("failed to write back depth")
            sample["images"] = paths
            self.saved_image_frames += 1
        else:
            sample["images"] = None
        self.frames_file.write(json.dumps(sample, separators=(",", ":")) + "\n")
        self.count += 1

    def close(self, summary: dict):
        if self.frames_file.closed:
            return
        self.frames_file.close()
        summary = {
            "frames": self.count,
            "saved_image_frames": self.saved_image_frames,
            "image_recording_mode": self.image_recording_mode,
            "image_stride": self.image_stride,
            **summary,
        }
        (self.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def abort(self):
        if not self.frames_file.closed:
            self.frames_file.close()
