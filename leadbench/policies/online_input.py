from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from train.data.lead_v3_dataset import coord_prompt


@dataclass(frozen=True)
class OnlineInputConfig:
    horizon: int = 24
    num_history_frames: int = 5
    history_window: int = 31
    image_size: int | tuple[int, int] | None = 384

    def __post_init__(self) -> None:
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.num_history_frames < 0 or self.history_window < 0:
            raise ValueError("history sizes must be non-negative")


class OnlineInputBuilder:
    def __init__(self, config: OnlineInputConfig) -> None:
        self.config = config
        self._frames: deque[tuple[int, np.ndarray, np.ndarray]] = deque(
            maxlen=max(1, config.history_window + 1)
        )
        self._next_index = 0

    def reset(self) -> None:
        self._frames.clear()
        self._next_index = 0

    @staticmethod
    def _check_bgr(value: np.ndarray, name: str) -> np.ndarray:
        array = np.asarray(value)
        if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
            raise ValueError(f"{name} must be uint8 HxWx3 BGR")
        return array.copy()

    def observe(self, front_bgr: np.ndarray, back_bgr: np.ndarray) -> int:
        index = self._next_index
        self._frames.append(
            (
                index,
                self._check_bgr(front_bgr, "front_bgr"),
                self._check_bgr(back_bgr, "back_bgr"),
            )
        )
        self._next_index += 1
        return index

    def _history_indices(self, current: int) -> list[int]:
        count = self.config.num_history_frames
        if count <= 0:
            return []
        if current == 0:
            return [0] * count
        first = max(0, current - self.config.history_window)
        return np.rint(np.linspace(first, current - 1, count)).astype(np.int64).tolist()

    def _pil(self, bgr: np.ndarray) -> Image.Image:
        image = Image.fromarray(bgr[:, :, ::-1], mode="RGB")
        size = self.config.image_size
        if isinstance(size, int):
            size = (size, size)
        if size is not None:
            image = image.resize(size, Image.Resampling.BILINEAR)
        return image

    def build(
        self,
        *,
        path_reference: np.ndarray,
        path_progress: np.ndarray,
        path_origin: np.ndarray,
        instruction_prompt: str,
        scale_executed: float,
        reaction_enabled: bool,
    ) -> dict[str, Any]:
        if not self._frames:
            raise RuntimeError("observe must be called before build")
        current = self._frames[-1][0]
        by_index = {index: (front, back) for index, front, back in self._frames}
        selected = self._history_indices(current) + [current]
        try:
            front = [self._pil(by_index[index][0]) for index in selected]
            back = [self._pil(by_index[index][1]) for index in selected]
        except KeyError as exc:
            raise RuntimeError("online history buffer does not cover requested window") from exc

        reference = np.asarray(path_reference, dtype=np.float32)[: self.config.horizon]
        progress = np.asarray(path_progress, dtype=np.float32)[: self.config.horizon]
        origin = np.asarray(path_origin, dtype=np.float32)
        if reference.shape != (self.config.horizon, 3):
            raise ValueError("path_reference must have shape [horizon, 3]")
        if progress.shape != (self.config.horizon,):
            raise ValueError("path_progress must have shape [horizon]")
        if origin.shape != (3,):
            raise ValueError("path_origin must have shape [3]")
        if not 0.0 <= float(scale_executed) <= 1.0:
            raise ValueError("scale_executed must be in [0, 1]")

        view_prompt = (
            f"The first {len(front)} images are the FRONT history and current view; "
            f"the next {len(back)} images are the REAR history and current view."
        )
        language = (
            f"You are a guiding robot. {view_prompt} {instruction_prompt} "
            f"{coord_prompt(reference[:10].tolist())} "
            f"Predict the next {self.config.horizon} robot waypoints."
        )
        return {
            "image": front + back,
            "lang": language,
            "path_reference": reference,
            "path_progress": progress,
            "path_origin": origin,
            "scale_executed": np.float32(scale_executed),
            "reaction_loss_mask": np.float32(bool(reaction_enabled)),
            "instruction_prompt": str(instruction_prompt),
            "online_frame_index": current,
            "online_history_indices": selected,
        }
