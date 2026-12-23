from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


PRESENCE_SCENARIOS = {
    "normal_visible",
    "target_absent_distractor_visible",
    "empty_rear_wait_reacquire",
    "stationary_fall_behind",
    "temporary_occlusion",
}

TARGET_VISIBLE = "TARGET_VISIBLE"
TARGET_ABSENT_DISTRACTOR_VISIBLE = "TARGET_ABSENT_DISTRACTOR_VISIBLE"
EMPTY_REAR = "EMPTY_REAR"

TARGET_VISIBLE_IN_HISTORY = "TARGET_VISIBLE_IN_HISTORY"
TARGET_ABSENT_FULL_HISTORY = "TARGET_ABSENT_FULL_HISTORY"
EMPTY_REAR_FULL_HISTORY = "EMPTY_REAR_FULL_HISTORY"

VISIBLE_FOLLOWER_STATE = "VISIBLE_FOLLOWER_STATE"
TARGET_LOST_WAIT = "TARGET_LOST_WAIT"
NOT_STOP = "NOT_STOP"


def validate_presence_scenario(value: str) -> str:
    scenario = str(value)
    if scenario not in PRESENCE_SCENARIOS:
        raise ValueError(f"unsupported presence scenario {scenario}")
    return scenario


def target_presence_context(row: dict) -> str:
    if bool(row.get("target_control_visible")):
        return TARGET_VISIBLE
    if any(bool(value) for value in row.get("distractor_visible_debug", [])):
        return TARGET_ABSENT_DISTRACTOR_VISIBLE
    return EMPTY_REAR


def stop_cause(row: dict, stop_scale_max: float) -> str:
    if str(row.get("task_phase")) != "LEAD" or float(row.get("scale_target", 1.0)) > float(
        stop_scale_max
    ):
        return NOT_STOP
    if str(row.get("target_observation_state")) in {
        "LOST_WAIT",
        "REACQUIRING",
    }:
        return TARGET_LOST_WAIT
    return VISIBLE_FOLLOWER_STATE


@dataclass
class PresenceHistoryLabeler:
    history_window_frames: int
    history_sample_count: int

    def __post_init__(self) -> None:
        if int(self.history_window_frames) < 1:
            raise ValueError("history_window_frames must be positive")
        if int(self.history_sample_count) < 1:
            raise ValueError("history_sample_count must be positive")
        self._contexts: list[str] = []

    def step(self, current: str) -> str:
        frame_index = len(self._contexts)
        if frame_index == 0:
            history_indices = [0] * int(self.history_sample_count)
            available = [current]
        else:
            first = max(0, frame_index - int(self.history_window_frames))
            if int(self.history_sample_count) == 1:
                history_indices = [frame_index - 1]
            else:
                history_indices = [
                    round(
                        first
                        + (frame_index - 1 - first)
                        * sample_index
                        / (int(self.history_sample_count) - 1)
                    )
                    for sample_index in range(int(self.history_sample_count))
                ]
            available = self._contexts
        contexts = [available[index] for index in history_indices] + [current]
        self._contexts.append(current)
        if all(value == EMPTY_REAR for value in contexts):
            return EMPTY_REAR_FULL_HISTORY
        if all(value != TARGET_VISIBLE for value in contexts):
            return TARGET_ABSENT_FULL_HISTORY
        return TARGET_VISIBLE_IN_HISTORY


def presence_counts(labels: list[dict]) -> dict:
    fields = (
        "presence_scenario",
        "target_presence_context_gt",
        "history_presence_context_gt",
        "stop_cause_gt",
    )
    return {
        field: dict(sorted(Counter(str(row[field]) for row in labels).items())) for field in fields
    }
