from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


LABEL_CONTRACT_VERSION = "leadvla_v3_5_train_data_v1"
BBOX_CONTRACT_VERSION = "half_open_xyxy_v1"

LATERAL_CLASSES = ("LEFT", "CENTER", "RIGHT")
DISTANCE_CLASSES = ("TOO_CLOSE", "IN_RANGE", "TOO_FAR")
OBSERVATION_CLASSES = ("TRACKED", "TEMPORARILY_MISSING", "LOST_WAIT", "REACQUIRING")
MOTION_CLASSES = ("MOVING", "SLOWING", "STOPPED")
FORMATION_CLASSES = ("ACQUIRING", "MAINTAINING", "CORRECTING")


CLASS_NAMES = {
    "target_lateral_gt": LATERAL_CLASSES,
    "target_distance_relation_gt": DISTANCE_CLASSES,
    "target_observation_state": OBSERVATION_CLASSES,
    "target_motion_state_gt": MOTION_CLASSES,
    "formation_state_gt": FORMATION_CLASSES,
}


class V35ContractError(ValueError):
    pass


@dataclass(frozen=True)
class V35Targets:
    target_bbox: np.ndarray
    bbox_valid_mask: np.float32
    target_lateral_gt: np.int64
    target_distance_relation_gt: np.int64
    spatial_valid_mask: np.float32
    target_observation_gt: np.int64
    observation_valid_mask: np.float32
    target_motion_gt: np.int64
    motion_valid_mask: np.float32
    formation_state_gt: np.int64
    formation_valid_mask: np.float32
    formation_feasible_gt: np.float32
    instruction_revision: np.int64

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _camera_size(metadata: dict) -> tuple[int, int]:
    camera_meta = metadata.get("camera_meta", {})
    back = camera_meta.get("back", camera_meta.get("back_rgb", {}))
    try:
        width, height = int(back["width"]), int(back["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise V35ContractError(
            "episode.camera_meta.back must provide integer width/height"
        ) from exc
    if width <= 0 or height <= 0:
        raise V35ContractError("rear image width/height must be positive")
    return width, height


def _mask(row: dict, key: str, *, strict: bool, default: int = 0) -> np.float32:
    if key not in row:
        if strict:
            raise V35ContractError(f"missing {key}")
        return np.float32(default)
    value = row[key]
    if value not in (0, 1, False, True):
        raise V35ContractError(f"{key} must be 0 or 1, got {value!r}")
    return np.float32(value)


def _class_index(value: Any, classes: tuple[str, ...], field: str) -> np.int64:
    normalized = str(value).upper()
    try:
        return np.int64(classes.index(normalized))
    except ValueError as exc:
        raise V35ContractError(f"invalid {field}={value!r}; expected one of {classes}") from exc


def lateral_from_bearing(bearing_deg: float) -> str:
    bearing = float(bearing_deg)
    if not math.isfinite(bearing):
        raise V35ContractError("bearing_deg must be finite")
    if bearing < -5.0:
        return "RIGHT"
    if bearing > 5.0:
        return "LEFT"
    return "CENTER"


def distance_relation(distance_m: float, target_gap_m: float, target_distance_class: str) -> str:
    error = float(distance_m) - float(target_gap_m)
    if not math.isfinite(error):
        raise V35ContractError("distance_m and target_gap_m must be finite")
    distance_class = str(target_distance_class).lower()
    if distance_class == "near":
        tolerance = 0.2
    elif distance_class == "far":
        tolerance = 0.3
    else:
        raise V35ContractError(f"invalid target_distance_class={target_distance_class!r}")
    if error < -tolerance:
        return "TOO_CLOSE"
    if error > tolerance:
        return "TOO_FAR"
    return "IN_RANGE"


def bbox_to_normalized_cxcywh(
    bbox_xyxy: Any,
    width: int,
    height: int,
    *,
    legacy_inclusive_endpoint: bool = False,
) -> np.ndarray:
    bbox = np.asarray(bbox_xyxy, dtype=np.float64)
    if bbox.shape != (4,) or not np.isfinite(bbox).all():
        raise V35ContractError("bbox_xyxy must contain four finite values")
    x0, y0, x1, y1 = bbox.tolist()
    if legacy_inclusive_endpoint:
        x1 = min(x1 + 1.0, float(width))
        y1 = min(y1 + 1.0, float(height))
    if not (0.0 <= x0 < x1 <= width and 0.0 <= y0 < y1 <= height):
        raise V35ContractError(
            f"bbox_xyxy={[x0, y0, x1, y1]} outside half-open rear image {width}x{height}"
        )
    return np.asarray(
        [
            (x0 + x1) / (2.0 * width),
            (y0 + y1) / (2.0 * height),
            (x1 - x0) / width,
            (y1 - y0) / height,
        ],
        dtype=np.float32,
    )


def _bbox_targets(row: dict, metadata: dict, *, strict: bool) -> tuple[np.ndarray, np.float32]:
    width, height = _camera_size(metadata)
    observation = row.get("target_camera_observation") or {}
    explicit_mask = row.get("bbox_valid_mask")
    visible = bool(observation.get("visible", False))
    bbox = observation.get("bbox_xyxy")
    valid = visible and bbox is not None
    bbox_version = row.get("bbox_contract_version", metadata.get("bbox_contract_version"))

    if strict and bbox_version != BBOX_CONTRACT_VERSION:
        raise V35ContractError(
            f"bbox_contract_version must be {BBOX_CONTRACT_VERSION!r}, got {bbox_version!r}"
        )
    if explicit_mask is not None and explicit_mask not in (0, 1, False, True):
        raise V35ContractError(f"bbox_valid_mask must be 0 or 1, got {explicit_mask!r}")
    if explicit_mask is not None and bool(explicit_mask) != valid:
        raise V35ContractError(
            "bbox_valid_mask must match target_camera_observation.visible and bbox availability"
        )
    if not valid:
        return np.zeros(4, dtype=np.float32), np.float32(0.0)

    normalized = bbox_to_normalized_cxcywh(
        bbox,
        width,
        height,
        legacy_inclusive_endpoint=bbox_version != BBOX_CONTRACT_VERSION,
    )
    return normalized, np.float32(1.0)


def build_v3_5_targets(
    row: dict,
    metadata: dict,
    *,
    mode: str = "strict",
) -> V35Targets:
    if mode not in {"strict", "pilot_compat"}:
        raise ValueError(f"unsupported v3.5 contract mode: {mode!r}")
    strict = mode == "strict"
    if strict:
        version = row.get("label_contract_version", metadata.get("label_contract_version"))
        if version != LABEL_CONTRACT_VERSION:
            raise V35ContractError(
                f"label_contract_version must be {LABEL_CONTRACT_VERSION!r}, got {version!r}"
            )

    bbox, bbox_mask = _bbox_targets(row, metadata, strict=strict)
    observation_value = row.get("target_observation_state")
    if observation_value is None:
        raise V35ContractError("missing target_observation_state")
    observation = _class_index(observation_value, OBSERVATION_CLASSES, "target_observation_state")
    observation_mask = _mask(row, "observation_valid_mask", strict=strict, default=1)

    lateral_value = row.get("target_lateral_gt")
    if lateral_value is None:
        if strict:
            raise V35ContractError("missing target_lateral_gt")
        lateral_value = lateral_from_bearing(row["bearing_deg"])
    lateral = _class_index(lateral_value, LATERAL_CLASSES, "target_lateral_gt")

    distance_value = row.get("target_distance_relation_gt")
    if distance_value is None:
        if strict:
            raise V35ContractError("missing target_distance_relation_gt")
        distance_value = distance_relation(
            row["distance_m"], row["target_gap_m"], row["target_distance_class"]
        )
    distance = _class_index(distance_value, DISTANCE_CLASSES, "target_distance_relation_gt")
    spatial_default = (
        bool(bbox_mask)
        and bool(row.get("target_control_visible", False))
        and str(observation_value).upper() in {"TRACKED", "REACQUIRING"}
    )
    spatial_mask = _mask(row, "spatial_valid_mask", strict=strict, default=int(spatial_default))

    motion_value = row.get("target_motion_state_gt")
    if motion_value is None:
        if strict:
            raise V35ContractError("missing target_motion_state_gt")
        motion_value = MOTION_CLASSES[0]
    motion = _class_index(motion_value, MOTION_CLASSES, "target_motion_state_gt")
    motion_mask = _mask(row, "motion_valid_mask", strict=strict, default=0)

    formation_value = row.get("formation_state_gt")
    if formation_value is None:
        if strict:
            raise V35ContractError("missing formation_state_gt")
        formation_value = FORMATION_CLASSES[0]
    formation = _class_index(formation_value, FORMATION_CLASSES, "formation_state_gt")
    formation_mask = _mask(row, "formation_valid_mask", strict=strict, default=0)
    formation_feasible = _mask(row, "formation_feasible_gt", strict=strict, default=0)

    revision = row.get("instruction_revision")
    if revision is None:
        if strict:
            raise V35ContractError("missing instruction_revision")
        revision = 0
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise V35ContractError(
            f"instruction_revision must be a non-negative integer, got {revision!r}"
        )

    return V35Targets(
        target_bbox=bbox,
        bbox_valid_mask=bbox_mask,
        target_lateral_gt=lateral,
        target_distance_relation_gt=distance,
        spatial_valid_mask=spatial_mask,
        target_observation_gt=observation,
        observation_valid_mask=observation_mask,
        target_motion_gt=motion,
        motion_valid_mask=motion_mask,
        formation_state_gt=formation,
        formation_valid_mask=formation_mask,
        formation_feasible_gt=formation_feasible,
        instruction_revision=np.int64(revision),
    )
