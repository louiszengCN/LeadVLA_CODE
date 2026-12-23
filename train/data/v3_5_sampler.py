from __future__ import annotations

import json
import math
from collections import Counter
from typing import Mapping

import numpy as np
from torch.utils.data import Sampler

from .v3_5_contract import LABEL_CONTRACT_VERSION


DEFAULT_DIMENSION_STRENGTHS = {
    "decision": 1.0,
    "observation": 0.35,
    "motion": 0.25,
    "formation": 0.25,
    "target_slot": 0.20,
    "feature": 0.25,
    "target_presence": 0.0,
    "history_presence": 0.0,
    "stop_cause": 0.0,
    "lateral": 0.0,
    "distance": 0.0,
    "bbox_area": 0.0,
}


def _masked_value(label: dict, key: str, mask_key: str | None = None):
    if mask_key is not None and int(label.get(mask_key, 0)) != 1:
        return None
    return label.get(key)


def _bbox_area_bucket(label: dict, metadata: dict) -> str | None:
    if int(label.get("bbox_valid_mask", 0)) != 1:
        return None
    camera_meta = metadata.get("camera_meta", {})
    back = camera_meta.get("back", camera_meta.get("back_rgb", {}))
    try:
        image_area = float(back["width"]) * float(back["height"])
    except (KeyError, TypeError, ValueError):
        return None
    if image_area <= 0.0:
        return None
    area_px = label.get("target_bbox_area_px")
    if area_px is None:
        bbox = label.get("target_bbox_xyxy")
        if not isinstance(bbox, list) or len(bbox) != 4:
            return None
        area_px = max(0.0, float(bbox[2]) - float(bbox[0])) * max(
            0.0, float(bbox[3]) - float(bbox[1])
        )
    ratio = float(area_px) / image_area
    if ratio < 0.01:
        return "tiny_lt_1pct"
    if ratio < 0.04:
        return "small_1_4pct"
    if ratio < 0.12:
        return "medium_4_12pct"
    return "large_ge_12pct"


def _feature_recipe(metadata: dict) -> str:
    value = metadata.get("feature_recipe")
    if value is None:
        value = (metadata.get("episode_spec") or {}).get("feature_recipe", "unknown")
    return str(value)


def _attributes_from_dataset(dataset) -> dict[str, np.ndarray]:
    existing = getattr(dataset, "sampling_attributes", None)
    if existing is not None:
        result = {}
        for key in DEFAULT_DIMENSION_STRENGTHS:
            value = existing[key] if key in existing else np.full(len(dataset), None, dtype=object)
            result[key] = np.asarray(value, dtype=object)
        return result

    values: dict[str, list[object]] = {key: [] for key in DEFAULT_DIMENSION_STRENGTHS}
    for episode in dataset.episodes:
        labels_path = episode.root / f"labels.{LABEL_CONTRACT_VERSION}.jsonl"
        if not labels_path.is_file():
            raise ValueError(f"v3.5 balanced sampling requires label sidecar: {labels_path}")
        eligible = episode.eligible_frames.tolist()
        eligible_position = 0
        feature = _feature_recipe(episode.metadata)
        with labels_path.open() as handle:
            for frame_index, line in enumerate(handle):
                if eligible_position >= len(eligible):
                    break
                if frame_index != eligible[eligible_position]:
                    continue
                label = json.loads(line)
                values["decision"].append(episode.decision_classes[eligible_position])
                values["observation"].append(
                    _masked_value(label, "target_observation_state_gt", "observation_valid_mask")
                )
                values["motion"].append(
                    _masked_value(label, "target_motion_state_gt", "motion_valid_mask")
                )
                values["formation"].append(
                    _masked_value(label, "formation_state_gt", "formation_valid_mask")
                )
                values["target_slot"].append(str(label["active_target_slot"]))
                values["feature"].append(feature)
                values["target_presence"].append(_masked_value(label, "target_presence_context_gt"))
                values["history_presence"].append(
                    _masked_value(label, "history_presence_context_gt")
                )
                values["stop_cause"].append(_masked_value(label, "stop_cause_gt"))
                values["lateral"].append(
                    _masked_value(label, "target_lateral_gt", "spatial_valid_mask")
                )
                values["distance"].append(
                    _masked_value(label, "target_distance_relation_gt", "spatial_valid_mask")
                )
                values["bbox_area"].append(_bbox_area_bucket(label, episode.metadata))
                eligible_position += 1
        if eligible_position != len(eligible):
            raise ValueError(
                f"{labels_path}: found {eligible_position}/{len(eligible)} eligible labels"
            )

    result = {key: np.asarray(value, dtype=object) for key, value in values.items()}
    if any(len(value) != len(dataset) for value in result.values()):
        sizes = {key: len(value) for key, value in result.items()}
        raise ValueError(
            f"sampling attribute size mismatch: dataset={len(dataset)} attributes={sizes}"
        )
    return result


class V35BalancedSampler(Sampler[int]):
    def __init__(
        self,
        dataset,
        *,
        num_samples: int | None = None,
        seed: int = 42,
        base_weight: float = 0.25,
        dimension_strengths: Mapping[str, float] | None = None,
        ignored_labels: Mapping[str, list[str]] | None = None,
        max_weight_ratio: float = 20.0,
        ensure_full_coverage: bool = False,
        extra_sample_fraction: float = 0.0,
        excluded_feature_recipes: list[str] | tuple[str, ...] = (),
    ) -> None:
        self.dataset = dataset
        self.ensure_full_coverage = bool(ensure_full_coverage)
        self.extra_sample_fraction = float(extra_sample_fraction)
        if self.extra_sample_fraction < 0.0:
            raise ValueError("extra_sample_fraction must be non-negative")
        default_samples = (
            math.ceil(len(dataset) * (1.0 + self.extra_sample_fraction))
            if self.ensure_full_coverage
            else len(dataset)
        )
        self.num_samples = int(num_samples or default_samples)
        self.seed = int(seed)
        self.epoch = 0
        self.base_weight = float(base_weight)
        self.max_weight_ratio = float(max_weight_ratio)
        self.excluded_feature_recipes = {str(value) for value in excluded_feature_recipes}
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.ensure_full_coverage and self.num_samples < len(dataset):
            raise ValueError("num_samples must cover the dataset when ensure_full_coverage=true")
        if self.base_weight <= 0.0:
            raise ValueError("base_weight must be positive")
        if self.max_weight_ratio < 1.0:
            raise ValueError("max_weight_ratio must be at least 1")

        strengths = dict(DEFAULT_DIMENSION_STRENGTHS)
        if dimension_strengths is not None:
            unknown = set(dimension_strengths) - set(strengths)
            if unknown:
                raise ValueError(f"unknown v3.5 sampling dimensions: {sorted(unknown)}")
            strengths.update({key: float(value) for key, value in dimension_strengths.items()})
        if any(value < 0.0 for value in strengths.values()):
            raise ValueError("sampling dimension strengths must be non-negative")
        self.dimension_strengths = strengths
        ignored_labels = ignored_labels or {}
        unknown_ignored = set(ignored_labels) - set(strengths)
        if unknown_ignored:
            raise ValueError(
                f"ignored labels reference unknown dimensions: {sorted(unknown_ignored)}"
            )
        self.ignored_labels = {
            key: {str(value) for value in values} for key, values in ignored_labels.items()
        }
        self.attributes = _attributes_from_dataset(dataset)
        self.raw_counts = {
            key: Counter(str(value) for value in values if value is not None)
            for key, values in self.attributes.items()
        }
        leaked_features = sorted(self.excluded_feature_recipes & set(self.raw_counts["feature"]))
        if leaked_features:
            raise ValueError(
                f"excluded feature recipes reached the sampler candidate pool: {leaked_features}"
            )
        self.balance_counts = {
            key: Counter(
                str(value)
                for value in values
                if value is not None and str(value) not in self.ignored_labels.get(key, set())
            )
            for key, values in self.attributes.items()
        }
        self.weights = self._build_weights()
        self.probabilities = self.weights / self.weights.sum()

    def _build_weights(self) -> np.ndarray:
        weights = np.full(len(self.dataset), self.base_weight, dtype=np.float64)
        for dimension, strength in self.dimension_strengths.items():
            if strength == 0.0:
                continue
            labels = self.attributes[dimension]
            ignored = self.ignored_labels.get(dimension, set())
            valid = np.asarray(
                [value is not None and str(value) not in ignored for value in labels],
                dtype=bool,
            )
            counts = self.balance_counts[dimension]
            if not counts:
                continue
            valid_count = int(valid.sum())
            class_count = len(counts)
            contribution = np.zeros(len(labels), dtype=np.float64)
            for label, count in counts.items():
                contribution[labels == label] = valid_count / (class_count * count)
            weights += strength * contribution
        median = float(np.median(weights))
        weights = np.minimum(weights, median * self.max_weight_ratio)
        if not np.isfinite(weights).all() or float(weights.sum()) <= 0.0:
            raise ValueError("invalid v3.5 sampling weights")
        return weights

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def sampling_report(self) -> dict:
        expected_counts: dict[str, dict[str, float]] = {}
        expected_rates: dict[str, dict[str, float]] = {}
        base_draws = len(self.dataset) if self.ensure_full_coverage else 0
        weighted_draws = self.num_samples - base_draws
        for dimension, counts in self.raw_counts.items():
            labels = self.attributes[dimension]
            dimension_expected = {}
            for label, raw_count in counts.items():
                probability_mass = float(self.probabilities[labels == label].sum())
                if self.ensure_full_coverage:
                    value = float(raw_count) + weighted_draws * probability_mass
                else:
                    value = self.num_samples * probability_mass
                dimension_expected[label] = value
            total = sum(dimension_expected.values())
            expected_counts[dimension] = dimension_expected
            expected_rates[dimension] = {
                label: value / total if total > 0.0 else 0.0
                for label, value in dimension_expected.items()
            }
        return {
            "num_samples": self.num_samples,
            "dataset_samples": len(self.dataset),
            "ensure_full_coverage": self.ensure_full_coverage,
            "extra_sample_fraction": self.extra_sample_fraction,
            "actual_extra_sample_fraction": (
                (self.num_samples - len(self.dataset)) / len(self.dataset)
                if self.ensure_full_coverage
                else None
            ),
            "excluded_feature_recipes": sorted(self.excluded_feature_recipes),
            "base_weight": self.base_weight,
            "max_weight_ratio": self.max_weight_ratio,
            "dimension_strengths": self.dimension_strengths,
            "ignored_labels": {key: sorted(value) for key, value in self.ignored_labels.items()},
            "raw_counts": {key: dict(value) for key, value in self.raw_counts.items()},
            "balance_counts": {key: dict(value) for key, value in self.balance_counts.items()},
            "expected_counts": expected_counts,
            "expected_rates": expected_rates,
            "weight_min": float(self.weights.min()),
            "weight_median": float(np.median(self.weights)),
            "weight_max": float(self.weights.max()),
        }

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        if self.ensure_full_coverage:
            base = rng.permutation(len(self.dataset))
            extra_count = self.num_samples - len(self.dataset)
            if extra_count:
                extra = rng.choice(
                    len(self.dataset), size=extra_count, replace=True, p=self.probabilities
                )
                indices = np.concatenate((base, extra))
                rng.shuffle(indices)
            else:
                indices = base
        else:
            indices = rng.choice(
                len(self.dataset), size=self.num_samples, replace=True, p=self.probabilities
            )
        return iter(indices.tolist())
