from __future__ import annotations

import torch
import torch.nn.functional as F

from .losses import masked_mean


def masked_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    values = F.cross_entropy(logits, target.long(), reduction="none")
    return masked_mean(values, mask.reshape(-1))


def compute_v3_5_auxiliary_losses(
    *,
    predictions: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    weights: dict[str, float],
) -> dict[str, torch.Tensor]:
    bbox_loss = masked_mean(
        F.smooth_l1_loss(predictions["target_bbox_pred"], targets["target_bbox"], reduction="none"),
        targets["bbox_valid_mask"],
    )
    lateral_loss = masked_cross_entropy(
        predictions["target_lateral_logits"],
        targets["target_lateral_gt"],
        targets["spatial_valid_mask"],
    )
    distance_loss = masked_cross_entropy(
        predictions["target_distance_logits"],
        targets["target_distance_relation_gt"],
        targets["spatial_valid_mask"],
    )
    observation_loss = masked_cross_entropy(
        predictions["target_observation_logits"],
        targets["target_observation_gt"],
        targets["observation_valid_mask"],
    )
    motion_loss = masked_cross_entropy(
        predictions["target_motion_logits"],
        targets["target_motion_gt"],
        targets["motion_valid_mask"],
    )
    formation_loss = masked_cross_entropy(
        predictions["formation_state_logits"],
        targets["formation_state_gt"],
        targets["formation_valid_mask"],
    )
    total = (
        float(weights.get("bbox", 1.0)) * bbox_loss
        + float(weights.get("lateral", 1.0)) * lateral_loss
        + float(weights.get("distance", 1.0)) * distance_loss
        + float(weights.get("observation", 1.0)) * observation_loss
        + float(weights.get("motion", 1.0)) * motion_loss
        + float(weights.get("formation", 1.0)) * formation_loss
    )
    return {
        "auxiliary_loss": total,
        "bbox_loss": bbox_loss.detach(),
        "lateral_loss": lateral_loss.detach(),
        "distance_loss": distance_loss.detach(),
        "observation_loss": observation_loss.detach(),
        "motion_loss": motion_loss.detach(),
        "formation_loss": formation_loss.detach(),
    }
