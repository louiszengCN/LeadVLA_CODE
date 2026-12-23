from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.to(device=value.device, dtype=value.dtype).expand_as(value)
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def compute_direct_trajectory_losses(
    *,
    waypoint_pred: torch.Tensor,
    waypoint_target: torch.Tensor,
    target_valid_mask: torch.Tensor,
    trajectory_loss_mask: torch.Tensor,
    weights: dict[str, float],
) -> dict[str, torch.Tensor]:
    trajectory_mask = target_valid_mask * trajectory_loss_mask.reshape(-1, 1)
    waypoint_loss = masked_mean(
        F.smooth_l1_loss(waypoint_pred, waypoint_target, reduction="none"),
        trajectory_mask,
    )
    total = float(weights.get("waypoint", 1.0)) * waypoint_loss
    return {
        "action_loss": total,
        "waypoint_loss": waypoint_loss.detach(),
        "total_loss": total,
    }


def compute_v3_losses(
    *,
    waypoint_pred: torch.Tensor,
    waypoint_target: torch.Tensor,
    scale_pred: torch.Tensor,
    scale_target: torch.Tensor,
    residual_pred: torch.Tensor,
    residual_target: torch.Tensor,
    target_valid_mask: torch.Tensor,
    trajectory_loss_mask: torch.Tensor,
    reaction_loss_mask: torch.Tensor,
    weights: dict[str, float],
) -> dict[str, torch.Tensor]:
    trajectory_mask = target_valid_mask * trajectory_loss_mask.reshape(-1, 1)
    reaction_mask = reaction_loss_mask.reshape(-1)

    waypoint_loss = masked_mean(
        F.smooth_l1_loss(waypoint_pred, waypoint_target, reduction="none"), trajectory_mask
    )
    scale_loss = masked_mean(
        F.smooth_l1_loss(scale_pred.reshape(-1), scale_target.reshape(-1), reduction="none"),
        reaction_mask,
    )
    residual_supervision_loss = masked_mean(
        F.smooth_l1_loss(residual_pred, residual_target, reduction="none"), trajectory_mask
    )
    residual_norm_loss = masked_mean(residual_pred.abs(), trajectory_mask)

    if residual_pred.shape[1] > 1:
        smooth_mask = trajectory_mask[:, 1:] * trajectory_mask[:, :-1]
        residual_delta = residual_pred[:, 1:] - residual_pred[:, :-1]
        residual_smooth_loss = masked_mean(residual_delta.abs(), smooth_mask)
    else:
        residual_smooth_loss = residual_pred.sum() * 0.0

    total = (
        float(weights.get("waypoint", 1.0)) * waypoint_loss
        + float(weights.get("scale", 1.0)) * scale_loss
        + float(weights.get("residual_supervision", 1.0)) * residual_supervision_loss
        + float(weights.get("residual_norm", 0.01)) * residual_norm_loss
        + float(weights.get("residual_smooth", 0.05)) * residual_smooth_loss
    )
    return {
        "action_loss": total,
        "waypoint_loss": waypoint_loss.detach(),
        "scale_loss": scale_loss.detach(),
        "residual_supervision_loss": residual_supervision_loss.detach(),
        "residual_norm_loss": residual_norm_loss.detach(),
        "residual_smooth_loss": residual_smooth_loss.detach(),
    }
