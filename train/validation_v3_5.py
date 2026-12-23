from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch


CLASS_METRICS = {
    "lateral": ("_target_lateral_logits", "target_lateral_gt", "spatial_valid_mask", 3),
    "distance": (
        "_target_distance_logits",
        "target_distance_relation_gt",
        "spatial_valid_mask",
        3,
    ),
    "observation": (
        "_target_observation_logits",
        "target_observation_gt",
        "observation_valid_mask",
        4,
    ),
    "motion": ("_target_motion_logits", "target_motion_gt", "motion_valid_mask", 3),
    "formation": (
        "_formation_state_logits",
        "formation_state_gt",
        "formation_valid_mask",
        3,
    ),
}


LOSS_WEIGHT_MASKS = {
    "waypoint_loss": "trajectory",
    "residual_supervision_loss": "trajectory",
    "residual_norm_loss": "trajectory",
    "residual_smooth_loss": "trajectory",
    "scale_loss": "reaction",
    "scale_mae": "reaction",
    "bbox_loss": "bbox_valid_mask",
    "lateral_loss": "spatial_valid_mask",
    "distance_loss": "spatial_valid_mask",
    "observation_loss": "observation_valid_mask",
    "motion_loss": "motion_valid_mask",
    "formation_loss": "formation_valid_mask",
}


def _tensor(examples: list[dict], key: str, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.stack([example[key] for example in examples]), device=device)


def _bbox_iou_cxcywh(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_center, pred_size = prediction[..., :2], prediction[..., 2:].clamp_min(0.0)
    target_center, target_size = target[..., :2], target[..., 2:].clamp_min(0.0)
    pred_min, pred_max = pred_center - pred_size / 2.0, pred_center + pred_size / 2.0
    target_min, target_max = target_center - target_size / 2.0, target_center + target_size / 2.0
    intersection_size = (
        torch.minimum(pred_max, target_max) - torch.maximum(pred_min, target_min)
    ).clamp_min(0.0)
    intersection = intersection_size.prod(dim=-1)
    pred_area = pred_size.prod(dim=-1)
    target_area = target_size.prod(dim=-1)
    return intersection / (pred_area + target_area - intersection).clamp_min(1e-8)


class V35ValidationAccumulator:
    def __init__(self) -> None:
        self.metric_sums: dict[str, float] = defaultdict(float)
        self.metric_counts: dict[str, float] = defaultdict(float)
        for key in ("bbox_iou", "waypoint_xy_ade", "waypoint_xy_fde"):
            self.metric_sums[key] = 0.0
            self.metric_counts[key] = 0.0
        self.confusions = {
            key: np.zeros((num_classes, num_classes), dtype=np.int64)
            for key, (_, _, _, num_classes) in CLASS_METRICS.items()
        }
        self.batches = 0
        self.samples = 0

    def update(self, output: dict[str, torch.Tensor], examples: list[dict]) -> None:
        device = output["_scale_pred"].device
        batch_size = len(examples)
        self.batches += 1
        self.samples += batch_size
        masks = {
            key: _tensor(examples, key, device).float().reshape(-1)
            for key in (
                "bbox_valid_mask",
                "spatial_valid_mask",
                "observation_valid_mask",
                "motion_valid_mask",
                "formation_valid_mask",
                "reaction_loss_mask",
            )
        }
        target_valid = _tensor(examples, "target_valid_mask", device).float()
        trajectory_mask = _tensor(examples, "trajectory_loss_mask", device).float().reshape(-1, 1)
        masks["trajectory"] = (target_valid * trajectory_mask).sum().reshape(1)
        masks["reaction"] = masks["reaction_loss_mask"].sum().reshape(1)

        for key, value in output.items():
            if key.startswith("_") or not isinstance(value, torch.Tensor) or value.numel() != 1:
                continue

            self.metric_sums[key] += 0.0
            self.metric_counts[key] += 0.0
            mask_key = LOSS_WEIGHT_MASKS.get(key)
            count = float(batch_size) if mask_key is None else float(masks[mask_key].sum().item())
            if count > 0.0:
                self.metric_sums[key] += float(value.detach().item()) * count
                self.metric_counts[key] += count

        for name, (prediction_key, target_key, mask_key, num_classes) in CLASS_METRICS.items():
            prediction = output[prediction_key].argmax(dim=-1)
            target = _tensor(examples, target_key, device).long().reshape(-1)
            valid = masks[mask_key] > 0.5
            if valid.any():
                encoded = target[valid] * num_classes + prediction[valid]
                confusion = torch.bincount(encoded, minlength=num_classes * num_classes)
                self.confusions[name] += confusion.reshape(num_classes, num_classes).cpu().numpy()

        bbox_valid = masks["bbox_valid_mask"] > 0.5
        if bbox_valid.any():
            bbox_target = _tensor(examples, "target_bbox", device).float()
            iou = _bbox_iou_cxcywh(output["_target_bbox_pred"], bbox_target)
            self.metric_sums["bbox_iou"] += float(iou[bbox_valid].sum().item())
            self.metric_counts["bbox_iou"] += float(bbox_valid.sum().item())

        waypoint_target = _tensor(examples, "expert_plan", device).float()
        waypoint_error = torch.linalg.vector_norm(
            output["_waypoint_pred"][..., :2] - waypoint_target[..., :2], dim=-1
        )
        valid_waypoints = target_valid * trajectory_mask
        self.metric_sums["waypoint_xy_ade"] += float(
            (waypoint_error * valid_waypoints).sum().item()
        )
        self.metric_counts["waypoint_xy_ade"] += float(valid_waypoints.sum().item())
        for sample_index in range(batch_size):
            valid_indices = torch.nonzero(valid_waypoints[sample_index] > 0.5, as_tuple=False)
            if valid_indices.numel() > 0:
                last_index = int(valid_indices[-1].item())
                self.metric_sums["waypoint_xy_fde"] += float(
                    waypoint_error[sample_index, last_index].item()
                )
                self.metric_counts["waypoint_xy_fde"] += 1.0

    def compute(self, accelerator) -> dict[str, float]:
        device = accelerator.device
        metrics: dict[str, float] = {}
        for key in sorted(self.metric_sums):
            pair = torch.tensor(
                [self.metric_sums[key], self.metric_counts[key]],
                device=device,
                dtype=torch.float64,
            )
            pair = accelerator.reduce(pair, reduction="sum")
            metrics[f"val_{key}"] = float((pair[0] / pair[1].clamp_min(1.0)).item())

        for name, confusion in self.confusions.items():
            tensor = torch.as_tensor(confusion, device=device, dtype=torch.float64)
            tensor = accelerator.reduce(tensor, reduction="sum")
            support = tensor.sum(dim=1)
            correct = tensor.diag()
            metrics[f"val_{name}_acc"] = float(
                correct.sum().div(tensor.sum().clamp_min(1.0)).item()
            )
            valid_classes = support > 0
            metrics[f"val_{name}_bacc"] = float(
                (correct[valid_classes] / support[valid_classes]).mean().item()
                if valid_classes.any()
                else 0.0
            )
        batch_sample = torch.tensor(
            [self.batches, self.samples], device=device, dtype=torch.float64
        )
        batch_sample = accelerator.reduce(batch_sample, reduction="sum")
        metrics["val_batches"] = float(batch_sample[0].item())
        metrics["val_samples"] = float(batch_sample[1].item())
        return metrics


@torch.inference_mode()
def evaluate_v3_5(
    model, loader, accelerator, *, max_batches: int | None = None
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    accumulator = V35ValidationAccumulator()
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        output = model(batch, return_predictions=True)
        accumulator.update(output, batch)
    metrics = accumulator.compute(accelerator)
    if was_training:
        model.train()
    return metrics
