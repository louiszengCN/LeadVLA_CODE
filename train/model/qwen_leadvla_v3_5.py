from __future__ import annotations

from typing import Any

import numpy as np
import torch

from starVLA.model.tools import FRAMEWORK_REGISTRY

from train.data.v3_5_contract import (
    DISTANCE_CLASSES,
    FORMATION_CLASSES,
    LATERAL_CLASSES,
    MOTION_CLASSES,
    OBSERVATION_CLASSES,
)

from .losses import compute_v3_losses
from .qwen_leadvla_v3 import QwenLeadVLAv3, _stack, cot_from_scale
from .v3_5_heads import V35AuxiliaryHeads
from .v3_5_losses import compute_v3_5_auxiliary_losses


def _stack_long(examples: list[dict], key: str, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(
        np.stack([example[key] for example in examples]), device=device, dtype=torch.long
    )


def _masked_accuracy(
    logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    correct = (logits.argmax(dim=-1) == target.long()).float()
    mask = mask.float().reshape(-1)
    return (correct * mask).sum() / mask.sum().clamp_min(1.0)


@FRAMEWORK_REGISTRY.register("QwenLeadVLA_v3_5")
class QwenLeadVLAv35(QwenLeadVLAv3):
    def __init__(self, config: Any = None, **kwargs) -> None:
        super().__init__(config=config, **kwargs)
        if self.action_mode != self.PATH_PACE_RESIDUAL:
            raise ValueError("QwenLeadVLA_v3_5 requires path_pace_residual action mode")
        v35_cfg = self.config.framework.get("v3_5", {})
        hidden_size = int(self.qwen_vl_interface.model.config.hidden_size)
        auxiliary_hidden_size = int(v35_cfg.get("auxiliary_hidden_dim", 256))
        self.fusion_mode = str(v35_cfg.get("fusion_mode", V35AuxiliaryHeads.LEGACY_SHARED_FUSION))
        self.auxiliary_heads = V35AuxiliaryHeads(
            hidden_size,
            auxiliary_hidden_size,
            fusion_mode=self.fusion_mode,
        )
        self.auxiliary_loss_weights = dict(v35_cfg.get("loss_weights", {}))
        self.auxiliary_loss_scale = float(v35_cfg.get("auxiliary_loss_scale", 1.0))

    def _predict_v3_5(self, qwen_inputs: dict) -> dict[str, torch.Tensor]:
        outputs = self.qwen_vl_interface(
            **qwen_inputs,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        action_queries = self._gather_action_token_embeddings(
            outputs.hidden_states[-1],
            qwen_inputs["input_ids"],
            action_token_id=self.action_token_id,
        )
        with torch.autocast(device_type="cuda", enabled=False):
            auxiliary = self.auxiliary_heads(action_queries)
            scale_queries = auxiliary["scale_action_queries"]
            residual_queries = auxiliary["residual_action_queries"]
            scale_dtype = next(self.scale_head.parameters()).dtype
            residual_dtype = next(self.action_model.parameters()).dtype
            scale_pred = (
                torch.sigmoid(self.scale_head(scale_queries.mean(dim=1).to(dtype=scale_dtype)))
                .squeeze(-1)
                .float()
            )
            residual_raw = self.action_model.predict_action(
                residual_queries.to(dtype=residual_dtype)
            ).float()
            if self.residual_limits is None:
                residual_pred = residual_raw
            else:
                residual_pred = torch.tanh(residual_raw) * self.residual_limits.float()
        auxiliary["scale_pred"] = scale_pred
        auxiliary["residual_pred"] = residual_pred
        return auxiliary

    @staticmethod
    def _auxiliary_targets(examples: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "target_bbox": _stack(examples, "target_bbox", device),
            "bbox_valid_mask": _stack(examples, "bbox_valid_mask", device).reshape(-1),
            "target_lateral_gt": _stack_long(examples, "target_lateral_gt", device).reshape(-1),
            "target_distance_relation_gt": _stack_long(
                examples, "target_distance_relation_gt", device
            ).reshape(-1),
            "spatial_valid_mask": _stack(examples, "spatial_valid_mask", device).reshape(-1),
            "target_observation_gt": _stack_long(examples, "target_observation_gt", device).reshape(
                -1
            ),
            "observation_valid_mask": _stack(examples, "observation_valid_mask", device).reshape(
                -1
            ),
            "target_motion_gt": _stack_long(examples, "target_motion_gt", device).reshape(-1),
            "motion_valid_mask": _stack(examples, "motion_valid_mask", device).reshape(-1),
            "formation_state_gt": _stack_long(examples, "formation_state_gt", device).reshape(-1),
            "formation_valid_mask": _stack(examples, "formation_valid_mask", device).reshape(-1),
        }

    def forward(self, examples: list[dict] | None = None, **kwargs) -> dict[str, torch.Tensor]:
        return_predictions = bool(kwargs.pop("return_predictions", False))
        if kwargs:
            raise TypeError(f"unexpected forward arguments: {sorted(kwargs)}")
        if not examples:
            raise ValueError("examples cannot be empty")
        qwen_inputs, _ = self._build_inputs(examples, resize=False)
        predictions = self._predict_v3_5(qwen_inputs)
        scale_pred = predictions["scale_pred"]
        residual_pred = predictions["residual_pred"]
        composed = self._compose(examples, scale_pred, residual_pred)
        device = scale_pred.device

        action_losses = compute_v3_losses(
            waypoint_pred=composed["waypoint"],
            waypoint_target=_stack(examples, "expert_plan", device),
            scale_pred=scale_pred,
            scale_target=_stack(examples, "scale_target", device).reshape(-1),
            residual_pred=residual_pred,
            residual_target=_stack(examples, "residual_gt", device),
            target_valid_mask=_stack(examples, "target_valid_mask", device),
            trajectory_loss_mask=_stack(examples, "trajectory_loss_mask", device).reshape(-1),
            reaction_loss_mask=_stack(examples, "reaction_loss_mask", device).reshape(-1),
            weights=self.loss_weights,
        )
        targets = self._auxiliary_targets(examples, device)
        auxiliary_losses = compute_v3_5_auxiliary_losses(
            predictions=predictions,
            targets=targets,
            weights=self.auxiliary_loss_weights,
        )
        total_loss = (
            action_losses["action_loss"]
            + self.auxiliary_loss_scale * auxiliary_losses["auxiliary_loss"]
        )
        losses = {**action_losses, **auxiliary_losses, "total_loss": total_loss}

        with torch.no_grad():
            losses["lateral_acc"] = _masked_accuracy(
                predictions["target_lateral_logits"],
                targets["target_lateral_gt"],
                targets["spatial_valid_mask"],
            )
            losses["distance_acc"] = _masked_accuracy(
                predictions["target_distance_logits"],
                targets["target_distance_relation_gt"],
                targets["spatial_valid_mask"],
            )
            losses["observation_acc"] = _masked_accuracy(
                predictions["target_observation_logits"],
                targets["target_observation_gt"],
                targets["observation_valid_mask"],
            )
            losses["motion_acc"] = _masked_accuracy(
                predictions["target_motion_logits"],
                targets["target_motion_gt"],
                targets["motion_valid_mask"],
            )
            losses["formation_acc"] = _masked_accuracy(
                predictions["formation_state_logits"],
                targets["formation_state_gt"],
                targets["formation_valid_mask"],
            )
            reaction_mask = _stack(examples, "reaction_loss_mask", device).reshape(-1)
            scale_target = _stack(examples, "scale_target", device).reshape(-1)
            losses["scale_mae"] = (
                (scale_pred - scale_target).abs() * reaction_mask
            ).sum() / reaction_mask.sum().clamp_min(1.0)
            action_query_norm = torch.linalg.vector_norm(
                predictions["scale_action_queries"].float(), dim=-1
            ).mean()
            residual_fusion_delta_norm = torch.linalg.vector_norm(
                predictions["residual_fusion_delta"], dim=-1
            ).mean()
            residual_xy_norm = torch.linalg.vector_norm(residual_pred[..., :2], dim=-1).mean()
            path_xy_norm = torch.linalg.vector_norm(
                composed["scaled_reference"][..., :2], dim=-1
            ).mean()
            losses["scale_pred_mean"] = scale_pred.mean()
            losses["residual_xy_norm"] = residual_xy_norm
            losses["residual_path_ratio"] = residual_xy_norm / path_xy_norm.clamp_min(1e-6)
            losses["residual_fusion_delta_norm"] = residual_fusion_delta_norm
            losses["action_query_norm"] = action_query_norm
            losses["residual_fusion_query_ratio"] = (
                residual_fusion_delta_norm / action_query_norm.clamp_min(1e-6)
            )
        if return_predictions:
            losses.update(
                {
                    "_waypoint_pred": composed["waypoint"],
                    "_scale_pred": scale_pred,
                    "_target_bbox_pred": predictions["target_bbox_pred"],
                    "_target_lateral_logits": predictions["target_lateral_logits"],
                    "_target_distance_logits": predictions["target_distance_logits"],
                    "_target_observation_logits": predictions["target_observation_logits"],
                    "_target_motion_logits": predictions["target_motion_logits"],
                    "_formation_state_logits": predictions["formation_state_logits"],
                }
            )
        return losses

    @torch.inference_mode()
    def predict_action(self, examples: list[dict] | dict | None = None, **kwargs) -> dict:
        del kwargs
        if isinstance(examples, dict):
            examples = [examples]
        if not examples:
            raise ValueError("examples cannot be empty")
        start = self._sync_time()
        qwen_inputs, _ = self._build_inputs(examples, resize=True)
        built = self._sync_time()
        predictions = self._predict_v3_5(qwen_inputs)
        encoded = self._sync_time()
        scale_pred = predictions["scale_pred"]
        residual_pred = predictions["residual_pred"]
        composed = self._compose(examples, scale_pred, residual_pred)
        finished = self._sync_time()

        def probabilities(key: str) -> np.ndarray:
            return predictions[key].softmax(dim=-1).detach().cpu().numpy()

        def labels(values: np.ndarray, classes: tuple[str, ...]) -> list[str]:
            return [classes[int(index)] for index in values.argmax(axis=-1)]

        lateral_probs = probabilities("target_lateral_logits")
        distance_probs = probabilities("target_distance_logits")
        observation_probs = probabilities("target_observation_logits")
        motion_probs = probabilities("target_motion_logits")
        formation_probs = probabilities("formation_state_logits")
        scale_np = scale_pred.detach().cpu().numpy()
        waypoint_np = composed["waypoint"].detach().cpu().numpy()
        phrases = [
            cot_from_scale(float(value), self.stop_scale_max, self.slow_scale_max)
            for value in scale_np
        ]
        return {
            "normalized_actions": waypoint_np,
            "actions": waypoint_np,
            "waypoint_pred": waypoint_np,
            "scale_pred": scale_np,
            "scale_profile_pred": composed["scale_profile"].detach().cpu().numpy(),
            "scaled_reference": composed["scaled_reference"].detach().cpu().numpy(),
            "residual_pred": residual_pred.detach().cpu().numpy(),
            "cot_phrase_derived": phrases,
            "target_id_pred": phrases,
            "target_bbox": predictions["target_bbox_pred"].detach().cpu().numpy(),
            "target_lateral_probs": lateral_probs,
            "target_lateral": labels(lateral_probs, LATERAL_CLASSES),
            "target_distance_probs": distance_probs,
            "target_distance": labels(distance_probs, DISTANCE_CLASSES),
            "target_observation_probs": observation_probs,
            "target_observation": labels(observation_probs, OBSERVATION_CLASSES),
            "target_motion_probs": motion_probs,
            "target_motion": labels(motion_probs, MOTION_CLASSES),
            "formation_state_probs": formation_probs,
            "formation_state": labels(formation_probs, FORMATION_CLASSES),
            "fusion_mode": self.fusion_mode,
            "residual_fusion_delta_norm": torch.linalg.vector_norm(
                predictions["residual_fusion_delta"], dim=-1
            )
            .detach()
            .cpu()
            .numpy(),
            "timing": {
                "input_build_ms": (built - start) * 1000.0,
                "vlm_and_heads_ms": (encoded - built) * 1000.0,
                "path_composer_ms": (finished - encoded) * 1000.0,
                "total_inference_ms": (finished - start) * 1000.0,
            },
        }
