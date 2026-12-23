from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from torch import nn

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.VLM4A.QwenOFT import Qwenvl_OFT
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils.trainer_tools import resize_images

from .losses import compute_direct_trajectory_losses, compute_v3_losses
from .path_composer import ArcLengthPathComposer, ComposerConfig


def _stack(examples: list[dict], key: str, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(
        np.stack([example[key] for example in examples]), device=device, dtype=torch.float32
    )


def cot_from_scale(scale: float, stop_max: float = 0.15, slow_max: float = 0.75) -> str:
    if scale <= stop_max:
        return "stop and wait"
    if scale < slow_max:
        return "slow down"
    return "keep leading"


@FRAMEWORK_REGISTRY.register("QwenLeadVLA_v3")
class QwenLeadVLAv3(Qwenvl_OFT):
    PATH_PACE_RESIDUAL = "path_pace_residual"
    DIRECT_TRAJECTORY = "direct_trajectory"
    SUPPORTED_ACTION_MODES = {PATH_PACE_RESIDUAL, DIRECT_TRAJECTORY}

    def __init__(self, config: Any = None, **kwargs) -> None:
        super().__init__(config=config, **kwargs)
        v3_cfg = self.config.framework.get("v3", {})
        self.action_mode = str(v3_cfg.get("action_mode", self.PATH_PACE_RESIDUAL))
        if self.action_mode not in self.SUPPORTED_ACTION_MODES:
            raise ValueError(
                f"unsupported v3 action_mode={self.action_mode!r}; "
                f"expected one of {sorted(self.SUPPORTED_ACTION_MODES)}"
            )
        self.loss_weights = dict(v3_cfg.get("loss_weights", {}))
        self.stop_scale_max = float(v3_cfg.get("stop_scale_max", 0.15))
        self.slow_scale_max = float(v3_cfg.get("slow_scale_max", 0.75))
        nn.init.zeros_(self.action_model.model.fc2.weight)
        nn.init.zeros_(self.action_model.model.fc2.bias)
        if self.action_mode == self.DIRECT_TRAJECTORY:
            return

        hidden_size = int(self.qwen_vl_interface.model.config.hidden_size)
        scale_hidden = int(v3_cfg.get("scale_hidden_dim", max(256, hidden_size // 4)))
        self.scale_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, scale_hidden),
            nn.SiLU(),
            nn.Linear(scale_hidden, 1),
        )
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.zeros_(self.scale_head[-1].bias)

        composer_cfg = v3_cfg.get("composer", {})
        self.path_composer = ArcLengthPathComposer(
            ComposerConfig(
                horizon=self.action_horizon,
                nominal_speed_mps=float(composer_cfg.get("nominal_speed_mps", 0.75)),
                trajectory_dt=float(composer_cfg.get("trajectory_dt", 0.2)),
                acceleration_mps2=float(composer_cfg.get("acceleration_mps2", 0.5)),
                deceleration_mps2=float(composer_cfg.get("deceleration_mps2", 0.6)),
                prepend_robot_origin=bool(composer_cfg.get("prepend_robot_origin", True)),
            )
        )
        limits = v3_cfg.get("residual_limits", None)
        if limits is None:
            self.residual_limits = None
        else:
            limit_tensor = torch.as_tensor(list(limits), dtype=torch.float32).reshape(1, 1, 3)
            self.register_buffer("residual_limits", limit_tensor, persistent=True)

    @property
    def residual_model(self):
        return self.action_model

    def _build_inputs(self, examples: list[dict], *, resize: bool) -> tuple[dict, list]:
        images = [to_pil_preserve(example["image"]) for example in examples]
        if resize:
            image_size = getattr(self.config.datasets.vla_data, "obs_image_size", None)
            if image_size:
                if isinstance(image_size, int):
                    image_size = (image_size, image_size)
                images = resize_images(images, target_size=image_size)
        action_tokens = self.action_token * self.chunk_len
        suffix = f" Action queries: <action>{action_tokens}<action>."
        instructions = [str(example["lang"]) + suffix for example in examples]
        return self.qwen_vl_interface.build_qwenvl_inputs(
            images=images, instructions=instructions
        ), images

    def _encode_action_queries(self, qwen_inputs: dict) -> torch.Tensor:
        outputs = self.qwen_vl_interface(
            **qwen_inputs,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        return self._gather_action_token_embeddings(
            outputs.hidden_states[-1],
            qwen_inputs["input_ids"],
            action_token_id=self.action_token_id,
        )

    def _predict_heads(self, qwen_inputs: dict) -> tuple[torch.Tensor, torch.Tensor]:
        if self.action_mode != self.PATH_PACE_RESIDUAL:
            raise RuntimeError("scale/residual heads are unavailable in direct trajectory mode")
        action_queries = self._encode_action_queries(qwen_inputs)
        with torch.autocast(device_type="cuda", enabled=False):
            scale_dtype = next(self.scale_head.parameters()).dtype
            residual_dtype = next(self.action_model.parameters()).dtype
            scale_queries = action_queries.mean(dim=1).to(dtype=scale_dtype)
            residual_queries = action_queries.to(dtype=residual_dtype)
            scale_pred = torch.sigmoid(self.scale_head(scale_queries)).squeeze(-1).float()
            residual_raw = self.action_model.predict_action(residual_queries).float()
            if self.residual_limits is None:
                residual_pred = residual_raw
            else:
                residual_pred = torch.tanh(residual_raw) * self.residual_limits.float()
        return scale_pred, residual_pred

    def _predict_direct_trajectory(self, qwen_inputs: dict) -> torch.Tensor:
        if self.action_mode != self.DIRECT_TRAJECTORY:
            raise RuntimeError("direct trajectory head is unavailable in path/pace/residual mode")
        action_queries = self._encode_action_queries(qwen_inputs)
        with torch.autocast(device_type="cuda", enabled=False):
            action_dtype = next(self.action_model.parameters()).dtype
            return self.action_model.predict_action(action_queries.to(dtype=action_dtype)).float()

    def _compose(self, examples: list[dict], scale_pred: torch.Tensor, residual_pred: torch.Tensor):
        device = scale_pred.device
        path_reference = _stack(examples, "path_reference", device)
        path_progress = _stack(examples, "path_progress", device)
        path_origin = _stack(examples, "path_origin", device)
        scale_executed = _stack(examples, "scale_executed", device).reshape(-1)
        reaction_mask = _stack(examples, "reaction_loss_mask", device).reshape(-1)
        effective_scale = torch.where(reaction_mask > 0.5, scale_pred, torch.ones_like(scale_pred))
        result = self.path_composer(
            path_reference,
            path_progress,
            effective_scale,
            scale_executed,
            residual_pred,
            path_origin=path_origin,
        )
        result["scale_pred"] = scale_pred
        result["effective_scale"] = effective_scale
        return result

    def forward(self, examples: list[dict] | None = None, **kwargs) -> dict[str, torch.Tensor]:
        return_predictions = bool(kwargs.pop("return_predictions", False))
        if kwargs:
            raise TypeError(f"unexpected forward arguments: {sorted(kwargs)}")
        if not examples:
            raise ValueError("examples cannot be empty")
        qwen_inputs, _ = self._build_inputs(examples, resize=False)
        if self.action_mode == self.DIRECT_TRAJECTORY:
            waypoint_pred = self._predict_direct_trajectory(qwen_inputs)
            device = waypoint_pred.device
            losses = compute_direct_trajectory_losses(
                waypoint_pred=waypoint_pred,
                waypoint_target=_stack(examples, "expert_plan", device),
                target_valid_mask=_stack(examples, "target_valid_mask", device),
                trajectory_loss_mask=_stack(examples, "trajectory_loss_mask", device).reshape(-1),
                weights=self.loss_weights,
            )
            if return_predictions:
                losses["_waypoint_pred"] = waypoint_pred
            return losses

        scale_pred, residual_pred = self._predict_heads(qwen_inputs)
        composed = self._compose(examples, scale_pred, residual_pred)
        device = scale_pred.device
        losses = compute_v3_losses(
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
        with torch.no_grad():
            reaction_mask = _stack(examples, "reaction_loss_mask", device).reshape(-1)
            scale_target = _stack(examples, "scale_target", device).reshape(-1)
            scale_mae = (
                (scale_pred - scale_target).abs() * reaction_mask
            ).sum() / reaction_mask.sum().clamp_min(1.0)
            residual_xy_norm = torch.linalg.vector_norm(residual_pred[..., :2], dim=-1).mean()
            path_xy_norm = torch.linalg.vector_norm(
                composed["scaled_reference"][..., :2], dim=-1
            ).mean()
            losses["scale_mae"] = scale_mae.detach()
            losses["scale_pred_mean"] = scale_pred.mean().detach()
            losses["residual_xy_norm"] = residual_xy_norm.detach()
            losses["residual_path_ratio"] = (
                residual_xy_norm / path_xy_norm.clamp_min(1e-6)
            ).detach()
        if return_predictions:
            losses.update(
                {
                    "_waypoint_pred": composed["waypoint"],
                    "_scale_pred": scale_pred,
                }
            )
        return losses

    @staticmethod
    def _sync_time() -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    @torch.inference_mode()
    def predict_action(self, examples: list[dict] | dict | None = None, **kwargs) -> dict:
        del kwargs
        if isinstance(examples, dict):
            examples = [examples]
        if not examples:
            raise ValueError("examples cannot be empty")
        start = time.perf_counter()
        qwen_inputs, _ = self._build_inputs(examples, resize=True)
        built = self._sync_time()
        if self.action_mode == self.DIRECT_TRAJECTORY:
            waypoint_pred = self._predict_direct_trajectory(qwen_inputs)
            finished = self._sync_time()
            waypoint_np = waypoint_pred.detach().cpu().numpy()
            return {
                "normalized_actions": waypoint_np,
                "actions": waypoint_np,
                "waypoint_pred": waypoint_np,
                "action_mode": self.action_mode,
                "timing": {
                    "input_build_ms": (built - start) * 1000.0,
                    "vlm_and_heads_ms": (finished - built) * 1000.0,
                    "path_composer_ms": 0.0,
                    "total_inference_ms": (finished - start) * 1000.0,
                },
            }

        scale_pred, residual_pred = self._predict_heads(qwen_inputs)
        encoded = self._sync_time()
        composed = self._compose(examples, scale_pred, residual_pred)
        finished = self._sync_time()
        scale_np = scale_pred.detach().cpu().numpy()
        residual_np = residual_pred.detach().cpu().numpy()
        waypoint_np = composed["waypoint"].detach().cpu().numpy()
        profile_np = composed["scale_profile"].detach().cpu().numpy()
        reference_np = composed["scaled_reference"].detach().cpu().numpy()
        phrases = [
            cot_from_scale(float(value), self.stop_scale_max, self.slow_scale_max)
            for value in scale_np
        ]
        return {
            "normalized_actions": waypoint_np,
            "actions": waypoint_np,
            "waypoint_pred": waypoint_np,
            "scale_pred": scale_np,
            "scale_profile_pred": profile_np,
            "scaled_reference": reference_np,
            "residual_pred": residual_np,
            "cot_phrase_derived": phrases,
            "target_id_pred": phrases,
            "action_mode": self.action_mode,
            "timing": {
                "input_build_ms": (built - start) * 1000.0,
                "vlm_and_heads_ms": (encoded - built) * 1000.0,
                "path_composer_ms": (finished - encoded) * 1000.0,
                "total_inference_ms": (finished - start) * 1000.0,
            },
        }
