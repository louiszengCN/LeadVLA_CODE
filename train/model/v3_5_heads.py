from __future__ import annotations

import torch
from torch import nn


class V35AuxiliaryHeads(nn.Module):
    LEGACY_SHARED_FUSION = "shared_all"
    RESIDUAL_SEMANTIC_FUSION = "residual_lateral_formation"
    NO_FUSION = "none"
    SUPPORTED_FUSION_MODES = {
        LEGACY_SHARED_FUSION,
        RESIDUAL_SEMANTIC_FUSION,
        NO_FUSION,
    }

    def __init__(
        self,
        hidden_size: int,
        auxiliary_hidden_size: int = 256,
        fusion_mode: str = LEGACY_SHARED_FUSION,
    ) -> None:
        super().__init__()
        hidden_size = int(hidden_size)
        auxiliary_hidden_size = int(auxiliary_hidden_size)
        self.fusion_mode = str(fusion_mode)
        if self.fusion_mode not in self.SUPPORTED_FUSION_MODES:
            raise ValueError(
                f"unsupported v3.5 fusion_mode={self.fusion_mode!r}; "
                f"expected one of {sorted(self.SUPPORTED_FUSION_MODES)}"
            )
        self.refer_encoder = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, auxiliary_hidden_size),
            nn.SiLU(),
        )
        self.formation_encoder = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, auxiliary_hidden_size),
            nn.SiLU(),
        )
        self.bbox_head = nn.Linear(auxiliary_hidden_size, 4)
        self.lateral_head = nn.Linear(auxiliary_hidden_size, 3)
        self.distance_head = nn.Linear(auxiliary_hidden_size, 3)
        self.observation_head = nn.Linear(auxiliary_hidden_size, 4)
        self.motion_head = nn.Linear(auxiliary_hidden_size, 3)
        self.formation_head = nn.Linear(auxiliary_hidden_size * 2, 3)

        if self.fusion_mode == self.LEGACY_SHARED_FUSION:
            fusion_input_size = auxiliary_hidden_size * 2 + 4 + 3 + 3 + 4 + 3 + 3
            self.action_fusion = self._build_fusion(
                fusion_input_size, auxiliary_hidden_size, hidden_size
            )
        elif self.fusion_mode == self.RESIDUAL_SEMANTIC_FUSION:
            self.residual_fusion = self._build_fusion(3 + 3, auxiliary_hidden_size, hidden_size)

    @staticmethod
    def _build_fusion(
        input_size: int, auxiliary_hidden_size: int, hidden_size: int
    ) -> nn.Sequential:
        fusion = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, auxiliary_hidden_size),
            nn.SiLU(),
            nn.Linear(auxiliary_hidden_size, hidden_size),
        )
        nn.init.zeros_(fusion[-1].weight)
        nn.init.zeros_(fusion[-1].bias)
        return fusion

    def forward(self, action_queries: torch.Tensor) -> dict[str, torch.Tensor]:
        if action_queries.ndim != 3:
            raise ValueError(f"action_queries must be [B,T,H], got {tuple(action_queries.shape)}")
        input_dtype = action_queries.dtype
        param_dtype = next(self.parameters()).dtype
        pooled = action_queries.mean(dim=1).to(dtype=param_dtype)
        refer_feature = self.refer_encoder(pooled)
        formation_feature = self.formation_encoder(pooled)

        bbox = torch.sigmoid(self.bbox_head(refer_feature))
        lateral_logits = self.lateral_head(refer_feature)
        distance_logits = self.distance_head(refer_feature)
        observation_logits = self.observation_head(refer_feature)
        motion_logits = self.motion_head(refer_feature)
        formation_logits = self.formation_head(
            torch.cat([refer_feature, formation_feature], dim=-1)
        )

        if self.fusion_mode == self.LEGACY_SHARED_FUSION:
            fusion_input = torch.cat(
                [
                    refer_feature,
                    formation_feature,
                    bbox,
                    lateral_logits.softmax(dim=-1),
                    distance_logits.softmax(dim=-1),
                    observation_logits.softmax(dim=-1),
                    motion_logits.softmax(dim=-1),
                    formation_logits.softmax(dim=-1),
                ],
                dim=-1,
            )
            fusion_delta = self.action_fusion(fusion_input)
            fused_queries = action_queries + fusion_delta.to(dtype=input_dtype).unsqueeze(1)
            scale_action_queries = fused_queries
            residual_action_queries = fused_queries
        elif self.fusion_mode == self.RESIDUAL_SEMANTIC_FUSION:
            fusion_input = torch.cat(
                [
                    lateral_logits.softmax(dim=-1),
                    formation_logits.softmax(dim=-1),
                ],
                dim=-1,
            )
            fusion_delta = self.residual_fusion(fusion_input)
            scale_action_queries = action_queries
            residual_action_queries = action_queries + fusion_delta.to(dtype=input_dtype).unsqueeze(
                1
            )
        else:
            fusion_input = action_queries.new_zeros((action_queries.shape[0], 0)).float()
            fusion_delta = action_queries.new_zeros(
                (action_queries.shape[0], action_queries.shape[-1])
            ).float()
            scale_action_queries = action_queries
            residual_action_queries = action_queries
        return {
            "target_bbox_pred": bbox.float(),
            "target_lateral_logits": lateral_logits.float(),
            "target_distance_logits": distance_logits.float(),
            "target_observation_logits": observation_logits.float(),
            "target_motion_logits": motion_logits.float(),
            "formation_state_logits": formation_logits.float(),
            "refer_feature": refer_feature,
            "formation_feature": formation_feature,
            "fusion_input": fusion_input.float(),
            "residual_fusion_delta": fusion_delta.float(),
            "scale_action_queries": scale_action_queries,
            "residual_action_queries": residual_action_queries,
            "action_fusion_delta": fusion_delta.float(),
            "fused_action_queries": residual_action_queries,
        }
