from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class PolicyAction:
    waypoints_local: np.ndarray
    scale: float
    scale_profile: np.ndarray
    latency_ms: float
    predictions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        waypoints = np.asarray(self.waypoints_local, dtype=np.float32)
        profile = np.asarray(self.scale_profile, dtype=np.float32)
        if waypoints.ndim != 2 or waypoints.shape[1] != 3 or not len(waypoints):
            raise ValueError("waypoints_local must have shape [H, 3]")
        if profile.shape != (len(waypoints),):
            raise ValueError("scale_profile must have shape [H]")
        if not np.isfinite(waypoints).all() or not np.isfinite(profile).all():
            raise ValueError("policy action contains non-finite values")
        if not np.isfinite(self.scale) or not 0.0 <= float(self.scale) <= 1.0:
            raise ValueError("scale must be finite and in [0, 1]")
        if not np.isfinite(self.latency_ms) or self.latency_ms < 0.0:
            raise ValueError("latency_ms must be finite and non-negative")
        object.__setattr__(self, "waypoints_local", waypoints)
        object.__setattr__(self, "scale_profile", profile)


class PolicyAdapter(Protocol):
    @property
    def policy_id(self) -> str: ...

    def reset(self) -> None: ...

    def predict(self, sample: dict[str, Any]) -> PolicyAction: ...

    def close(self) -> None: ...
