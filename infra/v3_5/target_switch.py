from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TargetSwitchConfig:
    enabled: bool
    requested_target_slot: str
    progress_fraction: float
    confirmation_s: float
    max_delay_m: float
    max_gap_error_m: float
    max_bearing_error_deg: float

    @classmethod
    def from_dict(cls, value: dict) -> "TargetSwitchConfig":
        config = cls(
            enabled=bool(value.get("enabled", False)),
            requested_target_slot=str(value.get("requested_target_slot", "B")).upper(),
            progress_fraction=float(value.get("progress_fraction", 0.45)),
            confirmation_s=float(value.get("confirmation_s", 0.5)),
            max_delay_m=float(value.get("max_delay_m", 8.0)),
            max_gap_error_m=float(value.get("max_gap_error_m", 1.2)),
            max_bearing_error_deg=float(value.get("max_bearing_error_deg", 12.0)),
        )
        if config.requested_target_slot not in {"A", "B"}:
            raise ValueError("requested target slot must be A or B")
        if not 0.0 < config.progress_fraction < 1.0:
            raise ValueError("target switch progress fraction must be in (0,1)")
        if (
            min(
                config.confirmation_s,
                config.max_delay_m,
                config.max_gap_error_m,
                config.max_bearing_error_deg,
            )
            <= 0.0
        ):
            raise ValueError("target switch gate limits must be positive")
        return config


class TargetSwitchController:
    def __init__(
        self,
        config: TargetSwitchConfig,
        *,
        initial_target_slot: str,
        start_progress_m: float,
        end_progress_m: float,
        dt: float,
    ):
        self.config = config
        self.initial_target_slot = str(initial_target_slot).upper()
        if self.initial_target_slot not in {"A", "B"}:
            raise ValueError("initial target slot must be A or B")
        if config.enabled and config.requested_target_slot == self.initial_target_slot:
            raise ValueError("dynamic target switch must change target identity")
        if end_progress_m <= start_progress_m:
            raise ValueError("target switch requires positive route progress")
        self.trigger_progress_m = float(start_progress_m) + config.progress_fraction * (
            float(end_progress_m) - float(start_progress_m)
        )
        self.deadline_progress_m = self.trigger_progress_m + config.max_delay_m
        self.dt = float(dt)
        self.confirmation_duration_s = 0.0
        self.committed = False
        self.committed_progress_m = None
        self.gate_state = "waiting_progress" if config.enabled else "disabled"

    def step(
        self,
        *,
        progress_m: float,
        new_target_visible: bool,
        new_target_gap_error_m: float,
        new_target_bearing_error_deg: float,
        observer_clear: bool,
        detour_clear: bool,
    ) -> dict:
        if not self.config.enabled:
            return self._result(False)
        if self.committed:
            self.gate_state = "committed"
            return self._result(False)
        progress = float(progress_m)
        if progress < self.trigger_progress_m:
            self.gate_state = "waiting_progress"
            return self._result(False)
        if progress > self.deadline_progress_m:
            raise RuntimeError("target switch qualification window expired")
        gate_valid = (
            bool(new_target_visible)
            and abs(float(new_target_gap_error_m)) <= self.config.max_gap_error_m
            and abs(float(new_target_bearing_error_deg)) <= self.config.max_bearing_error_deg
            and bool(observer_clear)
            and bool(detour_clear)
        )
        if not gate_valid:
            self.confirmation_duration_s = 0.0
            self.gate_state = "waiting_gate"
            return self._result(False)
        self.confirmation_duration_s += self.dt
        self.gate_state = "confirming"
        if self.confirmation_duration_s + 1e-9 < self.config.confirmation_s:
            return self._result(False)
        self.committed = True
        self.committed_progress_m = progress
        self.gate_state = "committed"
        return self._result(True)

    def _result(self, event: bool) -> dict:
        return {
            "instruction_switch_event": bool(event),
            "target_switch_gate_state": self.gate_state,
            "target_switch_progress_m": self.committed_progress_m,
            "target_switch_trigger_progress_m": self.trigger_progress_m,
            "target_switch_confirmation_s": self.confirmation_duration_s,
        }
