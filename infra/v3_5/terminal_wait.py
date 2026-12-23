from __future__ import annotations


def reasonable_terminal_distance_range(
    instructed_range_m: list[float] | tuple[float, float],
    *,
    slack_m: float = 0.75,
    minimum_m: float = 0.8,
    maximum_m: float = 4.0,
) -> tuple[float, float]:
    if len(instructed_range_m) != 2:
        raise ValueError("terminal distance range must contain two values")
    lower, upper = (float(value) for value in instructed_range_m)
    slack = float(slack_m)
    minimum = float(minimum_m)
    maximum = float(maximum_m)
    if lower > upper or slack < 0.0 or minimum > maximum:
        raise ValueError("invalid terminal reasonable-distance contract")
    result = (max(minimum, lower - slack), min(maximum, upper + slack))
    if result[0] > result[1]:
        raise ValueError("terminal reasonable-distance range is empty")
    return result


class TerminalWaitController:
    def __init__(self, timeout_s: float = 3.0) -> None:
        self.timeout_s = float(timeout_s)
        if self.timeout_s <= 0.0:
            raise ValueError("terminal wait timeout must be positive")
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.elapsed_s = 0.0

    def observe_robot_arrival(self, robot_arrived: bool) -> bool:
        if robot_arrived:
            self.active = True
        return bool(self.active)

    def step(
        self,
        *,
        robot_arrived: bool,
        contract_satisfied: bool,
        dt: float,
    ) -> str | None:
        self.observe_robot_arrival(robot_arrived)
        if not self.active or contract_satisfied:
            return None
        self.elapsed_s += float(dt)
        if self.elapsed_s >= self.timeout_s:
            return "terminal_sync_timeout"
        return None

    def snapshot(self) -> dict[str, float | bool]:
        return {
            "active": bool(self.active),
            "elapsed_s": float(self.elapsed_s),
            "timeout_s": float(self.timeout_s),
        }
