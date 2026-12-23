from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


def person_b_is_steady_active_target(
    *,
    active_target_slot: str,
    switch_committed: bool,
) -> bool:
    return str(active_target_slot).upper() == "B" and not bool(switch_committed)


@dataclass(frozen=True)
class Referent:
    role: str
    blueprint_id: str
    description_index: int
    description: str


def load_referents(config: dict, infra_root: Path) -> tuple[Referent, Referent]:
    settings = config["multiperson"]
    catalog_path = Path(settings["actor_catalog"])
    if not catalog_path.is_absolute():
        catalog_path = infra_root / catalog_path
    catalog = json.loads(catalog_path.read_text())
    actors = {actor["blueprint_id"]: actor["annotation"] for actor in catalog["actors"]}

    def resolve(role: str) -> Referent:
        entry = settings[role]
        blueprint_id = str(entry["blueprint_id"])
        if blueprint_id not in actors:
            raise ValueError(f"{role} actor is absent from catalog: {blueprint_id}")
        index = int(entry["description_index"])
        descriptions = actors[blueprint_id]["descriptions"]
        if not 0 <= index < len(descriptions):
            raise ValueError(f"{role} description index is out of range: {index}")
        return Referent(role, blueprint_id, index, str(descriptions[index]))

    target = resolve("target")
    distractor = resolve("distractor")
    if target.blueprint_id == distractor.blueprint_id:
        raise ValueError("target and distractor must use different actors")
    return target, distractor


def referent_prompt(
    description: str,
    distance_class: str,
    formation_class: str,
    *,
    setup_required: bool = True,
) -> str:
    formation_text = {
        "center": "in the center",
        "left": "on the left side",
        "right": "on the right side",
        "side": "on the side",
    }.get(formation_class, f"in the {formation_class} formation")
    action = "Set up and lead" if setup_required else "Lead"
    return f"{action} {description} at {distance_class} distance {formation_text}."


@dataclass(frozen=True)
class AvoidanceConfig:
    comfort_distance_m: float
    hard_distance_m: float
    influence_distance_m: float
    pedestrian_strength: float
    robot_strength: float
    decay_m: float
    max_repulsion_mps: float
    max_speed_mps: float
    acceleration_mps2: float

    @classmethod
    def from_dict(cls, value: dict) -> "AvoidanceConfig":
        return cls(**{field: float(value[field]) for field in cls.__dataclass_fields__})


class SocialAvoidanceController:
    def __init__(self, config: AvoidanceConfig):
        self.config = config
        self.velocity_by_role: dict[str, np.ndarray] = {}

    def _repulsion(
        self,
        position: np.ndarray,
        obstacle: np.ndarray,
        strength: float,
    ) -> tuple[np.ndarray, float]:
        delta = position - obstacle
        distance = float(np.linalg.norm(delta))
        if distance >= self.config.influence_distance_m:
            return np.zeros(2, dtype=np.float64), distance
        if distance <= 1e-6:
            direction = np.asarray([0.0, 1.0], dtype=np.float64)
        else:
            direction = delta / distance
        magnitude = strength * math.exp(
            (self.config.comfort_distance_m - distance) / max(self.config.decay_m, 1e-3)
        )
        if distance < self.config.hard_distance_m:
            magnitude += (
                strength
                * (self.config.hard_distance_m - distance)
                / max(self.config.hard_distance_m, 1e-3)
            )
        return direction * magnitude, distance

    def step(
        self,
        agents: list[dict],
        robot_position: np.ndarray,
        dt: float,
    ) -> dict[str, dict]:
        result = {}
        positions = {
            str(agent["role"]): np.asarray(agent["position"], dtype=np.float64) for agent in agents
        }
        for agent in agents:
            role = str(agent["role"])
            ignored_roles = {str(value) for value in agent.get("ignore_roles", ())}
            position = positions[role]
            goal = np.asarray(agent["goal"], dtype=np.float64)
            desired_speed = max(0.0, float(agent["desired_speed"]))
            goal_delta = goal - position
            goal_distance = float(np.linalg.norm(goal_delta))
            desired = (
                goal_delta / goal_distance * desired_speed
                if goal_distance > 1e-6 and desired_speed > 1e-6
                else np.zeros(2, dtype=np.float64)
            )
            min_distance = float("inf")
            repulsion = np.zeros(2, dtype=np.float64)
            for other_role, other_position in positions.items():
                if other_role == role or other_role in ignored_roles:
                    continue
                force, distance = self._repulsion(
                    position,
                    other_position,
                    self.config.pedestrian_strength,
                )
                repulsion += force
                min_distance = min(min_distance, distance)
            if bool(agent.get("avoid_robot", True)):
                robot_force, robot_distance = self._repulsion(
                    position,
                    np.asarray(robot_position, dtype=np.float64),
                    self.config.robot_strength,
                )
                repulsion += robot_force
                min_distance = min(min_distance, robot_distance)
            repulsion_norm = float(np.linalg.norm(repulsion))
            if repulsion_norm > self.config.max_repulsion_mps:
                repulsion *= self.config.max_repulsion_mps / repulsion_norm

            raw = np.zeros(2, dtype=np.float64) if desired_speed <= 1e-6 else desired + repulsion
            raw_speed = float(np.linalg.norm(raw))
            if raw_speed > self.config.max_speed_mps:
                raw *= self.config.max_speed_mps / raw_speed
            previous = self.velocity_by_role.get(role, np.zeros(2, dtype=np.float64))
            delta = raw - previous
            max_delta = self.config.acceleration_mps2 * float(dt)
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm > max_delta > 0.0:
                delta *= max_delta / delta_norm
            velocity = previous + delta
            if desired_speed <= 1e-6:
                velocity[:] = 0.0
            self.velocity_by_role[role] = velocity
            result[role] = {
                "velocity": velocity.copy(),
                "desired_velocity": desired,
                "repulsion_velocity": repulsion,
                "min_obstacle_distance_m": min_distance,
            }
        return result


def scripted_pair_yield_velocity(
    primary_position: np.ndarray,
    yielding_position: np.ndarray,
    primary_velocity: np.ndarray,
    yielding_velocity: np.ndarray,
    *,
    minimum_distance_m: float,
    influence_distance_m: float,
    time_horizon_s: float,
    max_speed_mps: float,
) -> np.ndarray:
    primary_position = np.asarray(primary_position, dtype=np.float64)
    yielding_position = np.asarray(yielding_position, dtype=np.float64)
    primary_velocity = np.asarray(primary_velocity, dtype=np.float64)
    adjusted = np.asarray(yielding_velocity, dtype=np.float64).copy()

    separation = yielding_position - primary_position
    distance = float(np.linalg.norm(separation))
    if distance >= float(influence_distance_m):
        return adjusted
    if distance <= 1e-6:
        direction = np.asarray([0.0, 1.0], dtype=np.float64)
    else:
        direction = separation / distance

    relative_radial_speed = float(np.dot(adjusted - primary_velocity, direction))
    minimum_radial_speed = (float(minimum_distance_m) - distance) / max(float(time_horizon_s), 1e-3)
    if relative_radial_speed < minimum_radial_speed:
        adjusted += direction * (minimum_radial_speed - relative_radial_speed)

    speed = float(np.linalg.norm(adjusted))
    if speed > float(max_speed_mps) > 0.0:
        adjusted *= float(max_speed_mps) / speed
    return adjusted


def target_switch_pair_yield_velocities(
    active_target_slot: str,
    person_a_position: np.ndarray,
    person_b_position: np.ndarray,
    person_a_velocity: np.ndarray,
    person_b_velocity: np.ndarray,
    *,
    minimum_distance_m: float,
    influence_distance_m: float,
    time_horizon_s: float,
    max_speed_mps: float,
) -> tuple[np.ndarray, np.ndarray]:
    active_target_slot = str(active_target_slot).upper()
    person_a_velocity = np.asarray(person_a_velocity, dtype=np.float64).copy()
    person_b_velocity = np.asarray(person_b_velocity, dtype=np.float64).copy()
    if active_target_slot == "A":
        person_b_velocity = scripted_pair_yield_velocity(
            person_a_position,
            person_b_position,
            person_a_velocity,
            person_b_velocity,
            minimum_distance_m=minimum_distance_m,
            influence_distance_m=influence_distance_m,
            time_horizon_s=time_horizon_s,
            max_speed_mps=max_speed_mps,
        )
    elif active_target_slot == "B":
        person_a_velocity = scripted_pair_yield_velocity(
            person_b_position,
            person_a_position,
            person_b_velocity,
            person_a_velocity,
            minimum_distance_m=minimum_distance_m,
            influence_distance_m=influence_distance_m,
            time_horizon_s=time_horizon_s,
            max_speed_mps=max_speed_mps,
        )
    else:
        raise ValueError("active target slot must be A or B")
    return person_a_velocity, person_b_velocity


def apply_walker_velocity(actor, velocity: np.ndarray, carla_module) -> None:
    velocity = np.asarray(velocity, dtype=np.float64)
    speed = float(np.linalg.norm(velocity))
    if speed <= 1e-4:
        direction = carla_module.Vector3D(x=1.0, y=0.0, z=0.0)
        speed = 0.0
    else:
        direction = carla_module.Vector3D(
            x=float(velocity[0] / speed),
            y=float(velocity[1] / speed),
            z=0.0,
        )
    actor.apply_control(carla_module.WalkerControl(direction=direction, speed=speed, jump=False))


def pair_distance(first_actor, second_actor) -> float:
    first = first_actor.get_transform().location
    second = second_actor.get_transform().location
    return math.hypot(float(first.x - second.x), float(first.y - second.y))
