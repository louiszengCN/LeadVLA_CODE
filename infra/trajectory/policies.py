from __future__ import annotations

from copy import deepcopy

import numpy as np


POLICY_IDS = (
    "steady_track",
    "mild_lag",
    "persistent_lag",
    "stop_recover",
    "short_pause",
    "gradual_slowdown",
    "multi_hesitate",
    "start_failure",
)


def follower_blueprint_pool(config):
    appearance = config["follower_appearance"]
    if "blueprint_ids" in appearance:
        pool = [str(value) for value in appearance["blueprint_ids"]]
    else:
        prefix = str(appearance["blueprint_prefix"])
        first = int(appearance["index_min"])
        last = int(appearance["index_max"])
        if first > last:
            raise ValueError("follower blueprint index range is empty")
        pool = [f"{prefix}{index:04d}" for index in range(first, last + 1)]
    excluded = {str(value) for value in appearance.get("excluded_blueprint_ids", [])}
    pool = [blueprint_id for blueprint_id in pool if blueprint_id not in excluded]
    if not pool or len(pool) != len(set(pool)):
        raise ValueError("follower blueprint pool must be non-empty and unique")
    return pool


def _uniform(rng, bounds):
    return float(rng.uniform(float(bounds[0]), float(bounds[1])))


def _sample_bin(rng, bins, requested=None):
    index = int(rng.integers(len(bins))) if requested is None else int(requested)
    if not 0 <= index < len(bins):
        raise ValueError(f"bin index {index} outside [0, {len(bins)})")
    return _uniform(rng, bins[index]), index


def _event(start, mode, speed=None):
    value = [round(float(start), 3), str(mode)]
    if speed is not None:
        value.append(round(float(speed), 4))
    return value


def sample_episode_spec(policy_config, policy_id, formation, seed, overrides=None):
    if policy_id not in POLICY_IDS:
        raise ValueError(f"unknown follower policy {policy_id}")
    if formation not in {"near-center", "far-center", "near-side", "far-side"}:
        raise ValueError(f"unknown formation {formation}")
    overrides = overrides or {}
    rng = np.random.default_rng(int(seed))
    formation_config = policy_config["formation"]
    lead_config = policy_config["lead"]
    distance_class, formation_class = formation.split("-")
    target_gap, distance_bin = _sample_bin(
        rng,
        formation_config[f"{distance_class}_bins_m"],
        overrides.get("distance_bin"),
    )
    if formation_class == "center":
        target_bearing, bearing_bin = _sample_bin(
            rng,
            formation_config["center_bins_deg"],
            overrides.get("bearing_bin"),
        )
        side_sign = 0
    else:
        bearing_abs, bearing_bin = _sample_bin(
            rng,
            formation_config["side_bins_deg"],
            overrides.get("bearing_bin"),
        )
        side_sign = int(overrides.get("side_sign", rng.choice([-1, 1])))
        target_bearing = side_sign * bearing_abs

    initial_gap = _uniform(rng, formation_config["initial_gap_m"])
    initial_lateral_abs = _uniform(rng, formation_config["initial_lateral_abs_m"])
    initial_sign = side_sign if side_sign else int(rng.choice([-1, 1]))
    follower_progress = _uniform(rng, formation_config["follower_progress_m"])
    duration = float(lead_config["duration_s"])
    delay = _uniform(rng, lead_config["start_delay_s"])
    nominal = float(lead_config["nominal_speed_mps"])
    track_speed = nominal
    mild_speed = _uniform(rng, lead_config["mild_lag_speed_mps"])
    severe_speed = _uniform(rng, lead_config["severe_lag_speed_mps"])
    catch_speed = _uniform(rng, lead_config["catch_up_speed_mps"])
    acceleration = _uniform(rng, lead_config["acceleration_mps2"])
    deceleration = _uniform(rng, lead_config["deceleration_mps2"])
    schedule = []

    if policy_id == "steady_track":
        delay = _uniform(rng, lead_config["immediate_start_delay_s"])
        schedule = [_event(delay, "TRACK", track_speed)]
    elif policy_id == "mild_lag":
        event = _uniform(rng, [0.18 * duration, 0.38 * duration])
        schedule = [_event(delay, "TRACK", track_speed), _event(event, "LAG", mild_speed)]
    elif policy_id == "persistent_lag":
        event = _uniform(rng, [0.15 * duration, 0.30 * duration])
        schedule = [_event(delay, "TRACK", track_speed), _event(event, "LAG", severe_speed)]
    elif policy_id == "stop_recover":
        stop = _uniform(rng, [0.28 * duration, 0.42 * duration])
        stop_duration = _uniform(rng, [3.0, 5.5])
        recover = min(stop + stop_duration, 0.72 * duration)
        track_again = min(recover + _uniform(rng, [4.0, 6.0]), 0.88 * duration)
        schedule = [
            _event(delay, "TRACK", track_speed),
            _event(stop, "STOP", 0.0),
            _event(recover, "CATCH_UP", catch_speed),
            _event(track_again, "TRACK", track_speed),
        ]
    elif policy_id == "short_pause":
        stop = _uniform(rng, [0.30 * duration, 0.58 * duration])
        recover = stop + _uniform(rng, lead_config["short_pause_duration_s"])
        track_again = min(recover + _uniform(rng, [1.5, 3.0]), 0.88 * duration)
        schedule = [
            _event(delay, "TRACK", track_speed),
            _event(stop, "STOP", 0.0),
            _event(recover, "CATCH_UP", catch_speed),
            _event(track_again, "TRACK", track_speed),
        ]
    elif policy_id == "gradual_slowdown":
        event = _uniform(rng, [0.22 * duration, 0.38 * duration])
        recover = event + _uniform(rng, [5.0, 7.0])
        track_again = min(recover + _uniform(rng, [3.5, 5.0]), 0.88 * duration)
        deceleration = _uniform(rng, lead_config["gradual_deceleration_mps2"])
        gradual_speed = _uniform(rng, lead_config["gradual_lag_speed_mps"])
        schedule = [
            _event(delay, "TRACK", track_speed),
            _event(event, "LAG", gradual_speed),
            _event(recover, "CATCH_UP", catch_speed),
            _event(track_again, "TRACK", track_speed),
        ]
    elif policy_id == "multi_hesitate":
        first = _uniform(rng, [0.18 * duration, 0.28 * duration])
        second = first + _uniform(rng, [2.0, 3.2])
        third = second + _uniform(rng, [2.0, 3.2])
        fourth = third + _uniform(rng, [1.5, 2.8])
        fifth = fourth + _uniform(rng, [2.0, 3.5])
        schedule = [
            _event(delay, "TRACK", track_speed),
            _event(first, "LAG", mild_speed),
            _event(second, "TRACK", track_speed),
            _event(third, "LAG", severe_speed),
            _event(fourth, "CATCH_UP", catch_speed),
            _event(min(fifth, 0.88 * duration), "TRACK", track_speed),
        ]
    elif policy_id == "start_failure":
        recover = _uniform(rng, [0.30 * duration, 0.45 * duration])
        track_again = min(
            recover + _uniform(rng, [4.0, 6.0]),
            0.75 * duration,
        )
        schedule = [
            _event(0.0, "WAIT", 0.0),
            _event(recover, "CATCH_UP", catch_speed),
            _event(track_again, "TRACK", track_speed),
        ]

    spec = {
        "schema_version": 1,
        "seed": int(seed),
        "policy_id": policy_id,
        "formation": formation,
        "target_gap_m": round(target_gap, 4),
        "target_bearing_deg": round(target_bearing, 4),
        "side_sign": side_sign,
        "distance_bin": distance_bin,
        "bearing_bin": bearing_bin,
        "initial_gap_m": round(initial_gap, 4),
        "initial_robot_lateral_m": round(-initial_sign * initial_lateral_abs, 4),
        "follower_progress_m": round(follower_progress, 4),
        "lead": {
            "duration_s": duration,
            "nominal_speed_mps": nominal,
            "follower_start_delay_s": round(delay, 4),
            "follower_lag_speed_mps": round(mild_speed, 4),
            "follower_catch_up_speed_mps": round(catch_speed, 4),
            "follower_track_gain": 0.6,
            "follower_catch_up_gain": 1.0,
            "follower_acceleration_mps2": round(acceleration, 4),
            "follower_deceleration_mps2": round(deceleration, 4),
            "schedule": schedule,
        },
    }
    spec["episode_id"] = f"policy__{policy_id}__{formation}__s{int(seed)}"
    return deepcopy(spec)


def sample_policy_id(policy_config, rng):
    weights = policy_config["policy_weights"]
    names = list(weights)
    probabilities = np.asarray([weights[name] for name in names], dtype=np.float64)
    probabilities /= probabilities.sum()
    return str(rng.choice(names, p=probabilities))
