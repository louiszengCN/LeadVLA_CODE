import math

LEGACY_TURN = "legacy_v1"
RELAXED_TURN = "relaxed_turn_v1"
NO_TURN_ATTENUATION = "no_turn_attenuation_v1"


def resolve_turn_speed_profile(config):
    profile = config.get("lead_controller", {}).get("turn_speed_profile", LEGACY_TURN)
    if profile not in (LEGACY_TURN, RELAXED_TURN, NO_TURN_ATTENUATION):
        raise ValueError(f"unknown LEAD turn-speed profile: {profile!r}")
    return profile


def turn_speed_scale(yaw_error_rad, profile=LEGACY_TURN):
    angle = abs(float(yaw_error_rad))
    if not math.isfinite(angle):
        raise ValueError("nonfinite turn heading error")
    if profile == NO_TURN_ATTENUATION:
        return 1.0
    if profile == LEGACY_TURN:
        return max(0.10, min(1.0, 1.0 - angle / math.radians(45.0)))
    if profile != RELAXED_TURN:
        raise ValueError(f"unknown LEAD turn-speed profile: {profile!r}")
    deg = math.degrees(angle)
    if deg <= 10.0:
        return 1.0
    if deg <= 45.0:
        return 1.0 - 0.40 * (deg - 10.0) / 35.0
    if deg < 90.0:
        return 0.60 - 0.50 * (deg - 45.0) / 45.0
    return 0.10
