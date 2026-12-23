from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean


PHYSICAL_TRS = "paper_physical_v1"
LEGACY_TRS = "legacy_action_scale"
TRS_MODES = (PHYSICAL_TRS, LEGACY_TRS)
DISTANCES = {"near": (1.10, 1.60), "far": (2.60, 4.00)}
RESPONSES = {"lead", "slow", "wait", "resume"}
EPS = 1e-8


def add_trs_mode_argument(parser) -> None:
    parser.add_argument(
        "--trs-mode",
        choices=TRS_MODES,
        default=PHYSICAL_TRS,
        help="Default: paper physical TRS. Use legacy_action_scale only to reproduce older reports.",
    )


def automatic_report_path(output: Path, *, fast_fail: bool, trs_mode: str) -> Path:
    stem = "metrics_fast_fail" if fast_fail else "metrics_official"
    target = output / f"{stem}.json"

    def compatible(path: Path) -> bool:
        if not path.exists():
            return True
        try:
            prior = json.loads(path.read_text())
        except (OSError, ValueError):
            return False
        return isinstance(prior, dict) and prior.get("trs_semantics") == trs_mode

    if compatible(target):
        return target
    suffix = "paper_trs_v1" if trs_mode == PHYSICAL_TRS else LEGACY_TRS
    versioned = output / f"{stem}_{suffix}.json"
    if not compatible(versioned):
        raise FileExistsError(f"refusing to overwrite an incompatible TRS report: {versioned}")
    return versioned


def _number(value) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("nonfinite physical TRS field")
    return value


def _physical_distance(row: dict) -> float:
    if row.get("target_distance_m") is not None:
        distance = _number(row["target_distance_m"])
    else:
        a, b = row["robot_pose_world"], row["follower_pose_world"]
        distance = math.hypot(_number(a[0]) - _number(b[0]), _number(a[1]) - _number(b[1]))
    if distance < 0 or not math.isfinite(distance):
        raise ValueError("invalid physical robot/target distance")
    return distance


def macro_event_scores(events: list[dict]) -> dict[str, float]:
    by_response = defaultdict(list)
    for event in events:
        by_response[event["expected_response"]].append(event["score"])
    return {key: mean(values) for key, values in sorted(by_response.items())}


def _event_score(times: list[float], samples: list, event: dict, default_grace: float) -> dict:
    onset = _number(event["start_s"])
    grace = _number(event.get("grace_s", default_grace))
    expected, source = event["expected_response"], event["source_role"]
    if (
        onset < 0
        or grace < 0
        or expected not in RESPONSES
        or source not in ("target", "distractor")
        or (source == "distractor" and expected != "lead")
    ):
        raise ValueError("invalid frozen TRS event")
    start, end = onset + grace, onset + grace + 2.0
    result = {
        "event_id": str(event["event_id"]),
        "source_role": source,
        "expected_response": expected,
        "response_start_s": start,
        "response_end_s": end,
        "score": 0.0,
        "usable_window": False,
    }
    if not times or times[-1] < end - EPS:
        return {**result, "reason": "rollout_ended_before_response_window"}
    if times[0] > start + EPS:
        raise ValueError("physical trace starts after the frozen response window begins")

    lo = bisect_left(times, start - EPS)
    hi = bisect_right(times, end + EPS)
    response = samples[lo:hi]

    before = [
        row[0]
        for row in samples[bisect_left(times, onset - 0.5 - EPS) : bisect_left(times, onset - EPS)]
        if row is not None
    ]
    after = [
        row[0]
        for row in samples[max(lo, bisect_right(times, end - 0.5 + EPS)) : hi]
        if row is not None
    ]
    intervals = [
        i for i, (a, b) in enumerate(zip(response, response[1:])) if a is not None and b is not None
    ]
    if not after or not intervals:
        return {**result, "reason": "no_unmasked_response_support"}
    if not before and expected in ("slow", "wait"):
        return {**result, "reason": "no_unmasked_pre_event_support"}

    dt = sum(times[lo + i + 1] - times[lo + i] for i in intervals)
    progress = max(0.0, sum(response[i + 1][1] - response[i][1] for i in intervals))
    e_pre, e_post = mean(before) if before else None, mean(after)
    qd = math.exp(-e_post / 0.75)
    if expected in ("lead", "resume"):
        score = math.sqrt(min(1.0, progress / dt / 0.5) * qd)
    else:
        qc = math.exp(-max(0.0, e_post - e_pre) / 0.75)
        score = (
            math.sqrt(qd * qc)
            if expected == "slow"
            else (qd * qc * math.exp(-progress / 0.5)) ** (1.0 / 3.0)
        )
    return {
        **result,
        "score": score,
        "usable_window": True,
        "valid_duration_s": dt,
        "nonnegative_progress_m": progress,
        "before_distance_error_m": e_pre,
        "after_distance_error_m": e_post,
    }


def score_physical_events(rows: list[dict], spec: dict, default_grace: float) -> list[dict]:
    events = spec.get("events", [])
    if not events:
        return []

    lead = [row for row in rows if row.get("task_phase") == "LEAD"]
    distance_class = str(spec.get("formation") or "").split("-", 1)[0]
    if not distance_class and lead:
        distance_class = lead[0].get("target_distance_class")
    if lead:
        if distance_class not in DISTANCES:
            raise ValueError("unknown instructed near/far class for physical TRS")
        lower, upper = DISTANCES[distance_class]
    times, samples = [], []
    for row in lead:
        time = _number(row["lead_time"])
        if time < 0 or (times and not math.isclose(time - times[-1], 0.1, abs_tol=1e-6)):
            raise ValueError("physical TRS requires chronological contiguous 10 Hz LEAD samples")
        times.append(time)
        masked = row["obstacle_corridor_mask"]
        if type(masked) is not bool:
            raise ValueError("physical TRS requires the frozen interference mask")
        if masked:
            samples.append(None)
        else:
            d = _physical_distance(row)
            samples.append(
                (max(lower - d, 0.0, d - upper), _number(row["route_progress_unwrapped_m"]))
            )
    return [_event_score(times, samples, event, default_grace) for event in events]
