from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
INFRA_ROOT = HERE.parent
sys.path.insert(0, str(INFRA_ROOT))

from v3_5.train_labels import (
    BBOX_CONTRACT_VERSION,
    LABEL_CONTRACT_VERSION,
    OBSERVATION_STATES,
    FormationLabeler,
    MotionLabeler,
    distance_label,
    episode_static_grid,
    half_open_bbox,
    lateral_label,
    plan_is_collision_free,
    target_person,
)
from v3_5.presence import (
    PresenceHistoryLabeler,
    presence_counts,
    stop_cause,
    target_presence_context,
    validate_presence_scenario,
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=INFRA_ROOT.parent,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def camera_shape(metadata: dict) -> tuple[int, int]:
    back = metadata["camera_meta"]["back"]
    return int(back["width"]), int(back["height"])


def process_episode(episode_root: Path, config: dict) -> dict:
    metadata = json.loads((episode_root / "episode.json").read_text())
    rows = [json.loads(line) for line in (episode_root / "frames.jsonl").open()]
    dt = float(config["sample_dt_s"])
    width, height = camera_shape(metadata)
    motion = MotionLabeler(config["motion"], dt)
    formation = FormationLabeler(config["formation"], dt)
    presence_scenario = validate_presence_scenario(
        metadata.get("presence_scenario", "normal_visible")
    )
    presence_history = PresenceHistoryLabeler(
        int(config["presence"]["history_window_frames"]),
        int(config["presence"]["history_sample_count"]),
    )
    static_grid = episode_static_grid(episode_root)
    labels = []
    counts: dict[str, Counter] = {
        name: Counter()
        for name in ("lateral", "distance", "observation", "motion", "formation")
    }
    mask_counts = Counter()

    for row in rows:
        observation = row.get("target_camera_observation")
        bbox = half_open_bbox(observation, width, height)
        observation_state = str(row["target_observation_state"])
        observation_visible = bool(observation and observation.get("visible"))
        if presence_scenario == "temporary_occlusion" and not observation_visible:
            observation_state = "TEMPORARILY_MISSING"
        supervision_visible = bool(
            row.get("target_control_visible")
            and (
                observation_visible
                if presence_scenario == "temporary_occlusion"
                else True
            )
        )
        if observation_state not in OBSERVATION_STATES:
            raise ValueError(f"invalid target observation state {observation_state}")
        spatial_valid = int(
            bbox["bbox_valid_mask"]
            and supervision_visible
            and observation_state in config["spatial"]["valid_observation_states"]
        )
        target = target_person(row)
        revision = int(row.get("instruction_revision", 0))
        active_slot = str(row.get("active_target_slot", row.get("target_slot", target["slot"])))
        segment_key = (revision, active_slot)
        motion_valid = bool(
            supervision_visible
            and observation_state in config["spatial"]["valid_observation_states"]
        )
        motion_values = motion.step(
            float(target["speed_mps"]), motion_valid, segment_key
        )
        distance_class = str(row["target_distance_class"])
        distance_tolerance = float(
            config["spatial"][f"{distance_class}_tolerance_m"]
        )
        formation_class = str(row["target_formation"])
        bearing_tolerance = float(
            config["formation"][
                "center_bearing_tolerance_deg"
                if formation_class == "center"
                else "side_bearing_tolerance_deg"
            ]
        )
        feasible = bool(
            not row.get("target_heading_hold_active", False)
            and plan_is_collision_free(row, static_grid)
        )
        formation_valid = bool(
            supervision_visible
            and observation_state == "TRACKED"
        )
        formation_values = formation.step(
            distance_error_m=float(row["distance_m"]) - float(row["target_gap_m"]),
            bearing_error_deg=float(row["bearing_deg"])
            - float(row["target_bearing_deg"]),
            distance_tolerance_m=distance_tolerance,
            bearing_tolerance_deg=bearing_tolerance,
            feasible=feasible,
            valid=formation_valid,
            segment_key=segment_key,
        )
        presence_row = row
        if presence_scenario == "temporary_occlusion":
            presence_row = {**row, "target_control_visible": observation_visible}
        presence_context = target_presence_context(presence_row)
        value = {
            "schema_version": 1,
            "label_contract_version": LABEL_CONTRACT_VERSION,
            "bbox_contract_version": BBOX_CONTRACT_VERSION,
            "episode_id": row["episode_id"],
            "frame_id": int(row["frame_id"]),
            "target_bbox_xyxy": bbox["bbox_xyxy"],
            "target_bbox_area_px": bbox["bbox_area_px"],
            "bbox_valid_mask": bbox["bbox_valid_mask"],
            "target_lateral_gt": lateral_label(
                row["bearing_deg"], config["spatial"]["center_half_width_deg"]
            ),
            "target_distance_relation_gt": distance_label(
                row["distance_m"], row["target_gap_m"], distance_tolerance
            ),
            "spatial_valid_mask": spatial_valid,
            "target_observation_state_gt": observation_state,
            "observation_valid_mask": 1,
            "instruction_revision": revision,
            "instruction_switch_event": bool(
                row.get("instruction_switch_event", False)
            ),
            "active_target_slot": active_slot,
            "presence_scenario": presence_scenario,
            "target_presence_context_gt": presence_context,
            "history_presence_context_gt": presence_history.step(
                presence_context
            ),
            "stop_cause_gt": stop_cause(
                row, config["presence"]["stop_scale_max"]
            ),
            **motion_values,
            **formation_values,
        }
        labels.append(value)
        counts["lateral"][value["target_lateral_gt"]] += 1
        counts["distance"][value["target_distance_relation_gt"]] += 1
        counts["observation"][observation_state] += 1
        counts["motion"][value["target_motion_state_gt"]] += int(
            value["motion_valid_mask"]
        )
        counts["formation"][value["formation_state_gt"]] += int(
            value["formation_valid_mask"]
        )
        for key in (
            "bbox_valid_mask",
            "spatial_valid_mask",
            "observation_valid_mask",
            "motion_valid_mask",
            "formation_valid_mask",
        ):
            mask_counts[f"{key}={value[key]}"] += 1

    output = episode_root / f"labels.{LABEL_CONTRACT_VERSION}.jsonl"
    payload = "".join(json.dumps(value, separators=(",", ":")) + "\n" for value in labels)
    output.write_text(payload)
    config_payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    report = {
        "schema_version": 1,
        "label_contract_version": LABEL_CONTRACT_VERSION,
        "bbox_contract_version": BBOX_CONTRACT_VERSION,
        "episode_id": metadata["episode_id"],
        "frame_count": len(labels),
        "labels_file": output.name,
        "labels_sha256": sha256_bytes(payload.encode()),
        "source_frames_sha256": sha256_bytes((episode_root / "frames.jsonl").read_bytes()),
        "label_postprocessor_commit": git_commit(),
        "label_postprocessor_config_hash": sha256_bytes(config_payload),
        "counts": {name: dict(value) for name, value in counts.items()},
        "presence_counts": presence_counts(labels),
        "mask_counts": dict(mask_counts),
    }
    (episode_root / "label_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("episode_roots", nargs="+", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=INFRA_ROOT / "configs" / "train_data_contract_v1.json",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    reports = [process_episode(root, config) for root in args.episode_roots]
    print(json.dumps({"episodes": len(reports), "frames": sum(x["frame_count"] for x in reports)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
