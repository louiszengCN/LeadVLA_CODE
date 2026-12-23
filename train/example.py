import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from train.data.v3_5_contract import BBOX_CONTRACT_VERSION, LABEL_CONTRACT_VERSION


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False) + "\n")


def create_episode(root, split):
    episode = root / split
    episode.mkdir()
    camera = {"width": 640, "height": 480}
    box = [270, 140, 370, 380]
    front = Image.new("RGB", (640, 480), "gray" if split == "train" else "navy")
    rear = front.copy()
    ImageDraw.Draw(rear).rectangle(box, fill="white")
    front.save(episode / "front.png")
    rear.save(episode / "back.png")
    write(
        episode / "episode.json",
        {
            "schema_version": 2,
            "episode_id": split,
            "map": "synthetic",
            "route_id": split,
            "feature_recipe": "synthetic",
            "training_ready": True,
            "camera_meta": {"front": camera, "back": camera},
            "trajectory_dt": 0.2,
            "trajectory_horizon": 24,
            "label_contract_version": LABEL_CONTRACT_VERSION,
            "bbox_contract_version": BBOX_CONTRACT_VERSION,
        },
    )
    progress = [round(0.15 * i, 2) for i in range(1, 25)]
    path = [[x, 0.0, 0.0] for x in progress]
    write(
        episode / "frames.jsonl",
        {
            "episode_id": split,
            "frame_id": 0,
            "task_phase": "LEAD",
            "trajectory_loss_mask": 1,
            "reaction_loss_mask": 1,
            "target_distance_class": "near",
            "target_formation": "center",
            "bearing_deg": 0.0,
            "distance_m": 1.3,
            "target_gap_m": 1.3,
            "target_control_visible": True,
            "scale_target": 1.0,
            "scale_executed": 1.0,
            "expert_scale_profile": [1.0] * 24,
            "cot_class": "keep",
            "route_hint": [pose[:2] for pose in path[:10]],
            "path_reference": path,
            "path_origin": [0.0, 0.0, 0.0],
            "path_progress": progress,
            "expert_plan": path,
            "scaled_path": path,
            "residual_gt": [[0.0, 0.0, 0.0]] * 24,
            "target_valid_mask": [1] * 24,
            "images": {"front_rgb": "front.png", "back_rgb": "back.png"},
        },
    )
    write(
        episode / f"labels.{LABEL_CONTRACT_VERSION}.jsonl",
        {
            "episode_id": split,
            "frame_id": 0,
            "instruction_revision": 0,
            "target_camera_observation": {"visible": True, "bbox_xyxy": box},
            "target_bbox_xyxy": box,
            "bbox_valid_mask": 1,
            "active_target_slot": "A",
            "target_lateral_gt": "CENTER",
            "target_distance_relation_gt": "IN_RANGE",
            "spatial_valid_mask": 1,
            "target_observation_state": "TRACKED",
            "target_observation_state_gt": "TRACKED",
            "observation_valid_mask": 1,
            "target_motion_state_gt": "MOVING",
            "motion_valid_mask": 1,
            "formation_state_gt": "MAINTAINING",
            "formation_valid_mask": 1,
            "formation_feasible_gt": 1,
            "target_presence_context_gt": "TARGET_VISIBLE",
            "history_presence_context_gt": "TARGET_VISIBLE_IN_HISTORY",
            "stop_cause_gt": "NOT_STOP",
        },
    )
    return {
        "episode_id": split,
        "episode_path": split,
        "route_family_id": split,
        "data_split": split,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Write synthetic schema fixtures for a training smoke test"
    )
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    root.mkdir(parents=True, exist_ok=False)
    write(
        root / "episode_split_manifest.json",
        {
            "manifest_type": "episode_split",
            "status": "frozen",
            "episodes": [create_episode(root, split) for split in ("train", "val")],
        },
    )


if __name__ == "__main__":
    main()
