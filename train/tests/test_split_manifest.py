from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from train.data.split_manifest import episode_dirs_from_split_manifest


class SplitManifestTest(unittest.TestCase):
    def test_selects_requested_split_and_rejects_family_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("train_ep", "val_ep"):
                episode = root / name
                episode.mkdir()
                (episode / "frames.jsonl").write_text("{}\n")
                (episode / "episode.json").write_text(json.dumps({"feature_recipe": "baseline"}))
            manifest = {
                "manifest_type": "episode_split",
                "status": "frozen",
                "episodes": [
                    {
                        "episode_id": "train_ep",
                        "episode_path": "train_ep",
                        "route_family_id": "family_a",
                        "data_split": "train",
                    },
                    {
                        "episode_id": "val_ep",
                        "episode_path": "val_ep",
                        "route_family_id": "family_b",
                        "data_split": "val",
                    },
                ],
            }
            path = root / "split.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(
                episode_dirs_from_split_manifest(path, ["val"]),
                [(root / "val_ep").resolve()],
            )
            manifest["episodes"][1]["route_family_id"] = "family_a"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "cross dataset splits"):
                episode_dirs_from_split_manifest(path, ["train"])

    def test_accepts_frozen_campaign_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            episode = root / "waves" / "wave_00" / "shards" / "shard_000" / "episode"
            episode.mkdir(parents=True)
            (episode / "frames.jsonl").write_text("{}\n")
            (episode / "episode.json").write_text(json.dumps({"feature_recipe": "baseline"}))
            manifest = {
                "manifest_type": "campaign_episode_split",
                "status": "frozen",
                "episodes": [
                    {
                        "episode_id": "episode",
                        "episode_path": str(episode.relative_to(root)),
                        "route_family_id": "family_a",
                        "data_split": "train",
                    }
                ],
            }
            path = root / "episode_split_manifest.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(
                episode_dirs_from_split_manifest(path, ["train"]),
                [episode.resolve()],
            )

    def test_excludes_feature_recipe_before_dataset_sampling(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            recipes = {
                "baseline": "baseline",
                "counterfactual": "counterfactual_refer_pair",
                "switch": "dynamic_target_switch",
                "val_counterfactual": "counterfactual_refer_pair",
            }
            records = []
            for index, (name, recipe) in enumerate(recipes.items()):
                episode = root / name
                episode.mkdir()
                (episode / "frames.jsonl").write_text("{}\n")
                (episode / "episode.json").write_text(
                    json.dumps({"episode_spec": {"feature_recipe": recipe}})
                )
                records.append(
                    {
                        "episode_id": name,
                        "episode_path": name,
                        "route_family_id": f"family_{index}",
                        "data_split": "val" if name.startswith("val_") else "train",
                    }
                )
            manifest = {
                "manifest_type": "episode_split",
                "status": "frozen",
                "episodes": records,
            }
            path = root / "split.json"
            path.write_text(json.dumps(manifest))

            selected = episode_dirs_from_split_manifest(
                path,
                ["train"],
                excluded_feature_recipes=["counterfactual_refer_pair"],
            )
            self.assertEqual(selected, [root / "baseline", root / "switch"])
            self.assertEqual(
                episode_dirs_from_split_manifest(path, ["val"]),
                [(root / "val_counterfactual").resolve()],
            )
            with self.assertRaisesRegex(ValueError, "were not found"):
                episode_dirs_from_split_manifest(
                    path,
                    ["train"],
                    excluded_feature_recipes=["misspelled_recipe"],
                )
