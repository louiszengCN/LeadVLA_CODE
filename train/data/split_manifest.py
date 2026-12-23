from __future__ import annotations

import json
from pathlib import Path


VALID_SPLITS = {"train", "val", "ood_eval", "ood_test"}
VALID_MANIFEST_TYPES = {"episode_split", "campaign_episode_split"}


def feature_recipe_from_episode_dir(episode_dir: str | Path) -> str:
    metadata = json.loads((Path(episode_dir) / "episode.json").read_text())
    value = metadata.get("feature_recipe")
    if value is None:
        value = (metadata.get("episode_spec") or {}).get("feature_recipe", "unknown")
    return str(value)


def episode_dirs_from_split_manifest(
    manifest_path: str | Path,
    splits: list[str] | tuple[str, ...],
    *,
    excluded_feature_recipes: list[str] | tuple[str, ...] = (),
) -> list[Path]:
    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text())
    manifest_type = manifest.get("manifest_type")
    if manifest_type not in VALID_MANIFEST_TYPES:
        raise ValueError(
            f"{manifest_path}: expected one of {sorted(VALID_MANIFEST_TYPES)}, "
            f"got {manifest_type!r}"
        )
    if manifest.get("status") != "frozen":
        raise ValueError(f"{manifest_path}: split manifest is not frozen")
    requested = {str(value) for value in splits}
    if not requested or not requested <= VALID_SPLITS:
        raise ValueError(f"invalid requested splits: {sorted(requested)}")
    excluded = {str(value) for value in excluded_feature_recipes}

    seen_episode_ids = set()
    family_splits: dict[str, set[str]] = {}
    observed_excluded: set[str] = set()
    paths = []
    for record in manifest["episodes"]:
        episode_id = str(record["episode_id"])
        data_split = str(record["data_split"])
        family_id = str(record["route_family_id"])
        if data_split not in VALID_SPLITS:
            raise ValueError(f"{episode_id}: invalid data_split={data_split}")
        if episode_id in seen_episode_ids:
            raise ValueError(f"duplicate episode_id in split manifest: {episode_id}")
        seen_episode_ids.add(episode_id)
        family_splits.setdefault(family_id, set()).add(data_split)
        if data_split in requested:
            path = (manifest_path.parent / record["episode_path"]).resolve()
            if not (path / "frames.jsonl").is_file():
                raise ValueError(f"{episode_id}: missing episode data at {path}")
            feature_recipe = feature_recipe_from_episode_dir(path)
            if feature_recipe in excluded:
                observed_excluded.add(feature_recipe)
                continue
            paths.append(path)
    leaked = sorted(family for family, values in family_splits.items() if len(values) != 1)
    if leaked:
        raise ValueError(f"route families cross dataset splits: {leaked}")
    missing_exclusions = sorted(excluded - observed_excluded)
    if missing_exclusions:
        raise ValueError(
            f"excluded feature recipes were not found in requested splits: {missing_exclusions}"
        )
    if not paths:
        raise ValueError(f"manifest has no episodes for splits={sorted(requested)}")
    return sorted(paths)
