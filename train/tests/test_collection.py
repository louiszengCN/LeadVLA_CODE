import json

from train.data.split_manifest import feature_recipe_from_episode_dir
from train.data.v3_5_sampler import _feature_recipe


def test_standalone_capture_without_episode_spec(tmp_path):
    metadata = {"episode_spec": None}
    (tmp_path / "episode.json").write_text(json.dumps(metadata))
    assert feature_recipe_from_episode_dir(tmp_path) == "unknown"
    assert _feature_recipe(metadata) == "unknown"
