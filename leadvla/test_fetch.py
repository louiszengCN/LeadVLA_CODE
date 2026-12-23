import hashlib
import json

import pytest

from leadvla import fetch as installer


def test_verified_download_and_reuse(tmp_path, monkeypatch):
    archive = tmp_path / "leadvla_t1.pt"
    archive.write_bytes(b"test fixture")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(installer, "T1_SHA256", sha)
    config = tmp_path / "config.json"
    spec = {"model_type": "leadvla_t1", "checkpoint": archive.name, "sha256": sha, "horizon": 24}
    config.write_text(json.dumps(spec))
    calls = []

    def download(filename, **options):
        assert options == {"repo_type": "model", "repo_id": "owner/model", "revision": "a" * 40}
        calls.append(filename)
        return tmp_path / filename

    dest = tmp_path / "models"
    for _ in range(2):
        result = installer.fetch("owner/model", "a" * 40, dest, download)
        assert result.read_bytes() == archive.read_bytes()
    assert calls == ["config.json", "leadvla_t1.pt"]
    archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        installer.fetch("owner/model", "a" * 40, dest, download)
    with pytest.raises(ValueError, match="checksum"):
        installer.fetch("owner/model", "a" * 40, tmp_path / "new", download)
    assert not (tmp_path / "new" / archive.name).exists()
    config.write_text(json.dumps({**spec, "checkpoint": "../other.pt"}))
    with pytest.raises(ValueError, match="configuration"):
        installer.fetch("owner/model", "a" * 40, tmp_path / "other", download)
    assert calls[-1] == "config.json"


def test_require_immutable_revision(tmp_path):
    with pytest.raises(ValueError, match="commit"):
        installer.fetch("owner/model", "main", tmp_path, None)
