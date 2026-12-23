import argparse
import hashlib
import json
import re
from pathlib import Path

T1_SHA256 = "50a9092b00739cd3f83f7c2e41df3242083f5abac44665bfb37b20de8bc01faa"


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def fetch(repo, revision, directory, download):
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Use the full model release commit hash")
    target = directory / "leadvla_t1.pt"
    if target.exists():
        if digest(target) != T1_SHA256:
            raise ValueError(f"Existing file has an unexpected checksum: {target}")
        return target
    options = dict(repo_id=repo, revision=revision, repo_type="model")
    config = json.loads(Path(download(filename="config.json", **options)).read_text())
    if (
        config["model_type"] != "leadvla_t1"
        or config["checkpoint"] != target.name
        or config["sha256"] != T1_SHA256
        or config["horizon"] != 24
    ):
        raise ValueError("This release requires the matching LeadVLA T1 configuration")
    cached = Path(download(filename=config["checkpoint"], **options))
    if digest(cached) != config["sha256"]:
        raise ValueError("Invalid T1 checkpoint checksum")
    directory.mkdir(parents=True, exist_ok=True)
    target.symlink_to(cached.absolute())
    return target


def main():
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description="Install the verified T1 checkpoint from the Hub cache")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print(fetch(args.repo, args.revision, Path("models"), hf_hub_download))


if __name__ == "__main__":
    main()
