import hashlib
import json
from pathlib import Path

from infra.tools.run_episode import INFRA_ROOT, load_episode_route, load_route_grid
from leadbench.metrics.schema import validate_manifest


def main():
    root = Path(__file__).resolve().parents[1] / "suites/leadbench_108"
    manifest = json.loads((root / "benchmark_manifest.json").read_text())
    validate_manifest(manifest)
    hashes = {row["benchmark_episode_id"]: row["spec_sha256"] for row in manifest["episodes"]}
    plan = json.loads((root / "run_plan.json").read_text())
    seen = set()
    routes = set()
    for entry in plan["episodes"]:
        key = entry["episode_id"]
        spec = json.loads((root / entry["spec"]).read_text())
        expected = spec.pop("spec_sha256")
        payload = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
        if key in seen or key != spec["episode_id"] or expected != hashes[key]:
            raise ValueError(f"Episode identity mismatch for {key}")
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Episode digest mismatch for {key}")
        spec["spec_sha256"] = expected
        _, route_id, _, route = load_episode_route({}, spec)
        load_route_grid(route, Path(route["_resolved_asset_path"]), INFRA_ROOT)
        routes.add(route_id)
        seen.add(key)
    if len(seen) != 108 or seen != set(hashes):
        raise ValueError("Incomplete suite")
    print(f"Verified {len(seen)} episodes and {len(routes)} routes")


if __name__ == "__main__":
    main()
