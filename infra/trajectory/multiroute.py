from __future__ import annotations

import hashlib
import json
from pathlib import Path


def route_hash(route):
    payload = json.dumps(route["points_xy"], separators=(",", ":"), sort_keys=False).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def route_grid_path(route: dict, route_asset_path: Path | None, infra_root: Path) -> Path:
    configured = route.get("planning_grid_asset_path")
    if configured is None:
        return Path(infra_root) / "assets" / "maps" / route["map"] / "planning_grid.npz"
    path = Path(str(configured)).expanduser()
    if path.is_absolute():
        return path.resolve()
    if route_asset_path is None:
        raise ValueError("relative planning_grid_asset_path requires a route asset path")
    return (Path(route_asset_path).resolve().parent / path).resolve()


def load_route_grid(route: dict, route_asset_path: Path | None, infra_root: Path):
    from .path import GridMap

    path = route_grid_path(route, route_asset_path, infra_root)
    if not path.is_file():
        raise FileNotFoundError(f"route planning grid is missing: {path}")
    return GridMap.load(path)
