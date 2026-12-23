from __future__ import annotations

from pathlib import Path


LEADBENCH_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = LEADBENCH_ROOT.parent


def infra_root(workspace_root: Path = WORKSPACE_ROOT) -> Path:
    workspace_root = Path(workspace_root).resolve()
    monorepo = workspace_root / "infra"
    if monorepo.is_dir():
        return monorepo
    component = workspace_root / "leadinfra" / "infra"
    return component


def resolve_workspace_path(
    value: str | Path,
    *,
    workspace_root: Path = WORKSPACE_ROOT,
    relative_to: Path | None = None,
) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    base = Path(relative_to or workspace_root).resolve()
    candidate = (base / path).resolve()
    if candidate.exists() or not path.parts:
        return candidate
    if path.parts[0] == "infra":
        return (infra_root(workspace_root) / Path(*path.parts[1:])).resolve()
    if path.parts[0] == "train":
        component = Path(workspace_root) / "leadvla-train" / path
        if component.exists():
            return component.resolve()
        compatibility = Path(workspace_root) / "leadinfra" / path
        return compatibility.resolve()
    return candidate
