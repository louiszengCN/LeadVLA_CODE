from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any

from infra.tools.server import wait_for_carla
from leadbench.policies.registry import POLICY_NAMES
from leadbench.runner.failure_protocol import effective_failure_rules as resolve_failure_rules
from leadbench.runner.model import build_vla_runtime
from leadbench.workspace import resolve_workspace_path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve(value: str | Path, *, relative_to: Path = REPO_ROOT) -> Path:
    return resolve_workspace_path(value, workspace_root=REPO_ROOT, relative_to=relative_to)


def _write(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _small_file_identity(path: Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    payload = resolved.read_bytes()
    return {
        "path": str(resolved),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _model_identity(
    plan: dict[str, Any],
    policy: str,
    checkpoint_override: Path | None,
    controller_stop_scale_threshold_override: float | None = None,
    model_config_override: Path | None = None,
) -> dict[str, Any] | None:
    if policy == "expert":
        return None
    model = plan.get("models", {}).get(policy, plan.get("model"))
    if model is None:
        raise ValueError(f"run plan has no model profile for policy {policy!r}")
    checkpoint = (
        Path(checkpoint_override).expanduser().resolve()
        if checkpoint_override is not None
        else _resolve(model["checkpoint"])
    )
    stat = checkpoint.stat()
    return {
        "policy": str(policy),
        "version": str(model.get("version", policy)),
        "checkpoint": str(checkpoint),
        "checkpoint_size_bytes": int(stat.st_size),
        "checkpoint_mtime_ns": int(stat.st_mtime_ns),
        "model_config": _small_file_identity(
            Path(model_config_override).expanduser().resolve()
            if model_config_override is not None
            else _resolve(model["model_config"])
        ),
        "base_vlm": str(_resolve(model["base_vlm"])),
        "device": str(model.get("device", "cuda")),
        "dtype": str(model.get("dtype", "bf16")),
        "decision_interval_frames": int(model.get("decision_interval_frames", 2)),
        "controller_lookahead_m": float(model.get("controller_lookahead_m", 0.8)),
        "controller_stop_scale_threshold": float(
            model.get("controller_stop_scale_threshold", 1e-3)
            if controller_stop_scale_threshold_override is None
            else controller_stop_scale_threshold_override
        ),
    }


def _assert_rpc_port_available(host: str, port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.25)
        if probe.connect_ex((host, int(port))) == 0:
            raise RuntimeError(
                f"CARLA RPC port {port} is already occupied; select another "
                "--port or stop the existing server"
            )


def _next_preserved_path(root: Path, stem: str) -> Path:
    candidate = root / stem
    suffix = 2
    while candidate.exists():
        candidate = root / f"{stem}__retry_{suffix:02d}"
        suffix += 1
    return candidate


def _complete(
    root: Path,
    *,
    expected_spec_sha256: str | None = None,
    require_debug_video: bool = True,
) -> bool:
    if not all(
        (root / name).is_file() for name in ("episode.json", "summary.json", "frames.jsonl")
    ):
        return False
    try:
        summary = json.loads((root / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False

    if (
        require_debug_video
        and not bool(summary.get("benchmark_failure", False))
        and not (root / "debug.mp4").is_file()
    ):
        return False
    if expected_spec_sha256 is None:
        return True
    try:
        metadata = json.loads((root / "episode.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return metadata.get("episode_spec", {}).get("spec_sha256") == expected_spec_sha256


def _promote_repeated_runtime_failure(
    episode_root: Path,
    attempt_records: list[dict[str, Any]],
    *,
    expected_spec_sha256: str,
    minimum_frames: int = 100,
) -> Path | None:
    runtime_attempts = [
        item
        for item in attempt_records
        if "after the CARLA worker died" in str(item.get("error", ""))
        and item.get("preserved_artifact")
    ]
    if len(runtime_attempts) < 2:
        return None
    candidates: list[tuple[int, Path, dict[str, Any]]] = []
    for item in runtime_attempts:
        path = Path(item["preserved_artifact"])
        metadata_path = path / "episode.json"
        frames_path = path / "frames.jsonl"
        if not metadata_path.is_file() or not frames_path.is_file():
            continue
        try:
            metadata = json.loads(metadata_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if metadata.get("episode_spec", {}).get("spec_sha256") != expected_spec_sha256:
            continue
        with frames_path.open() as stream:
            frame_count = sum(1 for line in stream if line.strip())
        if frame_count >= minimum_frames:
            candidates.append((frame_count, path, item))
    if not candidates or episode_root.exists():
        return None
    frame_count, selected, selected_record = max(candidates, key=lambda value: value[0])
    selected.rename(episode_root)
    metadata = json.loads((episode_root / "episode.json").read_text())
    summary = {
        "frames": frame_count,
        "complete": True,
        "route_complete": False,
        "benchmark_failure": True,
        "termination_reason": "repeated_carla_runtime_failure_after_partial_rollout",
        "rollout_policy_id": metadata.get("rollout_policy_id", metadata.get("policy_id")),
        "runtime_failure_attempt_count": len(runtime_attempts),
        "promoted_from": str(selected),
    }
    _write(episode_root / "summary.json", summary)
    selected_record["promoted_partial_failure"] = str(episode_root)
    return episode_root


def _stop_server(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)


def _prepare_engine_ini(
    runtime_config: dict[str, Any],
    logs: Path,
    port: int,
    runtime_config_path: Path | None = None,
) -> tuple[Path, Path]:
    template_value = runtime_config.get("engine_ini_template")
    if not template_value:
        raise ValueError("CARLA runtime config must define engine_ini_template")
    template = Path(str(template_value)).expanduser()
    if not template.is_absolute() and runtime_config_path is not None:
        template = Path(runtime_config_path).resolve().parent.parent / template
    template = template.resolve()
    if not template.is_file():
        raise FileNotFoundError(template)
    frozen_template = logs / "carla_engine.template.ini"
    if frozen_template.exists():
        if frozen_template.read_bytes() != template.read_bytes():
            raise ValueError(
                f"configured Engine.ini template drifted since this suite began: {template}"
            )
    else:
        shutil.copyfile(template, frozen_template)

    runtime_ini = logs / f"carla_engine_port_{port}.runtime.ini"
    shutil.copyfile(frozen_template, runtime_ini)
    return runtime_ini, frozen_template


def _runtime_fingerprint(
    runtime_config_path: Path,
    runtime_ini: Path,
    frozen_engine_template: Path,
    launcher: Path,
    launcher_prefix_arguments: list[str],
    port: int,
    launch_with_pty: bool,
    server_lifecycle: str,
    restart_cooldown_seconds: float,
    inter_episode_cooldown_seconds: float,
    display: str | None,
) -> dict[str, Any]:
    return {
        "runtime_config": str(runtime_config_path),
        "engine_ini": str(runtime_ini),
        "engine_template": str(frozen_engine_template),
        "engine_template_sha256": hashlib.sha256(frozen_engine_template.read_bytes()).hexdigest(),
        "launcher": str(launcher),
        "launcher_prefix_arguments": list(launcher_prefix_arguments),
        "launch_protocol": (
            "pty_script_engine_ini_v1"
            if launch_with_pty
            else "direct_shipping_binary_engine_ini_v2"
        ),
        "server_lifecycle": server_lifecycle,
        "rpc_port": int(port),
        "restart_cooldown_seconds": float(restart_cooldown_seconds),
        "inter_episode_cooldown_seconds": float(inter_episode_cooldown_seconds),
        "display": display,
        "arguments": [
            *launcher_prefix_arguments,
            "-RenderOffScreen",
            f"-EngineINI={runtime_ini}",
            "-quality-level=Epic",
            "-nosound",
            f"-carla-rpc-port={port}",
        ],
    }


def _policy_runtime(
    plan: dict[str, Any],
    policy: str,
    checkpoint_override: Path | None = None,
    *,
    controller_stop_scale_threshold_override: float | None = None,
    model_config_override: Path | None = None,
):
    if policy == "expert":
        return None
    model = plan.get("models", {}).get(policy, plan.get("model"))
    if model is None:
        raise ValueError(f"run plan has no model profile for policy {policy!r}")
    required = {
        key: (
            Path(checkpoint_override).expanduser().resolve()
            if key == "checkpoint" and checkpoint_override is not None
            else (
                Path(model_config_override).expanduser().resolve()
                if key == "model_config" and model_config_override is not None
                else _resolve(model[key])
            )
        )
        for key in ("checkpoint", "model_config", "base_vlm")
    }
    for path in required.values():
        if not path.exists():
            raise FileNotFoundError(path)
    return build_vla_runtime(
        checkpoint=required["checkpoint"],
        model_config=required["model_config"],
        base_vlm=required["base_vlm"],
        device=str(model.get("device", "cuda")),
        dtype=str(model.get("dtype", "bf16")),
        decision_interval_frames=int(model.get("decision_interval_frames", 2)),
        controller_lookahead_m=float(model.get("controller_lookahead_m", 0.8)),
        controller_stop_scale_threshold=float(
            model.get("controller_stop_scale_threshold", 1e-3)
            if controller_stop_scale_threshold_override is None
            else controller_stop_scale_threshold_override
        ),
        version=str(model.get("version", "v3_5")),
    )


def _ordered_episodes(
    plan: dict[str, Any],
    selected_episode_ids: set[str] | None = None,
    max_episodes: int | None = None,
) -> list[tuple[int, dict[str, Any]]]:
    indexed = list(enumerate(plan["episodes"], start=1))
    if selected_episode_ids is not None:
        known = {item["episode_id"] for _, item in indexed}
        unknown = selected_episode_ids - known
        if unknown:
            raise ValueError(f"unknown episode IDs: {sorted(unknown)}")
        indexed = [row for row in indexed if row[1]["episode_id"] in selected_episode_ids]
    if max_episodes is not None:
        indexed = indexed[:max_episodes]
    if bool(plan.get("execution", {}).get("group_by_map", False)):
        indexed.sort(key=lambda row: (str(row[1]["map"]), row[0]))
    return indexed


def run_suite(
    plan_path: Path,
    output: Path,
    *,
    policy: str,
    port: int,
    selected_episode_ids: set[str] | None = None,
    max_episodes: int | None = None,
    continue_on_error: bool = False,
    checkpoint_override: Path | None = None,
    controller_stop_scale_threshold_override: float | None = None,
    record_debug_video_all: bool = False,
    failure_rule_overrides: dict[str, Any] | None = None,
    image_recording_mode_override: str | None = None,
    disable_debug_video: bool = False,
    model_config_override: Path | None = None,
) -> dict[str, Any]:
    if policy not in POLICY_NAMES:
        raise ValueError("unsupported registered LeadBench policy")
    if record_debug_video_all and disable_debug_video:
        raise ValueError("record_debug_video_all and disable_debug_video are mutually exclusive")
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    model_config_override = (
        None
        if model_config_override is None
        else Path(model_config_override).expanduser().resolve()
    )
    plan_identity = _small_file_identity(plan_path)
    metric_config_identity = _small_file_identity(_resolve(plan["metric_config"]))
    model_identity = _model_identity(
        plan,
        policy,
        checkpoint_override,
        controller_stop_scale_threshold_override,
        model_config_override,
    )
    effective_failure_rules = resolve_failure_rules(
        plan.get("failure_rules"), failure_rule_overrides
    )
    indexed_episodes = _ordered_episodes(plan, selected_episode_ids, max_episodes)
    if not indexed_episodes:
        raise ValueError("run selection is empty")
    recording = dict(plan.get("recording", {}))
    image_recording_mode = str(image_recording_mode_override or recording.get("mode", "full"))
    image_stride = int(recording.get("image_stride", 1))
    if image_recording_mode not in {"full", "metrics_only", "state_only"}:
        raise ValueError("recording.mode must be full, metrics_only, or state_only")
    if image_stride < 1:
        raise ValueError("recording.image_stride must be at least one")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    manifest_path = output / "suite_run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("benchmark_id") != plan["benchmark_id"] or manifest.get("policy") != policy:
            raise ValueError("existing output belongs to another benchmark or policy")
        for key, expected in {
            "plan_identity": plan_identity,
            "evaluation_protocol": dict(plan.get("evaluation_protocol", {})),
            "failure_rules": effective_failure_rules,
            "metric_config_identity": metric_config_identity,
            "model_identity": model_identity,
        }.items():
            observed = manifest.get(key)
            if observed is not None and observed != expected:
                raise ValueError(f"existing output uses another {key.replace('_', ' ')}")
        expected_override = (
            None if checkpoint_override is None else str(Path(checkpoint_override).resolve())
        )
        if manifest.get("checkpoint_override") != expected_override:
            raise ValueError("existing output uses another checkpoint override")
        expected_model_config_override = (
            None if model_config_override is None else str(model_config_override)
        )
        if manifest.get("model_config_override") != expected_model_config_override:
            raise ValueError("existing output uses another model config override")
        expected_recording = {
            "mode": image_recording_mode,
            "image_stride": image_stride,
        }
        if manifest.get("recording") != expected_recording:
            raise ValueError("existing output uses another recording contract")
        if manifest.get("execution") != dict(plan.get("execution", {})):
            raise ValueError("existing output uses another execution-order contract")
        if bool(manifest.get("record_debug_video_all", False)) != bool(record_debug_video_all):
            raise ValueError("existing output uses another debug-video contract")
        if bool(manifest.get("disable_debug_video", False)) != bool(disable_debug_video):
            raise ValueError("existing output uses another no-video contract")
    else:
        manifest = {
            "schema_version": 1,
            "benchmark_id": plan["benchmark_id"],
            "policy": policy,
            "checkpoint_override": (
                None if checkpoint_override is None else str(Path(checkpoint_override).resolve())
            ),
            "model_config_override": (
                None if model_config_override is None else str(model_config_override)
            ),
            "plan": str(plan_path),
            "plan_identity": plan_identity,
            "evaluation_protocol": dict(plan.get("evaluation_protocol", {})),
            "failure_rules": effective_failure_rules,
            "metric_config_identity": metric_config_identity,
            "model_identity": model_identity,
            "port": int(port),
            "status": "running",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "execution": dict(plan.get("execution", {})),
            "recording": {
                "mode": image_recording_mode,
                "image_stride": image_stride,
            },
            "record_debug_video_all": bool(record_debug_video_all),
            "disable_debug_video": bool(disable_debug_video),
            "episodes": {},
        }
        _write(manifest_path, manifest)

    runtime_config_path = _resolve(plan["carla_runtime_config"])
    runtime_config = json.loads(runtime_config_path.read_text())["carla"]
    _assert_rpc_port_available("127.0.0.1", port)
    carla_root = _resolve(runtime_config["root"])
    launcher = carla_root / runtime_config.get("executable", "CarlaUE4.sh")
    if not launcher.is_file():
        raise FileNotFoundError(launcher)
    launcher_prefix_arguments = [
        str(value) for value in runtime_config.get("executable_prefix_arguments", [])
    ]
    adapter = os.environ.get("CARLA_GRAPHICS_ADAPTER")
    if adapter is not None:
        launcher_prefix_arguments.append(f"-graphicsadapter={int(adapter)}")
    base_config = _resolve(plan["base_infra_config"])
    runtime_ini, frozen_engine_template = _prepare_engine_ini(
        runtime_config, logs, port, runtime_config_path
    )
    launch_with_pty = bool(runtime_config.get("launch_with_pty", False))
    server_lifecycle = str(runtime_config.get("server_lifecycle", "episode"))
    if server_lifecycle not in {"episode", "suite"}:
        raise ValueError("carla.server_lifecycle must be 'episode' or 'suite'")
    restart_cooldown_seconds = float(runtime_config.get("restart_cooldown_seconds", 2.0))
    inter_episode_cooldown_seconds = float(
        runtime_config.get("inter_episode_cooldown_seconds", 2.0)
    )
    display_value = runtime_config.get("display")
    frozen_display = (
        None if display_value is None or str(display_value).strip() == "" else str(display_value)
    )
    runtime_fingerprint = _runtime_fingerprint(
        runtime_config_path,
        runtime_ini,
        frozen_engine_template,
        launcher,
        launcher_prefix_arguments,
        port,
        launch_with_pty,
        server_lifecycle,
        restart_cooldown_seconds,
        inter_episode_cooldown_seconds,
        frozen_display,
    )
    existing_runtime_fingerprint = manifest.get("runtime_fingerprint")
    if existing_runtime_fingerprint is None and manifest.get("episodes"):
        raise ValueError(
            "existing output predates the frozen GC-safe CARLA runtime; "
            "use a new output directory instead of mixing runtime contracts"
        )
    if (
        existing_runtime_fingerprint is not None
        and existing_runtime_fingerprint != runtime_fingerprint
    ):
        raise ValueError("existing output uses another CARLA runtime fingerprint")
    manifest["runtime_fingerprint"] = runtime_fingerprint
    _write(manifest_path, manifest)
    env = os.environ.copy()
    if frozen_display is None:
        env.pop("DISPLAY", None)
    else:
        env["DISPLAY"] = frozen_display
    env.update(
        {
            "VK_ICD_FILENAMES": runtime_config["vulkan_icd"],
            "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
        }
    )
    worker_env = env.copy()

    runtime = None
    persistent_server: subprocess.Popen | None = None
    try:
        for execution_index, (plan_index, episode) in enumerate(indexed_episodes, start=1):
            episode_id = str(episode["episode_id"])
            episode_root = output / episode_id
            spec_path = _resolve(episode["spec"], relative_to=plan_path.parent)
            expected_spec_sha256 = json.loads(spec_path.read_text())["spec_sha256"]
            visualization = plan.get("visualization")
            if disable_debug_video:
                record_debug_video = False
            elif record_debug_video_all or visualization is None:
                record_debug_video = True
            else:
                visualization_policies = set(
                    visualization.get("policies", [visualization.get("policy", "v3_5")])
                )
                explicit_video_episodes = {
                    str(value) for value in visualization.get("episode_ids", [])
                }
                interval = visualization.get("every_n_episodes")
                record_debug_video = policy in visualization_policies and (
                    episode_id in explicit_video_episodes
                    or (interval is not None and (plan_index - 1) % int(interval) == 0)
                )
            if _complete(
                episode_root,
                expected_spec_sha256=expected_spec_sha256,
                require_debug_video=record_debug_video,
            ):
                episode_record = dict(manifest["episodes"].get(episode_id, {}))
                episode_record.update(
                    status="complete",
                    resume="existing_artifact",
                    difficulty_cell=episode["difficulty_cell"],
                )
                manifest["episodes"][episode_id] = episode_record
                _write(manifest_path, manifest)
                print(
                    f"[{execution_index}/{len(indexed_episodes)}] SKIP {episode_id}",
                    flush=True,
                )
                continue
            if episode_root.exists():
                failed_root = output / "failed_attempts"
                failed_root.mkdir(exist_ok=True)
                preserved = _next_preserved_path(failed_root, f"{episode_id}__interrupted_resume")
                episode_root.rename(preserved)
                print(
                    f"[{execution_index}/{len(indexed_episodes)}] "
                    "PRESERVE interrupted artifact "
                    f"{preserved.name}",
                    flush=True,
                )
            carla_command = [
                str(launcher),
                *launcher_prefix_arguments,
                "-RenderOffScreen",
                f"-EngineINI={runtime_ini}",
                "-quality-level=Epic",
                "-nosound",
                f"-carla-rpc-port={port}",
            ]

            manifest["episodes"][episode_id] = {
                "status": "starting_carla",
                "difficulty_cell": episode["difficulty_cell"],
                "plan_index": plan_index,
                "execution_index": execution_index,
                "map": episode["map"],
                "spec": str(spec_path),
                "startup_attempts": [],
                "rollout_attempts": [],
            }
            _write(manifest_path, manifest)
            maximum_rollout_attempts = int(runtime_config.get("rollout_attempts", 3))
            startup_attempts = int(runtime_config.get("server_start_attempts", 3))
            completed = False
            last_error: Exception | None = None
            for rollout_attempt in range(1, maximum_rollout_attempts + 1):
                verb = "START" if rollout_attempt == 1 else "RETRY EPISODE"
                print(
                    f"[{execution_index}/{len(indexed_episodes)}] "
                    f"{verb} {episode_id} "
                    f"({rollout_attempt}/{maximum_rollout_attempts})",
                    flush=True,
                )
                attempt_record: dict[str, Any] = {
                    "attempt": rollout_attempt,
                    "status": "starting_carla",
                    "startup_attempts": [],
                }
                manifest["episodes"][episode_id]["rollout_attempts"].append(attempt_record)
                server = None
                server_log_handle = None
                try:
                    if (
                        server_lifecycle == "suite"
                        and persistent_server is not None
                        and persistent_server.poll() is None
                    ):
                        server = persistent_server
                        startup_record = {
                            "attempt": 0,
                            "status": "reused",
                            "pid": server.pid,
                        }
                        attempt_record["startup_attempts"].append(startup_record)
                        manifest["episodes"][episode_id]["startup_attempts"].append(startup_record)
                    elif server_lifecycle == "suite":
                        persistent_server = None
                    for startup_attempt in range(1, startup_attempts + 1) if server is None else ():
                        server_log = logs / (
                            f"{episode_id}.rollout{rollout_attempt:02d}."
                            f"startup{startup_attempt:02d}.log"
                        )
                        if launch_with_pty:
                            import shlex

                            command = [
                                "script",
                                "--quiet",
                                "--flush",
                                "--return",
                                "--command",
                                shlex.join(carla_command),
                                str(server_log),
                            ]
                            server = subprocess.Popen(
                                command,
                                cwd=carla_root,
                                env=env,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.STDOUT,
                                start_new_session=True,
                            )
                        else:
                            server_log_handle = server_log.open("w")
                            server = subprocess.Popen(
                                carla_command,
                                cwd=carla_root,
                                env=env,
                                stdout=server_log_handle,
                                stderr=subprocess.STDOUT,
                                start_new_session=True,
                            )
                            server_log_handle.close()
                            server_log_handle = None
                        try:
                            wait_for_carla(
                                "127.0.0.1",
                                port,
                                server,
                                float(runtime_config["startup_timeout_seconds"]),
                            )
                            startup_record = {
                                "attempt": startup_attempt,
                                "status": "ready",
                                "log": str(server_log),
                            }
                            attempt_record["startup_attempts"].append(startup_record)
                            manifest["episodes"][episode_id]["startup_attempts"].append(
                                startup_record
                            )
                            if server_lifecycle == "suite":
                                persistent_server = server
                            break
                        except (RuntimeError, TimeoutError) as error:
                            startup_record = {
                                "attempt": startup_attempt,
                                "status": "failed",
                                "log": str(server_log),
                                "error": f"{type(error).__name__}: {error}",
                            }
                            attempt_record["startup_attempts"].append(startup_record)
                            manifest["episodes"][episode_id]["startup_attempts"].append(
                                startup_record
                            )
                            _stop_server(server)
                            server = None
                            if server_log_handle is not None:
                                server_log_handle.close()
                                server_log_handle = None
                            _write(manifest_path, manifest)
                            if startup_attempt < startup_attempts:
                                print(
                                    f"[{execution_index}/{len(indexed_episodes)}] "
                                    f"RETRY CARLA {episode_id} "
                                    f"({startup_attempt}/{startup_attempts})",
                                    flush=True,
                                )
                                time.sleep(restart_cooldown_seconds)
                    if server is None:
                        raise RuntimeError("CARLA startup exhausted without a live worker")
                    manifest["episodes"][episode_id]["status"] = "running"
                    attempt_record["status"] = "running"
                    _write(manifest_path, manifest)
                    started = time.time()
                    worker_log = logs / (f"{episode_id}.rollout{rollout_attempt:02d}.worker.log")
                    worker_command = [
                        sys.executable,
                        "-m",
                        "leadbench.runner.episode_worker",
                        "--plan",
                        str(plan_path),
                        "--policy",
                        policy,
                        "--config",
                        str(base_config),
                        "--episode-spec",
                        str(spec_path),
                        "--output",
                        str(output),
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--image-recording-mode",
                        image_recording_mode,
                        "--image-stride",
                        str(image_stride),
                    ]
                    if record_debug_video:
                        worker_command.append("--record-debug-video")
                    if checkpoint_override is not None:
                        worker_command.extend(
                            ["--checkpoint", str(Path(checkpoint_override).resolve())]
                        )
                    if model_config_override is not None:
                        worker_command.extend(["--model-config", str(model_config_override)])
                    if controller_stop_scale_threshold_override is not None:
                        worker_command.extend(
                            [
                                "--controller-stop-scale-threshold",
                                str(controller_stop_scale_threshold_override),
                            ]
                        )
                    worker_command.extend(
                        [
                            "--effective-failure-rules-json",
                            json.dumps(effective_failure_rules, separators=(",", ":")),
                        ]
                    )
                    attempt_record["worker_log"] = str(worker_log)
                    with worker_log.open("w") as worker_stream:
                        worker_process = subprocess.Popen(
                            worker_command,
                            cwd=REPO_ROOT,
                            env=worker_env,
                            stdout=worker_stream,
                            stderr=subprocess.STDOUT,
                        )
                        simulator_died_first = False
                        while worker_process.poll() is None:
                            if server.poll() is not None:
                                simulator_died_first = True
                                worker_process.terminate()
                                try:
                                    worker_process.wait(timeout=5)
                                except subprocess.TimeoutExpired:
                                    worker_process.kill()
                                    worker_process.wait(timeout=5)
                                break
                            time.sleep(0.5)
                        worker_return_code = worker_process.wait()
                    if worker_return_code != 0:
                        reason = " after the CARLA worker died" if simulator_died_first else ""
                        raise RuntimeError(
                            "episode worker exited with code "
                            f"{worker_return_code}{reason}; see {worker_log}"
                        )
                    if not _complete(
                        episode_root,
                        expected_spec_sha256=expected_spec_sha256,
                        require_debug_video=record_debug_video,
                    ):
                        raise RuntimeError("Infra returned without a complete episode artifact")
                    wall_seconds = time.time() - started
                    episode_summary = json.loads((episode_root / "summary.json").read_text())
                    benchmark_failure = bool(episode_summary.get("benchmark_failure", False))
                    attempt_record.update(
                        status="complete",
                        wall_seconds=wall_seconds,
                        server_exit_code=server.poll(),
                        benchmark_failure=benchmark_failure,
                    )
                    manifest["episodes"][episode_id].update(
                        status="complete",
                        wall_seconds=wall_seconds,
                        server_exit_code=server.poll(),
                        benchmark_failure=benchmark_failure,
                        termination_reason=episode_summary.get("termination_reason"),
                    )
                    _write(manifest_path, manifest)
                    outcome = "SCORED FAILURE" if benchmark_failure else "PASS"
                    print(
                        f"[{execution_index}/{len(indexed_episodes)}] {outcome} {episode_id}",
                        flush=True,
                    )
                    completed = True
                except Exception as error:
                    last_error = error
                    attempt_record.update(
                        status="failed",
                        error=f"{type(error).__name__}: {error}",
                        server_exit_code=None if server is None else server.poll(),
                    )
                    manifest["episodes"][episode_id].update(
                        status="retrying"
                        if rollout_attempt < maximum_rollout_attempts
                        else "failed",
                        error=attempt_record["error"],
                        server_exit_code=attempt_record["server_exit_code"],
                    )
                    _write(manifest_path, manifest)
                finally:
                    if server is not None and (server_lifecycle == "episode" or not completed):
                        _stop_server(server)
                        if server is persistent_server:
                            persistent_server = None
                    if server_log_handle is not None:
                        server_log_handle.close()
                if completed:
                    break
                if episode_root.exists():
                    failed_root = output / "failed_attempts"
                    failed_root.mkdir(exist_ok=True)
                    preserved = _next_preserved_path(
                        failed_root,
                        f"{episode_id}__rollout_{rollout_attempt:02d}",
                    )
                    episode_root.rename(preserved)
                    attempt_record["preserved_artifact"] = str(preserved)
                    _write(manifest_path, manifest)

                if rollout_attempt >= maximum_rollout_attempts:
                    promoted = _promote_repeated_runtime_failure(
                        episode_root,
                        manifest["episodes"][episode_id]["rollout_attempts"],
                        expected_spec_sha256=expected_spec_sha256,
                        minimum_frames=int(
                            runtime_config.get("minimum_scorable_failure_frames", 100)
                        ),
                    )
                    if promoted is not None:
                        completed = True
                        manifest["episodes"][episode_id].update(
                            status="complete",
                            benchmark_failure=True,
                            termination_reason=(
                                "repeated_carla_runtime_failure_after_partial_rollout"
                            ),
                        )
                        _write(manifest_path, manifest)
                        print(
                            f"[{execution_index}/{len(indexed_episodes)}] "
                            f"SCORED FAILURE {episode_id}",
                            flush=True,
                        )
                        break
                if rollout_attempt < maximum_rollout_attempts:
                    time.sleep(restart_cooldown_seconds)
            if not completed:
                promoted = _promote_repeated_runtime_failure(
                    episode_root,
                    manifest["episodes"][episode_id]["rollout_attempts"],
                    expected_spec_sha256=expected_spec_sha256,
                    minimum_frames=int(runtime_config.get("minimum_scorable_failure_frames", 100)),
                )
                if promoted is not None:
                    completed = True
                    manifest["episodes"][episode_id].update(
                        status="complete",
                        benchmark_failure=True,
                        termination_reason=("repeated_carla_runtime_failure_after_partial_rollout"),
                    )
                    _write(manifest_path, manifest)
                    print(
                        f"[{execution_index}/{len(indexed_episodes)}] SCORED FAILURE {episode_id}",
                        flush=True,
                    )
            if not completed:
                manifest["status"] = "failed"
                _write(manifest_path, manifest)
                assert last_error is not None
                if not continue_on_error:
                    raise last_error
                print(
                    f"[{execution_index}/{len(indexed_episodes)}] "
                    f"FAIL {episode_id}: "
                    f"{type(last_error).__name__}: {last_error}",
                    flush=True,
                )
            time.sleep(inter_episode_cooldown_seconds)
    finally:
        if persistent_server is not None:
            _stop_server(persistent_server)
        if runtime is not None:
            runtime.close()
    failed_count = sum(item.get("status") == "failed" for item in manifest["episodes"].values())
    manifest["status"] = "complete" if failed_count == 0 else "complete_with_failures"
    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["completed_episode_count"] = sum(
        item.get("status") == "complete" for item in manifest["episodes"].values()
    )
    manifest["failed_episode_count"] = failed_count
    _write(manifest_path, manifest)
    return manifest
