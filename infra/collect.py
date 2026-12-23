import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from infra.tools.postprocess_v3_5_labels import process_episode
from infra.tools.server import wait_for_carla
from leadbench.runner.suite import _assert_rpc_port_available, _prepare_engine_ini, _stop_server


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "infra/configs"


def main():
    parser = argparse.ArgumentParser(description="Record an expert rollout with synchronized sensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--config", type=Path, default=CONFIGS / "collect.json")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--formation", default="near-left")
    choice.add_argument("--episode-spec", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    _assert_rpc_port_available("127.0.0.1", args.port)
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    config = CONFIGS / "runtime.json"
    runtime = json.loads(config.read_text())["carla"]
    carla = ROOT / runtime["root"]
    ini, _ = _prepare_engine_ini(runtime, logs, args.port, config)
    command = [str(carla / runtime["executable"]), *runtime["executable_prefix_arguments"]]
    if "CARLA_GRAPHICS_ADAPTER" in os.environ:
        command.append(f"-graphicsadapter={int(os.environ['CARLA_GRAPHICS_ADAPTER'])}")
    command.extend(["-RenderOffScreen", f"-EngineINI={ini}", "-quality-level=Epic",
                    "-nosound", f"-carla-rpc-port={args.port}"])
    env = dict(os.environ, VK_ICD_FILENAMES=runtime["vulkan_icd"], __GLX_VENDOR_LIBRARY_NAME="nvidia")
    env.pop("DISPLAY", None)
    worker = [sys.executable, "-m", "infra.tools.run_episode", "--config",
              str(args.config.resolve()), "--output", str(output), "--port", str(args.port)]
    if args.episode_spec:
        worker.extend(["--episode-spec", str(args.episode_spec.resolve())])
    else:
        worker.extend(["--formation", args.formation])
    with (logs / "carla.log").open("w") as log:
        process = subprocess.Popen(command, cwd=carla, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_for_carla("127.0.0.1", args.port, process, runtime["startup_timeout_seconds"])
            subprocess.run(worker, cwd=ROOT, env=env, check=True, timeout=runtime["episode_timeout_seconds"])
        finally:
            _stop_server(process)
    episodes = sorted(p.parent for p in output.glob("*/episode.json"))
    if not episodes:
        raise RuntimeError("No recorded episodes")
    contract = json.loads((CONFIGS / "train_data_contract_v1.json").read_text())
    for episode in episodes:
        report = process_episode(episode, contract)
        if not report["frame_count"]:
            raise RuntimeError(f"Empty capture in {episode}")
        print(f"{episode}  {report['frame_count']} labeled frames")


if __name__ == "__main__":
    main()
