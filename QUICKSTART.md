# LeadVLA setup and usage

[Agent quick start](AGENTS.md) · [Repository overview](README.md) · [Paper](https://arxiv.org/abs/2611.30149) · [Project](https://louiszengcn.github.io/LeadVLA_PAGE/)

LeadVLA guides a designated person along a reference route. The v3.5 T1 model uses front and rear RGB history, a route hint and an instruction to predict a pace and a local trajectory correction. Its path composer returns 24 robot-local poses at 0.2 s intervals.

| Task | Entry point |
| --- | --- |
| Predict a trajectory | `python -m leadvla.infer` |
| Record an expert demonstration | `python -m infra.collect` |
| Train or fine-tune a model | `python -m train.train_v3_5` |
| Evaluate a policy | `python -m leadbench.tools.run_suite` and `python -m leadbench.tools.evaluate` |

## Setup

Run commands from the repository root on Linux x86-64 with Python 3.10. Install PyTorch and torchvision for your CUDA environment. The reference environment uses torch 2.8.0 and torchvision 0.23.0 with CUDA 12.8. Use a BF16-capable GPU for the model and a working NVIDIA Vulkan driver for simulation.

For model tasks, use this public [StarVLA](https://github.com/starVLA/starVLA) revision. Keep the checkout outside this repository. The model requirements below cover the LeadVLA integration. For a scenario check or simulation-only work use `python -m pip install -r requirements.txt` and install the matching CARLA wheel only for simulation.

```bash
git clone https://github.com/starVLA/starVLA.git ../starVLA
git -C ../starVLA checkout --detach e8f8fbb1a60f521b6075a63258d898ae987f02a0
export LEADVLA_STARVLA_ROOT="$(cd ../starVLA && pwd)"
export PYTHONPATH="$PWD:$LEADVLA_STARVLA_ROOT"
python -m pip install -r requirements-model.txt
python -c 'import train.checkpoint, train.train_v3_5, starVLA; print(list(starVLA.__path__))'
python -m pytest -q
python -m leadbench.tools.verify_suite
```

## Download assets

For [T1 inference](https://huggingface.co/tianlezeng/LeadVLA) run both commands. For training from the Qwen base, run only the first. The helper validates the configuration and weights and links the cached checkpoint into `models/`.

```bash
hf download Qwen/Qwen3-VL-2B-Instruct --local-dir models/Qwen3-VL-2B-Instruct
python -m leadvla.fetch --repo tianlezeng/LeadVLA --revision 885bedb60daf08bd919e3ed527dc6cf245a2432e
```

For collection or closed-loop evaluation, install the [LeadInfra simulator and client](https://huggingface.co/datasets/tianlezeng/LeadInfra) using the [runtime guide](RUNTIME.md#install). The source checkout already contains the evaluation scenarios. For offline use, supply verified files at the following paths.

| Local location | Required content |
| --- | --- |
| `models/Qwen3-VL-2B-Instruct/` | [Qwen base model and processor](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) for training and inference |
| `models/leadvla_t1.pt` | T1 model weights for inference and learned-policy evaluation |
| `runtime/CARLA/` | LeadInfra simulator built on Unreal Engine 4 (UE4) and CARLA, including the G1 walker, Town maps, Engine and CarlaUE4 |
| Python environment | Matching CARLA CPython 3.10 wheel for recording and closed-loop evaluation |

For simulation, the expected executable is `runtime/CARLA/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping`. The package version alone does not identify a compatible simulator. See [runtime checks](RUNTIME.md#check-the-installation). The runner starts its own server. Use separate ports and new output directories for concurrent jobs.

## Inference

```bash
python -m leadvla.example observation.npz
python -m leadvla.infer observation.npz --output outputs/action.json
```

The example uses blank images to check the interface. For real observations, supply a NumPy archive with synchronized `front_bgr` and `rear_bgr` arrays of shape [T,H,W,3] in uint8, oldest first, sampled at 10 Hz. The latest 32 frames support the full history window. The input builder selects five past frames plus the current frame per view and resizes them to 384 × 384.

Include `instruction` as a scalar string, `scale_executed` as a scalar in [0,1], `path_origin` as [3], `path_reference` as [24,3] and `path_progress` as 24 strictly increasing positive arc lengths in metres. Poses use x forward, y left and yaw in radians. Outputs are `waypoints_local`, `scale` and `scale_profile`. Add `--states` to inspect the six predicted states from Appendix A, Table 6.

## LeadInfra collection

```bash
python -m infra.collect --output outputs/demo --port 2000
```

This starts CARLA, runs an expert demonstration on a standalone Town02 route, then records labels from the observations. Inspect the episode directory for front and rear RGB and depth images, `episode.json`, `frames.jsonl`, a label sidecar, `label_report.json` and `summary.json`. Use `--config` for a new collection configuration or `--episode-spec` for a custom scenario. The example is a pilot. Check image alignment, physical validity, labels and family splits before using a collection for training. Keep benchmark scenarios out of training.

## Training

The original training corpus is excluded. [Training instructions](TRAINING.md) include a programmatically generated example, the data contract and a one-step check. The provided YAML is an example for user-supplied data. It does not describe the original training budget.

## LeadBench

Start with a single rollout.

```bash
python -m leadbench.tools.run_suite --policy leadvla_t1 --max-episodes 1 --output outputs/smoke
```

For full scoring, run all 108 episodes and use the matching manifest.

```bash
python -m leadbench.tools.run_suite --policy leadvla_t1 --output outputs/t1
python -m leadbench.tools.evaluate \
  --manifest leadbench/suites/leadbench_108/benchmark_manifest.json \
  --artifact-root outputs/t1 --output outputs/metrics.json
```

Use `--checkpoint` to evaluate a compatible checkpoint. Use `--policy expert` for the simulator expert. The default paper protocol uses collision-based early termination. Overtake and follower-goal fast-fail flags are optional diagnostic settings. Keep their results separate. A completed simulation can still be a task failure.

The suite contains 36 Core, 36 Easy and 36 Constrained episodes. Use these fixed scenarios for reproducible comparisons. Scores do not establish performance on an independent test set. LSR uses equal weighting across the six difficulty and people-count cells. RF, TRS and SCS measure route fidelity, designated-person response and formation adherence. The default TRS mode is `paper_physical_v1`. Scenario IDs and hashes are release-specific. Use traces and manifests from the same release.

## Distribution

This source tree contains training, inference, collection and evaluation code, tests and the scenario resources needed to run them. Weights, third-party libraries, the simulator and training examples from the original corpus are excluded. The model and simulator are separate artifacts with their own distribution terms.
