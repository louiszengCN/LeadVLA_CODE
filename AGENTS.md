# Download the repo, then send AGENTS.md to your agent

[Download LeadVLA as a ZIP](https://github.com/louiszengCN/LeadVLA_CODE/archive/refs/heads/main.zip) · [Open the raw AGENTS.md file](https://raw.githubusercontent.com/louiszengCN/LeadVLA_CODE/main/AGENTS.md)

Unzip the repository, open the folder in your coding agent and share this file. Paste the prompt below to get started.

```text
Open https://github.com/louiszengCN/LeadVLA_CODE or use the existing checkout.
Read AGENTS.md and verify all 108 LeadBench scenarios.
If the model and simulator are ready, run one T1 episode and report how it ended.
Otherwise, list the missing assets and point me to the setup instructions.
```

Work from the repository root. Pick the smallest check that answers the user's request. Use a fresh environment and fresh outputs. Preserve existing runs. Do not start a full benchmark, a large download or a long training job when the user only asks to inspect the code.

## Start here

1. For a suite-only check, install `requirements.txt` and run `python -m leadbench.tools.verify_suite`. No model or simulator is needed. For all other tasks, read [Setup](QUICKSTART.md#setup). Use Linux x86-64 and Python 3.10. For model tasks, install the CUDA build of PyTorch and the pinned public StarVLA checkout shown there. Check that StarVLA imports from that checkout. For simulation, read [Runtime compatibility](RUNTIME.md) and check the client, server, maps, Vulkan device and available ports.
2. Run `python -m leadbench.tools.verify_suite`. Expect 108 scenarios and 41 routes. With PyTorch installed, run `python -m pytest -q` for the full test suite. These checks alone do not exercise the GPU or simulator.
3. Inspect the task-specific assets below. Use local assets first. If an asset is missing, use the release links supplied by the user or project. Report missing files if no verified release is available. Never substitute a different simulator or checkpoint. Keep tokens out of commands, files and reports.
4. Run one smoke test. Report the command, revision, result, output path and any remaining blocker. Distinguish successful execution from a successful task and from reproduction of paper metrics.

## Assets

| Task | Required assets beyond code and dependencies |
| --- | --- |
| Predict | CUDA with BF16, StarVLA, Qwen base and T1 |
| Train the example | CUDA with BF16, StarVLA and Qwen base |
| Record or run the expert | Matching CARLA server and wheel, NVIDIA Vulkan |
| Evaluate T1 | Both prediction and simulation requirements |

Use only the files needed for the requested task. Check local assets first. Ask before replacing an existing runtime, changing an active Python environment or starting a large download that the user did not request.

**Model.** After [setup](QUICKSTART.md#setup), download the [Qwen base](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) for training or prediction. The second command installs [T1](https://huggingface.co/tianlezeng/LeadVLA) for prediction and evaluation.

```bash
hf download Qwen/Qwen3-VL-2B-Instruct --local-dir models/Qwen3-VL-2B-Instruct
python -m leadvla.fetch --repo tianlezeng/LeadVLA --revision 885bedb60daf08bd919e3ed527dc6cf245a2432e
```

The helper checks the release configuration and SHA-256 before linking the checkpoint from the Hub cache. Keep the cached file available. For offline use, place verified copies at the [documented paths](QUICKSTART.md#setup).

**Simulation.** The LeadInfra simulator is built on Unreal Engine 4 (UE4) and CARLA. Follow [Install](RUNTIME.md#install) to download the [LeadInfra package](https://huggingface.co/datasets/tianlezeng/LeadInfra), check both files and install the wheel. Use the published revision and checksums in that guide. The matching scenarios are included in this repository. Skip the separate scenario ZIP when working from the source tree.

## Predict and inspect the states

```bash
python -m leadvla.example observation.npz
python -m leadvla.infer observation.npz --states --output outputs/action.json
python - <<'PY'
import json
import numpy as np
from pathlib import Path

a = json.loads(Path("outputs/action.json").read_text())
w = np.asarray(a["waypoints_local"])
assert w.shape == (24, 3) and np.isfinite(w).all()
assert np.isfinite(a["scale"]) and np.isfinite(a["scale_profile"]).all()
s = a["states"]
assert len(s["target_bbox"]) == 4
for key in ("target_lateral", "target_distance", "target_observation", "target_motion", "formation_state"):
    assert isinstance(s[key], str) and s[key]
print(s)
PY
```

The generated input uses blank images. Use synchronized real observations to assess behavior. The six outputs correspond to the target box, lateral position, distance relation, visibility, motion and formation in paper Table 6. The T1 residual branch uses lateral and formation probabilities. The pace branch uses the original action queries. Omit `--states` for the standard trajectory-only interface.

## Simulate, collect or train

- **Evaluate T1.** Run `python -m leadbench.tools.run_suite --policy leadvla_t1 --max-episodes 1 --output outputs/smoke`. Inspect the episode summary and termination reason. For a full result, use the complete suite and matching manifest in [LeadBench](QUICKSTART.md#leadbench). Never report a partial run as the benchmark score.
- **Record.** Run `python -m infra.collect --output outputs/demo --port 2000` with free adjacent ports. Check synchronized front and rear observations, frame and label counts, and the label report. The runner starts its own server. A pilot capture needs review before training.
- **Train.** Run the [one-step check](TRAINING.md#one-step-check) on synthetic data. Verify a finite loss, one optimizer step and validation. The pilot check in the same guide consumes a fresh capture. Keep benchmark episodes out of training. The original training corpus is excluded.

If a step fails, report the first actionable error and the checks already completed. Do not change scoring flags, relax checkpoint loading or disable validation to make a test pass.
