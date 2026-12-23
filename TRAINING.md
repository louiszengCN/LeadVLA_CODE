# Training LeadVLA v3.5 T1

## One-step check

Use the environment in the [setup guide](QUICKSTART.md#setup) and place the Qwen base model under `models/`. In a fresh directory, create one synthetic record per split and exercise data loading, loss computation, backpropagation, one update and validation. This check freezes the vision-language backbone, uses batch size one and skips checkpoint writes.

```bash
python -m train.example example_data
python -m train.train_v3_5 \
  run_id=smoke datasets.vla_data.split_manifest=example_data/episode_split_manifest.json \
  trainer.max_train_steps=1 trainer.num_warmup_steps=0 \
  trainer.freeze_modules=qwen_vl_interface trainer.gradient_checkpointing=false \
  trainer.save_final=false trainer.validation.save_best=false \
  datasets.vla_data.per_device_batch_size=1 datasets.vla_data.num_workers=0 \
  trainer.validation.per_device_batch_size=1 trainer.validation.num_workers=0
```

## User-supplied episodes

Each row of the split manifest identifies an episode, its relative directory, its route family and its split. One family must only occur in one split. Use `train/example.py` for a minimal executable schema.

- `episode.json` contains the ID, camera metadata, trajectory horizon, sampling period and readiness status.
- `frames.jsonl` contains image paths, task phase, reference path, progress, origin, route hints, expert plan, pace and residual targets, along with validity masks.
- `labels.leadvla_v3_5_train_data_v1.jsonl` contains one aligned record per frame. It covers the bounding box, lateral position, distance, observation, motion, formation and sampling attributes.
- Image paths are relative to the episode directory. Use continuous zero-based frame IDs. Use separate train and validation route families.
- The validators in `train/data/schema.py` and `train/data/v3_5_schema.py` run before training. For a local pilot check only, use `datasets.vla_data.allow_pilot=true`. This option does not certify the capture for training.

## Train on your data

```bash
accelerate launch -m train.train_v3_5 \
  --config train/configs/leadvla_t1.yaml \
  run_id=my_run datasets.vla_data.split_manifest=data/episode_split_manifest.json
```

Set batch size, step budget, warmup and validation cadence for your own dataset. The default initializes the backbone from Qwen. The example configuration is intended for training on your own data. To transfer selected modules, set `trainer.pretrained_checkpoint` and check the prefixes in `trainer.pretrained_modules`. For T1 fine-tuning include the compatible auxiliary heads when needed. This loads selected weights and starts a new optimizer. Check the reported number of loaded tensors.

The training run writes its resolved configuration, metrics and checkpoints under `runs/<run_id>/`. Keep runtime logs, generated examples, full configuration snapshots and local paths outside the distribution.


## Check a fresh LeadInfra capture

After the default collection command in QUICKSTART.md, create a one-episode pilot manifest in its output directory. This tests the raw capture and the aligned labels together. Use a fresh output directory for each new capture.

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("outputs/demo")
episode, = root.glob("*/episode.json")
meta = json.loads(episode.read_text())
record = {
    "episode_id": meta["episode_id"],
    "episode_path": episode.parent.name,
    "route_family_id": meta.get("route_family_id") or meta["route_id"],
    "data_split": "train",
}
manifest = {"manifest_type": "episode_split", "status": "frozen", "episodes": [record]}
(root / "pilot.json").write_text(json.dumps(manifest, indent=2))
PY
python -m train.train_v3_5 \
  run_id=pilot datasets.vla_data.split_manifest=outputs/demo/pilot.json \
  datasets.vla_data.allow_pilot=true trainer.validation.enabled=false \
  trainer.max_train_steps=1 trainer.num_warmup_steps=0 \
  trainer.freeze_modules=qwen_vl_interface trainer.gradient_checkpointing=false \
  trainer.save_final=false datasets.vla_data.per_device_batch_size=1 \
  datasets.vla_data.num_workers=0
```

The pilot uses only a training split. Use separate, disjoint routes for validation before evaluating a trained model.
