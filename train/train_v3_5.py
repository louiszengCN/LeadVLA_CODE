from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

V35_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STARVLA_ROOT = Path(os.environ.get("LEADVLA_STARVLA_ROOT", V35_ROOT.parent / "starVLA"))
if str(DEFAULT_STARVLA_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_STARVLA_ROOT))
if str(V35_ROOT) not in sys.path:
    sys.path.insert(0, str(V35_ROOT))

import torch
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_scheduler

from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils

from train.config import load_v3_config
from train.data.balanced_state_sampler import BalancedStateSampler
from train.data.lead_v3_dataset import LeadV35Dataset, lead_v3_collate
from train.data.schema import validate_roots
from train.data.split_manifest import episode_dirs_from_split_manifest
from train.data.v3_5_schema import validate_v3_5_roots
from train.data.v3_5_sampler import V35BalancedSampler
from train.model.qwen_leadvla_v3_5 import QwenLeadVLAv35
from train.optim import (
    append_metrics,
    build_optimizer,
    load_checkpoint_modules,
    save_checkpoint,
)
from train.validation_v3_5 import evaluate_v3_5


def load_config(path: Path):
    return apply_config_compat(load_v3_config(path))


def resolve_roots(
    data_cfg,
    splits: list[str] | None = None,
    *,
    apply_train_exclusions: bool = False,
) -> list[str]:
    split_manifest = data_cfg.get("split_manifest", None)
    if split_manifest:
        return episode_dirs_from_split_manifest(
            split_manifest,
            list(splits or data_cfg.get("splits", ["train"])),
            excluded_feature_recipes=(
                list(data_cfg.get("excluded_feature_recipes", [])) if apply_train_exclusions else []
            ),
        )
    return list(data_cfg.roots)


def validate_dataset_roots(cfg, roots: list[str], accelerator: Accelerator, label: str):
    data_cfg = cfg.datasets.vla_data
    if bool(data_cfg.get("skip_runtime_validation", False)):
        if accelerator.is_main_process:
            print(f"{label} contract: validation disabled by configuration")
        return None
    base_report = validate_roots(
        roots,
        allow_pilot=bool(data_cfg.allow_pilot),
        horizon=int(data_cfg.horizon),
        max_frames_per_episode=data_cfg.get("validate_max_frames_per_episode", None),
    )
    if not base_report.ok:
        raise RuntimeError(json.dumps(base_report.to_dict(), indent=2, ensure_ascii=False))
    contract_mode = str(data_cfg.get("contract_mode", "strict"))
    v35_report = validate_v3_5_roots(
        roots,
        mode=contract_mode,
        max_frames_per_episode=data_cfg.get("validate_max_frames_per_episode", None),
    )
    if not v35_report.ok:
        raise RuntimeError(json.dumps(v35_report.to_dict(), indent=2, ensure_ascii=False))
    if accelerator.is_main_process:
        print(
            f"{label} Infra contract: episodes={base_report.episodes} checked_frames={base_report.frames} "
            f"warnings={len(base_report.warnings)}"
        )
        print(f"{label} v3.5 contract:", json.dumps(v35_report.to_dict(), ensure_ascii=False))
    return v35_report


def build_dataset(cfg, roots: list[str]) -> LeadV35Dataset:
    data_cfg = cfg.datasets.vla_data
    return LeadV35Dataset(
        roots,
        allow_pilot=bool(data_cfg.allow_pilot),
        horizon=int(data_cfg.horizon),
        num_history_frames=int(data_cfg.num_history_frames),
        history_window=int(data_cfg.history_window),
        image_size=int(data_cfg.obs_image_size),
        stop_scale_max=float(cfg.framework.v3.stop_scale_max),
        slow_scale_max=float(cfg.framework.v3.slow_scale_max),
        v3_5_contract_mode=str(data_cfg.get("contract_mode", "strict")),
    )


def build_dataset_and_loader(cfg, accelerator: Accelerator):
    data_cfg = cfg.datasets.vla_data
    roots = resolve_roots(data_cfg, apply_train_exclusions=True)
    v35_report = validate_dataset_roots(cfg, roots, accelerator, "train")
    dataset = build_dataset(cfg, roots)
    sampler_name = str(data_cfg.get("sampler", "action_balanced"))
    if sampler_name == "v3_5_balanced":
        sampler_cfg = data_cfg.get("v3_5_sampler", {})
        sampler = V35BalancedSampler(
            dataset,
            num_samples=data_cfg.get("samples_per_epoch", None),
            seed=int(cfg.seed),
            base_weight=float(sampler_cfg.get("base_weight", 0.25)),
            dimension_strengths=dict(sampler_cfg.get("dimension_strengths", {})),
            ignored_labels=dict(sampler_cfg.get("ignored_labels", {})),
            max_weight_ratio=float(sampler_cfg.get("max_weight_ratio", 20.0)),
            ensure_full_coverage=bool(sampler_cfg.get("ensure_full_coverage", False)),
            extra_sample_fraction=float(sampler_cfg.get("extra_sample_fraction", 0.0)),
            excluded_feature_recipes=list(data_cfg.get("excluded_feature_recipes", [])),
        )
        if accelerator.is_main_process:
            print("v3.5 sampler:", json.dumps(sampler.sampling_report(), ensure_ascii=False))
    elif sampler_name == "action_balanced":
        sampler = BalancedStateSampler(
            dataset,
            setup_fraction=float(data_cfg.setup_fraction),
            num_samples=data_cfg.get("samples_per_epoch", None),
            seed=int(cfg.seed),
        )
    else:
        raise ValueError(f"unsupported sampler={sampler_name!r}")

    workers = int(data_cfg.num_workers)
    loader = DataLoader(
        dataset,
        batch_size=int(data_cfg.per_device_batch_size),
        sampler=sampler,
        collate_fn=lead_v3_collate,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )
    return dataset, sampler, loader, v35_report


def build_validation_dataset_and_loader(cfg, accelerator: Accelerator):
    validation_cfg = cfg.trainer.get("validation", {})
    if not bool(validation_cfg.get("enabled", False)):
        return None, None, None
    data_cfg = cfg.datasets.vla_data
    roots = resolve_roots(data_cfg, list(validation_cfg.get("splits", ["val"])))
    report = validate_dataset_roots(cfg, roots, accelerator, "validation")
    dataset = build_dataset(cfg, roots)
    workers = int(validation_cfg.get("num_workers", data_cfg.num_workers))
    loader = DataLoader(
        dataset,
        batch_size=int(validation_cfg.get("per_device_batch_size", data_cfg.per_device_batch_size)),
        shuffle=False,
        collate_fn=lead_v3_collate,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )
    return dataset, loader, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train LeadVLA v3.5")
    parser.add_argument(
        "--config",
        type=Path,
        default=V35_ROOT / "train/configs/leadvla_t1.yaml",
    )
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))

    deepspeed_plugin = (
        DeepSpeedPlugin()
        if os.environ.get("ACCELERATE_USE_DEEPSPEED", "false").lower() == "true"
        else None
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=int(cfg.trainer.gradient_accumulation_steps),
        mixed_precision=str(cfg.trainer.mixed_precision),
        deepspeed_plugin=deepspeed_plugin,
    )
    set_seed(int(cfg.seed) + accelerator.process_index)
    output_dir = Path(cfg.run_root_dir) / str(cfg.run_id)
    if accelerator.is_main_process:
        (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, output_dir / "config.full.yaml", resolve=True)

    dataset, sampler, loader, contract_report = build_dataset_and_loader(cfg, accelerator)
    validation_dataset, validation_loader, validation_contract_report = (
        build_validation_dataset_and_loader(cfg, accelerator)
    )
    model = QwenLeadVLAv35(cfg)
    if bool(cfg.trainer.gradient_checkpointing):
        model.qwen_vl_interface.model.gradient_checkpointing_enable()
    model = TrainerUtils.freeze_backbones(model, str(cfg.trainer.freeze_modules))

    load_report = None
    checkpoint = cfg.trainer.get("pretrained_checkpoint", None)
    if checkpoint:
        load_report = load_checkpoint_modules(
            model,
            str(checkpoint),
            list(
                cfg.trainer.get(
                    "pretrained_modules", ["qwen_vl_interface", "action_model", "scale_head"]
                )
            ),
        )
        if accelerator.is_main_process:
            print("Pretrained v3 load:", json.dumps(load_report, indent=2))

    optimizer = build_optimizer(model, cfg)
    scheduler = get_scheduler(
        name=str(cfg.trainer.lr_scheduler_type),
        optimizer=optimizer,
        num_warmup_steps=int(cfg.trainer.num_warmup_steps),
        num_training_steps=int(cfg.trainer.max_train_steps),
        scheduler_specific_kwargs=dict(cfg.trainer.scheduler_specific_kwargs),
    )
    if validation_loader is None:
        model, optimizer, loader, scheduler = accelerator.prepare(
            model, optimizer, loader, scheduler
        )
    else:
        model, optimizer, loader, validation_loader, scheduler = accelerator.prepare(
            model, optimizer, loader, validation_loader, scheduler
        )
    optimizer.zero_grad(set_to_none=True)

    step = 0
    epoch = 0
    iterator = iter(loader)
    max_steps = int(cfg.trainer.max_train_steps)
    progress = tqdm(
        total=max_steps, disable=not accelerator.is_local_main_process, desc="LeadVLA v3.5"
    )
    started = time.time()
    validation_cfg = cfg.trainer.get("validation", {})
    validation_interval = int(validation_cfg.get("interval_steps", max_steps))
    if validation_loader is not None and validation_interval <= 0:
        raise ValueError("trainer.validation.interval_steps must be positive")
    validation_max_batches = validation_cfg.get("max_batches", None)
    validation_max_batches = None if validation_max_batches is None else int(validation_max_batches)
    if validation_max_batches is not None and validation_max_batches <= 0:
        raise ValueError("trainer.validation.max_batches must be positive or null")
    save_best = bool(validation_cfg.get("save_best", True))
    selection_metric = str(validation_cfg.get("selection_metric", "val_total_loss"))
    selection_mode = str(validation_cfg.get("selection_mode", "min"))
    if selection_mode not in {"min", "max"}:
        raise ValueError("trainer.validation.selection_mode must be min or max")
    best_value = None
    best_checkpoint = None
    last_validation_step = 0
    saved_checkpoints: dict[int, Path] = {}

    def record_best_checkpoint(current_step: int, checkpoint_path: Path) -> None:
        nonlocal best_checkpoint
        best_checkpoint = checkpoint_path
        if accelerator.is_main_process:
            (output_dir / "best_checkpoint.json").write_text(
                json.dumps(
                    {
                        "step": current_step,
                        "metric": selection_metric,
                        "mode": selection_mode,
                        "value": best_value,
                        "checkpoint": str(checkpoint_path),
                    },
                    indent=2,
                )
                + "\n"
            )

    def run_validation(current_step: int) -> tuple[dict[str, float], bool]:
        nonlocal best_value, last_validation_step
        if validation_loader is None:
            return {}, False
        metrics = evaluate_v3_5(
            model,
            validation_loader,
            accelerator,
            max_batches=validation_max_batches,
        )
        last_validation_step = current_step
        if selection_metric not in metrics:
            raise KeyError(f"selection metric {selection_metric!r} missing from validation")
        value = metrics[selection_metric]
        improved = best_value is None or (
            value < best_value if selection_mode == "min" else value > best_value
        )
        if improved:
            best_value = value
        if accelerator.is_main_process:
            print(
                f"validation step={current_step} "
                + " ".join(f"{key}={value:.6g}" for key, value in metrics.items())
            )
            append_metrics(output_dir / "val_log.csv", current_step, metrics)
        return metrics, improved

    while step < max_steps:
        try:
            batch = next(iterator)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            iterator = iter(loader)
            batch = next(iterator)

        with accelerator.accumulate(model):
            output = model(batch)
            loss = output["total_loss"]
            accelerator.backward(loss)
            if accelerator.sync_gradients and cfg.trainer.gradient_clipping is not None:
                accelerator.clip_grad_norm_(
                    model.parameters(), float(cfg.trainer.gradient_clipping)
                )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if not accelerator.sync_gradients:
            continue
        step += 1
        progress.update(1)
        if step % int(cfg.trainer.logging_frequency) == 0 or step == 1:
            metrics = {}
            for key, value in output.items():
                if isinstance(value, torch.Tensor) and value.numel() == 1:
                    metrics[key] = float(
                        accelerator.reduce(value.detach(), reduction="mean").item()
                    )
            metrics["learning_rate"] = float(scheduler.get_last_lr()[0])
            metrics["samples_per_second"] = (
                step
                * int(cfg.datasets.vla_data.per_device_batch_size)
                * accelerator.num_processes
                / max(time.time() - started, 1e-6)
            )
            if accelerator.is_main_process:
                print(
                    f"step={step} "
                    + " ".join(f"{key}={value:.6g}" for key, value in metrics.items())
                )
                append_metrics(output_dir / "loss_log.csv", step, metrics)
        improved = False
        if validation_loader is not None and step % validation_interval == 0:
            _, improved = run_validation(step)
        should_save = step % int(cfg.trainer.save_interval) == 0 or (improved and save_best)
        if should_save:
            saved_checkpoints[step] = save_checkpoint(accelerator, model, cfg, output_dir, step)
        if improved and save_best:
            record_best_checkpoint(step, saved_checkpoints[step])

    final_checkpoint = None
    if validation_loader is not None and last_validation_step != step:
        _, improved = run_validation(step)
        if improved and save_best and step not in saved_checkpoints:
            saved_checkpoints[step] = save_checkpoint(accelerator, model, cfg, output_dir, step)
        if improved and save_best:
            record_best_checkpoint(step, saved_checkpoints[step])
    if bool(cfg.trainer.get("save_final", True)):
        final_checkpoint = saved_checkpoints.get(step)
        if final_checkpoint is None:
            final_checkpoint = save_checkpoint(accelerator, model, cfg, output_dir, step)
    if accelerator.is_main_process:
        summary = {
            "completed_steps": step,
            "wall_seconds": time.time() - started,
            "dataset_frames": len(dataset),
            "state_pools": {key: len(value) for key, value in dataset.state_pools.items()},
            "sampler": (
                sampler.sampling_report()
                if isinstance(sampler, V35BalancedSampler)
                else {"name": "action_balanced", "class_counts": sampler.class_counts()}
            ),
            "v3_5_contract": None if contract_report is None else contract_report.to_dict(),
            "validation_dataset_frames": (
                None if validation_dataset is None else len(validation_dataset)
            ),
            "validation_contract": (
                None if validation_contract_report is None else validation_contract_report.to_dict()
            ),
            "best_checkpoint": None if best_checkpoint is None else str(best_checkpoint),
            "best_metric": (
                None
                if best_value is None
                else {"name": selection_metric, "mode": selection_mode, "value": best_value}
            ),
            "checkpoint": None if final_checkpoint is None else str(final_checkpoint),
            "pretrained_load": load_report,
        }
        (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    progress.close()
    dataset.close()
    if validation_dataset is not None:
        validation_dataset.close()
    accelerator.end_training()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
