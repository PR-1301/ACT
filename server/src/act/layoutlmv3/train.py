"""Hardware-aware LayoutLMv3 fine-tuning pipeline (PyTorch)."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from act.data.dataset import encode_sample_windows
from act.data.samples import TrainingSample, load_samples_jsonl
from act.layoutlmv3.config import (
    DEFAULT_TRAIN_CONFIG_PATH,
    LayoutLMv3PipelineConfig,
    load_training_config,
    resolve_runtime_device,
    resolve_server_path,
)
from act.layoutlmv3.evaluate import evaluate_model
from act.layoutlmv3.model import (
    enforce_apply_ocr_false,
    load_processor,
    load_token_classification_model,
    prune_old_checkpoints,
    save_checkpoint,
)
from act.schemas.labels import LabelSchema, load_label_schema


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_windowed_features(
    samples: Sequence[TrainingSample],
    processor: Any,
    label_schema: LabelSchema,
    *,
    images_root: Path | str | None = None,
    max_length: int = 512,
    doc_stride: int = 128,
    label_all_tokens: bool = False,
) -> list[dict[str, Any]]:
    """Expand documents into sliding-window feature dicts so long invoices are kept."""
    enforce_apply_ocr_false(processor)
    features: list[dict[str, Any]] = []
    for sample in samples:
        windows = encode_sample_windows(
            sample,
            processor,
            label_schema,
            images_root=images_root,
            max_length=max_length,
            doc_stride=doc_stride,
            label_all_tokens=label_all_tokens,
        )
        features.extend(windows)
    return features


class _FeatureListDataset:
    def __init__(self, features: Sequence[dict[str, Any]]) -> None:
        self._features = list(features)

    def __len__(self) -> int:
        return len(self._features)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._features[index]


def collate_layoutlmv3_batch(features: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stack LayoutLMv3 feature dicts into PyTorch batch tensors."""
    import torch

    if not features:
        raise ValueError("Cannot collate an empty batch.")

    batch: dict[str, Any] = {}
    keys = features[0].keys()
    for key in keys:
        values = [item[key] for item in features]
        first = values[0]
        if isinstance(first, torch.Tensor):
            batch[key] = torch.stack(values)
        elif key == "pixel_values":
            arr = np.stack([np.asarray(v, dtype=np.float32) for v in values], axis=0)
            batch[key] = torch.from_numpy(arr)
        else:
            batch[key] = torch.tensor(values, dtype=torch.long)
    return batch


def _build_linear_warmup_scheduler(
    optimizer: Any,
    *,
    num_warmup_steps: int,
    num_training_steps: int,
) -> Any:
    import torch

    def lr_lambda(current_step: int) -> float:
        if num_training_steps <= 0:
            return 1.0
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        remaining = max(0, num_training_steps - current_step)
        total_decay = max(1, num_training_steps - num_warmup_steps)
        return float(remaining) / float(total_decay)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _infer_images_root(config: LayoutLMv3PipelineConfig, server_root: Path) -> Path | None:
    if config.data.images_root is not None:
        return resolve_server_path(config.data.images_root, server_root=server_root)
    train_dir = resolve_server_path(config.data.train_dir, server_root=server_root)
    manifest_path = train_dir.parent / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_root = manifest.get("images_root")
        if isinstance(raw_root, str) and raw_root.strip():
            return Path(raw_root)
    return None


def _is_better_metrics(
    candidate: dict[str, Any],
    best: dict[str, Any] | None,
) -> bool:
    if best is None:
        return True
    cand_f1 = float(candidate.get("f1", 0.0))
    best_f1 = float(best.get("f1", 0.0))
    if cand_f1 > best_f1 + 1e-12:
        return True
    if abs(cand_f1 - best_f1) <= 1e-12:
        return float(candidate.get("loss", float("inf"))) < float(
            best.get("loss", float("inf"))
        )
    return False


def train_layoutlmv3(
    config: LayoutLMv3PipelineConfig,
    *,
    server_root: Path | None = None,
    force_cpu: bool = False,
    model: Any | None = None,
    processor: Any | None = None,
    label_schema: LabelSchema | None = None,
    train_samples: Sequence[TrainingSample] | None = None,
    val_samples: Sequence[TrainingSample] | None = None,
    test_samples: Sequence[TrainingSample] | None = None,
    images_root: Path | str | None = None,
) -> dict[str, Any]:
    """Run LayoutLMv3 fine-tuning with automatic CPU/GPU fallback and checkpointing."""
    import torch
    from torch.utils.data import DataLoader

    root = server_root if server_root is not None else Path(__file__).resolve().parents[3]
    set_seed(config.training.seed)

    runtime = resolve_runtime_device(
        requested_fp16=config.training.fp16,
        force_cpu=force_cpu,
    )

    schema = (
        label_schema
        if label_schema is not None
        else load_label_schema(
            resolve_server_path(config.data.labels_config, server_root=root)
        )
    )
    active_processor = (
        processor
        if processor is not None
        else load_processor(config.model.base_checkpoint, apply_ocr=False)
    )
    enforce_apply_ocr_false(active_processor)

    resolved_images_root = (
        Path(images_root)
        if images_root is not None
        else _infer_images_root(config, root)
    )

    if train_samples is None:
        train_path = (
            resolve_server_path(config.data.train_dir, server_root=root)
            / "samples.jsonl"
        )
        loaded_train = load_samples_jsonl(train_path)
    else:
        loaded_train = list(train_samples)

    if val_samples is None:
        val_path = (
            resolve_server_path(config.data.val_dir, server_root=root) / "samples.jsonl"
        )
        loaded_val = load_samples_jsonl(val_path) if val_path.is_file() else []
    else:
        loaded_val = list(val_samples)

    if test_samples is None:
        test_path = (
            resolve_server_path(config.data.test_dir, server_root=root) / "samples.jsonl"
        )
        loaded_test = load_samples_jsonl(test_path) if test_path.is_file() else []
    else:
        loaded_test = list(test_samples)

    if config.training.max_train_samples is not None:
        loaded_train = loaded_train[: config.training.max_train_samples]
    if config.training.max_eval_samples is not None:
        loaded_val = loaded_val[: config.training.max_eval_samples]
        loaded_test = loaded_test[: config.training.max_eval_samples]

    if not loaded_train:
        raise ValueError("Training dataset is empty; cannot fine-tune LayoutLMv3.")

    active_model = (
        model
        if model is not None
        else load_token_classification_model(
            config.model.base_checkpoint,
            schema,
            gradient_checkpointing=config.training.gradient_checkpointing,
        )
    )
    active_model.to(runtime.device)

    train_features = build_windowed_features(
        loaded_train,
        active_processor,
        schema,
        images_root=resolved_images_root,
        max_length=config.model.max_length,
        doc_stride=config.model.doc_stride,
        label_all_tokens=config.model.label_all_tokens,
    )
    val_features = build_windowed_features(
        loaded_val,
        active_processor,
        schema,
        images_root=resolved_images_root,
        max_length=config.model.max_length,
        doc_stride=config.model.doc_stride,
        label_all_tokens=config.model.label_all_tokens,
    )

    train_loader = DataLoader(
        _FeatureListDataset(train_features),
        batch_size=config.training.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collate_layoutlmv3_batch,
    )
    val_loader = (
        DataLoader(
            _FeatureListDataset(val_features),
            batch_size=config.training.per_device_eval_batch_size,
            shuffle=False,
            collate_fn=collate_layoutlmv3_batch,
        )
        if val_features
        else None
    )

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    param_groups = [
        {
            "params": [
                p
                for n, p in active_model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": config.training.weight_decay,
        },
        {
            "params": [
                p
                for n, p in active_model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=config.training.learning_rate)

    grad_accum = config.training.gradient_accumulation_steps
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = steps_per_epoch * config.training.num_train_epochs
    warmup_steps = int(round(total_steps * config.training.warmup_ratio))
    scheduler = _build_linear_warmup_scheduler(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=runtime.use_fp16 and runtime.device == "cuda")

    output_dir = resolve_server_path(config.training.output_dir, server_root=root)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_config.json").write_text(
        config.model_dump_json(indent=2), encoding="utf-8"
    )

    history: list[dict[str, Any]] = []
    best_val_metrics: dict[str, Any] | None = None
    best_epoch: int | None = None
    best_state_dict: dict[str, Any] | None = None
    global_step = 0

    for epoch in range(1, config.training.num_train_epochs + 1):
        active_model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        num_batches = len(train_loader)

        for batch_idx, batch in enumerate(train_loader, start=1):
            moved = {
                key: val.to(runtime.device) if hasattr(val, "to") else val
                for key, val in batch.items()
            }
            with torch.amp.autocast(
                "cuda", enabled=runtime.use_fp16 and runtime.device == "cuda"
            ):
                outputs = active_model(**moved)
                loss = outputs.loss

            epoch_loss += float(loss.detach().cpu().item())
            scaled_loss = loss / grad_accum
            scaler.scale(scaled_loss).backward()

            should_step = (batch_idx % grad_accum == 0) or (batch_idx == num_batches)
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    active_model.parameters(), config.training.max_grad_norm
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

        avg_train_loss = epoch_loss / max(1, num_batches)
        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": avg_train_loss,
        }

        if val_loader is not None:
            val_metrics = evaluate_model(
                active_model,
                val_loader,
                id2label_int=schema.id2label_int,
                ignore_label_id=schema.ignore_label_id,
                device=runtime.device,
                use_fp16=runtime.use_fp16,
            )
            epoch_record["val"] = val_metrics
            is_best = _is_better_metrics(val_metrics, best_val_metrics)
        else:
            val_metrics = None
            is_best = epoch == config.training.num_train_epochs

        history.append(epoch_record)

        ckpt_meta = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": avg_train_loss,
            "val_metrics": val_metrics,
            "labels_version": schema.version,
            "base_checkpoint": config.model.base_checkpoint,
            "device": runtime.device,
            "use_fp16": runtime.use_fp16,
        }
        save_checkpoint(
            active_model,
            active_processor,
            schema,
            output_dir / f"checkpoint-{epoch}",
            metadata=ckpt_meta,
        )
        prune_old_checkpoints(output_dir, save_total_limit=config.training.save_total_limit)

        if is_best:
            best_val_metrics = val_metrics
            best_epoch = epoch
            if (
                loaded_test
                and hasattr(active_model, "state_dict")
                and hasattr(active_model, "load_state_dict")
            ):
                best_state_dict = {
                    key: val.detach().cpu().clone()
                    for key, val in active_model.state_dict().items()
                }
            save_checkpoint(
                active_model,
                active_processor,
                schema,
                output_dir / "best",
                metadata=ckpt_meta,
            )

    test_metrics: dict[str, Any] | None = None
    if loaded_test:
        if best_state_dict is not None:
            active_model.load_state_dict(
                {key: val.to(runtime.device) for key, val in best_state_dict.items()}
            )
        test_features = build_windowed_features(
            loaded_test,
            active_processor,
            schema,
            images_root=resolved_images_root,
            max_length=config.model.max_length,
            doc_stride=config.model.doc_stride,
            label_all_tokens=config.model.label_all_tokens,
        )
        test_loader = DataLoader(
            _FeatureListDataset(test_features),
            batch_size=config.training.per_device_eval_batch_size,
            shuffle=False,
            collate_fn=collate_layoutlmv3_batch,
        )
        test_metrics = evaluate_model(
            active_model,
            test_loader,
            id2label_int=schema.id2label_int,
            ignore_label_id=schema.ignore_label_id,
            device=runtime.device,
            use_fp16=runtime.use_fp16,
        )

    summary: dict[str, Any] = {
        "labels_version": schema.version,
        "num_labels": schema.num_labels,
        "base_checkpoint": config.model.base_checkpoint,
        "runtime": {
            "device": runtime.device,
            "use_fp16": runtime.use_fp16,
            "fallback_reason": runtime.fallback_reason,
        },
        "num_train_documents": len(loaded_train),
        "num_train_windows": len(train_features),
        "num_val_documents": len(loaded_val),
        "num_val_windows": len(val_features),
        "num_test_documents": len(loaded_test),
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "final_test_metrics": test_metrics,
        "output_dir": str(output_dir),
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune LayoutLMv3 on ACT BIO data.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG_PATH)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_training_config(args.config)
    overrides: dict[str, Any] = {}
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if args.epochs is not None:
        overrides["num_train_epochs"] = args.epochs
    if args.max_train_samples is not None:
        overrides["max_train_samples"] = args.max_train_samples
    if args.max_eval_samples is not None:
        overrides["max_eval_samples"] = args.max_eval_samples
    if overrides:
        config = config.model_copy(
            update={"training": config.training.model_copy(update=overrides)}
        )
    summary = train_layoutlmv3(config, force_cpu=args.cpu)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
