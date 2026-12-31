"""LayoutLMv3 model/processor loading and checkpoint persistence helpers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from act.schemas.labels import LabelSchema, load_label_schema

DEFAULT_MODEL_CHECKPOINT = "microsoft/layoutlmv3-base"


def enforce_apply_ocr_false(processor: Any) -> None:
    """Ensure internal OCR is strictly disabled on a LayoutLMv3 processor."""
    if getattr(processor, "apply_ocr", False):
        raise ValueError(
            "LayoutLMv3 processor must use apply_ocr=False; "
            "external OCR is strictly handled by PaddleOCR."
        )
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and getattr(image_processor, "apply_ocr", False):
        raise ValueError(
            "LayoutLMv3 image_processor must use apply_ocr=False; "
            "external OCR is strictly handled by PaddleOCR."
        )


def load_processor(
    checkpoint: str | Path = DEFAULT_MODEL_CHECKPOINT,
    *,
    apply_ocr: bool = False,
) -> Any:
    """Load a ``LayoutLMv3Processor`` with ``apply_ocr=False`` strictly enforced."""
    if apply_ocr:
        raise ValueError(
            "apply_ocr must be False; external OCR is strictly handled by PaddleOCR."
        )
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(checkpoint), apply_ocr=False)
    enforce_apply_ocr_false(processor)
    return processor


def load_token_classification_model(
    checkpoint: str | Path,
    label_schema: LabelSchema,
    *,
    gradient_checkpointing: bool = False,
    ignore_mismatched_sizes: bool = True,
) -> Any:
    """Load a ``LayoutLMv3ForTokenClassification`` model sized to ``label_schema``."""
    from transformers import AutoModelForTokenClassification

    model = AutoModelForTokenClassification.from_pretrained(
        str(checkpoint),
        num_labels=label_schema.num_labels,
        id2label=label_schema.id2label_int,
        label2id=label_schema.label2id,
        ignore_mismatched_sizes=ignore_mismatched_sizes,
    )
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return model


def save_checkpoint(
    model: Any,
    processor: Any,
    label_schema: LabelSchema,
    output_dir: Path | str,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist model weights, processor config, frozen labels snapshot, and metadata."""
    enforce_apply_ocr_false(processor)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(target))
    processor.save_pretrained(str(target))

    labels_path = target / "labels.json"
    labels_path.write_text(label_schema.model_dump_json(indent=2), encoding="utf-8")

    if metadata is not None:
        meta_path = target / "checkpoint_metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return target


def load_checkpoint(
    checkpoint_dir: Path | str,
    *,
    device: str | None = None,
    labels_path: Path | str | None = None,
) -> tuple[Any, Any, LabelSchema]:
    """Load a saved ACT LayoutLMv3 checkpoint, processor (``apply_ocr=False``), and labels."""
    target = Path(checkpoint_dir)
    if not target.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {target}")

    resolved_labels_path = (
        Path(labels_path) if labels_path is not None else target / "labels.json"
    )
    label_schema = load_label_schema(resolved_labels_path)
    processor = load_processor(target, apply_ocr=False)
    model = load_token_classification_model(
        target,
        label_schema,
        gradient_checkpointing=False,
        ignore_mismatched_sizes=False,
    )
    if device is not None and hasattr(model, "to"):
        model.to(device)
    if hasattr(model, "eval"):
        model.eval()
    return model, processor, label_schema


def prune_old_checkpoints(output_dir: Path | str, *, save_total_limit: int) -> list[Path]:
    """Keep only the newest ``save_total_limit`` ``checkpoint-*`` directories."""
    if save_total_limit <= 0:
        raise ValueError("save_total_limit must be positive.")
    root = Path(output_dir)
    if not root.is_dir():
        return []

    def _sort_key(path: Path) -> tuple[int, str]:
        suffix = path.name.removeprefix("checkpoint-")
        if suffix.isdigit():
            return (int(suffix), path.name)
        return (-1, path.name)

    checkpoints = sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")),
        key=_sort_key,
    )
    to_remove = checkpoints[: max(0, len(checkpoints) - save_total_limit)]
    removed: list[Path] = []
    for ckpt in to_remove:
        shutil.rmtree(ckpt)
        removed.append(ckpt)
    return removed
