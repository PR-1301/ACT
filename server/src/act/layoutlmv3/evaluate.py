"""Token-, entity-, and field-level exact-match evaluation for LayoutLMv3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


def extract_bio_spans(labels: Sequence[str]) -> list[tuple[str, int, int]]:
    """Extract ``(entity_type, start, end_exclusive)`` spans from a BIO sequence.

    Malformed transitions (e.g. ``I-X`` after ``O`` or ``B-Y``) start a new span
    so raw model predictions can be evaluated safely without crashing.
    """
    spans: list[tuple[str, int, int]] = []
    current_entity: str | None = None
    start_idx: int | None = None

    for idx, label in enumerate(labels):
        if label == "O":
            if current_entity is not None and start_idx is not None:
                spans.append((current_entity, start_idx, idx))
                current_entity = None
                start_idx = None
        elif label.startswith("B-"):
            if current_entity is not None and start_idx is not None:
                spans.append((current_entity, start_idx, idx))
            current_entity = label[2:]
            start_idx = idx
        elif label.startswith("I-"):
            entity = label[2:]
            if current_entity != entity:
                if current_entity is not None and start_idx is not None:
                    spans.append((current_entity, start_idx, idx))
                current_entity = entity
                start_idx = idx
        else:
            if current_entity is not None and start_idx is not None:
                spans.append((current_entity, start_idx, idx))
                current_entity = None
                start_idx = None

    if current_entity is not None and start_idx is not None:
        spans.append((current_entity, start_idx, len(labels)))
    return spans


def align_predictions_to_labels(
    pred_ids_batch: Sequence[Sequence[int]],
    label_ids_batch: Sequence[Sequence[int]],
    id2label_int: Mapping[int, str],
    *,
    ignore_label_id: int = -100,
) -> tuple[list[list[str]], list[list[str]]]:
    """Filter out ``ignore_label_id`` tokens and map integer IDs to BIO strings."""
    if len(pred_ids_batch) != len(label_ids_batch):
        raise ValueError(
            f"Batch size mismatch: {len(pred_ids_batch)} predictions vs "
            f"{len(label_ids_batch)} label sequences."
        )

    all_true: list[list[str]] = []
    all_pred: list[list[str]] = []
    for pred_ids, label_ids in zip(pred_ids_batch, label_ids_batch):
        if len(pred_ids) != len(label_ids):
            raise ValueError(
                f"Sequence length mismatch: {len(pred_ids)} predictions vs {len(label_ids)} labels."
            )
        seq_true: list[str] = []
        seq_pred: list[str] = []
        for pred_id, label_id in zip(pred_ids, label_ids):
            if label_id == ignore_label_id:
                continue
            seq_true.append(id2label_int[int(label_id)])
            seq_pred.append(id2label_int[int(pred_id)])
        all_true.append(seq_true)
        all_pred.append(seq_pred)
    return all_true, all_pred


def compute_token_classification_metrics(
    true_labels: Sequence[Sequence[str]],
    pred_labels: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Compute seqeval P/R/F1, token accuracy, and field/document exact match."""
    if len(true_labels) != len(pred_labels):
        raise ValueError(
            f"Sequence count mismatch: {len(true_labels)} gold vs {len(pred_labels)} pred."
        )

    total_tokens = 0
    correct_tokens = 0
    total_entity_tokens = 0
    correct_entity_tokens = 0
    total_gold_spans = 0
    exact_matched_spans = 0
    exact_matched_docs = 0

    for gold_seq, pred_seq in zip(true_labels, pred_labels):
        if len(gold_seq) != len(pred_seq):
            raise ValueError(
                f"Token length mismatch: {len(gold_seq)} gold vs {len(pred_seq)} pred."
            )
        for gold_tag, pred_tag in zip(gold_seq, pred_seq):
            total_tokens += 1
            if gold_tag == pred_tag:
                correct_tokens += 1
            if gold_tag != "O":
                total_entity_tokens += 1
                if pred_tag == gold_tag:
                    correct_entity_tokens += 1

        gold_spans = set(extract_bio_spans(gold_seq))
        pred_spans = set(extract_bio_spans(pred_seq))
        total_gold_spans += len(gold_spans)
        exact_matched_spans += len(gold_spans & pred_spans)
        if gold_spans == pred_spans:
            exact_matched_docs += 1

    has_any_entity = total_gold_spans > 0 or any(
        bool(extract_bio_spans(pred_seq)) for pred_seq in pred_labels
    )
    if true_labels and has_any_entity:
        precision = float(precision_score(true_labels, pred_labels, zero_division=0))
        recall = float(recall_score(true_labels, pred_labels, zero_division=0))
        f1 = float(f1_score(true_labels, pred_labels, zero_division=0))
        raw_report = classification_report(
            true_labels, pred_labels, output_dict=True, zero_division=0
        )
        per_entity = {
            key: {
                "precision": float(vals["precision"]),
                "recall": float(vals["recall"]),
                "f1": float(vals["f1-score"]),
                "support": int(vals["support"]),
            }
            for key, vals in sorted(raw_report.items())
            if key not in ("micro avg", "macro avg", "weighted avg")
            and isinstance(vals, Mapping)
        }
    else:
        precision = 0.0
        recall = 0.0
        f1 = 0.0
        per_entity = {}

    num_docs = len(true_labels)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "token_accuracy": (correct_tokens / total_tokens) if total_tokens else 0.0,
        "entity_token_accuracy": (
            (correct_entity_tokens / total_entity_tokens) if total_entity_tokens else 0.0
        ),
        "field_exact_match": (
            (exact_matched_spans / total_gold_spans) if total_gold_spans else 0.0
        ),
        "document_exact_match": (exact_matched_docs / num_docs) if num_docs else 0.0,
        "num_sequences": num_docs,
        "num_tokens": total_tokens,
        "num_gold_spans": total_gold_spans,
        "per_entity": per_entity,
    }


def evaluate_model(
    model: Any,
    dataloader: Any,
    *,
    id2label_int: Mapping[int, str],
    ignore_label_id: int = -100,
    device: str = "cpu",
    use_fp16: bool = False,
) -> dict[str, Any]:
    """Run an evaluation pass and return average loss plus BIO extraction metrics."""
    import torch

    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()

    total_loss = 0.0
    num_batches = 0
    all_true: list[list[str]] = []
    all_pred: list[list[str]] = []

    try:
        with torch.no_grad():
            for batch in dataloader:
                moved = {
                    key: val.to(device) if hasattr(val, "to") else val
                    for key, val in batch.items()
                }
                with torch.amp.autocast("cuda", enabled=use_fp16 and device == "cuda"):
                    outputs = model(**moved)

                if getattr(outputs, "loss", None) is not None:
                    total_loss += float(outputs.loss.detach().cpu().item())
                num_batches += 1

                logits = outputs.logits.detach().cpu()
                pred_ids = logits.argmax(dim=-1).tolist()
                label_ids = moved["labels"].detach().cpu().tolist()
                seq_true, seq_pred = align_predictions_to_labels(
                    pred_ids,
                    label_ids,
                    id2label_int,
                    ignore_label_id=ignore_label_id,
                )
                all_true.extend(seq_true)
                all_pred.extend(seq_pred)
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    metrics = compute_token_classification_metrics(all_true, all_pred)
    metrics["loss"] = (total_loss / num_batches) if num_batches else 0.0
    return metrics
