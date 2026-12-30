"""Lightweight Label Studio annotation export/import bridge for Phase 1 BIO data.

Connects standardized ``OCRDocumentResult`` JSON outputs (from Colab Notebook 01)
to manual annotation and back into validated ``TrainingSample`` JSONLs (for Colab
Notebook 02) targeting frozen ``server/configs/labels.json`` v1.0.0.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from act.data.samples import TrainingSample, validate_bio_sequence
from act.ocr.paddle_ocr import load_ocr_result
from act.schemas.labels import LabelSchema, load_label_schema
from act.schemas.ocr import OCRDocumentResult, OCRPageResult

# Stable, readable Label Studio palette (cycled across the 57 frozen entity types).
_LABEL_COLORS: tuple[str, ...] = (
    "#1D4ED8",
    "#047857",
    "#B45309",
    "#7C3AED",
    "#BE123C",
    "#0F766E",
    "#4338CA",
    "#A16207",
)


@dataclass(frozen=True)
class AnnotationImportReport:
    """Result container from importing Label Studio annotated tasks."""

    samples: list[TrainingSample] = field(default_factory=list)
    skipped_unannotated: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _sha256_if_exists(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_full_text_and_char_spans(words: Sequence[str]) -> tuple[str, list[list[int]]]:
    """Join OCR words with single spaces and track exact ``[start, end)`` offsets."""
    parts: list[str] = []
    spans: list[list[int]] = []
    cursor = 0
    for idx, word in enumerate(words):
        if idx > 0:
            parts.append(" ")
            cursor += 1
        start = cursor
        end = start + len(word)
        parts.append(word)
        spans.append([start, end])
        cursor = end
    return "".join(parts), spans


def export_label_studio_config(label_schema: LabelSchema | None = None) -> str:
    """Generate a Label Studio XML config covering all frozen ACT BIO entity types."""
    schema = label_schema if label_schema is not None else load_label_schema()
    label_nodes = "\n".join(
        f'    <Label value="{escape(entity)}" background="{_LABEL_COLORS[idx % len(_LABEL_COLORS)]}"/>'
        for idx, entity in enumerate(schema.entity_types)
    )
    return (
        "<View>\n"
        '  <Header value="Carbon Bridge — Invoice Entity Annotation (Frozen BIO v'
        f'{escape(schema.version)})"/>\n'
        '  <Labels name="entity_labels" toName="ocr_text">\n'
        f"{label_nodes}\n"
        "  </Labels>\n"
        '  <Text name="ocr_text" value="$full_text"/>\n'
        '  <Header value="Reference Image (optional box labeling)"/>\n'
        '  <RectangleLabels name="entity_boxes" toName="page_image">\n'
        f"{label_nodes}\n"
        "  </RectangleLabels>\n"
        '  <Image name="page_image" value="$image"/>\n'
        "</View>\n"
    )


def export_ocr_page_to_label_studio_task(
    ocr_page: OCRPageResult,
    *,
    document_id: str,
    image_ref: str,
    source_filename: str | None = None,
    label_schema: LabelSchema | None = None,
) -> dict[str, Any]:
    """Convert one ``OCRPageResult`` into a pre-tokenized Label Studio task dict."""
    schema = label_schema if label_schema is not None else load_label_schema()
    word_texts = ocr_page.word_texts
    full_text, char_spans = _build_full_text_and_char_spans(word_texts)

    words_payload = [
        {
            "index": idx,
            "text": word.text,
            "bbox": word.bbox.to_list(),
            "norm_bbox": word.bbox.normalize_to_1000(
                ocr_page.image_width, ocr_page.image_height
            ),
            "confidence": word.confidence,
        }
        for idx, word in enumerate(ocr_page.words)
    ]

    return {
        "data": {
            "document_id": document_id,
            "page_number": ocr_page.page_number,
            "source_filename": source_filename,
            "image": image_ref,
            "image_width": ocr_page.image_width,
            "image_height": ocr_page.image_height,
            "full_text": full_text,
            "words": words_payload,
        },
        "meta": {
            "labels_version": schema.version,
            "ocr_engine": ocr_page.ocr_engine,
            "word_char_spans": char_spans,
        },
    }


def export_ocr_documents_to_label_studio_tasks(
    ocr_documents: Sequence[OCRDocumentResult],
    *,
    image_prefix: str = "",
    label_schema: LabelSchema | None = None,
) -> list[dict[str, Any]]:
    """Convert multiple ``OCRDocumentResult`` objects into page-level Label Studio tasks."""
    schema = label_schema if label_schema is not None else load_label_schema()
    tasks: list[dict[str, Any]] = []
    for doc in ocr_documents:
        filename = doc.source_filename or f"{doc.document_id}.png"
        image_ref = f"{image_prefix}{filename}" if image_prefix else filename
        for page in doc.pages:
            tasks.append(
                export_ocr_page_to_label_studio_task(
                    page,
                    document_id=doc.document_id,
                    image_ref=image_ref,
                    source_filename=doc.source_filename,
                    label_schema=schema,
                )
            )
    return tasks


def export_ocr_json_dir_to_label_studio(
    ocr_json_dir: Path | str,
    output_tasks_path: Path | str,
    *,
    output_config_path: Path | str | None = None,
    image_prefix: str = "",
    label_schema: LabelSchema | None = None,
) -> tuple[Path, Path | None, int]:
    """Read Notebook 01 OCR JSON outputs and write Label Studio task JSON (+ XML config)."""
    schema = label_schema if label_schema is not None else load_label_schema()
    input_dir = Path(ocr_json_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"OCR JSON directory not found: {input_dir}")

    ocr_docs: list[OCRDocumentResult] = []
    for json_path in sorted(input_dir.glob("*.json")):
        if json_path.name.startswith("_"):
            continue
        loaded = load_ocr_result(json_path)
        if isinstance(loaded, OCRDocumentResult):
            ocr_docs.append(loaded)
        else:
            ocr_docs.append(
                OCRDocumentResult(
                    document_id=json_path.stem,
                    source_filename=f"{json_path.stem}.png",
                    pages=[loaded],
                )
            )

    tasks = export_ocr_documents_to_label_studio_tasks(
        ocr_docs, image_prefix=image_prefix, label_schema=schema
    )
    out_tasks = Path(output_tasks_path)
    out_tasks.parent.mkdir(parents=True, exist_ok=True)
    out_tasks.write_text(json.dumps(tasks, indent=2), encoding="utf-8")

    out_cfg: Path | None = None
    if output_config_path is not None:
        out_cfg = Path(output_config_path)
        out_cfg.parent.mkdir(parents=True, exist_ok=True)
        out_cfg.write_text(export_label_studio_config(schema), encoding="utf-8")

    return out_tasks, out_cfg, len(tasks)


def _assign_bio_indices(labels: list[str], indices: Sequence[int], entity: str) -> None:
    if not indices:
        return
    ordered = sorted(set(indices))
    prev_idx: int | None = None
    for idx in ordered:
        prefix = "I" if (prev_idx is not None and idx == prev_idx + 1) else "B"
        labels[idx] = f"{prefix}-{entity}"
        prev_idx = idx


def _extract_latest_results(task: dict[str, Any]) -> list[dict[str, Any]] | None:
    annotations = task.get("annotations")
    if not annotations:
        return None
    # Prefer the newest non-cancelled annotation entry.
    for ann in reversed(annotations):
        if isinstance(ann, dict) and not ann.get("was_cancelled", False):
            results = ann.get("result")
            if isinstance(results, list):
                return results
    return None


def _match_text_span_indices(
    char_spans: Sequence[Sequence[int]],
    span_start: int,
    span_end: int,
) -> list[int]:
    matched: list[int] = []
    for idx, (w_start, w_end) in enumerate(char_spans):
        if w_end > span_start and w_start < span_end:
            matched.append(idx)
    return matched


def _match_rect_indices(
    pixel_boxes: Sequence[Sequence[int]],
    rect_x0: float,
    rect_y0: float,
    rect_x1: float,
    rect_y1: float,
) -> list[int]:
    matched: list[int] = []
    for idx, (bx0, by0, bx1, by1) in enumerate(pixel_boxes):
        cx = (bx0 + bx1) / 2.0
        cy = (by0 + by1) / 2.0
        if rect_x0 <= cx <= rect_x1 and rect_y0 <= cy <= rect_y1:
            matched.append(idx)
    return matched


def import_label_studio_annotations(
    tasks: Sequence[dict[str, Any]],
    *,
    label_schema: LabelSchema | None = None,
    source_dataset: str = "carbon_bridge_annotated",
    source_split: str | None = None,
    images_root: Path | str | None = None,
    compute_hash: bool = True,
) -> AnnotationImportReport:
    """Import annotated Label Studio tasks into validated ACT ``TrainingSample``s.

    Supports both character-offset ``labels`` annotations on ``full_text`` and
    percent-based ``rectanglelabels`` bounding-box annotations on ``page_image``.
    Raises ``ValueError`` if an annotation references an entity outside the
    frozen ``labels.json`` schema.
    """
    schema = label_schema if label_schema is not None else load_label_schema()
    valid_entities = set(schema.entity_types)
    samples: list[TrainingSample] = []
    skipped: list[str] = []
    warnings: list[str] = []

    for task_idx, task in enumerate(tasks):
        data = task.get("data") or {}
        doc_id = str(data.get("document_id") or f"task-{task_idx}")
        page_num = int(data.get("page_number") or 1)
        sample_id = f"{source_dataset}:{doc_id}:p{page_num}"

        results = _extract_latest_results(task)
        if results is None:
            skipped.append(sample_id)
            continue

        words_payload = data.get("words") or []
        words = [str(item["text"]) for item in words_payload]
        pixel_boxes = [[int(v) for v in item["bbox"]] for item in words_payload]
        norm_boxes = [[int(v) for v in item["norm_bbox"]] for item in words_payload]
        width = int(data["image_width"])
        height = int(data["image_height"])

        char_spans = (task.get("meta") or {}).get("word_char_spans")
        if not char_spans or len(char_spans) != len(words):
            _, char_spans = _build_full_text_and_char_spans(words)

        labels = ["O"] * len(words)

        # Deterministic sort so overlapping annotations resolve consistently.
        for item in results:
            item_type = item.get("type")
            value = item.get("value") or {}
            if item_type == "labels":
                tag_names = value.get("labels") or []
                if not tag_names:
                    continue
                entity = str(tag_names[0])
                if entity not in valid_entities:
                    raise ValueError(
                        f"Unknown entity label '{entity}' in task '{sample_id}' "
                        f"(frozen schema v{schema.version} allows {len(valid_entities)} entities)."
                    )
                span_start = int(value["start"])
                span_end = int(value["end"])
                indices = _match_text_span_indices(char_spans, span_start, span_end)
                if not indices:
                    warnings.append(
                        f"{sample_id}: text span [{span_start}, {span_end}) matched no OCR words."
                    )
                    continue
                _assign_bio_indices(labels, indices, entity)
            elif item_type == "rectanglelabels":
                tag_names = value.get("rectanglelabels") or []
                if not tag_names:
                    continue
                entity = str(tag_names[0])
                if entity not in valid_entities:
                    raise ValueError(
                        f"Unknown entity label '{entity}' in task '{sample_id}' "
                        f"(frozen schema v{schema.version} allows {len(valid_entities)} entities)."
                    )
                rx0 = float(value["x"]) * width / 100.0
                ry0 = float(value["y"]) * height / 100.0
                rx1 = rx0 + float(value["width"]) * width / 100.0
                ry1 = ry0 + float(value["height"]) * height / 100.0
                indices = _match_rect_indices(pixel_boxes, rx0, ry0, rx1, ry1)
                if not indices:
                    warnings.append(
                        f"{sample_id}: box annotation for '{entity}' matched no OCR words."
                    )
                    continue
                _assign_bio_indices(labels, indices, entity)

        validate_bio_sequence(labels, label_schema=schema)

        image_path_str = str(data.get("source_filename") or data.get("image") or f"{doc_id}.png")
        img_hash: str | None = None
        if compute_hash:
            candidate = (
                Path(images_root) / image_path_str
                if images_root is not None and not Path(image_path_str).is_absolute()
                else Path(image_path_str)
            )
            img_hash = _sha256_if_exists(candidate)

        samples.append(
            TrainingSample(
                document_id=sample_id,
                source_dataset=source_dataset,
                source_split=source_split,
                image_path=image_path_str.replace("\\", "/"),
                image_width=width,
                image_height=height,
                image_sha256=img_hash,
                words=words,
                boxes=norm_boxes,
                pixel_boxes=pixel_boxes,
                labels=labels,
                metadata={
                    "annotation_source": "label_studio",
                    "labels_version": schema.version,
                    "page_number": page_num,
                },
            )
        )

    return AnnotationImportReport(
        samples=samples,
        skipped_unannotated=skipped,
        warnings=warnings,
    )
