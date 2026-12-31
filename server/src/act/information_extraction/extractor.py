"""Structured invoice extraction from LayoutLMv3 token predictions (FR-006..008)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from act.information_extraction.reconstructor import (
    ReconstructedSpan,
    reconstruct_document_spans,
)
from act.layoutlmv3.infer import DocumentPrediction, LayoutLMv3Predictor
from act.schemas.extraction import (
    ActivityRecord,
    CommonInvoiceFields,
    ExtractedField,
    ExtractionResult,
    LineItem,
    ValidationStatus,
)
from act.schemas.ocr import OCRDocumentResult

COMMON_ENTITY_TO_FIELD: dict[str, str] = {
    "INVOICE_NUMBER": "invoice_number",
    "INVOICE_DATE": "invoice_date",
    "BILLING_PERIOD_START": "billing_period_start",
    "BILLING_PERIOD_END": "billing_period_end",
    "SUPPLIER_NAME": "supplier_name",
    "SUPPLIER_ADDRESS": "supplier_address",
    "CUSTOMER_NAME": "customer_name",
    "CUSTOMER_ADDRESS": "customer_address",
    "SUBTOTAL": "subtotal",
    "TAX_AMOUNT": "tax_amount",
    "TOTAL_AMOUNT": "total_amount",
    "CURRENCY": "currency",
}

LINE_ITEM_ENTITY_TO_FIELD: dict[str, str] = {
    "LINE_ITEM_DESCRIPTION": "description",
    "LINE_ITEM_QUANTITY": "quantity",
    "LINE_ITEM_UNIT": "unit",
    "LINE_ITEM_UNIT_PRICE": "unit_price",
    "LINE_ITEM_AMOUNT": "amount",
}


@dataclass(frozen=True)
class ExtractionConfig:
    """Thresholds controlling review flags and line-item row grouping."""

    confidence_threshold: float = 0.75
    ocr_confidence_threshold: float = 0.6
    row_overlap_ratio: float = 0.4

    def __post_init__(self) -> None:
        if not (0.0 <= self.confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be between 0.0 and 1.0.")
        if not (0.0 <= self.ocr_confidence_threshold <= 1.0):
            raise ValueError("ocr_confidence_threshold must be between 0.0 and 1.0.")
        if not (0.0 < self.row_overlap_ratio <= 1.0):
            raise ValueError("row_overlap_ratio must be in (0.0, 1.0].")


def _select_best_field(
    spans: Sequence[ReconstructedSpan],
    config: ExtractionConfig,
    *,
    field_name: str,
) -> ExtractedField:
    """Pick the highest-confidence span and flag conflicting duplicates as AMBIGUOUS."""
    ordered = sorted(
        spans,
        key=lambda s: (s.confidence, s.ocr_confidence, -s.page_number),
        reverse=True,
    )
    winner = ordered[0]
    field = winner.to_extracted_field(
        confidence_threshold=config.confidence_threshold,
        ocr_confidence_threshold=config.ocr_confidence_threshold,
    )
    field = field.model_copy(update={"field_name": field_name})

    distinct_values = {s.raw_value.strip().casefold() for s in ordered}
    if len(distinct_values) > 1:
        conflict_note = (
            f"Multiple conflicting values extracted ({len(ordered)} spans); "
            "retained highest-confidence candidate."
        )
        merged_note = f"{field.notes} {conflict_note}" if field.notes else conflict_note
        field = field.model_copy(
            update={
                "validation_status": ValidationStatus.AMBIGUOUS,
                "notes": merged_note,
            }
        )
    return field


def _group_spans_into_rows(
    spans: Sequence[ReconstructedSpan],
    *,
    row_overlap_ratio: float,
) -> list[list[ReconstructedSpan]]:
    """Group line-item spans on a single page into visual rows top-to-bottom."""
    if not spans:
        return []

    def _y_center(span: ReconstructedSpan) -> float:
        return (span.bbox.y0 + span.bbox.y1) / 2.0

    def _height(span: ReconstructedSpan) -> float:
        return float(max(1, span.bbox.y1 - span.bbox.y0))

    ordered = sorted(spans, key=lambda s: (_y_center(s), s.bbox.x0))
    rows: list[list[ReconstructedSpan]] = []
    stats: list[tuple[float, float, float, float]] = []

    for span in ordered:
        best_idx: int | None = None
        best_dist = float("inf")
        cy = _y_center(span)
        h = _height(span)

        for idx, (mean_y0, mean_y1, mean_cy, mean_h) in enumerate(stats):
            overlap = min(span.bbox.y1, mean_y1) - max(span.bbox.y0, mean_y0)
            min_h = min(h, mean_h)
            center_dist = abs(cy - mean_cy)
            if (
                overlap / min_h >= row_overlap_ratio or center_dist <= 0.5 * min_h
            ) and center_dist < best_dist:
                best_idx = idx
                best_dist = center_dist

        if best_idx is None:
            rows.append([span])
            stats.append((float(span.bbox.y0), float(span.bbox.y1), cy, h))
        else:
            row = rows[best_idx]
            row.append(span)
            count = len(row)
            stats[best_idx] = (
                sum(item.bbox.y0 for item in row) / count,
                sum(item.bbox.y1 for item in row) / count,
                sum(_y_center(item) for item in row) / count,
                sum(_height(item) for item in row) / count,
            )

    rows.sort(
        key=lambda row: (
            sum(_y_center(item) for item in row) / len(row),
            min(item.bbox.x0 for item in row),
        )
    )
    return rows


def extract_structured_document(
    prediction: DocumentPrediction,
    *,
    config: ExtractionConfig | None = None,
    schema_version: str = "1.0.0",
) -> ExtractionResult:
    """Convert token-level ``DocumentPrediction`` into a validated ``ExtractionResult``.

    Guarantees:
    - Never invents missing values (unseen fields remain ``None``).
    - Keeps ``normalized_value=None`` (normalization belongs to Phase 2 validation).
    - Never assigns carbon Scope or calculates emissions.
    - Retains every reconstructed span in ``raw_fields`` for full auditability.
    """
    cfg = config if config is not None else ExtractionConfig()
    spans = reconstruct_document_spans(prediction)

    raw_fields = [
        span.to_extracted_field(
            confidence_threshold=cfg.confidence_threshold,
            ocr_confidence_threshold=cfg.ocr_confidence_threshold,
        )
        for span in spans
    ]

    common_buckets: dict[str, list[ReconstructedSpan]] = defaultdict(list)
    line_item_by_page: dict[int, list[ReconstructedSpan]] = defaultdict(list)
    activity_by_page: dict[int, dict[str, list[ReconstructedSpan]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for span in spans:
        if span.entity_type in COMMON_ENTITY_TO_FIELD:
            common_buckets[COMMON_ENTITY_TO_FIELD[span.entity_type]].append(span)
        elif span.entity_type in LINE_ITEM_ENTITY_TO_FIELD:
            line_item_by_page[span.page_number].append(span)
        else:
            activity_by_page[span.page_number][span.entity_type.lower()].append(span)

    common_kwargs: dict[str, ExtractedField] = {}
    for field_name, bucket in common_buckets.items():
        common_kwargs[field_name] = _select_best_field(
            bucket, cfg, field_name=field_name
        )
    common_fields = CommonInvoiceFields(**common_kwargs)

    line_items: list[LineItem] = []
    for page_num in sorted(line_item_by_page):
        rows = _group_spans_into_rows(
            line_item_by_page[page_num],
            row_overlap_ratio=cfg.row_overlap_ratio,
        )
        for row in rows:
            row_buckets: dict[str, list[ReconstructedSpan]] = defaultdict(list)
            for span in row:
                row_buckets[LINE_ITEM_ENTITY_TO_FIELD[span.entity_type]].append(span)
            row_kwargs = {
                attr: _select_best_field(bucket, cfg, field_name=attr)
                for attr, bucket in row_buckets.items()
            }
            line_items.append(LineItem(**row_kwargs))

    activity_records: list[ActivityRecord] = []
    for page_num in sorted(activity_by_page):
        fields_map = {
            field_name: _select_best_field(bucket, cfg, field_name=field_name)
            for field_name, bucket in sorted(activity_by_page[page_num].items())
        }
        # activity_type intentionally remains None until Phase 2 classification.
        activity_records.append(ActivityRecord(activity_type=None, fields=fields_map))

    def _needs_review(field: ExtractedField) -> bool:
        return field.validation_status in (
            ValidationStatus.REQUIRES_REVIEW,
            ValidationStatus.AMBIGUOUS,
            ValidationStatus.INVALID,
        )

    flagged = any(_needs_review(f) for f in raw_fields)
    flagged = flagged or any(
        _needs_review(f) for f in common_kwargs.values()
    )
    for item in line_items:
        for attr in ("description", "quantity", "unit", "unit_price", "amount"):
            val = getattr(item, attr)
            if val is not None and _needs_review(val):
                flagged = True
    for record in activity_records:
        if any(_needs_review(f) for f in record.fields.values()):
            flagged = True

    if not spans:
        flagged = True

    malformed_count = sum(1 for s in spans if s.has_malformed_bio_start)
    return ExtractionResult(
        document_id=prediction.document_id,
        schema_version=schema_version,
        model_name=prediction.model_name,
        common_fields=common_fields,
        line_items=line_items,
        activity_records=activity_records,
        raw_fields=raw_fields,
        requires_review=flagged,
        extraction_metadata={
            "num_pages": len(prediction.pages),
            "num_spans": len(spans),
            "num_common_fields_found": len(common_kwargs),
            "num_line_items": len(line_items),
            "num_activity_records": len(activity_records),
            "malformed_bio_spans": malformed_count,
            "confidence_threshold": cfg.confidence_threshold,
            "ocr_confidence_threshold": cfg.ocr_confidence_threshold,
        },
    )


def extract_from_ocr_and_model(
    page_images: Sequence[Image.Image],
    ocr_document: OCRDocumentResult,
    predictor: LayoutLMv3Predictor,
    *,
    config: ExtractionConfig | None = None,
) -> ExtractionResult:
    """Run LayoutLMv3 inference on OCR output and return structured extraction."""
    if len(page_images) != len(ocr_document.pages):
        raise ValueError(
            f"Page count mismatch: {len(page_images)} images vs "
            f"{len(ocr_document.pages)} OCR pages."
        )
    prediction = predictor.predict_document(
        list(zip(page_images, ocr_document.pages)),
        document_id=ocr_document.document_id,
        source_filename=ocr_document.source_filename,
    )
    return extract_structured_document(prediction, config=config)


def save_extraction_result(result: ExtractionResult, path: Path | str) -> Path:
    """Persist an ``ExtractionResult`` as UTF-8 JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return output_path
