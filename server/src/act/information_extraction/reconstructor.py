"""BIO token-to-span reconstruction preserving full OCR and model provenance."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from act.layoutlmv3.infer import DocumentPrediction, PagePrediction, WordPrediction
from act.schemas.extraction import ExtractedField, ValidationStatus
from act.schemas.ocr import BoundingBox


def compute_union_bbox(boxes: Sequence[BoundingBox]) -> BoundingBox:
    """Return the smallest axis-aligned bounding box enclosing all ``boxes``."""
    if not boxes:
        raise ValueError("Cannot compute union bounding box of an empty sequence.")
    return BoundingBox(
        x0=min(box.x0 for box in boxes),
        y0=min(box.y0 for box in boxes),
        x1=max(box.x1 for box in boxes),
        y1=max(box.y1 for box in boxes),
    )


class ReconstructedSpan(BaseModel):
    """Multi-token entity span reconstructed from word-level BIO predictions."""

    entity_type: str = Field(min_length=1)
    raw_value: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    min_token_confidence: float = Field(ge=0.0, le=1.0)
    ocr_confidence: float = Field(ge=0.0, le=1.0)
    page_number: int = Field(ge=1)
    bbox: BoundingBox
    word_indices: list[int] = Field(min_length=1)
    has_malformed_bio_start: bool = False

    def to_extracted_field(
        self,
        *,
        confidence_threshold: float = 0.75,
        ocr_confidence_threshold: float = 0.6,
    ) -> ExtractedField:
        """Convert this span to a Phase 1 ``ExtractedField`` without normalizing.

        ``normalized_value`` is intentionally left ``None`` so Phase 2
        ``data_validation`` owns all parsing and unit normalization.
        """
        reasons: list[str] = []
        if self.has_malformed_bio_start:
            reasons.append("Span started with malformed I- BIO transition.")
        if self.confidence < confidence_threshold:
            reasons.append(
                f"Model confidence {self.confidence:.3f} below threshold {confidence_threshold:.3f}."
            )
        if self.ocr_confidence < ocr_confidence_threshold:
            reasons.append(
                f"OCR confidence {self.ocr_confidence:.3f} below threshold {ocr_confidence_threshold:.3f}."
            )

        status = (
            ValidationStatus.REQUIRES_REVIEW if reasons else ValidationStatus.VALID
        )
        return ExtractedField(
            field_name=self.entity_type.lower(),
            raw_value=self.raw_value,
            normalized_value=None,
            unit=None,
            confidence=self.confidence,
            page_number=self.page_number,
            bbox=self.bbox,
            validation_status=status,
            notes=" ".join(reasons) if reasons else None,
        )


def _finalize_span(
    entity_type: str,
    tokens: list[WordPrediction],
    *,
    page_number: int,
    has_malformed_start: bool,
) -> ReconstructedSpan:
    raw_value = " ".join(tok.text for tok in tokens)
    model_confs = [tok.confidence for tok in tokens]
    ocr_confs = [tok.ocr_confidence for tok in tokens]
    return ReconstructedSpan(
        entity_type=entity_type,
        raw_value=raw_value,
        confidence=sum(model_confs) / len(model_confs),
        min_token_confidence=min(model_confs),
        ocr_confidence=sum(ocr_confs) / len(ocr_confs),
        page_number=page_number,
        bbox=compute_union_bbox([tok.bbox for tok in tokens]),
        word_indices=[tok.word_index for tok in tokens],
        has_malformed_bio_start=has_malformed_start,
    )


def reconstruct_page_spans(page: PagePrediction) -> list[ReconstructedSpan]:
    """Reconstruct contiguous BIO entity spans from a single page's predictions.

    Malformed ``I-<ENTITY>`` predictions that do not continue an active span of
    the same entity start a new span marked with ``has_malformed_bio_start=True``.
    """
    spans: list[ReconstructedSpan] = []
    current_entity: str | None = None
    current_tokens: list[WordPrediction] = []
    current_malformed = False

    def _flush() -> None:
        nonlocal current_entity, current_tokens, current_malformed
        if current_entity is not None and current_tokens:
            spans.append(
                _finalize_span(
                    current_entity,
                    current_tokens,
                    page_number=page.page_number,
                    has_malformed_start=current_malformed,
                )
            )
        current_entity = None
        current_tokens = []
        current_malformed = False

    for word in page.words:
        label = word.label
        if label == "O":
            _flush()
        elif label.startswith("B-"):
            entity = label[2:]
            _flush()
            if entity:
                current_entity = entity
                current_tokens = [word]
                current_malformed = False
        elif label.startswith("I-"):
            entity = label[2:]
            if not entity:
                _flush()
                continue
            if current_entity == entity:
                current_tokens.append(word)
            else:
                _flush()
                current_entity = entity
                current_tokens = [word]
                current_malformed = True
        else:
            _flush()

    _flush()
    return spans


def reconstruct_document_spans(document: DocumentPrediction) -> list[ReconstructedSpan]:
    """Reconstruct BIO spans page-by-page so spans never merge across pages."""
    all_spans: list[ReconstructedSpan] = []
    for page in document.pages:
        all_spans.extend(reconstruct_page_spans(page))
    return all_spans
