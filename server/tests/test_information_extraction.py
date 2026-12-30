"""Unit tests for BIO span reconstruction and structured extraction."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from act.information_extraction import (
    COMMON_ENTITY_TO_FIELD,
    LINE_ITEM_ENTITY_TO_FIELD,
    ExtractionConfig,
    compute_union_bbox,
    extract_from_ocr_and_model,
    extract_structured_document,
    reconstruct_document_spans,
    reconstruct_page_spans,
    save_extraction_result,
)
from act.layoutlmv3.infer import (
    DocumentPrediction,
    LayoutLMv3Predictor,
    PagePrediction,
    WordPrediction,
)
from act.schemas.extraction import ExtractionResult, ValidationStatus
from act.schemas.labels import load_label_schema
from act.schemas.ocr import BoundingBox, OCRDocumentResult, OCRPageResult, OCRWord


def _word(
    idx: int,
    text: str,
    bbox: tuple[int, int, int, int],
    label: str,
    *,
    confidence: float = 0.95,
    ocr_confidence: float = 0.96,
    page_number: int = 1,
) -> WordPrediction:
    return WordPrediction(
        word_index=idx,
        page_number=page_number,
        text=text,
        bbox=BoundingBox(x0=bbox[0], y0=bbox[1], x1=bbox[2], y1=bbox[3]),
        label=label,
        confidence=confidence,
        ocr_confidence=ocr_confidence,
    )


class TestReconstructor:
    def test_union_bbox_and_empty_error(self) -> None:
        boxes = [
            BoundingBox(x0=10, y0=20, x1=50, y1=40),
            BoundingBox(x0=45, y0=15, x1=120, y1=45),
        ]
        assert compute_union_bbox(boxes).to_list() == [10, 15, 120, 45]
        with pytest.raises(ValueError, match="empty"):
            compute_union_bbox([])

    def test_reconstructs_multitoken_adjacent_and_malformed_spans(self) -> None:
        page = PagePrediction(
            page_number=1,
            image_width=500,
            image_height=800,
            words=[
                _word(0, "ACME", (10, 10, 60, 30), "B-SUPPLIER_NAME", confidence=0.90),
                _word(1, "ENERGY", (65, 10, 140, 30), "I-SUPPLIER_NAME", confidence=0.80),
                _word(2, "INC", (145, 10, 190, 30), "B-SUPPLIER_NAME", confidence=0.92),
                _word(3, "1250", (10, 60, 60, 80), "I-ELECTRICITY_CONSUMPTION", confidence=0.88),
                _word(4, "kWh", (65, 60, 110, 80), "B-ELECTRICITY_UNIT", confidence=0.99),
            ],
        )
        spans = reconstruct_page_spans(page)
        assert len(spans) == 4

        assert spans[0].entity_type == "SUPPLIER_NAME"
        assert spans[0].raw_value == "ACME ENERGY"
        assert spans[0].confidence == pytest.approx(0.85)
        assert spans[0].min_token_confidence == pytest.approx(0.80)
        assert spans[0].bbox.to_list() == [10, 10, 140, 30]
        assert spans[0].has_malformed_bio_start is False

        assert spans[1].raw_value == "INC"
        assert spans[1].entity_type == "SUPPLIER_NAME"

        assert spans[2].entity_type == "ELECTRICITY_CONSUMPTION"
        assert spans[2].raw_value == "1250"
        assert spans[2].has_malformed_bio_start is True

        assert spans[3].entity_type == "ELECTRICITY_UNIT"
        assert spans[3].raw_value == "kWh"

    def test_spans_do_not_merge_across_pages(self) -> None:
        doc = DocumentPrediction(
            document_id="multi-1",
            pages=[
                PagePrediction(
                    page_number=1,
                    image_width=500,
                    image_height=800,
                    words=[_word(0, "ACME", (10, 10, 60, 30), "B-SUPPLIER_NAME", page_number=1)],
                ),
                PagePrediction(
                    page_number=2,
                    image_width=500,
                    image_height=800,
                    words=[_word(0, "POWER", (10, 10, 70, 30), "I-SUPPLIER_NAME", page_number=2)],
                ),
            ],
        )
        spans = reconstruct_document_spans(doc)
        assert len(spans) == 2
        assert spans[0].page_number == 1 and spans[0].raw_value == "ACME"
        assert spans[1].page_number == 2 and spans[1].raw_value == "POWER"
        assert spans[1].has_malformed_bio_start is True


class TestStructuredExtractor:
    def test_all_frozen_labels_are_routed_without_orphans(self) -> None:
        schema = load_label_schema()
        assert schema.version == "1.0.0"
        common = set(COMMON_ENTITY_TO_FIELD.keys())
        line_items = set(LINE_ITEM_ENTITY_TO_FIELD.keys())
        assert common.isdisjoint(line_items)
        assert common.issubset(schema.entity_types)
        assert line_items.issubset(schema.entity_types)
        activity_entities = set(schema.entity_types) - common - line_items
        assert len(activity_entities) == 40

    def test_config_validation(self) -> None:
        with pytest.raises(ValueError, match="confidence_threshold"):
            ExtractionConfig(confidence_threshold=1.5)
        with pytest.raises(ValueError, match="ocr_confidence_threshold"):
            ExtractionConfig(ocr_confidence_threshold=-0.1)
        with pytest.raises(ValueError, match="row_overlap_ratio"):
            ExtractionConfig(row_overlap_ratio=0.0)

    def test_empty_prediction_invents_nothing_and_requires_review(self) -> None:
        doc = DocumentPrediction(
            document_id="empty-doc",
            pages=[
                PagePrediction(page_number=1, image_width=100, image_height=100, words=[])
            ],
        )
        result = extract_structured_document(doc)
        assert result.requires_review is True
        assert result.raw_fields == []
        assert result.line_items == []
        assert result.activity_records == []
        assert result.common_fields.total_amount is None
        assert result.common_fields.invoice_date is None

    def test_extracts_common_line_items_and_activity_fields(self, tmp_path: Path) -> None:
        doc = DocumentPrediction(
            document_id="elec-001",
            model_name="layoutlmv3-act-best",
            pages=[
                PagePrediction(
                    page_number=1,
                    image_width=1000,
                    image_height=1400,
                    words=[
                        _word(0, "GRIDCO", (40, 40, 150, 70), "B-SUPPLIER_NAME"),
                        _word(1, "INV-100", (600, 40, 720, 70), "B-INVOICE_NUMBER"),
                        # Line item row 1
                        _word(2, "Peak", (40, 200, 100, 225), "B-LINE_ITEM_DESCRIPTION"),
                        _word(3, "Power", (105, 200, 180, 225), "I-LINE_ITEM_DESCRIPTION"),
                        _word(4, "500", (400, 202, 460, 227), "B-LINE_ITEM_QUANTITY"),
                        _word(5, "kWh", (470, 202, 520, 227), "B-LINE_ITEM_UNIT"),
                        _word(6, "120.00", (800, 200, 900, 225), "B-LINE_ITEM_AMOUNT"),
                        # Line item row 2
                        _word(7, "OffPeak", (40, 260, 150, 285), "B-LINE_ITEM_DESCRIPTION"),
                        _word(8, "750", (400, 260, 460, 285), "B-LINE_ITEM_QUANTITY"),
                        _word(9, "130.00", (800, 260, 900, 285), "B-LINE_ITEM_AMOUNT"),
                        # Activity-specific fields
                        _word(10, "1,250", (200, 400, 280, 425), "B-ELECTRICITY_CONSUMPTION"),
                        _word(11, "kWh", (290, 400, 340, 425), "B-ELECTRICITY_UNIT"),
                        # Total
                        _word(12, "250.00", (800, 600, 900, 630), "B-TOTAL_AMOUNT"),
                    ],
                )
            ],
        )
        result = extract_structured_document(doc)
        assert result.requires_review is False
        assert result.common_fields.supplier_name is not None
        assert result.common_fields.supplier_name.raw_value == "GRIDCO"
        assert result.common_fields.supplier_name.normalized_value is None
        assert result.common_fields.supplier_name.validation_status == ValidationStatus.VALID
        assert result.common_fields.total_amount.raw_value == "250.00"
        assert result.common_fields.currency is None  # Missing stays None

        assert len(result.line_items) == 2
        assert result.line_items[0].description.raw_value == "Peak Power"
        assert result.line_items[0].quantity.raw_value == "500"
        assert result.line_items[0].unit.raw_value == "kWh"
        assert result.line_items[0].amount.raw_value == "120.00"
        assert result.line_items[1].description.raw_value == "OffPeak"
        assert result.line_items[1].unit is None

        assert len(result.activity_records) == 1
        record = result.activity_records[0]
        assert record.activity_type is None  # Deferred to Phase 2
        assert record.fields["electricity_consumption"].raw_value == "1,250"
        assert record.fields["electricity_unit"].raw_value == "kWh"

        dumped = result.model_dump()
        assert "scope" not in dumped
        assert "emissions" not in dumped

        out_path = save_extraction_result(result, tmp_path / "extraction.json")
        reloaded = ExtractionResult.model_validate_json(out_path.read_text(encoding="utf-8"))
        assert reloaded == result

    def test_flags_low_confidence_and_conflicting_duplicates(self) -> None:
        doc = DocumentPrediction(
            document_id="ambig-001",
            pages=[
                PagePrediction(
                    page_number=1,
                    image_width=500,
                    image_height=800,
                    words=[
                        _word(0, "100.00", (10, 100, 80, 120), "B-TOTAL_AMOUNT", confidence=0.82),
                        _word(1, "120.00", (10, 200, 80, 220), "B-TOTAL_AMOUNT", confidence=0.96),
                        _word(2, "2026-12-01", (10, 300, 120, 320), "B-INVOICE_DATE", confidence=0.50),
                        _word(3, "Diesel", (10, 400, 90, 420), "B-FUEL_TYPE", ocr_confidence=0.40),
                    ],
                )
            ],
        )
        result = extract_structured_document(doc)
        assert result.requires_review is True
        assert result.common_fields.total_amount.raw_value == "120.00"
        assert result.common_fields.total_amount.validation_status == ValidationStatus.AMBIGUOUS
        assert result.common_fields.invoice_date.validation_status == ValidationStatus.REQUIRES_REVIEW
        assert result.activity_records[0].fields["fuel_type"].validation_status == ValidationStatus.REQUIRES_REVIEW
        # Both total candidates remain preserved in raw_fields.
        assert len([f for f in result.raw_fields if f.field_name == "total_amount"]) == 2

    def test_extract_from_ocr_and_model_end_to_end_glue(self) -> None:
        import torch

        schema = load_label_schema()
        total_id = schema.label2id["B-TOTAL_AMOUNT"]

        class _Enc(dict):
            def word_ids(self, batch_index: int = 0) -> list[int | None]:
                return [None, 0, 1, None]

        class _Proc:
            image_processor = SimpleNamespace(apply_ocr=False)

            def __call__(self, *args, **kwargs):
                return _Enc(
                    input_ids=[[0, 10, 20, 2]],
                    attention_mask=[[1, 1, 1, 1]],
                    bbox=[[[0, 0, 0, 0]] * 4],
                    pixel_values=[np.zeros((3, 4, 4), dtype=np.float32)],
                )

        class _Model:
            def to(self, device):
                return self

            def eval(self):
                return self

            def __call__(self, **kwargs):
                logits = torch.full((1, 4, schema.num_labels), -10.0)
                logits[0, 1, 0] = 10.0  # "TOTAL" -> O
                logits[0, 2, total_id] = 10.0  # "99.50" -> B-TOTAL_AMOUNT
                return SimpleNamespace(logits=logits)

        predictor = LayoutLMv3Predictor(
            _Model(), _Proc(), schema, device="cpu", model_name="fake-ckpt"
        )
        ocr_doc = OCRDocumentResult(
            document_id="doc-glue",
            pages=[
                OCRPageResult(
                    page_number=1,
                    image_width=200,
                    image_height=200,
                    words=[
                        OCRWord(text="TOTAL", bbox=BoundingBox(x0=10, y0=10, x1=60, y1=30), confidence=0.95),
                        OCRWord(text="99.50", bbox=BoundingBox(x0=70, y0=10, x1=130, y1=30), confidence=0.98),
                    ],
                )
            ],
        )
        img = Image.new("RGB", (200, 200), color="white")
        result = extract_from_ocr_and_model([img], ocr_doc, predictor)
        assert result.document_id == "doc-glue"
        assert result.common_fields.total_amount.raw_value == "99.50"
        assert result.common_fields.total_amount.validation_status == ValidationStatus.VALID
        assert result.requires_review is False

        with pytest.raises(ValueError, match="Page count mismatch"):
            extract_from_ocr_and_model([], ocr_doc, predictor)
