"""Unit tests for ACT Phase 1 BIO label schema and Pydantic schemas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from act.schemas import (
    ActivityRecord,
    BoundingBox,
    CommonInvoiceFields,
    DEFAULT_LABELS_PATH,
    ExtractedField,
    ExtractionResult,
    LabelSchema,
    LineItem,
    OCRDocumentResult,
    OCRPageResult,
    OCRWord,
    ValidationStatus,
    load_label_schema,
)


class TestLabelSchema:
    def test_default_labels_json_loads_and_is_consistent(self) -> None:
        schema = load_label_schema()
        assert DEFAULT_LABELS_PATH.exists()
        assert schema.labels[0] == "O"
        assert schema.ignore_label_id == -100
        assert schema.num_labels == 1 + 2 * len(schema.entity_types)
        assert len(schema.label2id) == schema.num_labels
        assert len(schema.id2label) == schema.num_labels
        assert schema.id2label_int[0] == "O"

        # Spot-check common and activity-specific entities
        for entity in (
            "INVOICE_NUMBER",
            "INVOICE_DATE",
            "BILLING_PERIOD_START",
            "BILLING_PERIOD_END",
            "SUPPLIER_NAME",
            "SUPPLIER_ADDRESS",
            "CUSTOMER_NAME",
            "CUSTOMER_ADDRESS",
            "SUBTOTAL",
            "TAX_AMOUNT",
            "TOTAL_AMOUNT",
            "CURRENCY",
            "LINE_ITEM_DESCRIPTION",
            "LINE_ITEM_QUANTITY",
            "LINE_ITEM_UNIT",
            "LINE_ITEM_UNIT_PRICE",
            "LINE_ITEM_AMOUNT",
            "ELECTRICITY_CONSUMPTION",
            "FUEL_TYPE",
            "FUEL_QUANTITY",
            "GAS_CONSUMPTION",
            "STEAM_CONSUMPTION",
            "TRANSPORT_MODE",
            "VEHICLE_TYPE",
            "DISTANCE",
            "CARGO_WEIGHT",
            "WATER_CONSUMPTION",
            "WASTE_TYPE",
            "WASTE_QUANTITY",
            "DISPOSAL_METHOD",
            "MATERIAL_DESCRIPTION",
        ):
            assert schema.is_valid_bio_label(f"B-{entity}")
            assert schema.is_valid_bio_label(f"I-{entity}")

    def test_strip_bio_prefix(self) -> None:
        assert LabelSchema.strip_bio_prefix("O") == "O"
        assert LabelSchema.strip_bio_prefix("B-TOTAL_AMOUNT") == "TOTAL_AMOUNT"
        assert LabelSchema.strip_bio_prefix("I-TOTAL_AMOUNT") == "TOTAL_AMOUNT"

    def test_rejects_unpaired_bio_label(self) -> None:
        with pytest.raises(ValidationError, match="Unpaired BIO labels"):
            LabelSchema(
                entity_types=["TOTAL_AMOUNT"],
                labels=["O", "B-TOTAL_AMOUNT"],
                label2id={"O": 0, "B-TOTAL_AMOUNT": 1},
                id2label={"0": "O", "1": "B-TOTAL_AMOUNT"},
            )

    def test_rejects_non_zero_o_label(self) -> None:
        with pytest.raises(ValidationError, match="first label"):
            LabelSchema(
                entity_types=["TOTAL_AMOUNT"],
                labels=["B-TOTAL_AMOUNT", "I-TOTAL_AMOUNT", "O"],
                label2id={"B-TOTAL_AMOUNT": 0, "I-TOTAL_AMOUNT": 1, "O": 2},
                id2label={"0": "B-TOTAL_AMOUNT", "1": "I-TOTAL_AMOUNT", "2": "O"},
            )

    def test_rejects_mismatched_label2id(self) -> None:
        with pytest.raises(ValidationError, match="label2id does not match"):
            LabelSchema(
                entity_types=["TOTAL_AMOUNT"],
                labels=["O", "B-TOTAL_AMOUNT", "I-TOTAL_AMOUNT"],
                label2id={"O": 0, "B-TOTAL_AMOUNT": 2, "I-TOTAL_AMOUNT": 1},
                id2label={"0": "O", "1": "B-TOTAL_AMOUNT", "2": "I-TOTAL_AMOUNT"},
            )

    def test_rejects_undeclared_entity_type(self) -> None:
        with pytest.raises(ValidationError, match="entity_types mismatch"):
            LabelSchema(
                entity_types=[],
                labels=["O", "B-TOTAL_AMOUNT", "I-TOTAL_AMOUNT"],
                label2id={"O": 0, "B-TOTAL_AMOUNT": 1, "I-TOTAL_AMOUNT": 2},
                id2label={"0": "O", "1": "B-TOTAL_AMOUNT", "2": "I-TOTAL_AMOUNT"},
            )

    def test_rejects_invalid_prefix(self) -> None:
        with pytest.raises(ValidationError, match="Invalid label"):
            LabelSchema(
                entity_types=["TOTAL_AMOUNT"],
                labels=["O", "E-TOTAL_AMOUNT"],
                label2id={"O": 0, "E-TOTAL_AMOUNT": 1},
                id2label={"0": "O", "1": "E-TOTAL_AMOUNT"},
            )

    def test_load_from_custom_path(self, tmp_path: Path) -> None:
        custom = tmp_path / "labels.json"
        custom.write_text(
            json.dumps(
                {
                    "entity_types": ["FUEL_TYPE"],
                    "labels": ["O", "B-FUEL_TYPE", "I-FUEL_TYPE"],
                    "label2id": {"O": 0, "B-FUEL_TYPE": 1, "I-FUEL_TYPE": 2},
                    "id2label": {"0": "O", "1": "B-FUEL_TYPE", "2": "I-FUEL_TYPE"},
                }
            ),
            encoding="utf-8",
        )
        schema = load_label_schema(custom)
        assert schema.num_labels == 3
        assert schema.entity_types == ["FUEL_TYPE"]


class TestOCRSchemas:
    def test_valid_bbox_and_normalization(self) -> None:
        bbox = BoundingBox(x0=100, y0=200, x1=300, y1=250)
        assert bbox.to_list() == [100, 200, 300, 250]
        assert bbox.normalize_to_1000(1000, 500) == [100, 400, 300, 500]

    def test_bbox_normalization_clamps_out_of_bounds(self) -> None:
        bbox = BoundingBox(x0=10, y0=20, x1=1200, y1=600)
        assert bbox.normalize_to_1000(1000, 500) == [10, 40, 1000, 1000]

    def test_rejects_inverted_bbox(self) -> None:
        with pytest.raises(ValidationError, match="x1"):
            BoundingBox(x0=300, y0=100, x1=100, y1=200)
        with pytest.raises(ValidationError, match="y1"):
            BoundingBox(x0=100, y0=250, x1=200, y1=100)

    def test_rejects_negative_bbox_coords(self) -> None:
        with pytest.raises(ValidationError):
            BoundingBox(x0=-1, y0=0, x1=10, y1=10)

    def test_ocr_word_and_page_result(self) -> None:
        page = OCRPageResult(
            page_number=1,
            image_width=1000,
            image_height=2000,
            words=[
                OCRWord(
                    text="1250",
                    bbox=BoundingBox(x0=100, y0=400, x1=200, y1=460),
                    confidence=0.98,
                    line_index=0,
                ),
                OCRWord(
                    text="kWh",
                    bbox=BoundingBox(x0=210, y0=400, x1=280, y1=460),
                    confidence=0.96,
                    line_index=0,
                ),
            ],
        )
        assert page.ocr_engine == "paddleocr"
        assert page.word_texts == ["1250", "kWh"]
        assert page.boxes == [[100, 400, 200, 460], [210, 400, 280, 460]]
        assert page.normalized_boxes == [[100, 200, 200, 230], [210, 200, 280, 230]]

    def test_rejects_invalid_ocr_confidence_and_blank_text(self) -> None:
        bbox = BoundingBox(x0=0, y0=0, x1=10, y1=10)
        with pytest.raises(ValidationError):
            OCRWord(text="kWh", bbox=bbox, confidence=1.5)
        with pytest.raises(ValidationError, match="whitespace-only"):
            OCRWord(text="   ", bbox=bbox, confidence=0.9)

    def test_ocr_document_rejects_duplicate_pages(self) -> None:
        page = OCRPageResult(page_number=1, image_width=100, image_height=100, words=[])
        with pytest.raises(ValidationError, match="unique"):
            OCRDocumentResult(document_id="doc-001", pages=[page, page])


class TestExtractionSchemas:
    def test_missing_field_defaults(self) -> None:
        field = ExtractedField(field_name="meter_number")
        assert field.raw_value is None
        assert field.normalized_value is None
        assert field.validation_status == ValidationStatus.MISSING

    def test_rejects_normalized_value_without_raw_value(self) -> None:
        with pytest.raises(ValidationError, match="do not invent missing values"):
            ExtractedField(field_name="electricity_consumption", normalized_value=1250)

    def test_rejects_valid_status_without_raw_value(self) -> None:
        with pytest.raises(ValidationError, match="cannot be 'valid'"):
            ExtractedField(
                field_name="electricity_consumption",
                validation_status=ValidationStatus.VALID,
            )

    def test_rejects_missing_status_with_raw_value(self) -> None:
        with pytest.raises(ValidationError, match="cannot be 'missing'"):
            ExtractedField(
                field_name="invoice_number",
                raw_value="INV-2026-001",
                validation_status=ValidationStatus.MISSING,
            )

    def test_rejects_whitespace_only_raw_value(self) -> None:
        with pytest.raises(ValidationError, match="non-empty"):
            ExtractedField(
                field_name="invoice_number",
                raw_value="   ",
                validation_status=ValidationStatus.REQUIRES_REVIEW,
            )

    def test_extraction_result_preserves_provenance_and_serializes(self) -> None:
        consumption = ExtractedField(
            field_name="electricity_consumption",
            raw_value="1,250 Units",
            normalized_value=1250,
            unit="kWh",
            confidence=0.94,
            page_number=1,
            bbox=BoundingBox(x0=230, y0=200, x1=350, y1=230),
            validation_status=ValidationStatus.VALID,
        )
        result = ExtractionResult(
            document_id="inv-001",
            model_name="microsoft/layoutlmv3-base",
            common_fields=CommonInvoiceFields(
                invoice_date=ExtractedField(
                    field_name="invoice_date",
                    raw_value="15/12/2026",
                    normalized_value="2026-12-15",
                    confidence=0.97,
                    page_number=1,
                    validation_status=ValidationStatus.VALID,
                )
            ),
            line_items=[
                LineItem(
                    description=ExtractedField(
                        field_name="line_item_description",
                        raw_value="Grid electricity supply",
                        confidence=0.91,
                        page_number=1,
                        validation_status=ValidationStatus.VALID,
                    ),
                    quantity=consumption,
                )
            ],
            activity_records=[
                ActivityRecord(fields={"electricity_consumption": consumption})
            ],
        )

        payload = result.model_dump()
        assert payload["document_id"] == "inv-001"
        assert payload["activity_records"][0]["fields"]["electricity_consumption"]["raw_value"] == "1,250 Units"
        assert payload["activity_records"][0]["fields"]["electricity_consumption"]["normalized_value"] == 1250
        assert "scope" not in payload
        assert "emissions" not in payload
