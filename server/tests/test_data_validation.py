"""Lightweight offline unit tests for Phase 2 data validation and normalization."""

from __future__ import annotations

import pytest

from act.data_validation import (
    ACTIVITY_QUANTITY_UNIT_PAIRS,
    ValidationConfig,
    compute_duplicate_fingerprint,
    normalize_currency,
    normalize_unit,
    parse_date_value,
    parse_number_value,
    parse_quantity_value,
    validate_extraction_result,
)
from act.schemas.extraction import (
    ActivityRecord,
    CommonInvoiceFields,
    ExtractedField,
    ExtractionResult,
    LineItem,
    ValidationStatus,
)
from act.schemas.labels import load_label_schema


def _field(name: str, raw: str, status: ValidationStatus = ValidationStatus.VALID) -> ExtractedField:
    return ExtractedField(field_name=name, raw_value=raw, confidence=0.95, validation_status=status)


class TestParsers:
    def test_date_parsing_iso_unambiguous_ambiguous_and_invalid(self) -> None:
        assert parse_date_value("2026-12-15").normalized_iso == "2026-12-15"
        assert parse_date_value("2026-01-01 07:00").normalized_iso == "2026-01-01"
        assert parse_date_value("25/12/2026").normalized_iso == "2026-12-25"
        assert parse_date_value("25/12/2026").status == ValidationStatus.VALID
        assert parse_date_value("12/25/2026").normalized_iso == "2026-12-25"
        assert parse_date_value("15 Dec 2026").normalized_iso == "2026-12-15"

        ambig_dmy = parse_date_value("03/04/2026", prefer_day_first=True)
        assert ambig_dmy.normalized_iso == "2026-04-03"
        assert ambig_dmy.status == ValidationStatus.AMBIGUOUS

        ambig_mdy = parse_date_value("03/04/2026", prefer_day_first=False)
        assert ambig_mdy.normalized_iso == "2026-03-04"
        assert ambig_mdy.status == ValidationStatus.AMBIGUOUS

        assert parse_date_value("31/02/2026").status == ValidationStatus.INVALID
        assert parse_date_value("not-a-date").status == ValidationStatus.INVALID

    def test_number_parsing_us_eu_currency_and_negative(self) -> None:
        assert parse_number_value("1,250").value == pytest.approx(1250.0)
        assert parse_number_value("1,234.56").value == pytest.approx(1234.56)
        assert parse_number_value("1.234,56").value == pytest.approx(1234.56)
        assert parse_number_value("RM 42.50").value == pytest.approx(42.50)
        assert parse_number_value("₹ 1,500.00").value == pytest.approx(1500.00)
        assert parse_number_value("-5.00").status == ValidationStatus.INVALID
        assert parse_number_value("-5.00", allow_negative=True).value == pytest.approx(-5.0)
        assert parse_number_value("abc").status == ValidationStatus.INVALID

    def test_unit_and_quantity_normalization_respects_context_rules(self) -> None:
        assert normalize_unit("kwh")[:2] == ("kWh", ValidationStatus.VALID)
        assert normalize_unit("litres")[:2] == ("L", ValidationStatus.VALID)
        assert normalize_unit("m³")[:2] == ("m3", ValidationStatus.VALID)
        assert normalize_unit("tonnes")[:2] == ("t", ValidationStatus.VALID)

        # Ambiguous "Units" must NOT silently become kWh without explicit rule.
        q_ambig = parse_quantity_value("1,250 Units")
        assert q_ambig.value == pytest.approx(1250.0)
        assert q_ambig.status == ValidationStatus.AMBIGUOUS
        assert q_ambig.unit == "Units"

        q_override = parse_quantity_value(
            "1,250 Units", approved_unit_overrides={"units": "kWh"}
        )
        assert q_override.value == pytest.approx(1250.0)
        assert q_override.unit == "kWh"
        assert q_override.status == ValidationStatus.VALID

        assert normalize_unit("glorp")[1] == ValidationStatus.REQUIRES_REVIEW

    def test_currency_normalization_never_guesses_bare_dollar(self) -> None:
        assert normalize_currency("₹").code == "INR"
        assert normalize_currency("RM").code == "MYR"
        assert normalize_currency("eur").code == "EUR"
        bare = normalize_currency("$")
        assert bare.status == ValidationStatus.AMBIGUOUS
        assert bare.code == "$"

    def test_activity_unit_pairs_match_frozen_labels(self) -> None:
        schema = load_label_schema()
        for qty, unit in ACTIVITY_QUANTITY_UNIT_PAIRS.items():
            assert qty.upper() in schema.entity_types
            assert unit.upper() in schema.entity_types


class TestValidator:
    def test_valid_electricity_invoice_and_immutability(self) -> None:
        raw_result = ExtractionResult(
            document_id="elec-100",
            common_fields=CommonInvoiceFields(
                invoice_number=_field("invoice_number", "INV-100"),
                invoice_date=_field("invoice_date", "15/12/2026"),
                billing_period_start=_field("billing_period_start", "01 Nov 2026"),
                billing_period_end=_field("billing_period_end", "30/11/2026"),
                supplier_name=_field("supplier_name", "GridCo"),
                subtotal=_field("subtotal", "100.00"),
                tax_amount=_field("tax_amount", "18.00"),
                total_amount=_field("total_amount", "118.00"),
                currency=_field("currency", "₹"),
            ),
            line_items=[
                LineItem(
                    description=_field("description", "Grid electricity"),
                    quantity=_field("quantity", "1,000"),
                    unit=_field("unit", "kwh"),
                    unit_price=_field("unit_price", "0.10"),
                    amount=_field("amount", "100.00"),
                )
            ],
            activity_records=[
                ActivityRecord(
                    fields={
                        "meter_reading_previous": _field("meter_reading_previous", "5,000"),
                        "meter_reading_current": _field("meter_reading_current", "6,000"),
                        "electricity_consumption": _field("electricity_consumption", "1,000"),
                        "electricity_unit": _field("electricity_unit", "kWh"),
                    }
                )
            ],
        )

        validated = validate_extraction_result(raw_result)
        assert validated.overall_status == ValidationStatus.VALID
        assert validated.requires_review is False
        assert validated.missing_mandatory_fields == []
        assert validated.issues == []

        # Original input remains untouched.
        assert raw_result.common_fields.invoice_date.normalized_value is None
        assert validated.extraction.common_fields.invoice_date.raw_value == "15/12/2026"
        assert validated.extraction.common_fields.invoice_date.normalized_value == "2026-12-15"
        assert validated.extraction.common_fields.currency.normalized_value == "INR"
        assert validated.extraction.activity_records[0].fields["electricity_consumption"].unit == "kWh"

    def test_detects_inconsistencies_missing_mandatory_and_duplicates(self) -> None:
        result = ExtractionResult(
            document_id="doc-bad",
            common_fields=CommonInvoiceFields(
                invoice_number=_field("invoice_number", "INV-9"),
                invoice_date=_field("invoice_date", "2026-12-15"),
                billing_period_start=_field("billing_period_start", "2026-12-20"),
                billing_period_end=_field("billing_period_end", "2026-12-10"),
                subtotal=_field("subtotal", "100.00"),
                tax_amount=_field("tax_amount", "10.00"),
                total_amount=_field("total_amount", "200.00"),
            ),
            line_items=[
                LineItem(
                    quantity=_field("quantity", "2"),
                    unit_price=_field("unit_price", "10.00"),
                    amount=_field("amount", "50.00"),
                )
            ],
            activity_records=[
                ActivityRecord(
                    fields={
                        "meter_reading_previous": _field("meter_reading_previous", "500"),
                        "meter_reading_current": _field("meter_reading_current", "400"),
                    }
                )
            ],
        )

        fp = compute_duplicate_fingerprint(
            validate_extraction_result(result).extraction
        )
        assert fp is not None

        validated = validate_extraction_result(
            result,
            config=ValidationConfig(),
            known_fingerprints={fp: "doc-original"},
        )
        assert validated.overall_status == ValidationStatus.INVALID
        assert validated.requires_review is True
        assert validated.missing_mandatory_fields == ["supplier_name"]
        assert validated.is_potential_duplicate is True
        assert validated.matching_document_id == "doc-original"

        codes = {issue.code for issue in validated.issues}
        assert {
            "missing_mandatory_field",
            "invalid_billing_period",
            "total_mismatch",
            "line_item_amount_mismatch",
            "meter_reading_reversal",
            "potential_duplicate_document",
        }.issubset(codes)

    def test_raw_value_preserved_when_normalization_fails(self) -> None:
        result = ExtractionResult(
            document_id="doc-fail",
            common_fields=CommonInvoiceFields(
                invoice_date=_field("invoice_date", "xx/yy/2026"),
                supplier_name=_field("supplier_name", "Vendor"),
                total_amount=_field("total_amount", "N/A"),
            ),
        )
        validated = validate_extraction_result(result)
        assert validated.extraction.common_fields.invoice_date.raw_value == "xx/yy/2026"
        assert validated.extraction.common_fields.invoice_date.normalized_value is None
        assert validated.extraction.common_fields.invoice_date.validation_status == ValidationStatus.INVALID
        assert validated.extraction.common_fields.total_amount.raw_value == "N/A"
        assert validated.extraction.common_fields.total_amount.normalized_value is None
