"""Lightweight offline unit tests for Phase 2 document, activity, and Scope classifiers."""

from __future__ import annotations

import pytest

from act.activity_classification import ActivityType, classify_activities
from act.data_validation import validate_extraction_result
from act.document_classification import DocumentCategory, classify_document
from act.schemas.extraction import (
    ActivityRecord,
    CommonInvoiceFields,
    ExtractedField,
    ExtractionResult,
    ValidationStatus,
)
from act.scope_classification import (
    EmissionScope,
    OrganizationalContext,
    classify_scope,
)


def _field(name: str, raw: str) -> ExtractedField:
    return ExtractedField(
        field_name=name,
        raw_value=raw,
        confidence=0.95,
        validation_status=ValidationStatus.VALID,
    )


def _validated_doc(
    doc_id: str,
    activity_fields: dict[str, ExtractedField],
    *,
    supplier: str = "Sample Corp",
    total: str = "100.00",
    invoice_date: str = "15/12/2026",
):
    ext = ExtractionResult(
        document_id=doc_id,
        common_fields=CommonInvoiceFields(
            supplier_name=_field("supplier_name", supplier),
            invoice_date=_field("invoice_date", invoice_date),
            total_amount=_field("total_amount", total),
        ),
        activity_records=[ActivityRecord(fields=activity_fields)] if activity_fields else [],
    )
    return validate_extraction_result(ext)


class TestDocumentClassification:
    def test_classifies_core_categories_without_scope_field(self) -> None:
        elec = _validated_doc(
            "d-elec",
            {
                "electricity_consumption": _field("electricity_consumption", "1250"),
                "electricity_unit": _field("electricity_unit", "kWh"),
            },
        )
        res = classify_document(elec)
        assert res.document_type == DocumentCategory.ELECTRICITY_INVOICE
        assert res.status == "classified"
        assert res.requires_review is False
        assert "scope" not in res.model_dump()

        diesel = _validated_doc(
            "d-diesel",
            {
                "fuel_type": _field("fuel_type", "Diesel"),
                "fuel_quantity": _field("fuel_quantity", "100 L"),
            },
        )
        assert classify_document(diesel).document_type == DocumentCategory.DIESEL_INVOICE

        water = _validated_doc(
            "d-water",
            {
                "water_consumption": _field("water_consumption", "45"),
                "water_unit": _field("water_unit", "m3"),
            },
        )
        assert classify_document(water).document_type == DocumentCategory.WATER_INVOICE

    def test_unknown_and_conflicting_documents_require_review(self) -> None:
        unknown = _validated_doc("d-unk", {}, supplier="Corner Bakery")
        res_u = classify_document(unknown)
        assert res_u.document_type == DocumentCategory.UNKNOWN
        assert res_u.status == "unknown"
        assert res_u.requires_review is True

        conflict = _validated_doc(
            "d-mix",
            {
                "electricity_consumption": _field("electricity_consumption", "500"),
                "fuel_type": _field("fuel_type", "Diesel"),
            },
        )
        res_c = classify_document(conflict)
        assert res_c.status == "uncertain"
        assert res_c.requires_review is True


class TestActivityClassification:
    def test_extracts_normalized_activity_without_scope(self) -> None:
        diesel = _validated_doc(
            "a-diesel",
            {
                "fuel_type": _field("fuel_type", "Diesel"),
                "fuel_quantity": _field("fuel_quantity", "100"),
                "fuel_unit": _field("fuel_unit", "litres"),
            },
        )
        activities = classify_activities(diesel)
        assert len(activities) == 1
        act = activities[0]
        assert act.activity_type == ActivityType.FUEL_COMBUSTION_DIESEL
        assert act.quantity == pytest.approx(100.0)
        assert act.unit == "L"
        assert act.requires_review is False
        assert "scope" not in act.model_dump()

    def test_unknown_activity_and_fallback_require_review(self) -> None:
        empty = _validated_doc("a-empty", {})
        acts = classify_activities(empty)
        assert acts[0].activity_type == ActivityType.UNKNOWN_ACTIVITY
        assert acts[0].requires_review is True

        doc_cls = classify_document(empty, extra_text=["LPG cylinder refill"])
        fallback_acts = classify_activities(empty, document_classification=doc_cls)
        assert fallback_acts[0].activity_type == ActivityType.FUEL_COMBUSTION_LPG
        assert fallback_acts[0].requires_review is True


class TestContextAwareScopeClassification:
    def test_same_diesel_invoice_depends_on_organizational_control(self) -> None:
        diesel = _validated_doc(
            "s-diesel",
            {
                "fuel_type": _field("fuel_type", "Diesel"),
                "fuel_quantity": _field("fuel_quantity", "100"),
                "fuel_unit": _field("fuel_unit", "L"),
            },
        )
        activity = classify_activities(diesel)[0]

        # Unknown context -> MUST NOT assume Scope 1!
        unknown_scope = classify_scope(activity)
        assert unknown_scope.scope == EmissionScope.UNCLASSIFIED
        assert unknown_scope.requires_review is True
        assert "asset_control" in unknown_scope.missing_context_fields

        # Owned/controlled -> Scope 1.
        s1 = classify_scope(activity, OrganizationalContext(asset_control="owned_or_controlled"))
        assert s1.scope == EmissionScope.SCOPE_1
        assert s1.review_status == "classified"

        # Third-party transport -> Scope 3.
        s3 = classify_scope(activity, OrganizationalContext(asset_control="third_party"))
        assert s3.scope == EmissionScope.SCOPE_3
        assert s3.review_status == "classified"

    def test_electricity_requires_purchased_energy_confirmation(self) -> None:
        elec = _validated_doc(
            "s-elec",
            {
                "electricity_consumption": _field("electricity_consumption", "1250"),
                "electricity_unit": _field("electricity_unit", "kWh"),
            },
        )
        activity = classify_activities(elec)[0]
        assert classify_scope(activity).scope == EmissionScope.UNCLASSIFIED

        s2 = classify_scope(
            activity,
            OrganizationalContext(energy_purchased_from_external_utility=True),
        )
        assert s2.scope == EmissionScope.SCOPE_2
        assert s2.requires_review is False

    def test_water_requires_explicit_accounting_methodology(self) -> None:
        water = _validated_doc(
            "s-water",
            {
                "water_consumption": _field("water_consumption", "250"),
                "water_unit": _field("water_unit", "m3"),
            },
        )
        activity = classify_activities(water)[0]
        assert classify_scope(activity).scope == EmissionScope.UNCLASSIFIED

        s3 = classify_scope(
            activity,
            OrganizationalContext(water_accounting_method="scope_3_upstream_supply"),
        )
        assert s3.scope == EmissionScope.SCOPE_3

        oos = classify_scope(
            activity,
            OrganizationalContext(water_accounting_method="out_of_scope"),
        )
        assert oos.scope == EmissionScope.UNCLASSIFIED
        assert oos.requires_review is False

    def test_transport_own_fleet_vs_third_party_and_manual_override(self) -> None:
        freight = _validated_doc(
            "s-freight",
            {
                "cargo_weight": _field("cargo_weight", "5"),
                "cargo_weight_unit": _field("cargo_weight_unit", "t"),
            },
        )
        activity = classify_activities(freight)[0]
        assert activity.activity_type == ActivityType.FREIGHT_SHIPPING
        assert classify_scope(
            activity, OrganizationalContext(asset_control="owned_or_controlled")
        ).scope == EmissionScope.SCOPE_1
        assert classify_scope(
            activity, OrganizationalContext(asset_control="third_party")
        ).scope == EmissionScope.SCOPE_3

        overridden = classify_scope(
            activity,
            OrganizationalContext(
                manual_scope_override=EmissionScope.SCOPE_3,
                manual_override_reason="Confirmed contracted carrier.",
            ),
        )
        assert overridden.scope == EmissionScope.SCOPE_3
        assert overridden.review_status == "manually_overridden"
        assert "contracted carrier" in overridden.explanation
