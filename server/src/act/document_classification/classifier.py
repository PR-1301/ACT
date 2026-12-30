"""Deterministic document-type classification decoupled from Scope (FR-004)."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from act.data_validation import ValidatedDocumentResult


class DocumentCategory(str, Enum):
    """Supported ACT/Carbon Bridge document categories (FR-004).

    Document category alone MUST NOT determine emission Scope.
    """

    PETROL_INVOICE = "petrol_invoice"
    DIESEL_INVOICE = "diesel_invoice"
    LPG_INVOICE = "lpg_invoice"
    NATURAL_GAS_INVOICE = "natural_gas_invoice"
    OTHER_FUEL_INVOICE = "other_fuel_invoice"
    REFRIGERANT_HVAC_RECORD = "refrigerant_hvac_record"
    ELECTRICITY_INVOICE = "electricity_invoice"
    STEAM_INVOICE = "steam_invoice"
    PURCHASED_HEATING_INVOICE = "purchased_heating_invoice"
    PURCHASED_COOLING_INVOICE = "purchased_cooling_invoice"
    TRANSPORTATION_INVOICE = "transportation_invoice"
    FREIGHT_INVOICE = "freight_invoice"
    BUSINESS_TRAVEL_DOCUMENT = "business_travel_document"
    WATER_INVOICE = "water_invoice"
    WASTE_MANAGEMENT_INVOICE = "waste_management_invoice"
    PURCHASED_GOODS_INVOICE = "purchased_goods_invoice"
    UNKNOWN = "unknown"


class DocumentClassificationResult(BaseModel):
    """Document category prediction without any Scope assignment."""

    document_id: str = Field(min_length=1)
    document_type: DocumentCategory
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal["classified", "uncertain", "unknown"]
    matched_signals: list[str] = Field(default_factory=list)
    candidate_scores: dict[str, float] = Field(default_factory=dict)
    requires_review: bool


# Ordered keyword rules mapped to DocumentCategory and signal weights.
_KEYWORD_RULES: tuple[tuple[DocumentCategory, tuple[str, ...], float], ...] = (
    (DocumentCategory.PETROL_INVOICE, ("petrol", "gasoline", "unleaded", "ms fuel", "octane"), 0.7),
    (DocumentCategory.DIESEL_INVOICE, ("diesel", "hsd", "gas oil"), 0.7),
    (DocumentCategory.LPG_INVOICE, ("lpg", "liquefied petroleum gas", "propane", "butane"), 0.75),
    (DocumentCategory.NATURAL_GAS_INVOICE, ("natural gas", "png", "cng", "methane", "piped gas"), 0.75),
    (DocumentCategory.REFRIGERANT_HVAC_RECORD, ("refrigerant", "hvac", "r-410a", "r410a", "r-134a", "r134a", "r-32", "chiller service"), 0.8),
    (DocumentCategory.ELECTRICITY_INVOICE, ("electricity", "kwh", "mwh", "power supply", "grid power", "energy charge", "meter no"), 0.75),
    (DocumentCategory.STEAM_INVOICE, ("steam", "purchased steam", "district steam"), 0.75),
    (DocumentCategory.PURCHASED_HEATING_INVOICE, ("district heating", "purchased heating", "thermal heating"), 0.75),
    (DocumentCategory.PURCHASED_COOLING_INVOICE, ("district cooling", "purchased cooling", "chilled water supply"), 0.75),
    (DocumentCategory.FREIGHT_INVOICE, ("freight", "cargo", "bill of lading", "air waybill", "shipping", "haulage"), 0.75),
    (DocumentCategory.TRANSPORTATION_INVOICE, ("transport", "logistics", "courier", "fleet service", "delivery charge"), 0.65),
    (DocumentCategory.BUSINESS_TRAVEL_DOCUMENT, ("flight", "airline", "boarding pass", "hotel", "rail ticket", "business travel", "passenger"), 0.75),
    (DocumentCategory.WATER_INVOICE, ("water supply", "water consumption", "sewerage", "potable water", "water bill", "water utility"), 0.75),
    (DocumentCategory.WASTE_MANAGEMENT_INVOICE, ("waste", "landfill", "incineration", "recycling", "disposal", "scrap collection"), 0.75),
    (DocumentCategory.PURCHASED_GOODS_INVOICE, ("raw material", "cement", "steel", "packaging", "purchased goods", "material supply"), 0.55),
)

_ACTIVITY_FIELD_SIGNALS: tuple[tuple[str, DocumentCategory, float], ...] = (
    ("electricity_consumption", DocumentCategory.ELECTRICITY_INVOICE, 0.85),
    ("meter_number", DocumentCategory.ELECTRICITY_INVOICE, 0.5),
    ("meter_reading_previous", DocumentCategory.ELECTRICITY_INVOICE, 0.45),
    ("meter_reading_current", DocumentCategory.ELECTRICITY_INVOICE, 0.45),
    ("steam_consumption", DocumentCategory.STEAM_INVOICE, 0.85),
    ("water_consumption", DocumentCategory.WATER_INVOICE, 0.85),
    ("waste_type", DocumentCategory.WASTE_MANAGEMENT_INVOICE, 0.6),
    ("waste_quantity", DocumentCategory.WASTE_MANAGEMENT_INVOICE, 0.6),
    ("disposal_method", DocumentCategory.WASTE_MANAGEMENT_INVOICE, 0.6),
    ("cargo_weight", DocumentCategory.FREIGHT_INVOICE, 0.75),
    ("travel_mode", DocumentCategory.BUSINESS_TRAVEL_DOCUMENT, 0.75),
    ("passenger_count", DocumentCategory.BUSINESS_TRAVEL_DOCUMENT, 0.6),
    ("material_description", DocumentCategory.PURCHASED_GOODS_INVOICE, 0.5),
    ("material_category", DocumentCategory.PURCHASED_GOODS_INVOICE, 0.5),
    ("material_weight", DocumentCategory.PURCHASED_GOODS_INVOICE, 0.5),
)


def _gather_text_corpus(
    validated: ValidatedDocumentResult,
    extra_text: Sequence[str] | None,
) -> str:
    parts: list[str] = []
    common = validated.extraction.common_fields
    if common.supplier_name and common.supplier_name.raw_value:
        parts.append(common.supplier_name.raw_value)
    for item in validated.extraction.line_items:
        if item.description and item.description.raw_value:
            parts.append(item.description.raw_value)
    for record in validated.extraction.activity_records:
        for val in record.fields.values():
            if val.raw_value:
                parts.append(val.raw_value)
    if extra_text:
        parts.extend(extra_text)
    return " ".join(parts).casefold()


def classify_document(
    validated: ValidatedDocumentResult,
    *,
    extra_text: Sequence[str] | None = None,
    confidence_threshold: float = 0.65,
    ambiguity_margin: float = 0.15,
) -> DocumentClassificationResult:
    """Classify a validated document into a ``DocumentCategory`` (or ``UNKNOWN``)."""
    if not (0.0 <= confidence_threshold <= 1.0):
        raise ValueError("confidence_threshold must be between 0.0 and 1.0.")
    if not (0.0 <= ambiguity_margin <= 1.0):
        raise ValueError("ambiguity_margin must be between 0.0 and 1.0.")

    scores: dict[DocumentCategory, float] = {}
    signals: dict[DocumentCategory, list[str]] = {}

    def _add(cat: DocumentCategory, weight: float, signal: str) -> None:
        scores[cat] = min(1.0, scores.get(cat, 0.0) + weight)
        signals.setdefault(cat, []).append(signal)

    # 1. Strong signals from structured activity fields.
    present_activity_fields: dict[str, str] = {}
    for record in validated.extraction.activity_records:
        for field_name, field_obj in record.fields.items():
            if field_obj.raw_value:
                present_activity_fields[field_name] = field_obj.raw_value.casefold()

    for field_name, cat, weight in _ACTIVITY_FIELD_SIGNALS:
        if field_name in present_activity_fields:
            _add(cat, weight, f"field:{field_name}")

    fuel_val = present_activity_fields.get("fuel_type", "")
    if fuel_val:
        if any(k in fuel_val for k in ("petrol", "gasoline", "unleaded")):
            _add(DocumentCategory.PETROL_INVOICE, 0.9, f"fuel_type:{fuel_val}")
        elif "diesel" in fuel_val or "hsd" in fuel_val:
            _add(DocumentCategory.DIESEL_INVOICE, 0.9, f"fuel_type:{fuel_val}")
        elif "lpg" in fuel_val or "propane" in fuel_val:
            _add(DocumentCategory.LPG_INVOICE, 0.9, f"fuel_type:{fuel_val}")
        elif "natural gas" in fuel_val or "cng" in fuel_val or "png" in fuel_val:
            _add(DocumentCategory.NATURAL_GAS_INVOICE, 0.9, f"fuel_type:{fuel_val}")
        else:
            _add(DocumentCategory.OTHER_FUEL_INVOICE, 0.75, f"fuel_type:{fuel_val}")
    elif "fuel_quantity" in present_activity_fields:
        _add(DocumentCategory.OTHER_FUEL_INVOICE, 0.5, "field:fuel_quantity")

    gas_val = present_activity_fields.get("gas_type", "")
    if gas_val:
        if "lpg" in gas_val or "propane" in gas_val or "butane" in gas_val:
            _add(DocumentCategory.LPG_INVOICE, 0.9, f"gas_type:{gas_val}")
        elif "natural" in gas_val or "png" in gas_val or "cng" in gas_val:
            _add(DocumentCategory.NATURAL_GAS_INVOICE, 0.9, f"gas_type:{gas_val}")
        else:
            _add(DocumentCategory.OTHER_FUEL_INVOICE, 0.7, f"gas_type:{gas_val}")

    energy_val = present_activity_fields.get("energy_type", "")
    if energy_val:
        if "steam" in energy_val:
            _add(DocumentCategory.STEAM_INVOICE, 0.85, f"energy_type:{energy_val}")
        elif "heat" in energy_val:
            _add(DocumentCategory.PURCHASED_HEATING_INVOICE, 0.85, f"energy_type:{energy_val}")
        elif "cool" in energy_val or "chill" in energy_val:
            _add(DocumentCategory.PURCHASED_COOLING_INVOICE, 0.85, f"energy_type:{energy_val}")
        elif "electr" in energy_val:
            _add(DocumentCategory.ELECTRICITY_INVOICE, 0.85, f"energy_type:{energy_val}")

    if "transport_mode" in present_activity_fields:
        mode = present_activity_fields["transport_mode"]
        if any(k in mode for k in ("air", "flight", "rail")) and "passenger_count" in present_activity_fields:
            _add(DocumentCategory.BUSINESS_TRAVEL_DOCUMENT, 0.8, f"transport_mode:{mode}")
        elif "cargo_weight" in present_activity_fields:
            _add(DocumentCategory.FREIGHT_INVOICE, 0.8, f"transport_mode:{mode}")
        else:
            _add(DocumentCategory.TRANSPORTATION_INVOICE, 0.65, f"transport_mode:{mode}")

    # 2. Keyword signals across supplier, line items, activity values, and optional OCR text.
    corpus = _gather_text_corpus(validated, extra_text)
    if corpus:
        for cat, keywords, weight in _KEYWORD_RULES:
            matched_kw = [kw for kw in keywords if kw in corpus]
            if matched_kw:
                _add(cat, weight, f"keyword:{','.join(matched_kw)}")

    if not scores:
        return DocumentClassificationResult(
            document_id=validated.document_id,
            document_type=DocumentCategory.UNKNOWN,
            confidence=0.0,
            status="unknown",
            matched_signals=[],
            candidate_scores={},
            requires_review=True,
        )

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_cat, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    candidate_scores = {cat.value: round(score, 4) for cat, score in ranked}

    is_ambiguous = len(ranked) > 1 and (
        (top_score - second_score) <= ambiguity_margin or second_score >= 0.7
    )
    if top_score < confidence_threshold or is_ambiguous:
        return DocumentClassificationResult(
            document_id=validated.document_id,
            document_type=top_cat,
            confidence=round(top_score, 4),
            status="uncertain",
            matched_signals=signals.get(top_cat, []),
            candidate_scores=candidate_scores,
            requires_review=True,
        )

    return DocumentClassificationResult(
        document_id=validated.document_id,
        document_type=top_cat,
        confidence=round(top_score, 4),
        status="classified",
        matched_signals=signals.get(top_cat, []),
        candidate_scores=candidate_scores,
        requires_review=False,
    )
