"""Carbon-related activity classification separate from document type and Scope (FR-010)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from act.data_validation import ValidatedDocumentResult
from act.document_classification import DocumentCategory, DocumentClassificationResult
from act.schemas.extraction import ExtractedField


class ActivityType(str, Enum):
    """Normalized carbon-related activity types (without assigning Scope)."""

    FUEL_COMBUSTION_PETROL = "fuel_combustion_petrol"
    FUEL_COMBUSTION_DIESEL = "fuel_combustion_diesel"
    FUEL_COMBUSTION_LPG = "fuel_combustion_lpg"
    FUEL_COMBUSTION_NATURAL_GAS = "fuel_combustion_natural_gas"
    FUEL_COMBUSTION_OTHER = "fuel_combustion_other"
    REFRIGERANT_LEAKAGE_OR_SERVICE = "refrigerant_leakage_or_service"
    PURCHASED_ELECTRICITY = "purchased_electricity"
    PURCHASED_STEAM = "purchased_steam"
    PURCHASED_HEATING = "purchased_heating"
    PURCHASED_COOLING = "purchased_cooling"
    TRANSPORTATION_SERVICE = "transportation_service"
    FREIGHT_SHIPPING = "freight_shipping"
    BUSINESS_TRAVEL = "business_travel"
    WATER_SUPPLY_OR_CONSUMPTION = "water_supply_or_consumption"
    WASTE_DISPOSAL_OR_TREATMENT = "waste_disposal_or_treatment"
    PURCHASED_GOODS_MATERIALS = "purchased_goods_materials"
    UNKNOWN_ACTIVITY = "unknown_activity"


_DOC_CATEGORY_FALLBACK: dict[DocumentCategory, tuple[ActivityType, str]] = {
    DocumentCategory.PETROL_INVOICE: (ActivityType.FUEL_COMBUSTION_PETROL, "fuel_combustion"),
    DocumentCategory.DIESEL_INVOICE: (ActivityType.FUEL_COMBUSTION_DIESEL, "fuel_combustion"),
    DocumentCategory.LPG_INVOICE: (ActivityType.FUEL_COMBUSTION_LPG, "fuel_combustion"),
    DocumentCategory.NATURAL_GAS_INVOICE: (ActivityType.FUEL_COMBUSTION_NATURAL_GAS, "fuel_combustion"),
    DocumentCategory.OTHER_FUEL_INVOICE: (ActivityType.FUEL_COMBUSTION_OTHER, "fuel_combustion"),
    DocumentCategory.REFRIGERANT_HVAC_RECORD: (ActivityType.REFRIGERANT_LEAKAGE_OR_SERVICE, "refrigerant"),
    DocumentCategory.ELECTRICITY_INVOICE: (ActivityType.PURCHASED_ELECTRICITY, "purchased_energy"),
    DocumentCategory.STEAM_INVOICE: (ActivityType.PURCHASED_STEAM, "purchased_energy"),
    DocumentCategory.PURCHASED_HEATING_INVOICE: (ActivityType.PURCHASED_HEATING, "purchased_energy"),
    DocumentCategory.PURCHASED_COOLING_INVOICE: (ActivityType.PURCHASED_COOLING, "purchased_energy"),
    DocumentCategory.TRANSPORTATION_INVOICE: (ActivityType.TRANSPORTATION_SERVICE, "transportation"),
    DocumentCategory.FREIGHT_INVOICE: (ActivityType.FREIGHT_SHIPPING, "freight"),
    DocumentCategory.BUSINESS_TRAVEL_DOCUMENT: (ActivityType.BUSINESS_TRAVEL, "business_travel"),
    DocumentCategory.WATER_INVOICE: (ActivityType.WATER_SUPPLY_OR_CONSUMPTION, "water"),
    DocumentCategory.WASTE_MANAGEMENT_INVOICE: (ActivityType.WASTE_DISPOSAL_OR_TREATMENT, "waste"),
    DocumentCategory.PURCHASED_GOODS_INVOICE: (ActivityType.PURCHASED_GOODS_MATERIALS, "purchased_goods"),
}


class ClassifiedActivity(BaseModel):
    """Structured activity classification record (Scope intentionally excluded)."""

    activity_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    activity_type: ActivityType
    activity_category: str = Field(min_length=1)
    quantity: float | None = None
    unit: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    requires_review: bool
    notes: str | None = None


def _extract_numeric(field_obj: ExtractedField | None) -> tuple[float | None, str | None]:
    if field_obj is None:
        return None, None
    val = field_obj.normalized_value
    num = float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None
    return num, field_obj.unit


def _classify_from_fields(
    fields: dict[str, ExtractedField],
) -> tuple[ActivityType, str, float, float | None, str | None, list[str]] | None:
    def _raw(name: str) -> str:
        f = fields.get(name)
        return f.raw_value.casefold() if f and f.raw_value else ""

    if "electricity_consumption" in fields or "meter_number" in fields:
        qty, unit = _extract_numeric(fields.get("electricity_consumption"))
        unit = unit or (fields["electricity_unit"].unit if "electricity_unit" in fields else None)
        return (ActivityType.PURCHASED_ELECTRICITY, "purchased_energy", 0.9, qty, unit, ["electricity_field"])

    fuel_type = _raw("fuel_type")
    if fuel_type or "fuel_quantity" in fields:
        qty, unit = _extract_numeric(fields.get("fuel_quantity"))
        unit = unit or (fields["fuel_unit"].unit if "fuel_unit" in fields else None)
        if any(k in fuel_type for k in ("petrol", "gasoline", "unleaded")):
            return (ActivityType.FUEL_COMBUSTION_PETROL, "fuel_combustion", 0.9, qty, unit, [f"fuel_type:{fuel_type}"])
        if "diesel" in fuel_type or "hsd" in fuel_type:
            return (ActivityType.FUEL_COMBUSTION_DIESEL, "fuel_combustion", 0.9, qty, unit, [f"fuel_type:{fuel_type}"])
        if "lpg" in fuel_type or "propane" in fuel_type:
            return (ActivityType.FUEL_COMBUSTION_LPG, "fuel_combustion", 0.9, qty, unit, [f"fuel_type:{fuel_type}"])
        if any(k in fuel_type for k in ("natural gas", "cng", "png")):
            return (ActivityType.FUEL_COMBUSTION_NATURAL_GAS, "fuel_combustion", 0.9, qty, unit, [f"fuel_type:{fuel_type}"])
        return (ActivityType.FUEL_COMBUSTION_OTHER, "fuel_combustion", 0.7, qty, unit, ["fuel_field"])

    gas_type = _raw("gas_type")
    if gas_type or "gas_consumption" in fields:
        qty, unit = _extract_numeric(fields.get("gas_consumption"))
        unit = unit or (fields["gas_unit"].unit if "gas_unit" in fields else None)
        if "lpg" in gas_type or "propane" in gas_type or "butane" in gas_type:
            return (ActivityType.FUEL_COMBUSTION_LPG, "fuel_combustion", 0.9, qty, unit, [f"gas_type:{gas_type}"])
        if "natural" in gas_type or "png" in gas_type or "cng" in gas_type:
            return (ActivityType.FUEL_COMBUSTION_NATURAL_GAS, "fuel_combustion", 0.9, qty, unit, [f"gas_type:{gas_type}"])
        return (ActivityType.FUEL_COMBUSTION_OTHER, "fuel_combustion", 0.7, qty, unit, ["gas_field"])

    if "steam_consumption" in fields:
        qty, unit = _extract_numeric(fields.get("steam_consumption"))
        unit = unit or (fields["energy_unit"].unit if "energy_unit" in fields else None)
        return (ActivityType.PURCHASED_STEAM, "purchased_energy", 0.9, qty, unit, ["steam_consumption"])

    energy_type = _raw("energy_type")
    if energy_type or "energy_consumption" in fields:
        qty, unit = _extract_numeric(fields.get("energy_consumption"))
        unit = unit or (fields["energy_unit"].unit if "energy_unit" in fields else None)
        if "steam" in energy_type:
            return (ActivityType.PURCHASED_STEAM, "purchased_energy", 0.85, qty, unit, [f"energy_type:{energy_type}"])
        if "heat" in energy_type:
            return (ActivityType.PURCHASED_HEATING, "purchased_energy", 0.85, qty, unit, [f"energy_type:{energy_type}"])
        if "cool" in energy_type or "chill" in energy_type:
            return (ActivityType.PURCHASED_COOLING, "purchased_energy", 0.85, qty, unit, [f"energy_type:{energy_type}"])
        if "electr" in energy_type:
            return (ActivityType.PURCHASED_ELECTRICITY, "purchased_energy", 0.85, qty, unit, [f"energy_type:{energy_type}"])

    if "water_consumption" in fields:
        qty, unit = _extract_numeric(fields.get("water_consumption"))
        unit = unit or (fields["water_unit"].unit if "water_unit" in fields else None)
        return (ActivityType.WATER_SUPPLY_OR_CONSUMPTION, "water", 0.9, qty, unit, ["water_consumption"])

    if "waste_quantity" in fields or "waste_type" in fields or "disposal_method" in fields:
        qty, unit = _extract_numeric(fields.get("waste_quantity"))
        unit = unit or (fields["waste_unit"].unit if "waste_unit" in fields else None)
        return (ActivityType.WASTE_DISPOSAL_OR_TREATMENT, "waste", 0.85, qty, unit, ["waste_field"])

    if "travel_mode" in fields or "travel_date" in fields or "passenger_count" in fields:
        qty, unit = _extract_numeric(fields.get("distance"))
        unit = unit or (fields["distance_unit"].unit if "distance_unit" in fields else None)
        return (ActivityType.BUSINESS_TRAVEL, "business_travel", 0.85, qty, unit, ["travel_field"])

    if "cargo_weight" in fields:
        qty, unit = _extract_numeric(fields.get("cargo_weight"))
        unit = unit or (fields["cargo_weight_unit"].unit if "cargo_weight_unit" in fields else None)
        return (ActivityType.FREIGHT_SHIPPING, "freight", 0.85, qty, unit, ["cargo_weight"])

    if "transport_mode" in fields or "distance" in fields or "vehicle_type" in fields:
        qty, unit = _extract_numeric(fields.get("distance"))
        unit = unit or (fields["distance_unit"].unit if "distance_unit" in fields else None)
        return (ActivityType.TRANSPORTATION_SERVICE, "transportation", 0.75, qty, unit, ["transport_field"])

    if any(k in fields for k in ("material_description", "material_quantity", "material_weight", "material_category")):
        qty, unit = _extract_numeric(fields.get("material_weight") or fields.get("material_quantity"))
        unit = unit or (
            fields["material_weight_unit"].unit
            if "material_weight_unit" in fields
            else (fields["material_unit"].unit if "material_unit" in fields else None)
        )
        return (ActivityType.PURCHASED_GOODS_MATERIALS, "purchased_goods", 0.75, qty, unit, ["material_field"])

    return None


def classify_activities(
    validated: ValidatedDocumentResult,
    *,
    document_classification: DocumentClassificationResult | None = None,
) -> list[ClassifiedActivity]:
    """Classify extracted activity records without assigning emission Scope."""
    results: list[ClassifiedActivity] = []
    for idx, record in enumerate(validated.extraction.activity_records):
        act_id = f"{validated.document_id}:act-{idx + 1}"
        matched = _classify_from_fields(record.fields)
        if matched is not None:
            act_type, category, conf, qty, unit, evidence = matched
            needs_review = validated.requires_review or conf < 0.75 or qty is None
            note = None
            if qty is None:
                note = "Activity quantity missing; manual review required before calculation."
            results.append(
                ClassifiedActivity(
                    activity_id=act_id,
                    document_id=validated.document_id,
                    activity_type=act_type,
                    activity_category=category,
                    quantity=qty,
                    unit=unit,
                    confidence=conf,
                    evidence=evidence,
                    requires_review=needs_review,
                    notes=note,
                )
            )
        else:
            results.append(
                ClassifiedActivity(
                    activity_id=act_id,
                    document_id=validated.document_id,
                    activity_type=ActivityType.UNKNOWN_ACTIVITY,
                    activity_category="unknown",
                    confidence=0.0,
                    evidence=[],
                    requires_review=True,
                    notes="Insufficient activity-specific fields to classify activity.",
                )
            )

    if results:
        return results

    # Fallback when no activity-specific fields were extracted: use document category
    # ONLY as a low-confidence review candidate (never definitive!).
    if document_classification is not None and document_classification.document_type in _DOC_CATEGORY_FALLBACK:
        act_type, category = _DOC_CATEGORY_FALLBACK[document_classification.document_type]
        return [
            ClassifiedActivity(
                activity_id=f"{validated.document_id}:act-1",
                document_id=validated.document_id,
                activity_type=act_type,
                activity_category=category,
                quantity=None,
                unit=None,
                confidence=round(min(0.6, document_classification.confidence * 0.7), 4),
                evidence=[f"document_type_fallback:{document_classification.document_type.value}"],
                requires_review=True,
                notes="Inferred from document category without extracted activity fields; confirm manually.",
            )
        ]

    return [
        ClassifiedActivity(
            activity_id=f"{validated.document_id}:act-1",
            document_id=validated.document_id,
            activity_type=ActivityType.UNKNOWN_ACTIVITY,
            activity_category="unknown",
            confidence=0.0,
            evidence=[],
            requires_review=True,
            notes="No activity records or recognizable document category found.",
        )
    ]
