"""Extraction validation, normalization, consistency, and duplicate checks (FR-009)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from act.data_validation.parsers import (
    normalize_currency,
    normalize_unit,
    parse_date_value,
    parse_number_value,
    parse_quantity_value,
)
from act.schemas.extraction import (
    ActivityRecord,
    CommonInvoiceFields,
    ExtractedField,
    ExtractionResult,
    LineItem,
    ValidationStatus,
)

DATE_COMMON_FIELDS: tuple[str, ...] = (
    "invoice_date",
    "billing_period_start",
    "billing_period_end",
)
NUMBER_COMMON_FIELDS: tuple[str, ...] = (
    "subtotal",
    "tax_amount",
    "total_amount",
)
ACTIVITY_DATE_FIELDS: frozenset[str] = frozenset(
    {"service_date", "travel_date", "collection_date"}
)
ACTIVITY_NUMBER_FIELDS: frozenset[str] = frozenset(
    {"meter_reading_previous", "meter_reading_current", "passenger_count"}
)
# Quantity field -> optional companion unit field in ActivityRecord.fields
ACTIVITY_QUANTITY_UNIT_PAIRS: dict[str, str] = {
    "electricity_consumption": "electricity_unit",
    "fuel_quantity": "fuel_unit",
    "gas_consumption": "gas_unit",
    "steam_consumption": "energy_unit",  # Frozen labels v1.0.0 reuses ENERGY_UNIT
    "energy_consumption": "energy_unit",
    "distance": "distance_unit",
    "cargo_weight": "cargo_weight_unit",
    "water_consumption": "water_unit",
    "waste_quantity": "waste_unit",
    "material_quantity": "material_unit",
    "material_weight": "material_weight_unit",
}
ACTIVITY_STANDALONE_UNIT_FIELDS: frozenset[str] = frozenset(
    ACTIVITY_QUANTITY_UNIT_PAIRS.values()
)

_SEVERITY_ORDER: dict[ValidationStatus, int] = {
    ValidationStatus.VALID: 0,
    ValidationStatus.MISSING: 1,
    ValidationStatus.REQUIRES_REVIEW: 2,
    ValidationStatus.AMBIGUOUS: 3,
    ValidationStatus.INVALID: 4,
}


class ValidationIssue(BaseModel):
    """Structured issue recorded during extraction validation."""

    severity: Literal["error", "warning", "info"]
    code: str = Field(min_length=1)
    field_path: str = Field(min_length=1)
    message: str = Field(min_length=1)


class ValidatedDocumentResult(BaseModel):
    """Validated and normalized view of an ``ExtractionResult``."""

    document_id: str = Field(min_length=1)
    extraction: ExtractionResult
    overall_status: ValidationStatus
    missing_mandatory_fields: list[str] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)
    requires_review: bool
    duplicate_fingerprint: str | None = None
    is_potential_duplicate: bool = False
    matching_document_id: str | None = None


@dataclass(frozen=True)
class ValidationConfig:
    """Configurable thresholds and rules for Phase 2 data validation."""

    mandatory_common_fields: tuple[str, ...] = (
        "invoice_date",
        "supplier_name",
        "total_amount",
    )
    amount_tolerance: float = 0.05
    meter_tolerance: float = 0.01
    prefer_day_first: bool = True
    allow_negative_amounts: bool = False
    approved_unit_overrides: Mapping[str, str] = field(default_factory=dict)


def _merge_status(
    current: ValidationStatus,
    incoming: ValidationStatus,
) -> ValidationStatus:
    """Return the stricter validation status without downgrading existing flags."""
    return incoming if _SEVERITY_ORDER[incoming] > _SEVERITY_ORDER[current] else current


def _append_note(existing: str | None, extra: str | None) -> str | None:
    if not extra:
        return existing
    if not existing:
        return extra
    if extra in existing:
        return existing
    return f"{existing} {extra}"


def _validate_date_field(
    field_obj: ExtractedField,
    field_path: str,
    cfg: ValidationConfig,
    issues: list[ValidationIssue],
) -> ExtractedField:
    if field_obj.raw_value is None:
        return field_obj
    parsed = parse_date_value(field_obj.raw_value, prefer_day_first=cfg.prefer_day_first)
    merged = _merge_status(field_obj.validation_status, parsed.status)
    if parsed.status == ValidationStatus.INVALID:
        issues.append(
            ValidationIssue(
                severity="error",
                code="invalid_date",
                field_path=field_path,
                message=parsed.note or f"Invalid date '{field_obj.raw_value}'.",
            )
        )
    elif parsed.status == ValidationStatus.AMBIGUOUS:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="ambiguous_date",
                field_path=field_path,
                message=parsed.note or f"Ambiguous date '{field_obj.raw_value}'.",
            )
        )
    return field_obj.model_copy(
        update={
            "normalized_value": parsed.normalized_iso,
            "validation_status": merged,
            "notes": _append_note(field_obj.notes, parsed.note),
        }
    )


def _validate_number_field(
    field_obj: ExtractedField,
    field_path: str,
    cfg: ValidationConfig,
    issues: list[ValidationIssue],
    *,
    allow_negative: bool = False,
) -> ExtractedField:
    if field_obj.raw_value is None:
        return field_obj
    parsed = parse_number_value(field_obj.raw_value, allow_negative=allow_negative)
    merged = _merge_status(field_obj.validation_status, parsed.status)
    if parsed.status == ValidationStatus.INVALID:
        issues.append(
            ValidationIssue(
                severity="error",
                code="invalid_number",
                field_path=field_path,
                message=parsed.note or f"Invalid number '{field_obj.raw_value}'.",
            )
        )
    return field_obj.model_copy(
        update={
            "normalized_value": parsed.value,
            "validation_status": merged,
            "notes": _append_note(field_obj.notes, parsed.note),
        }
    )


def _validate_currency_field(
    field_obj: ExtractedField,
    field_path: str,
    issues: list[ValidationIssue],
) -> ExtractedField:
    if field_obj.raw_value is None:
        return field_obj
    parsed = normalize_currency(field_obj.raw_value)
    merged = _merge_status(field_obj.validation_status, parsed.status)
    if parsed.status in (ValidationStatus.AMBIGUOUS, ValidationStatus.REQUIRES_REVIEW):
        issues.append(
            ValidationIssue(
                severity="warning",
                code="currency_review",
                field_path=field_path,
                message=parsed.note or f"Uncertain currency '{field_obj.raw_value}'.",
            )
        )
    return field_obj.model_copy(
        update={
            "normalized_value": parsed.code,
            "validation_status": merged,
            "notes": _append_note(field_obj.notes, parsed.note),
        }
    )


def _validate_unit_field(
    field_obj: ExtractedField,
    field_path: str,
    cfg: ValidationConfig,
    issues: list[ValidationIssue],
) -> ExtractedField:
    if field_obj.raw_value is None:
        return field_obj
    norm_unit, status, note = normalize_unit(
        field_obj.raw_value, approved_unit_overrides=cfg.approved_unit_overrides
    )
    merged = _merge_status(field_obj.validation_status, status)
    if status in (ValidationStatus.AMBIGUOUS, ValidationStatus.REQUIRES_REVIEW):
        issues.append(
            ValidationIssue(
                severity="warning",
                code="unit_review",
                field_path=field_path,
                message=note or f"Uncertain unit '{field_obj.raw_value}'.",
            )
        )
    return field_obj.model_copy(
        update={
            "normalized_value": norm_unit,
            "unit": norm_unit,
            "validation_status": merged,
            "notes": _append_note(field_obj.notes, note),
        }
    )


def _validate_quantity_field(
    field_obj: ExtractedField,
    field_path: str,
    cfg: ValidationConfig,
    issues: list[ValidationIssue],
    *,
    explicit_unit: str | None = None,
) -> ExtractedField:
    if field_obj.raw_value is None:
        return field_obj
    parsed = parse_quantity_value(
        field_obj.raw_value,
        explicit_unit=explicit_unit,
        approved_unit_overrides=cfg.approved_unit_overrides,
        allow_negative=False,
    )
    merged = _merge_status(field_obj.validation_status, parsed.status)
    if parsed.status == ValidationStatus.INVALID:
        issues.append(
            ValidationIssue(
                severity="error",
                code="invalid_quantity",
                field_path=field_path,
                message=parsed.note or f"Invalid quantity '{field_obj.raw_value}'.",
            )
        )
    elif parsed.status in (ValidationStatus.AMBIGUOUS, ValidationStatus.REQUIRES_REVIEW):
        issues.append(
            ValidationIssue(
                severity="warning",
                code="unit_review",
                field_path=field_path,
                message=parsed.note or f"Uncertain quantity unit in '{field_obj.raw_value}'.",
            )
        )
    return field_obj.model_copy(
        update={
            "normalized_value": parsed.value,
            "unit": parsed.unit,
            "validation_status": merged,
            "notes": _append_note(field_obj.notes, parsed.note),
        }
    )


def compute_duplicate_fingerprint(result: ExtractionResult) -> str | None:
    """Compute a deterministic duplicate-detection hash from key invoice fields."""
    common = result.common_fields
    components = {
        "supplier_name": (
            common.supplier_name.raw_value.strip().casefold()
            if common.supplier_name and common.supplier_name.raw_value
            else None
        ),
        "invoice_number": (
            common.invoice_number.raw_value.strip().casefold()
            if common.invoice_number and common.invoice_number.raw_value
            else None
        ),
        "invoice_date": (
            str(common.invoice_date.normalized_value or common.invoice_date.raw_value).strip().casefold()
            if common.invoice_date and common.invoice_date.raw_value
            else None
        ),
        "total_amount": (
            str(common.total_amount.normalized_value if common.total_amount.normalized_value is not None else common.total_amount.raw_value).strip().casefold()
            if common.total_amount and common.total_amount.raw_value
            else None
        ),
    }
    populated = sum(1 for val in components.values() if val)
    has_identifier = bool(components["supplier_name"] or components["invoice_number"])
    if populated < 3 or not has_identifier:
        return None
    canonical = json.dumps(components, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _as_float(field_obj: ExtractedField | None) -> float | None:
    if field_obj is None or isinstance(field_obj.normalized_value, bool):
        return None
    if isinstance(field_obj.normalized_value, (int, float)):
        return float(field_obj.normalized_value)
    return None


def _as_date(field_obj: ExtractedField | None) -> date | None:
    if field_obj is None or not isinstance(field_obj.normalized_value, str):
        return None
    try:
        return date.fromisoformat(field_obj.normalized_value)
    except ValueError:
        return None


def _collect_all_statuses(extraction: ExtractionResult) -> list[ValidationStatus]:
    statuses: list[ValidationStatus] = []
    for name in CommonInvoiceFields.model_fields:
        val = getattr(extraction.common_fields, name)
        if val is not None:
            statuses.append(val.validation_status)
    for item in extraction.line_items:
        for name in LineItem.model_fields:
            val = getattr(item, name)
            if val is not None:
                statuses.append(val.validation_status)
    for record in extraction.activity_records:
        for val in record.fields.values():
            statuses.append(val.validation_status)
    return statuses


def validate_extraction_result(
    result: ExtractionResult,
    *,
    config: ValidationConfig | None = None,
    known_fingerprints: Mapping[str, str] | None = None,
) -> ValidatedDocumentResult:
    """Validate and normalize an ``ExtractionResult`` without modifying the original."""
    cfg = config if config is not None else ValidationConfig()
    issues: list[ValidationIssue] = []

    # 1. Common invoice fields
    common_updates: dict[str, ExtractedField | None] = {}
    for name in CommonInvoiceFields.model_fields:
        field_obj = getattr(result.common_fields, name)
        if field_obj is None:
            common_updates[name] = None
            continue
        path = f"common_fields.{name}"
        if name in DATE_COMMON_FIELDS:
            common_updates[name] = _validate_date_field(field_obj, path, cfg, issues)
        elif name in NUMBER_COMMON_FIELDS:
            common_updates[name] = _validate_number_field(
                field_obj, path, cfg, issues, allow_negative=cfg.allow_negative_amounts
            )
        elif name == "currency":
            common_updates[name] = _validate_currency_field(field_obj, path, issues)
        else:
            common_updates[name] = field_obj.model_copy()

    common = CommonInvoiceFields(**common_updates)

    # Mandatory common fields check (never invent missing values!)
    missing_mandatory: list[str] = []
    for field_name in cfg.mandatory_common_fields:
        val = getattr(common, field_name, None)
        if val is None or val.raw_value is None:
            missing_mandatory.append(field_name)
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="missing_mandatory_field",
                    field_path=f"common_fields.{field_name}",
                    message=f"Mandatory field '{field_name}' is missing.",
                )
            )

    # Cross-field common checks
    start_dt = _as_date(common.billing_period_start)
    end_dt = _as_date(common.billing_period_end)
    if start_dt is not None and end_dt is not None and end_dt < start_dt:
        issues.append(
            ValidationIssue(
                severity="error",
                code="invalid_billing_period",
                field_path="common_fields.billing_period_end",
                message=f"billing_period_end ({end_dt}) precedes billing_period_start ({start_dt}).",
            )
        )
        if common.billing_period_end is not None:
            common = common.model_copy(
                update={
                    "billing_period_end": common.billing_period_end.model_copy(
                        update={"validation_status": ValidationStatus.INVALID}
                    )
                }
            )

    subtotal_val = _as_float(common.subtotal)
    tax_val = _as_float(common.tax_amount)
    total_val = _as_float(common.total_amount)
    if subtotal_val is not None and tax_val is not None and total_val is not None:
        expected_total = subtotal_val + tax_val
        if abs(expected_total - total_val) > cfg.amount_tolerance:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="total_mismatch",
                    field_path="common_fields.total_amount",
                    message=(
                        f"subtotal ({subtotal_val}) + tax ({tax_val}) = {expected_total:.2f} "
                        f"differs from total_amount ({total_val})."
                    ),
                )
            )

    # 2. Line items
    validated_line_items: list[LineItem] = []
    for idx, item in enumerate(result.line_items):
        item_path = f"line_items[{idx}]"
        desc = item.description.model_copy() if item.description is not None else None
        unit_f = (
            _validate_unit_field(item.unit, f"{item_path}.unit", cfg, issues)
            if item.unit is not None
            else None
        )
        explicit_unit = unit_f.raw_value if unit_f is not None else None
        qty_f = (
            _validate_quantity_field(
                item.quantity,
                f"{item_path}.quantity",
                cfg,
                issues,
                explicit_unit=explicit_unit,
            )
            if item.quantity is not None
            else None
        )
        unit_price_f = (
            _validate_number_field(
                item.unit_price,
                f"{item_path}.unit_price",
                cfg,
                issues,
                allow_negative=cfg.allow_negative_amounts,
            )
            if item.unit_price is not None
            else None
        )
        amount_f = (
            _validate_number_field(
                item.amount,
                f"{item_path}.amount",
                cfg,
                issues,
                allow_negative=cfg.allow_negative_amounts,
            )
            if item.amount is not None
            else None
        )

        q_val, up_val, amt_val = _as_float(qty_f), _as_float(unit_price_f), _as_float(amount_f)
        if q_val is not None and up_val is not None and amt_val is not None:
            expected_amt = q_val * up_val
            if abs(expected_amt - amt_val) > cfg.amount_tolerance:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="line_item_amount_mismatch",
                        field_path=f"{item_path}.amount",
                        message=(
                            f"quantity ({q_val}) * unit_price ({up_val}) = {expected_amt:.2f} "
                            f"differs from amount ({amt_val})."
                        ),
                    )
                )

        validated_line_items.append(
            LineItem(
                description=desc,
                quantity=qty_f,
                unit=unit_f,
                unit_price=unit_price_f,
                amount=amount_f,
            )
        )

    # 3. Activity records
    validated_activities: list[ActivityRecord] = []
    for rec_idx, record in enumerate(result.activity_records):
        rec_path = f"activity_records[{rec_idx}].fields"
        new_fields: dict[str, ExtractedField] = {}

        # Normalize standalone unit fields first so companion quantities can inherit them.
        for field_name, field_obj in record.fields.items():
            if field_name in ACTIVITY_STANDALONE_UNIT_FIELDS:
                new_fields[field_name] = _validate_unit_field(
                    field_obj, f"{rec_path}.{field_name}", cfg, issues
                )

        for field_name, field_obj in record.fields.items():
            if field_name in new_fields:
                continue
            path = f"{rec_path}.{field_name}"
            if field_name in ACTIVITY_DATE_FIELDS:
                new_fields[field_name] = _validate_date_field(field_obj, path, cfg, issues)
            elif field_name in ACTIVITY_NUMBER_FIELDS:
                new_fields[field_name] = _validate_number_field(
                    field_obj, path, cfg, issues, allow_negative=False
                )
            elif field_name in ACTIVITY_QUANTITY_UNIT_PAIRS:
                unit_field_name = ACTIVITY_QUANTITY_UNIT_PAIRS[field_name]
                companion = record.fields.get(unit_field_name)
                explicit_unit = companion.raw_value if companion is not None else None
                new_fields[field_name] = _validate_quantity_field(
                    field_obj, path, cfg, issues, explicit_unit=explicit_unit
                )
            else:
                new_fields[field_name] = field_obj.model_copy()

        # Cross-check electricity consumption vs meter readings when all three are present.
        prev_val = _as_float(new_fields.get("meter_reading_previous"))
        curr_val = _as_float(new_fields.get("meter_reading_current"))
        elec_val = _as_float(new_fields.get("electricity_consumption"))
        if prev_val is not None and curr_val is not None:
            if curr_val < prev_val:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="meter_reading_reversal",
                        field_path=f"{rec_path}.meter_reading_current",
                        message=(
                            f"Current meter reading ({curr_val}) is less than "
                            f"previous reading ({prev_val})."
                        ),
                    )
                )
                new_fields["meter_reading_current"] = new_fields["meter_reading_current"].model_copy(
                    update={"validation_status": ValidationStatus.INVALID}
                )
            elif elec_val is not None:
                delta = curr_val - prev_val
                if abs(delta - elec_val) > cfg.meter_tolerance:
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            code="meter_consumption_mismatch",
                            field_path=f"{rec_path}.electricity_consumption",
                            message=(
                                f"Meter delta ({delta:.2f}) differs from "
                                f"electricity_consumption ({elec_val})."
                            ),
                        )
                    )

        validated_activities.append(
            ActivityRecord(
                activity_type=record.activity_type,
                fields=new_fields,
                notes=record.notes,
            )
        )

    validated_extraction = result.model_copy(
        update={
            "common_fields": common,
            "line_items": validated_line_items,
            "activity_records": validated_activities,
        }
    )

    # 4. Duplicate detection
    fingerprint = compute_duplicate_fingerprint(validated_extraction)
    matching_doc_id: str | None = None
    is_duplicate = False
    if fingerprint and known_fingerprints and fingerprint in known_fingerprints:
        candidate_id = known_fingerprints[fingerprint]
        if candidate_id != result.document_id:
            is_duplicate = True
            matching_doc_id = candidate_id
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="potential_duplicate_document",
                    field_path="document_id",
                    message=f"Matches existing document '{candidate_id}' fingerprint.",
                )
            )

    # 5. Overall status roll-up
    statuses = _collect_all_statuses(validated_extraction)
    overall = ValidationStatus.VALID
    for st in statuses:
        overall = _merge_status(overall, st)
    if any(issue.severity == "error" for issue in issues):
        overall = ValidationStatus.INVALID
    elif any(issue.severity == "warning" for issue in issues) and overall == ValidationStatus.VALID:
        overall = ValidationStatus.REQUIRES_REVIEW

    requires_review = (
        result.requires_review
        or overall != ValidationStatus.VALID
        or bool(missing_mandatory)
        or is_duplicate
        or any(issue.severity in ("error", "warning") for issue in issues)
    )
    validated_extraction = validated_extraction.model_copy(
        update={"requires_review": requires_review}
    )

    return ValidatedDocumentResult(
        document_id=result.document_id,
        extraction=validated_extraction,
        overall_status=overall,
        missing_mandatory_fields=missing_mandatory,
        issues=issues,
        requires_review=requires_review,
        duplicate_fingerprint=fingerprint,
        is_potential_duplicate=is_duplicate,
        matching_document_id=matching_doc_id,
    )
