"""Traceable carbon emission calculation engine (FR-012).

Consumes validated, classified activity records and Scope results directly —
completely decoupled from OCR, LayoutLMv3, and invoice images.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, Field

from act.activity_classification import ActivityType, ClassifiedActivity
from act.carbon_calculation.units import (
    UnitConversionError,
    UnitConversionResult,
    convert_unit,
)
from act.emission_factors import (
    AmbiguousEmissionFactorError,
    EmissionFactorQuery,
    EmissionFactorRegistry,
    EmissionOutputUnit,
    Scope2Method,
)
from act.scope_classification import EmissionScope, ScopeClassificationResult


class CalculationStatus(str, Enum):
    """Outcome status for a single emission calculation attempt."""

    CALCULATED = "calculated"
    SKIPPED_MISSING_DATA = "skipped_missing_data"
    SKIPPED_UNCLASSIFIED_SCOPE = "skipped_unclassified_scope"
    SKIPPED_MISSING_FACTOR = "skipped_missing_factor"
    SKIPPED_UNIT_MISMATCH = "skipped_unit_mismatch"
    SKIPPED_REVIEW_REQUIRED = "skipped_review_required"


class CalculationRequest(BaseModel):
    """Input payload for calculating emissions for one classified activity."""

    activity: ClassifiedActivity
    scope_result: ScopeClassificationResult
    region: str = Field(min_length=1)
    reporting_year: int = Field(ge=1990, le=2100)
    scope2_method: Scope2Method | None = None
    output_unit: EmissionOutputUnit = "kg CO2e"
    allow_unreviewed: bool = False
    allow_global_fallback: bool = False


class EmissionCalculationResult(BaseModel):
    """Full audit-ready result of one emission calculation."""

    calculation_id: str = Field(min_length=1)
    activity_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    activity_type: ActivityType
    scope: EmissionScope
    status: CalculationStatus
    activity_quantity: float | None = None
    activity_unit: str | None = None
    converted_quantity: float | None = None
    conversion_details: UnitConversionResult | None = None
    emission_factor_id: str | None = None
    emission_factor_value: float | None = None
    emission_factor_unit: str | None = None
    emission_factor_source: str | None = None
    emission_factor_region: str | None = None
    emission_factor_year: int | None = None
    scope2_method: Scope2Method | None = None
    formula: str | None = None
    emissions_kg_co2e: float | None = None
    emissions_tonnes_co2e: float | None = None
    calculated_emissions: float | None = None
    output_unit: EmissionOutputUnit = "kg CO2e"
    calculated_at: str = Field(min_length=1)
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None


class EmissionsSummary(BaseModel):
    """Aggregated totals over calculated records without hiding skipped ones."""

    total_kg_co2e: float = 0.0
    total_tonnes_co2e: float = 0.0
    by_scope_kg_co2e: dict[str, float] = Field(default_factory=dict)
    by_activity_type_kg_co2e: dict[str, float] = Field(default_factory=dict)
    calculated_count: int = 0
    skipped_count: int = 0


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _skipped(
    request: CalculationRequest,
    status: CalculationStatus,
    message: str,
    *,
    warnings: list[str] | None = None,
) -> EmissionCalculationResult:
    return EmissionCalculationResult(
        calculation_id=str(uuid4()),
        activity_id=request.activity.activity_id,
        document_id=request.activity.document_id,
        activity_type=request.activity.activity_type,
        scope=request.scope_result.scope,
        status=status,
        activity_quantity=request.activity.quantity,
        activity_unit=request.activity.unit,
        scope2_method=request.scope2_method,
        output_unit=request.output_unit,
        calculated_at=_now_iso(),
        warnings=list(warnings) if warnings else [],
        error_message=message,
    )


def calculate_emissions(
    request: CalculationRequest,
    registry: EmissionFactorRegistry,
) -> EmissionCalculationResult:
    """Calculate GHG emissions for one activity using ``Emissions = Activity × Factor``."""
    activity = request.activity
    scope_result = request.scope_result

    if activity.activity_id != scope_result.activity_id:
        raise ValueError(
            f"Activity ID mismatch: '{activity.activity_id}' vs '{scope_result.activity_id}'."
        )

    if not request.allow_unreviewed and (
        activity.requires_review or scope_result.requires_review
    ):
        return _skipped(
            request,
            CalculationStatus.SKIPPED_REVIEW_REQUIRED,
            "Activity or Scope classification requires manual review before calculation.",
        )

    if scope_result.scope == EmissionScope.UNCLASSIFIED:
        return _skipped(
            request,
            CalculationStatus.SKIPPED_UNCLASSIFIED_SCOPE,
            "Cannot calculate emissions without a classified Scope.",
        )

    if activity.quantity is None or activity.unit is None or activity.quantity < 0:
        return _skipped(
            request,
            CalculationStatus.SKIPPED_MISSING_DATA,
            "Activity quantity (non-negative) and measurement unit are required.",
        )

    if scope_result.scope == EmissionScope.SCOPE_2 and request.scope2_method is None:
        return _skipped(
            request,
            CalculationStatus.SKIPPED_MISSING_DATA,
            "Scope 2 calculations require explicit scope2_method ('location_based' or 'market_based').",
        )

    effective_scope2_method = (
        request.scope2_method if scope_result.scope == EmissionScope.SCOPE_2 else None
    )
    query = EmissionFactorQuery(
        activity_type=activity.activity_type,
        region=request.region,
        reporting_year=request.reporting_year,
        scope2_method=effective_scope2_method,
        allow_global_fallback=request.allow_global_fallback,
    )
    try:
        match = registry.find_factor(query)
    except AmbiguousEmissionFactorError as exc:
        return _skipped(request, CalculationStatus.SKIPPED_MISSING_FACTOR, str(exc))

    if match is None:
        return _skipped(
            request,
            CalculationStatus.SKIPPED_MISSING_FACTOR,
            (
                f"No emission factor found for activity='{activity.activity_type.value}', "
                f"region='{request.region}', year={request.reporting_year}, "
                f"scope2_method={effective_scope2_method}."
            ),
        )

    factor = match.factor
    try:
        conversion = convert_unit(activity.quantity, activity.unit, factor.activity_unit)
    except UnitConversionError as exc:
        return _skipped(
            request,
            CalculationStatus.SKIPPED_UNIT_MISMATCH,
            str(exc),
            warnings=match.warnings,
        )

    raw_emissions = conversion.converted_value * factor.factor_value
    kg_conv = convert_unit(raw_emissions, factor.output_unit, "kg CO2e")
    t_conv = convert_unit(raw_emissions, factor.output_unit, "t CO2e")
    requested_conv = convert_unit(raw_emissions, factor.output_unit, request.output_unit)

    formula = (
        f"{conversion.converted_value:.6g} {factor.activity_unit} × "
        f"{factor.factor_value:.6g} {factor.factor_unit_label} = "
        f"{requested_conv.converted_value:.6g} {request.output_unit}"
    )
    return EmissionCalculationResult(
        calculation_id=str(uuid4()),
        activity_id=activity.activity_id,
        document_id=activity.document_id,
        activity_type=activity.activity_type,
        scope=scope_result.scope,
        status=CalculationStatus.CALCULATED,
        activity_quantity=activity.quantity,
        activity_unit=activity.unit,
        converted_quantity=conversion.converted_value,
        conversion_details=conversion,
        emission_factor_id=factor.factor_id,
        emission_factor_value=factor.factor_value,
        emission_factor_unit=factor.factor_unit_label,
        emission_factor_source=f"{factor.source_organization} ({factor.source_reference})",
        emission_factor_region=factor.region,
        emission_factor_year=factor.reporting_year,
        scope2_method=factor.scope2_method,
        formula=formula,
        emissions_kg_co2e=kg_conv.converted_value,
        emissions_tonnes_co2e=t_conv.converted_value,
        calculated_emissions=requested_conv.converted_value,
        output_unit=request.output_unit,
        calculated_at=_now_iso(),
        warnings=list(match.warnings),
    )


def calculate_scope2_dual(
    request: CalculationRequest,
    registry: EmissionFactorRegistry,
) -> dict[Scope2Method, EmissionCalculationResult]:
    """Run both location-based and market-based Scope 2 calculations explicitly."""
    if request.scope_result.scope != EmissionScope.SCOPE_2:
        raise ValueError("calculate_scope2_dual requires a Scope 2 classification result.")
    return {
        "location_based": calculate_emissions(
            request.model_copy(update={"scope2_method": "location_based"}),
            registry,
        ),
        "market_based": calculate_emissions(
            request.model_copy(update={"scope2_method": "market_based"}),
            registry,
        ),
    }


def aggregate_emissions(
    results: Sequence[EmissionCalculationResult],
) -> EmissionsSummary:
    """Sum ONLY successfully calculated records while reporting skipped record counts."""
    total_kg = 0.0
    by_scope: dict[str, float] = defaultdict(float)
    by_activity: dict[str, float] = defaultdict(float)
    calculated_count = 0
    skipped_count = 0

    for item in results:
        if item.status == CalculationStatus.CALCULATED and item.emissions_kg_co2e is not None:
            total_kg += item.emissions_kg_co2e
            by_scope[item.scope.value] += item.emissions_kg_co2e
            by_activity[item.activity_type.value] += item.emissions_kg_co2e
            calculated_count += 1
        else:
            skipped_count += 1

    return EmissionsSummary(
        total_kg_co2e=total_kg,
        total_tonnes_co2e=total_kg / 1000.0,
        by_scope_kg_co2e=dict(sorted(by_scope.items())),
        by_activity_type_kg_co2e=dict(sorted(by_activity.items())),
        calculated_count=calculated_count,
        skipped_count=skipped_count,
    )
