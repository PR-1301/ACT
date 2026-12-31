"""Unit conversions and traceable GHG emission calculation engine."""

from act.carbon_calculation.calculator import (
    CalculationRequest,
    CalculationStatus,
    EmissionCalculationResult,
    EmissionsSummary,
    aggregate_emissions,
    calculate_emissions,
    calculate_scope2_dual,
)
from act.carbon_calculation.units import (
    UnitConversionError,
    UnitConversionResult,
    convert_unit,
)

__all__ = [
    "CalculationRequest",
    "CalculationStatus",
    "EmissionCalculationResult",
    "EmissionsSummary",
    "UnitConversionError",
    "UnitConversionResult",
    "aggregate_emissions",
    "calculate_emissions",
    "calculate_scope2_dual",
    "convert_unit",
]
