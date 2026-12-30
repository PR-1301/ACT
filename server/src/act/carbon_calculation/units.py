"""Explicit dimensional unit conversions for carbon calculations."""

from __future__ import annotations

from pydantic import BaseModel

from act.data_validation.parsers import UNIT_ALIASES


class UnitConversionError(ValueError):
    """Raised when units are unknown or belong to incompatible dimensions."""


class UnitConversionResult(BaseModel):
    """Transparent record of a unit conversion applied before calculation."""

    original_value: float
    original_unit: str
    converted_value: float
    target_unit: str
    conversion_factor: float
    dimension: str


# Dimension -> {canonical unit: multiplier to dimension base unit}
_DIMENSION_SCALES: dict[str, dict[str, float]] = {
    "energy": {
        "Wh": 0.001,
        "kWh": 1.0,
        "MWh": 1000.0,
        "MJ": 1.0 / 3.6,
        "GJ": 1000.0 / 3.6,
        "BTU": 0.00029307107,
        "MMBtu": 293.07107,
        "therm": 29.307107,
    },
    "volume": {
        "mL": 0.001,
        "L": 1.0,
        "kL": 1000.0,
        "m3": 1000.0,
        "gal": 3.785411784,  # US liquid gallon
    },
    "mass": {
        "g": 0.001,
        "kg": 1.0,
        "t": 1000.0,
    },
    "distance": {
        "m": 0.001,
        "km": 1.0,
        "mi": 1.609344,
    },
    "emissions": {
        "kg CO2e": 1.0,
        "t CO2e": 1000.0,
    },
    "count": {
        "passenger": 1.0,
    },
}

_UNIT_TO_DIMENSION: dict[str, tuple[str, str, float]] = {}
for _dim, _scales in _DIMENSION_SCALES.items():
    for _unit, _scale in _scales.items():
        _UNIT_TO_DIMENSION[_unit.casefold()] = (_dim, _unit, _scale)


def _resolve_unit(unit: str) -> tuple[str, str, float]:
    cleaned = unit.strip()
    key = cleaned.casefold()
    if key in _UNIT_TO_DIMENSION:
        return _UNIT_TO_DIMENSION[key]
    canonical = UNIT_ALIASES.get(key)
    if canonical is not None and canonical.casefold() in _UNIT_TO_DIMENSION:
        return _UNIT_TO_DIMENSION[canonical.casefold()]
    raise UnitConversionError(f"Unsupported measurement unit for conversion: '{unit}'.")


def convert_unit(value: float, from_unit: str, to_unit: str) -> UnitConversionResult:
    """Convert ``value`` from ``from_unit`` to ``to_unit`` within the same dimension."""
    src_dim, src_canonical, src_scale = _resolve_unit(from_unit)
    dst_dim, dst_canonical, dst_scale = _resolve_unit(to_unit)

    if src_dim != dst_dim:
        raise UnitConversionError(
            f"Incompatible unit dimensions: cannot convert '{from_unit}' ({src_dim}) "
            f"to '{to_unit}' ({dst_dim})."
        )

    factor = src_scale / dst_scale
    return UnitConversionResult(
        original_value=value,
        original_unit=src_canonical,
        converted_value=value * factor,
        target_unit=dst_canonical,
        conversion_factor=factor,
        dimension=src_dim,
    )
