"""Versioned emission factor models and lookup registry."""

from act.emission_factors.registry import (
    AmbiguousEmissionFactorError,
    EmissionFactor,
    EmissionFactorMatch,
    EmissionFactorQuery,
    EmissionFactorRegistry,
    EmissionOutputUnit,
    Scope2Method,
)

__all__ = [
    "AmbiguousEmissionFactorError",
    "EmissionFactor",
    "EmissionFactorMatch",
    "EmissionFactorQuery",
    "EmissionFactorRegistry",
    "EmissionOutputUnit",
    "Scope2Method",
]
