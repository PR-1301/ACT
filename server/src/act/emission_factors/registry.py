"""Emission factor schema and versioned lookup registry (FR-012).

Production emission factor datasets are intentionally NOT hardcoded here so
official, region- and year-specific factors can be loaded and audited from
external versioned JSON sources.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from act.activity_classification import ActivityType

Scope2Method = Literal["location_based", "market_based"]
EmissionOutputUnit = Literal["kg CO2e", "t CO2e"]


class AmbiguousEmissionFactorError(ValueError):
    """Raised when multiple emission factors match the exact same lookup criteria."""


class EmissionFactor(BaseModel):
    """Single auditable emission factor record."""

    factor_id: str = Field(min_length=1)
    activity_type: ActivityType
    factor_value: float = Field(ge=0.0)
    output_unit: EmissionOutputUnit = "kg CO2e"
    activity_unit: str = Field(min_length=1, description="Canonical denominator unit, e.g. kWh, L, t.")
    region: str = Field(min_length=1, description="Country/grid/region code, e.g. IN, UK, US, GLOBAL.")
    reporting_year: int = Field(ge=1990, le=2100)
    source_organization: str = Field(min_length=1)
    source_reference: str = Field(min_length=1)
    methodology: str = Field(min_length=1)
    scope2_method: Scope2Method | None = None
    version: str = Field(default="1.0.0", min_length=1)
    notes: str | None = None

    @property
    def factor_unit_label(self) -> str:
        """Human-readable factor unit string such as ``kg CO2e/kWh``."""
        return f"{self.output_unit}/{self.activity_unit}"


class EmissionFactorQuery(BaseModel):
    """Lookup criteria for selecting an applicable emission factor."""

    activity_type: ActivityType
    region: str = Field(min_length=1)
    reporting_year: int = Field(ge=1990, le=2100)
    scope2_method: Scope2Method | None = None
    allow_global_fallback: bool = False


class EmissionFactorMatch(BaseModel):
    """Matched emission factor paired with lookup provenance."""

    factor: EmissionFactor
    match_type: Literal["exact", "global_fallback"]
    warnings: list[str] = Field(default_factory=list)


class EmissionFactorRegistry:
    """In-memory versioned registry backed by JSON serialization."""

    def __init__(self, factors: Iterable[EmissionFactor] | None = None) -> None:
        self._factors: dict[str, EmissionFactor] = {}
        if factors is not None:
            for factor in factors:
                self.register(factor)

    def __len__(self) -> int:
        return len(self._factors)

    def register(self, factor: EmissionFactor) -> None:
        """Register an emission factor, rejecting duplicate ``factor_id`` values."""
        if factor.factor_id in self._factors:
            raise ValueError(f"Duplicate emission factor_id: '{factor.factor_id}'.")
        self._factors[factor.factor_id] = factor

    def list_factors(self) -> list[EmissionFactor]:
        """Return all registered factors in deterministic ID order."""
        return [self._factors[key] for key in sorted(self._factors)]

    def get(self, factor_id: str) -> EmissionFactor | None:
        """Fetch a single factor by ID."""
        return self._factors.get(factor_id)

    def _filter_matches(
        self,
        *,
        activity_type: ActivityType,
        region_key: str,
        reporting_year: int,
        scope2_method: Scope2Method | None,
    ) -> list[EmissionFactor]:
        matches: list[EmissionFactor] = []
        for factor in self._factors.values():
            if factor.activity_type != activity_type:
                continue
            if factor.reporting_year != reporting_year:
                continue
            if factor.region.strip().casefold() != region_key:
                continue
            if scope2_method is not None and factor.scope2_method != scope2_method:
                continue
            if scope2_method is None and factor.scope2_method is not None:
                continue
            matches.append(factor)
        return matches

    def find_factor(self, query: EmissionFactorQuery) -> EmissionFactorMatch | None:
        """Look up a single unambiguous factor matching ``query``."""
        target_region = query.region.strip().casefold()
        exact = self._filter_matches(
            activity_type=query.activity_type,
            region_key=target_region,
            reporting_year=query.reporting_year,
            scope2_method=query.scope2_method,
        )
        if len(exact) > 1:
            ids = sorted(f.factor_id for f in exact)
            raise AmbiguousEmissionFactorError(
                f"Multiple emission factors match exact criteria "
                f"({query.activity_type.value}, {query.region}, {query.reporting_year}, "
                f"{query.scope2_method}): {ids}."
            )
        if len(exact) == 1:
            return EmissionFactorMatch(factor=exact[0], match_type="exact")

        if query.allow_global_fallback and target_region != "global":
            fallback = self._filter_matches(
                activity_type=query.activity_type,
                region_key="global",
                reporting_year=query.reporting_year,
                scope2_method=query.scope2_method,
            )
            if len(fallback) > 1:
                ids = sorted(f.factor_id for f in fallback)
                raise AmbiguousEmissionFactorError(
                    f"Multiple GLOBAL fallback factors match criteria: {ids}."
                )
            if len(fallback) == 1:
                return EmissionFactorMatch(
                    factor=fallback[0],
                    match_type="global_fallback",
                    warnings=[
                        f"No exact factor for region '{query.region}' ({query.reporting_year}); "
                        f"used GLOBAL fallback '{fallback[0].factor_id}'."
                    ],
                )
        return None

    def save_json(self, path: Path | str) -> Path:
        """Serialize the registry to a UTF-8 JSON file."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0.0",
            "factors": [factor.model_dump() for factor in self.list_factors()],
        }
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output_path

    @classmethod
    def load_json(cls, path: Path | str) -> EmissionFactorRegistry:
        """Load and validate an emission factor registry JSON file."""
        input_path = Path(path)
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("factors"), list):
            raise ValueError(
                f"Invalid emission factor registry format in '{input_path}': "
                "expected JSON object with 'factors' list."
            )
        factors = [EmissionFactor.model_validate(item) for item in payload["factors"]]
        return cls(factors)
