"""Lightweight offline unit tests for Phase 3 emission factors and calculator."""

from __future__ import annotations

from pathlib import Path

import pytest

from act.activity_classification import ActivityType, classify_activities
from act.carbon_calculation import (
    CalculationRequest,
    CalculationStatus,
    UnitConversionError,
    aggregate_emissions,
    calculate_emissions,
    calculate_scope2_dual,
    convert_unit,
)
from act.data_validation import validate_extraction_result
from act.emission_factors import (
    AmbiguousEmissionFactorError,
    EmissionFactor,
    EmissionFactorQuery,
    EmissionFactorRegistry,
)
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


def _fixture_registry() -> EmissionFactorRegistry:
    # Clearly labeled synthetic test factors ONLY — NOT official emission factors.
    return EmissionFactorRegistry(
        [
            EmissionFactor(
                factor_id="test-elec-in-loc-2026",
                activity_type=ActivityType.PURCHASED_ELECTRICITY,
                factor_value=0.7,
                output_unit="kg CO2e",
                activity_unit="kWh",
                region="IN",
                reporting_year=2026,
                source_organization="TEST_FIXTURE_NOT_FOR_PRODUCTION",
                source_reference="fixture-v1",
                methodology="test-location-based",
                scope2_method="location_based",
            ),
            EmissionFactor(
                factor_id="test-elec-in-mkt-2026",
                activity_type=ActivityType.PURCHASED_ELECTRICITY,
                factor_value=0.2,
                output_unit="kg CO2e",
                activity_unit="kWh",
                region="IN",
                reporting_year=2026,
                source_organization="TEST_FIXTURE_NOT_FOR_PRODUCTION",
                source_reference="fixture-v1",
                methodology="test-market-based",
                scope2_method="market_based",
            ),
            EmissionFactor(
                factor_id="test-diesel-global-2026",
                activity_type=ActivityType.FUEL_COMBUSTION_DIESEL,
                factor_value=2.5,
                output_unit="kg CO2e",
                activity_unit="L",
                region="GLOBAL",
                reporting_year=2026,
                source_organization="TEST_FIXTURE_NOT_FOR_PRODUCTION",
                source_reference="fixture-v1",
                methodology="test-direct-combustion",
            ),
        ]
    )


def _field(name: str, raw: str) -> ExtractedField:
    return ExtractedField(
        field_name=name,
        raw_value=raw,
        confidence=0.95,
        validation_status=ValidationStatus.VALID,
    )


class TestEmissionFactorRegistry:
    def test_json_roundtrip_and_duplicate_rejection(self, tmp_path: Path) -> None:
        reg = _fixture_registry()
        path = tmp_path / "factors.json"
        reg.save_json(path)
        reloaded = EmissionFactorRegistry.load_json(path)
        assert len(reloaded) == 3
        assert reloaded.get("test-elec-in-loc-2026") is not None

        with pytest.raises(ValueError, match="Duplicate"):
            reloaded.register(reg.get("test-elec-in-loc-2026"))

    def test_exact_region_scope2_and_global_fallback(self) -> None:
        reg = _fixture_registry()

        loc = reg.find_factor(
            EmissionFactorQuery(
                activity_type=ActivityType.PURCHASED_ELECTRICITY,
                region="in",
                reporting_year=2026,
                scope2_method="location_based",
            )
        )
        assert loc is not None and loc.match_type == "exact"
        assert loc.factor.factor_id == "test-elec-in-loc-2026"

        # No global fallback unless explicitly requested.
        assert (
            reg.find_factor(
                EmissionFactorQuery(
                    activity_type=ActivityType.FUEL_COMBUSTION_DIESEL,
                    region="IN",
                    reporting_year=2026,
                    allow_global_fallback=False,
                )
            )
            is None
        )
        fb = reg.find_factor(
            EmissionFactorQuery(
                activity_type=ActivityType.FUEL_COMBUSTION_DIESEL,
                region="IN",
                reporting_year=2026,
                allow_global_fallback=True,
            )
        )
        assert fb is not None and fb.match_type == "global_fallback"
        assert len(fb.warnings) == 1

    def test_raises_on_ambiguous_duplicate_factors(self) -> None:
        reg = _fixture_registry()
        reg.register(
            EmissionFactor(
                factor_id="test-diesel-global-2026-dup",
                activity_type=ActivityType.FUEL_COMBUSTION_DIESEL,
                factor_value=2.6,
                activity_unit="L",
                region="GLOBAL",
                reporting_year=2026,
                source_organization="TEST_FIXTURE_NOT_FOR_PRODUCTION",
                source_reference="fixture-v2",
                methodology="test",
            )
        )
        with pytest.raises(AmbiguousEmissionFactorError, match="Multiple emission factors"):
            reg.find_factor(
                EmissionFactorQuery(
                    activity_type=ActivityType.FUEL_COMBUSTION_DIESEL,
                    region="GLOBAL",
                    reporting_year=2026,
                )
            )


class TestUnitConversions:
    def test_same_dimension_conversions(self) -> None:
        assert convert_unit(2.0, "MWh", "kWh").converted_value == pytest.approx(2000.0)
        assert convert_unit(1.5, "kL", "L").converted_value == pytest.approx(1500.0)
        assert convert_unit(1.0, "m3", "L").converted_value == pytest.approx(1000.0)
        assert convert_unit(3.0, "t", "kg").converted_value == pytest.approx(3000.0)
        assert convert_unit(2500.0, "kg CO2e", "t CO2e").converted_value == pytest.approx(2.5)
        assert convert_unit(10.0, "mi", "km").converted_value == pytest.approx(16.09344)

    def test_rejects_incompatible_dimensions_and_unknown_units(self) -> None:
        with pytest.raises(UnitConversionError, match="Incompatible"):
            convert_unit(10.0, "L", "kWh")
        with pytest.raises(UnitConversionError, match="Incompatible"):
            convert_unit(5.0, "kg", "km")
        with pytest.raises(UnitConversionError, match="Unsupported"):
            convert_unit(5.0, "Units", "kWh")


class TestCarbonCalculator:
    def test_end_to_end_scope2_dual_and_scope1_aggregation(self) -> None:
        reg = _fixture_registry()

        elec_doc = validate_extraction_result(
            ExtractionResult(
                document_id="elec-1",
                common_fields=CommonInvoiceFields(
                    supplier_name=_field("supplier_name", "GridCo"),
                    invoice_date=_field("invoice_date", "2026-12-15"),
                    total_amount=_field("total_amount", "500.00"),
                ),
                activity_records=[
                    ActivityRecord(
                        fields={
                            "electricity_consumption": _field("electricity_consumption", "2"),
                            "electricity_unit": _field("electricity_unit", "MWh"),
                        }
                    )
                ],
            )
        )
        elec_act = classify_activities(elec_doc)[0]
        elec_scope = classify_scope(
            elec_act,
            OrganizationalContext(energy_purchased_from_external_utility=True),
        )
        dual = calculate_scope2_dual(
            CalculationRequest(
                activity=elec_act,
                scope_result=elec_scope,
                region="IN",
                reporting_year=2026,
                output_unit="t CO2e",
            ),
            reg,
        )
        assert dual["location_based"].status == CalculationStatus.CALCULATED
        assert dual["location_based"].emissions_kg_co2e == pytest.approx(1400.0)
        assert dual["location_based"].calculated_emissions == pytest.approx(1.4)
        assert dual["market_based"].emissions_kg_co2e == pytest.approx(400.0)
        assert "2000 kWh × 0.7 kg CO2e/kWh = 1.4 t CO2e" == dual["location_based"].formula

        diesel_doc = validate_extraction_result(
            ExtractionResult(
                document_id="diesel-1",
                common_fields=CommonInvoiceFields(
                    supplier_name=_field("supplier_name", "FuelCo"),
                    invoice_date=_field("invoice_date", "2026-12-15"),
                    total_amount=_field("total_amount", "200.00"),
                ),
                activity_records=[
                    ActivityRecord(
                        fields={
                            "fuel_type": _field("fuel_type", "Diesel"),
                            "fuel_quantity": _field("fuel_quantity", "100"),
                            "fuel_unit": _field("fuel_unit", "litres"),
                        }
                    )
                ],
            )
        )
        diesel_act = classify_activities(diesel_doc)[0]
        diesel_scope = classify_scope(
            diesel_act,
            OrganizationalContext(asset_control="owned_or_controlled"),
        )
        diesel_calc = calculate_emissions(
            CalculationRequest(
                activity=diesel_act,
                scope_result=diesel_scope,
                region="IN",
                reporting_year=2026,
                allow_global_fallback=True,
            ),
            reg,
        )
        assert diesel_calc.status == CalculationStatus.CALCULATED
        assert diesel_calc.emissions_kg_co2e == pytest.approx(250.0)
        assert len(diesel_calc.warnings) == 1

        # Skipped record (missing scope2_method) must NOT corrupt totals.
        skipped_calc = calculate_emissions(
            CalculationRequest(
                activity=elec_act,
                scope_result=elec_scope,
                region="IN",
                reporting_year=2026,
                scope2_method=None,
            ),
            reg,
        )
        assert skipped_calc.status == CalculationStatus.SKIPPED_MISSING_DATA

        summary = aggregate_emissions([dual["location_based"], diesel_calc, skipped_calc])
        assert summary.calculated_count == 2
        assert summary.skipped_count == 1
        assert summary.total_kg_co2e == pytest.approx(1650.0)
        assert summary.total_tonnes_co2e == pytest.approx(1.65)
        assert summary.by_scope_kg_co2e == {"scope_1": 250.0, "scope_2": 1400.0}

    def test_refuses_to_calculate_on_missing_or_unreviewed_or_unit_mismatch(self) -> None:
        reg = _fixture_registry()
        diesel_doc = validate_extraction_result(
            ExtractionResult(
                document_id="d-miss",
                common_fields=CommonInvoiceFields(
                    supplier_name=_field("supplier_name", "FuelCo"),
                    invoice_date=_field("invoice_date", "2026-12-15"),
                    total_amount=_field("total_amount", "200.00"),
                ),
                activity_records=[
                    ActivityRecord(
                        fields={
                            "fuel_type": _field("fuel_type", "Diesel"),
                            "fuel_quantity": _field("fuel_quantity", "100"),
                            "fuel_unit": _field("fuel_unit", "kg"),  # Wrong dimension vs L factor
                        }
                    )
                ],
            )
        )
        act = classify_activities(diesel_doc)[0]

        # Unclassified Scope (no asset_control) -> SKIPPED_REVIEW_REQUIRED
        unclassified_scope = classify_scope(act)
        r_review = calculate_emissions(
            CalculationRequest(
                activity=act,
                scope_result=unclassified_scope,
                region="GLOBAL",
                reporting_year=2026,
            ),
            reg,
        )
        assert r_review.status == CalculationStatus.SKIPPED_REVIEW_REQUIRED

        # Explicit allow_unreviewed still stops at UNCLASSIFIED scope!
        r_uncls = calculate_emissions(
            CalculationRequest(
                activity=act,
                scope_result=unclassified_scope,
                region="GLOBAL",
                reporting_year=2026,
                allow_unreviewed=True,
            ),
            reg,
        )
        assert r_uncls.status == CalculationStatus.SKIPPED_UNCLASSIFIED_SCOPE

        # Valid Scope 1 but kg vs L -> SKIPPED_UNIT_MISMATCH
        s1 = classify_scope(act, OrganizationalContext(asset_control="owned_or_controlled"))
        r_unit = calculate_emissions(
            CalculationRequest(
                activity=act,
                scope_result=s1,
                region="GLOBAL",
                reporting_year=2026,
            ),
            reg,
        )
        assert r_unit.status == CalculationStatus.SKIPPED_UNIT_MISMATCH

        # Wrong year -> SKIPPED_MISSING_FACTOR
        r_year = calculate_emissions(
            CalculationRequest(
                activity=act.model_copy(update={"unit": "L"}),
                scope_result=s1,
                region="GLOBAL",
                reporting_year=2020,
            ),
            reg,
        )
        assert r_year.status == CalculationStatus.SKIPPED_MISSING_FACTOR
