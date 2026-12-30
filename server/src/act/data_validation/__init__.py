"""Phase 2 lightweight data validation, normalization, and consistency checks."""

from act.data_validation.parsers import (
    AMBIGUOUS_CURRENCIES,
    AMBIGUOUS_UNITS,
    CURRENCY_ALIASES,
    UNIT_ALIASES,
    ParsedCurrency,
    ParsedDate,
    ParsedNumber,
    ParsedQuantity,
    normalize_currency,
    normalize_unit,
    parse_date_value,
    parse_number_value,
    parse_quantity_value,
)
from act.data_validation.validator import (
    ACTIVITY_QUANTITY_UNIT_PAIRS,
    ValidatedDocumentResult,
    ValidationConfig,
    ValidationIssue,
    compute_duplicate_fingerprint,
    validate_extraction_result,
)

__all__ = [
    "ACTIVITY_QUANTITY_UNIT_PAIRS",
    "AMBIGUOUS_CURRENCIES",
    "AMBIGUOUS_UNITS",
    "CURRENCY_ALIASES",
    "ParsedCurrency",
    "ParsedDate",
    "ParsedNumber",
    "ParsedQuantity",
    "UNIT_ALIASES",
    "ValidatedDocumentResult",
    "ValidationConfig",
    "ValidationIssue",
    "compute_duplicate_fingerprint",
    "normalize_currency",
    "normalize_unit",
    "parse_date_value",
    "parse_number_value",
    "parse_quantity_value",
    "validate_extraction_result",
]
