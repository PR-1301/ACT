"""Lightweight parsers and normalizers for dates, numbers, units, and currencies."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime

from act.schemas.extraction import ValidationStatus

_ISO_DATE_RE = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T\s].*)?$")
_NUMERIC_DATE_RE = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?:\s+.*)?$")
_TEXT_DATE_FORMATS: tuple[str, ...] = (
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
)

_NUMBER_UNIT_RE = re.compile(
    r"^\s*([+-]?(?:\d[\d,.\s]*|\.\d+))\s*([^\d\s].*?)?\s*$"
)
_LEADING_CURRENCY_RE = re.compile(
    r"^\s*(US\$|S\$|A\$|C\$|Rs\.?|INR|USD|EUR|GBP|MYR|SGD|AUD|CAD|JPY|RM|₹|€|£|\$|¥)\s*",
    re.IGNORECASE,
)

# Explicit canonical unit aliases (lowercase normalized key -> canonical unit symbol).
UNIT_ALIASES: dict[str, str] = {
    # Energy
    "kwh": "kWh",
    "kw-h": "kWh",
    "kw h": "kWh",
    "kilowatt hour": "kWh",
    "kilowatt hours": "kWh",
    "kilowatt-hour": "kWh",
    "kilowatt-hours": "kWh",
    "mwh": "MWh",
    "megawatt hour": "MWh",
    "megawatt hours": "MWh",
    "mj": "MJ",
    "gj": "GJ",
    "btu": "BTU",
    "mmbtu": "MMBtu",
    "therm": "therm",
    "therms": "therm",
    # Volume
    "l": "L",
    "lt": "L",
    "ltr": "L",
    "ltrs": "L",
    "liter": "L",
    "liters": "L",
    "litre": "L",
    "litres": "L",
    "ml": "mL",
    "m3": "m3",
    "m³": "m3",
    "cbm": "m3",
    "cubic meter": "m3",
    "cubic meters": "m3",
    "cubic metre": "m3",
    "cubic metres": "m3",
    "kl": "kL",
    "kiloliter": "kL",
    "kilolitre": "kL",
    "gal": "gal",
    "gallon": "gal",
    "gallons": "gal",
    # Mass
    "g": "g",
    "gm": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "kgs": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "t": "t",
    "ton": "t",
    "tons": "t",
    "tonne": "t",
    "tonnes": "t",
    "mt": "t",
    "metric ton": "t",
    "metric tonne": "t",
    # Distance
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "km": "km",
    "kms": "km",
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    "mi": "mi",
    "mile": "mi",
    "miles": "mi",
    # Count
    "pax": "passenger",
    "passenger": "passenger",
    "passengers": "passenger",
}

# Ambiguous unit labels that MUST NOT be guessed without explicit context approval.
AMBIGUOUS_UNITS: frozenset[str] = frozenset({"unit", "units"})

# Unambiguous currency aliases -> ISO 4217 code.
CURRENCY_ALIASES: dict[str, str] = {
    "inr": "INR",
    "rs": "INR",
    "rs.": "INR",
    "₹": "INR",
    "usd": "USD",
    "us$": "USD",
    "eur": "EUR",
    "€": "EUR",
    "gbp": "GBP",
    "£": "GBP",
    "myr": "MYR",
    "rm": "MYR",
    "sgd": "SGD",
    "s$": "SGD",
    "aud": "AUD",
    "a$": "AUD",
    "cad": "CAD",
    "c$": "CAD",
    "jpy": "JPY",
    "¥": "JPY",
}

# Bare symbols shared by multiple currencies.
AMBIGUOUS_CURRENCIES: frozenset[str] = frozenset({"$"})


@dataclass(frozen=True)
class ParsedDate:
    """Result of parsing a raw date string."""

    normalized_iso: str | None
    status: ValidationStatus
    note: str | None = None


@dataclass(frozen=True)
class ParsedNumber:
    """Result of parsing a raw numeric string."""

    value: float | None
    status: ValidationStatus
    note: str | None = None


@dataclass(frozen=True)
class ParsedQuantity:
    """Result of parsing a raw quantity string with optional unit."""

    value: float | None
    unit: str | None
    status: ValidationStatus
    note: str | None = None


@dataclass(frozen=True)
class ParsedCurrency:
    """Result of normalizing a currency string or symbol."""

    code: str | None
    status: ValidationStatus
    note: str | None = None


def parse_date_value(raw: str, *, prefer_day_first: bool = True) -> ParsedDate:
    """Parse a raw date string into ISO ``YYYY-MM-DD`` format.

    Flags dates where both day and month are <= 12 as ``AMBIGUOUS`` while
    returning a candidate interpreted using ``prefer_day_first``.
    """
    text = raw.strip()
    if not text:
        return ParsedDate(None, ValidationStatus.INVALID, "Empty date value.")

    iso_match = _ISO_DATE_RE.match(text)
    if iso_match:
        year, month, day = (int(iso_match.group(i)) for i in (1, 2, 3))
        try:
            parsed = date(year, month, day)
        except ValueError as exc:
            return ParsedDate(None, ValidationStatus.INVALID, f"Invalid calendar date: {exc}.")
        return ParsedDate(parsed.isoformat(), ValidationStatus.VALID)

    num_match = _NUMERIC_DATE_RE.match(text)
    if num_match:
        first, second, year = (int(num_match.group(i)) for i in (1, 2, 3))
        if first > 12 and second <= 12:
            day, month, ambiguous = first, second, False
        elif second > 12 and first <= 12:
            day, month, ambiguous = second, first, False
        elif first <= 12 and second <= 12:
            day, month = (first, second) if prefer_day_first else (second, first)
            ambiguous = first != second
        else:
            return ParsedDate(None, ValidationStatus.INVALID, f"Invalid numeric date '{text}'.")

        try:
            parsed = date(year, month, day)
        except ValueError as exc:
            return ParsedDate(None, ValidationStatus.INVALID, f"Invalid calendar date: {exc}.")
        if ambiguous:
            order = "DD/MM/YYYY" if prefer_day_first else "MM/DD/YYYY"
            return ParsedDate(
                parsed.isoformat(),
                ValidationStatus.AMBIGUOUS,
                f"Ambiguous date '{text}'; interpreted as {order}.",
            )
        return ParsedDate(parsed.isoformat(), ValidationStatus.VALID)

    cleaned = re.sub(r"\s+", " ", text)
    for fmt in _TEXT_DATE_FORMATS:
        try:
            parsed = datetime.strptime(cleaned, fmt).date()
            return ParsedDate(parsed.isoformat(), ValidationStatus.VALID)
        except ValueError:
            continue

    return ParsedDate(
        None,
        ValidationStatus.INVALID,
        f"Unrecognized date format: '{text}'.",
    )


def _normalize_numeric_string(token: str) -> str | None:
    """Normalize US, EU, or space-grouped numeric strings into standard float syntax."""
    cleaned = token.strip().replace(" ", "")
    if not cleaned:
        return None

    sign = ""
    if cleaned[0] in "+-":
        sign, cleaned = cleaned[0], cleaned[1:]
    if not cleaned:
        return None

    has_comma = "," in cleaned
    has_dot = "." in cleaned

    if has_comma and has_dot:
        # Whichever separator appears last is treated as the decimal separator.
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif has_comma:
        parts = cleaned.split(",")
        if len(parts) > 2 and all(len(p) == 3 for p in parts[1:]):
            cleaned = "".join(parts)
        elif len(parts) == 2 and len(parts[1]) == 3 and parts[0].isdigit() and len(parts[0]) >= 1:
            # e.g., "1,250" -> 1250
            cleaned = "".join(parts)
        elif len(parts) == 2:
            # e.g., "4,83" -> 4.83
            cleaned = cleaned.replace(",", ".")
        else:
            return None
    elif has_dot:
        parts = cleaned.split(".")
        if len(parts) > 2:
            if all(len(p) == 3 for p in parts[1:]):
                cleaned = "".join(parts)
            else:
                return None

    if not re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)", cleaned):
        return None
    return f"{sign}{cleaned}"


def parse_number_value(raw: str, *, allow_negative: bool = False) -> ParsedNumber:
    """Parse a raw numeric string (stripping optional leading currency prefixes)."""
    text = raw.strip()
    if not text:
        return ParsedNumber(None, ValidationStatus.INVALID, "Empty numeric value.")

    stripped = _LEADING_CURRENCY_RE.sub("", text, count=1).strip()
    normalized = _normalize_numeric_string(stripped)
    if normalized is None:
        return ParsedNumber(None, ValidationStatus.INVALID, f"Invalid numeric value: '{text}'.")

    value = float(normalized)
    if not allow_negative and value < 0:
        return ParsedNumber(
            value,
            ValidationStatus.INVALID,
            f"Negative value '{text}' is not allowed for this field.",
        )
    return ParsedNumber(value, ValidationStatus.VALID)


def normalize_unit(
    raw_unit: str | None,
    *,
    approved_unit_overrides: Mapping[str, str] | None = None,
) -> tuple[str | None, ValidationStatus, str | None]:
    """Normalize a raw measurement unit using explicit aliases and overrides."""
    if raw_unit is None:
        return None, ValidationStatus.MISSING, None

    cleaned = re.sub(r"\s+", " ", raw_unit.strip()).rstrip(".")
    if not cleaned:
        return None, ValidationStatus.MISSING, None

    key = cleaned.casefold()
    if approved_unit_overrides:
        override_map = {k.strip().casefold(): v for k, v in approved_unit_overrides.items()}
        if key in override_map:
            return override_map[key], ValidationStatus.VALID, None

    if key in UNIT_ALIASES:
        return UNIT_ALIASES[key], ValidationStatus.VALID, None

    if key in AMBIGUOUS_UNITS:
        return (
            cleaned,
            ValidationStatus.AMBIGUOUS,
            f"Ambiguous unit '{raw_unit}'; requires context or an approved conversion rule.",
        )

    return (
        cleaned,
        ValidationStatus.REQUIRES_REVIEW,
        f"Unrecognized measurement unit '{raw_unit}'.",
    )


def parse_quantity_value(
    raw: str,
    *,
    explicit_unit: str | None = None,
    approved_unit_overrides: Mapping[str, str] | None = None,
    allow_negative: bool = False,
) -> ParsedQuantity:
    """Parse a quantity string such as ``'1,250 kWh'`` or ``'1,250 Units'``."""
    text = raw.strip()
    if not text:
        return ParsedQuantity(None, None, ValidationStatus.INVALID, "Empty quantity value.")

    match = _NUMBER_UNIT_RE.match(text)
    if not match:
        return ParsedQuantity(
            None,
            None,
            ValidationStatus.INVALID,
            f"Could not parse quantity from '{text}'.",
        )

    num_part, inline_unit = match.group(1), match.group(2)
    parsed_num = parse_number_value(num_part, allow_negative=allow_negative)
    if parsed_num.value is None or parsed_num.status == ValidationStatus.INVALID:
        return ParsedQuantity(parsed_num.value, None, ValidationStatus.INVALID, parsed_num.note)

    raw_unit = explicit_unit if explicit_unit is not None else inline_unit
    if raw_unit is None:
        return ParsedQuantity(parsed_num.value, None, ValidationStatus.VALID)

    norm_unit, unit_status, unit_note = normalize_unit(
        raw_unit, approved_unit_overrides=approved_unit_overrides
    )
    return ParsedQuantity(parsed_num.value, norm_unit, unit_status, unit_note)


def normalize_currency(raw: str) -> ParsedCurrency:
    """Normalize a currency code or symbol into ISO 4217 without guessing bare ``$``."""
    cleaned = raw.strip()
    if not cleaned:
        return ParsedCurrency(None, ValidationStatus.INVALID, "Empty currency value.")

    key = cleaned.casefold()
    if key in CURRENCY_ALIASES:
        return ParsedCurrency(CURRENCY_ALIASES[key], ValidationStatus.VALID)
    if key in AMBIGUOUS_CURRENCIES:
        return ParsedCurrency(
            cleaned,
            ValidationStatus.AMBIGUOUS,
            f"Ambiguous currency symbol '{cleaned}'; ISO code cannot be inferred reliably.",
        )
    if re.fullmatch(r"[a-zA-Z]{3}", cleaned):
        return ParsedCurrency(cleaned.upper(), ValidationStatus.VALID)
    return ParsedCurrency(
        None,
        ValidationStatus.REQUIRES_REVIEW,
        f"Unrecognized currency value '{cleaned}'.",
    )
