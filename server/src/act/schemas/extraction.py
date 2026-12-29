"""Standardized Pydantic schemas for structured invoice extraction."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator

from act.schemas.ocr import BoundingBox


class ValidationStatus(str, Enum):
    """Validation outcome for an extracted field (FR-009)."""

    VALID = "valid"
    INVALID = "invalid"
    MISSING = "missing"
    AMBIGUOUS = "ambiguous"
    REQUIRES_REVIEW = "requires_review"


class ExtractedField(BaseModel):
    """A single extracted invoice field with full provenance.

    Preserves raw OCR text separately from normalized values and avoids
    inventing missing values.
    """

    field_name: str = Field(min_length=1)
    raw_value: str | None = None
    normalized_value: str | int | float | bool | None = None
    unit: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    page_number: int | None = Field(default=None, ge=1)
    bbox: BoundingBox | None = None
    validation_status: ValidationStatus = ValidationStatus.MISSING
    notes: str | None = None

    @model_validator(mode="after")
    def _check_missing_value_integrity(self) -> ExtractedField:
        if self.raw_value is None:
            if self.normalized_value is not None:
                raise ValueError(
                    "normalized_value cannot be set when raw_value is None "
                    "(do not invent missing values)."
                )
            if self.validation_status == ValidationStatus.VALID:
                raise ValueError(
                    "validation_status cannot be 'valid' when raw_value is None."
                )
        else:
            if not self.raw_value.strip():
                raise ValueError("raw_value must be None or non-empty text.")
            if self.validation_status == ValidationStatus.MISSING:
                raise ValueError(
                    "validation_status cannot be 'missing' when raw_value is present."
                )
        return self


class LineItem(BaseModel):
    """Structured representation of a single invoice line item."""

    description: ExtractedField | None = None
    quantity: ExtractedField | None = None
    unit: ExtractedField | None = None
    unit_price: ExtractedField | None = None
    amount: ExtractedField | None = None


class CommonInvoiceFields(BaseModel):
    """Common invoice fields defined in FR-006."""

    invoice_number: ExtractedField | None = None
    invoice_date: ExtractedField | None = None
    billing_period_start: ExtractedField | None = None
    billing_period_end: ExtractedField | None = None
    supplier_name: ExtractedField | None = None
    supplier_address: ExtractedField | None = None
    customer_name: ExtractedField | None = None
    customer_address: ExtractedField | None = None
    subtotal: ExtractedField | None = None
    tax_amount: ExtractedField | None = None
    total_amount: ExtractedField | None = None
    currency: ExtractedField | None = None


class ActivityRecord(BaseModel):
    """Activity-specific extracted fields (FR-007).

    Scope classification and emission calculations are intentionally excluded
    from extraction output so those layers remain strictly decoupled.
    """

    activity_type: str | None = None
    fields: dict[str, ExtractedField] = Field(default_factory=dict)
    notes: str | None = None


class ExtractionResult(BaseModel):
    """Standardized document-level extraction output (FR-008)."""

    document_id: str = Field(min_length=1)
    schema_version: str = Field(default="1.0.0", min_length=1)
    model_name: str | None = None
    common_fields: CommonInvoiceFields = Field(default_factory=CommonInvoiceFields)
    line_items: list[LineItem] = Field(default_factory=list)
    activity_records: list[ActivityRecord] = Field(default_factory=list)
    raw_fields: list[ExtractedField] = Field(default_factory=list)
    requires_review: bool = False
    extraction_metadata: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict
    )
