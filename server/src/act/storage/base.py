"""Storage contracts and persistent record models for Carbon Bridge / ACT."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from act.activity_classification import ClassifiedActivity
from act.carbon_calculation import EmissionCalculationResult
from act.data_validation import ValidatedDocumentResult
from act.document_classification import DocumentClassificationResult
from act.emission_factors import EmissionFactor, EmissionFactorRegistry
from act.schemas.extraction import ExtractionResult
from act.schemas.ocr import OCRDocumentResult
from act.scope_classification import OrganizationalContext, ScopeClassificationResult


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class StorageError(Exception):
    """Base error raised by Carbon Bridge persistence backends."""


class DuplicateRecordError(StorageError):
    """Raised when inserting a record that violates a unique identifier."""


class DocumentStatus(str, Enum):
    """Lifecycle status of an uploaded invoice document."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    NEEDS_REVIEW = "needs_review"
    COMPLETED = "completed"
    FAILED = "failed"


class StoredDocument(BaseModel):
    """Document metadata stored in the ``documents`` collection."""

    document_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    file_type: str = Field(min_length=1)
    file_size_bytes: int = Field(ge=0)
    file_sha256: str = Field(min_length=1)
    storage_path: str = Field(min_length=1)
    status: DocumentStatus = DocumentStatus.UPLOADED
    page_count: int | None = Field(default=None, ge=1)
    duplicate_fingerprint: str | None = None
    is_potential_duplicate: bool = False
    matching_document_id: str | None = None
    error_stage: str | None = None
    error_message: str | None = None
    uploaded_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    processed_at: str | None = None


class ManualCorrection(BaseModel):
    """Audit-ready record of a human correction applied to an extracted field.

    Stored separately from ``raw_extraction`` so original model outputs are
    never overwritten.
    """

    correction_id: str = Field(default_factory=lambda: str(uuid4()))
    field_path: str = Field(min_length=1)
    previous_raw_value: str | None = None
    corrected_raw_value: str = Field(min_length=1)
    corrected_unit: str | None = None
    reason: str | None = None
    reviewer: str | None = None
    corrected_at: str = Field(default_factory=utc_now_iso)


class StoredExtractionBundle(BaseModel):
    """Extraction record preserving immutable model output alongside review state."""

    document_id: str = Field(min_length=1)
    raw_extraction: ExtractionResult
    manual_corrections: list[ManualCorrection] = Field(default_factory=list)
    validated_result: ValidatedDocumentResult
    updated_at: str = Field(default_factory=utc_now_iso)


class StoredClassificationBundle(BaseModel):
    """Decoupled document, activity, and Scope classification state."""

    document_id: str = Field(min_length=1)
    document_classification: DocumentClassificationResult
    activities: list[ClassifiedActivity] = Field(default_factory=list)
    scope_results: list[ScopeClassificationResult] = Field(default_factory=list)
    scope_contexts: dict[str, OrganizationalContext] = Field(default_factory=dict)
    updated_at: str = Field(default_factory=utc_now_iso)


class AuditLogEntry(BaseModel):
    """Immutable timestamped audit event."""

    log_id: str = Field(default_factory=lambda: str(uuid4()))
    document_id: str | None = None
    event_type: str = Field(min_length=1)
    actor: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


class CarbonStore(Protocol):
    """Persistence interface implemented by MongoDB and in-memory backends."""

    def ping(self) -> bool: ...

    def ensure_indexes(self) -> None: ...

    def close(self) -> None: ...

    def save_document(self, doc: StoredDocument) -> StoredDocument: ...

    def get_document(self, document_id: str) -> StoredDocument | None: ...

    def list_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        limit: int = 100,
        skip: int = 0,
    ) -> list[StoredDocument]: ...

    def update_document(
        self,
        document_id: str,
        updates: dict[str, Any],
    ) -> StoredDocument | None: ...

    def find_by_duplicate_fingerprint(
        self,
        fingerprint: str,
        *,
        exclude_document_id: str | None = None,
    ) -> StoredDocument | None: ...

    def save_ocr_result(self, result: OCRDocumentResult) -> OCRDocumentResult: ...

    def get_ocr_result(self, document_id: str) -> OCRDocumentResult | None: ...

    def save_extraction_bundle(
        self,
        bundle: StoredExtractionBundle,
    ) -> StoredExtractionBundle: ...

    def get_extraction_bundle(
        self,
        document_id: str,
    ) -> StoredExtractionBundle | None: ...

    def save_classification_bundle(
        self,
        bundle: StoredClassificationBundle,
    ) -> StoredClassificationBundle: ...

    def get_classification_bundle(
        self,
        document_id: str,
    ) -> StoredClassificationBundle | None: ...

    def add_emission_factor(self, factor: EmissionFactor) -> EmissionFactor: ...

    def get_emission_factor(self, factor_id: str) -> EmissionFactor | None: ...

    def list_emission_factors(self) -> list[EmissionFactor]: ...

    def build_factor_registry(self) -> EmissionFactorRegistry: ...

    def save_emission_results(
        self,
        document_id: str,
        results: list[EmissionCalculationResult],
        *,
        replace_for_document: bool = True,
    ) -> list[EmissionCalculationResult]: ...

    def list_emission_results(
        self,
        *,
        document_id: str | None = None,
    ) -> list[EmissionCalculationResult]: ...

    def append_audit_log(self, entry: AuditLogEntry) -> AuditLogEntry: ...

    def list_audit_logs(
        self,
        *,
        document_id: str | None = None,
        limit: int = 100,
    ) -> list[AuditLogEntry]: ...
