"""Persistence backends for Carbon Bridge / ACT (MongoDB and in-memory)."""

from act.storage.base import (
    AuditLogEntry,
    CarbonStore,
    DocumentStatus,
    DuplicateRecordError,
    ManualCorrection,
    StorageError,
    StoredClassificationBundle,
    StoredDocument,
    StoredExtractionBundle,
    utc_now_iso,
)
from act.storage.memory import InMemoryCarbonStore
from act.storage.mongo import (
    COLLECTION_AUDIT_LOGS,
    COLLECTION_CLASSIFICATION_RESULTS,
    COLLECTION_DOCUMENTS,
    COLLECTION_EMISSION_FACTORS,
    COLLECTION_EMISSION_RESULTS,
    COLLECTION_EXTRACTION_RESULTS,
    COLLECTION_OCR_RESULTS,
    MongoCarbonStore,
)

__all__ = [
    "AuditLogEntry",
    "COLLECTION_AUDIT_LOGS",
    "COLLECTION_CLASSIFICATION_RESULTS",
    "COLLECTION_DOCUMENTS",
    "COLLECTION_EMISSION_FACTORS",
    "COLLECTION_EMISSION_RESULTS",
    "COLLECTION_EXTRACTION_RESULTS",
    "COLLECTION_OCR_RESULTS",
    "CarbonStore",
    "DocumentStatus",
    "DuplicateRecordError",
    "InMemoryCarbonStore",
    "ManualCorrection",
    "MongoCarbonStore",
    "StorageError",
    "StoredClassificationBundle",
    "StoredDocument",
    "StoredExtractionBundle",
    "utc_now_iso",
]
