"""In-memory implementation of ``CarbonStore`` for fast offline testing."""

from __future__ import annotations

from threading import RLock
from typing import Any

from act.carbon_calculation import EmissionCalculationResult
from act.emission_factors import EmissionFactor, EmissionFactorRegistry
from act.schemas.ocr import OCRDocumentResult
from act.storage.base import (
    AuditLogEntry,
    DocumentStatus,
    DuplicateRecordError,
    StoredClassificationBundle,
    StoredDocument,
    StoredExtractionBundle,
    utc_now_iso,
)


class InMemoryCarbonStore:
    """Thread-safe in-memory store mirroring ``MongoCarbonStore`` semantics."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._documents: dict[str, StoredDocument] = {}
        self._ocr_results: dict[str, OCRDocumentResult] = {}
        self._extraction_results: dict[str, StoredExtractionBundle] = {}
        self._classification_results: dict[str, StoredClassificationBundle] = {}
        self._emission_factors: dict[str, EmissionFactor] = {}
        self._emission_results: dict[str, EmissionCalculationResult] = {}
        self._audit_logs: list[AuditLogEntry] = []

    def ping(self) -> bool:
        return True

    def ensure_indexes(self) -> None:
        return None

    def close(self) -> None:
        return None

    def save_document(self, doc: StoredDocument) -> StoredDocument:
        with self._lock:
            if doc.document_id in self._documents:
                raise DuplicateRecordError(f"Duplicate document_id: '{doc.document_id}'.")
            stored = doc.model_copy(deep=True)
            self._documents[stored.document_id] = stored
            return stored.model_copy(deep=True)

    def get_document(self, document_id: str) -> StoredDocument | None:
        with self._lock:
            doc = self._documents.get(document_id)
            return doc.model_copy(deep=True) if doc is not None else None

    def list_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        limit: int = 100,
        skip: int = 0,
    ) -> list[StoredDocument]:
        with self._lock:
            docs = list(self._documents.values())
            if status is not None:
                docs = [d for d in docs if d.status == status]
            docs.sort(key=lambda d: d.uploaded_at, reverse=True)
            window = docs[skip : skip + limit] if limit > 0 else []
            return [d.model_copy(deep=True) for d in window]

    def update_document(
        self,
        document_id: str,
        updates: dict[str, Any],
    ) -> StoredDocument | None:
        with self._lock:
            existing = self._documents.get(document_id)
            if existing is None:
                return None
            merged = existing.model_dump()
            merged.update(updates)
            merged.setdefault("updated_at", utc_now_iso())
            if "updated_at" not in updates:
                merged["updated_at"] = utc_now_iso()
            updated = StoredDocument.model_validate(merged)
            self._documents[document_id] = updated
            return updated.model_copy(deep=True)

    def find_by_duplicate_fingerprint(
        self,
        fingerprint: str,
        *,
        exclude_document_id: str | None = None,
    ) -> StoredDocument | None:
        with self._lock:
            matches = [
                d
                for d in self._documents.values()
                if d.duplicate_fingerprint == fingerprint
                and d.document_id != exclude_document_id
            ]
            if not matches:
                return None
            matches.sort(key=lambda d: d.uploaded_at)
            return matches[0].model_copy(deep=True)

    def save_ocr_result(self, result: OCRDocumentResult) -> OCRDocumentResult:
        with self._lock:
            stored = result.model_copy(deep=True)
            self._ocr_results[stored.document_id] = stored
            return stored.model_copy(deep=True)

    def get_ocr_result(self, document_id: str) -> OCRDocumentResult | None:
        with self._lock:
            res = self._ocr_results.get(document_id)
            return res.model_copy(deep=True) if res is not None else None

    def save_extraction_bundle(
        self,
        bundle: StoredExtractionBundle,
    ) -> StoredExtractionBundle:
        with self._lock:
            stored = bundle.model_copy(deep=True)
            self._extraction_results[stored.document_id] = stored
            return stored.model_copy(deep=True)

    def get_extraction_bundle(
        self,
        document_id: str,
    ) -> StoredExtractionBundle | None:
        with self._lock:
            bundle = self._extraction_results.get(document_id)
            return bundle.model_copy(deep=True) if bundle is not None else None

    def save_classification_bundle(
        self,
        bundle: StoredClassificationBundle,
    ) -> StoredClassificationBundle:
        with self._lock:
            stored = bundle.model_copy(deep=True)
            self._classification_results[stored.document_id] = stored
            return stored.model_copy(deep=True)

    def get_classification_bundle(
        self,
        document_id: str,
    ) -> StoredClassificationBundle | None:
        with self._lock:
            bundle = self._classification_results.get(document_id)
            return bundle.model_copy(deep=True) if bundle is not None else None

    def add_emission_factor(self, factor: EmissionFactor) -> EmissionFactor:
        with self._lock:
            if factor.factor_id in self._emission_factors:
                raise DuplicateRecordError(f"Duplicate emission factor_id: '{factor.factor_id}'.")
            stored = factor.model_copy(deep=True)
            self._emission_factors[stored.factor_id] = stored
            return stored.model_copy(deep=True)

    def get_emission_factor(self, factor_id: str) -> EmissionFactor | None:
        with self._lock:
            factor = self._emission_factors.get(factor_id)
            return factor.model_copy(deep=True) if factor is not None else None

    def list_emission_factors(self) -> list[EmissionFactor]:
        with self._lock:
            return [
                self._emission_factors[key].model_copy(deep=True)
                for key in sorted(self._emission_factors)
            ]

    def build_factor_registry(self) -> EmissionFactorRegistry:
        return EmissionFactorRegistry(self.list_emission_factors())

    def save_emission_results(
        self,
        document_id: str,
        results: list[EmissionCalculationResult],
        *,
        replace_for_document: bool = True,
    ) -> list[EmissionCalculationResult]:
        with self._lock:
            if replace_for_document:
                to_delete = [
                    calc_id
                    for calc_id, item in self._emission_results.items()
                    if item.document_id == document_id
                ]
                for calc_id in to_delete:
                    del self._emission_results[calc_id]
            saved: list[EmissionCalculationResult] = []
            for item in results:
                if item.calculation_id in self._emission_results:
                    raise DuplicateRecordError(
                        f"Duplicate calculation_id: '{item.calculation_id}'."
                    )
                copy = item.model_copy(deep=True)
                self._emission_results[copy.calculation_id] = copy
                saved.append(copy.model_copy(deep=True))
            return saved

    def list_emission_results(
        self,
        *,
        document_id: str | None = None,
    ) -> list[EmissionCalculationResult]:
        with self._lock:
            items = list(self._emission_results.values())
            if document_id is not None:
                items = [i for i in items if i.document_id == document_id]
            items.sort(key=lambda i: (i.document_id, i.activity_id, i.calculated_at))
            return [i.model_copy(deep=True) for i in items]

    def append_audit_log(self, entry: AuditLogEntry) -> AuditLogEntry:
        with self._lock:
            stored = entry.model_copy(deep=True)
            self._audit_logs.append(stored)
            return stored.model_copy(deep=True)

    def list_audit_logs(
        self,
        *,
        document_id: str | None = None,
        limit: int = 100,
    ) -> list[AuditLogEntry]:
        with self._lock:
            entries = list(self._audit_logs)
            if document_id is not None:
                entries = [e for e in entries if e.document_id == document_id]
            entries.sort(key=lambda e: e.timestamp, reverse=True)
            window = entries[:limit] if limit > 0 else []
            return [e.model_copy(deep=True) for e in window]
