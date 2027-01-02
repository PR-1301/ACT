"""MongoDB implementation of ``CarbonStore`` supporting Atlas (SRV) and local URIs.

``pymongo`` is imported lazily so lightweight environments or offline test suites
never fail when importing this module without a live database.
"""

from __future__ import annotations

from typing import Any

from act.carbon_calculation import EmissionCalculationResult
from act.emission_factors import EmissionFactor, EmissionFactorRegistry
from act.schemas.ocr import OCRDocumentResult
from act.storage.base import (
    AuditLogEntry,
    DocumentStatus,
    DuplicateRecordError,
    StorageError,
    StoredClassificationBundle,
    StoredDocument,
    StoredExtractionBundle,
    utc_now_iso,
)

COLLECTION_DOCUMENTS = "documents"
COLLECTION_OCR_RESULTS = "ocr_results"
COLLECTION_EXTRACTION_RESULTS = "extraction_results"
COLLECTION_CLASSIFICATION_RESULTS = "classification_results"
COLLECTION_EMISSION_FACTORS = "emission_factors"
COLLECTION_EMISSION_RESULTS = "emission_results"
COLLECTION_AUDIT_LOGS = "audit_logs"


def _strip_mongo_id(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    if doc is None:
        return None
    cleaned = dict(doc)
    cleaned.pop("_id", None)
    return cleaned


class MongoCarbonStore:
    """MongoDB-backed store across the 7 ACT / Carbon Bridge collections."""

    def __init__(
        self,
        uri: str,
        *,
        database_name: str = "carbon_iq",
        server_selection_timeout_ms: int = 5000,
        client: Any | None = None,
    ) -> None:
        if client is None:
            import pymongo

            self._client: Any = pymongo.MongoClient(
                uri,
                serverSelectionTimeoutMS=server_selection_timeout_ms,
            )
            self._owns_client = True
        else:
            self._client = client
            self._owns_client = False

        self._db: Any = self._client[database_name]
        self.database_name = database_name

    @staticmethod
    def _is_duplicate_error(exc: Exception) -> bool:
        try:
            from pymongo.errors import DuplicateKeyError

            if isinstance(exc, DuplicateKeyError):
                return True
        except ImportError:
            pass
        return getattr(exc, "code", None) == 11000

    def ping(self) -> bool:
        try:
            self._client.admin.command("ping")
            return True
        except Exception:
            return False

    def ensure_indexes(self) -> None:
        """Create unique and query indexes idempotently across all collections."""
        self._db[COLLECTION_DOCUMENTS].create_index("document_id", unique=True)
        self._db[COLLECTION_DOCUMENTS].create_index("status")
        self._db[COLLECTION_DOCUMENTS].create_index("duplicate_fingerprint")
        self._db[COLLECTION_DOCUMENTS].create_index("uploaded_at")

        self._db[COLLECTION_OCR_RESULTS].create_index("document_id", unique=True)
        self._db[COLLECTION_EXTRACTION_RESULTS].create_index("document_id", unique=True)
        self._db[COLLECTION_CLASSIFICATION_RESULTS].create_index("document_id", unique=True)

        self._db[COLLECTION_EMISSION_FACTORS].create_index("factor_id", unique=True)
        self._db[COLLECTION_EMISSION_FACTORS].create_index(
            [
                ("activity_type", 1),
                ("region", 1),
                ("reporting_year", 1),
                ("scope2_method", 1),
            ]
        )

        self._db[COLLECTION_EMISSION_RESULTS].create_index("calculation_id", unique=True)
        self._db[COLLECTION_EMISSION_RESULTS].create_index("document_id")
        self._db[COLLECTION_EMISSION_RESULTS].create_index("activity_id")

        self._db[COLLECTION_AUDIT_LOGS].create_index("log_id", unique=True)
        self._db[COLLECTION_AUDIT_LOGS].create_index("document_id")
        self._db[COLLECTION_AUDIT_LOGS].create_index("timestamp")

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def save_document(self, doc: StoredDocument) -> StoredDocument:
        payload = doc.model_dump(mode="json")
        try:
            self._db[COLLECTION_DOCUMENTS].insert_one(payload)
        except Exception as exc:
            if self._is_duplicate_error(exc):
                raise DuplicateRecordError(
                    f"Duplicate document_id: '{doc.document_id}'."
                ) from exc
            raise StorageError(f"Failed to save document '{doc.document_id}': {exc}") from exc
        return doc.model_copy(deep=True)

    def get_document(self, document_id: str) -> StoredDocument | None:
        raw = _strip_mongo_id(
            self._db[COLLECTION_DOCUMENTS].find_one({"document_id": document_id})
        )
        return StoredDocument.model_validate(raw) if raw is not None else None

    def list_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        limit: int = 100,
        skip: int = 0,
    ) -> list[StoredDocument]:
        query: dict[str, Any] = {}
        if status is not None:
            query["status"] = status.value
        cursor = (
            self._db[COLLECTION_DOCUMENTS]
            .find(query)
            .sort("uploaded_at", -1)
            .skip(max(0, skip))
            .limit(max(0, limit))
        )
        results: list[StoredDocument] = []
        for row in cursor:
            cleaned = _strip_mongo_id(row)
            if cleaned is not None:
                results.append(StoredDocument.model_validate(cleaned))
        return results

    def update_document(
        self,
        document_id: str,
        updates: dict[str, Any],
    ) -> StoredDocument | None:
        patch = dict(updates)
        if "status" in patch and isinstance(patch["status"], DocumentStatus):
            patch["status"] = patch["status"].value
        patch.setdefault("updated_at", utc_now_iso())
        result = self._db[COLLECTION_DOCUMENTS].update_one(
            {"document_id": document_id},
            {"$set": patch},
        )
        if getattr(result, "matched_count", 0) == 0:
            return None
        return self.get_document(document_id)

    def find_by_duplicate_fingerprint(
        self,
        fingerprint: str,
        *,
        exclude_document_id: str | None = None,
    ) -> StoredDocument | None:
        query: dict[str, Any] = {"duplicate_fingerprint": fingerprint}
        if exclude_document_id is not None:
            query["document_id"] = {"$ne": exclude_document_id}
        raw = _strip_mongo_id(
            self._db[COLLECTION_DOCUMENTS].find_one(
                query,
                sort=[("uploaded_at", 1)],
            )
        )
        return StoredDocument.model_validate(raw) if raw is not None else None

    def save_ocr_result(self, result: OCRDocumentResult) -> OCRDocumentResult:
        payload = result.model_dump(mode="json")
        self._db[COLLECTION_OCR_RESULTS].replace_one(
            {"document_id": result.document_id},
            payload,
            upsert=True,
        )
        return result.model_copy(deep=True)

    def get_ocr_result(self, document_id: str) -> OCRDocumentResult | None:
        raw = _strip_mongo_id(
            self._db[COLLECTION_OCR_RESULTS].find_one({"document_id": document_id})
        )
        return OCRDocumentResult.model_validate(raw) if raw is not None else None

    def save_extraction_bundle(
        self,
        bundle: StoredExtractionBundle,
    ) -> StoredExtractionBundle:
        payload = bundle.model_dump(mode="json")
        self._db[COLLECTION_EXTRACTION_RESULTS].replace_one(
            {"document_id": bundle.document_id},
            payload,
            upsert=True,
        )
        return bundle.model_copy(deep=True)

    def get_extraction_bundle(
        self,
        document_id: str,
    ) -> StoredExtractionBundle | None:
        raw = _strip_mongo_id(
            self._db[COLLECTION_EXTRACTION_RESULTS].find_one({"document_id": document_id})
        )
        return StoredExtractionBundle.model_validate(raw) if raw is not None else None

    def save_classification_bundle(
        self,
        bundle: StoredClassificationBundle,
    ) -> StoredClassificationBundle:
        payload = bundle.model_dump(mode="json")
        self._db[COLLECTION_CLASSIFICATION_RESULTS].replace_one(
            {"document_id": bundle.document_id},
            payload,
            upsert=True,
        )
        return bundle.model_copy(deep=True)

    def get_classification_bundle(
        self,
        document_id: str,
    ) -> StoredClassificationBundle | None:
        raw = _strip_mongo_id(
            self._db[COLLECTION_CLASSIFICATION_RESULTS].find_one(
                {"document_id": document_id}
            )
        )
        return (
            StoredClassificationBundle.model_validate(raw)
            if raw is not None
            else None
        )

    def add_emission_factor(self, factor: EmissionFactor) -> EmissionFactor:
        payload = factor.model_dump(mode="json")
        try:
            self._db[COLLECTION_EMISSION_FACTORS].insert_one(payload)
        except Exception as exc:
            if self._is_duplicate_error(exc):
                raise DuplicateRecordError(
                    f"Duplicate emission factor_id: '{factor.factor_id}'."
                ) from exc
            raise StorageError(
                f"Failed to store emission factor '{factor.factor_id}': {exc}"
            ) from exc
        return factor.model_copy(deep=True)

    def get_emission_factor(self, factor_id: str) -> EmissionFactor | None:
        raw = _strip_mongo_id(
            self._db[COLLECTION_EMISSION_FACTORS].find_one({"factor_id": factor_id})
        )
        return EmissionFactor.model_validate(raw) if raw is not None else None

    def list_emission_factors(self) -> list[EmissionFactor]:
        cursor = self._db[COLLECTION_EMISSION_FACTORS].find({}).sort("factor_id", 1)
        results: list[EmissionFactor] = []
        for row in cursor:
            cleaned = _strip_mongo_id(row)
            if cleaned is not None:
                results.append(EmissionFactor.model_validate(cleaned))
        return results

    def build_factor_registry(self) -> EmissionFactorRegistry:
        return EmissionFactorRegistry(self.list_emission_factors())

    def save_emission_results(
        self,
        document_id: str,
        results: list[EmissionCalculationResult],
        *,
        replace_for_document: bool = True,
    ) -> list[EmissionCalculationResult]:
        coll = self._db[COLLECTION_EMISSION_RESULTS]
        if replace_for_document:
            coll.delete_many({"document_id": document_id})
        if results:
            payloads = [item.model_dump(mode="json") for item in results]
            coll.insert_many(payloads)
        return [item.model_copy(deep=True) for item in results]

    def list_emission_results(
        self,
        *,
        document_id: str | None = None,
    ) -> list[EmissionCalculationResult]:
        query: dict[str, Any] = {}
        if document_id is not None:
            query["document_id"] = document_id
        cursor = (
            self._db[COLLECTION_EMISSION_RESULTS]
            .find(query)
            .sort([("document_id", 1), ("activity_id", 1), ("calculated_at", 1)])
        )
        results: list[EmissionCalculationResult] = []
        for row in cursor:
            cleaned = _strip_mongo_id(row)
            if cleaned is not None:
                results.append(EmissionCalculationResult.model_validate(cleaned))
        return results

    def append_audit_log(self, entry: AuditLogEntry) -> AuditLogEntry:
        self._db[COLLECTION_AUDIT_LOGS].insert_one(entry.model_dump(mode="json"))
        return entry.model_copy(deep=True)

    def list_audit_logs(
        self,
        *,
        document_id: str | None = None,
        limit: int = 100,
    ) -> list[AuditLogEntry]:
        query: dict[str, Any] = {}
        if document_id is not None:
            query["document_id"] = document_id
        cursor = (
            self._db[COLLECTION_AUDIT_LOGS]
            .find(query)
            .sort("timestamp", -1)
            .limit(max(0, limit))
        )
        results: list[AuditLogEntry] = []
        for row in cursor:
            cleaned = _strip_mongo_id(row)
            if cleaned is not None:
                results.append(AuditLogEntry.model_validate(cleaned))
        return results
