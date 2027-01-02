"""Application service orchestrating decoupled ACT / Carbon Bridge modules."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from act.activity_classification import classify_activities
from act.api.config import BackendSettings
from act.carbon_calculation import (
    CalculationRequest,
    EmissionCalculationResult,
    EmissionsSummary,
    aggregate_emissions,
    calculate_emissions,
    calculate_scope2_dual,
)
from act.data_validation import ValidationConfig, validate_extraction_result
from act.document_classification import classify_document
from act.document_processing import (
    SUPPORTED_EXTENSIONS,
    DocumentProcessingError,
    load_document,
    validate_document_file,
)
from act.emission_factors import (
    EmissionFactor,
    EmissionFactorRegistry,
    EmissionOutputUnit,
    Scope2Method,
)
from act.inference_client import RemoteInferenceClient, RemoteInferenceError
from act.information_extraction import ExtractionConfig, extract_structured_document
from act.schemas.extraction import (
    CommonInvoiceFields,
    ExtractedField,
    ExtractionResult,
    LineItem,
    ValidationStatus,
)
from act.scope_classification import (
    EmissionScope,
    OrganizationalContext,
    classify_scope,
)
from act.storage import (
    AuditLogEntry,
    CarbonStore,
    DocumentStatus,
    DuplicateRecordError,
    ManualCorrection,
    StoredClassificationBundle,
    StoredDocument,
    StoredExtractionBundle,
    utc_now_iso,
)

_COMMON_PATH_RE = re.compile(r"^common_fields\.([a-z_]+)$")
_LINE_ITEM_PATH_RE = re.compile(r"^line_items\[(\d+)\]\.([a-z_]+)$")
_ACTIVITY_PATH_RE = re.compile(r"^activity_records\[(\d+)\]\.fields\.([a-z_]+)$")


class DocumentNotFoundError(Exception):
    """Raised when a requested document does not exist."""


class StageNotReadyError(Exception):
    """Raised when a downstream endpoint is called before its prerequisite stage."""


class ValidationRequestError(ValueError):
    """Raised on invalid client input (file format, size, field path, etc.)."""


class ServiceUnavailableError(RuntimeError):
    """Raised when a required backend dependency (e.g., MongoDB) is not ready."""


class FieldCorrectionItem(BaseModel):
    """Single requested human correction on an extracted field."""

    field_path: str = Field(min_length=1)
    corrected_raw_value: str = Field(min_length=1)
    corrected_unit: str | None = None
    reason: str | None = None


class ExtractionCorrectionRequest(BaseModel):
    """Payload for ``PATCH /api/documents/{document_id}/extraction``."""

    corrections: list[FieldCorrectionItem] = Field(min_length=1)
    reviewer: str | None = None


class ScopeConfirmRequest(BaseModel):
    """Payload for ``POST /api/documents/{document_id}/scope/confirm``."""

    activity_id: str | None = None
    context: OrganizationalContext
    reviewer: str | None = None


class CalculateEmissionsRequest(BaseModel):
    """Payload for ``POST /api/documents/{document_id}/calculate``."""

    region: str = Field(min_length=1)
    reporting_year: int = Field(ge=1990, le=2100)
    scope2_method: Scope2Method | None = None
    output_unit: EmissionOutputUnit = "kg CO2e"
    allow_unreviewed: bool = False
    allow_global_fallback: bool = False
    scope2_dual: bool = False


class DocumentDetailResponse(BaseModel):
    """Aggregate view returned by ``GET /api/documents/{document_id}``."""

    document: StoredDocument
    has_ocr: bool
    has_extraction: bool
    has_classification: bool
    emission_result_count: int
    audit_logs: list[AuditLogEntry] = Field(default_factory=list)


def _apply_single_correction(
    extraction: ExtractionResult,
    correction: ManualCorrection,
) -> tuple[ExtractionResult, str | None]:
    """Return a copied ``ExtractionResult`` with one human correction applied."""
    updated = extraction.model_copy(deep=True)
    path = correction.field_path.strip()
    note = "Manually corrected by reviewer"
    if correction.reviewer:
        note += f" ({correction.reviewer})"
    if correction.reason:
        note += f": {correction.reason}"
    note += "."

    def _build_field(field_name: str, existing: ExtractedField | None) -> ExtractedField:
        unit = (
            correction.corrected_unit
            if correction.corrected_unit is not None
            else (existing.unit if existing is not None else None)
        )
        merged_notes = f"{existing.notes} {note}" if existing and existing.notes else note
        return ExtractedField(
            field_name=field_name,
            raw_value=correction.corrected_raw_value,
            normalized_value=None,
            unit=unit,
            confidence=1.0,
            page_number=existing.page_number if existing is not None else None,
            bbox=existing.bbox if existing is not None else None,
            validation_status=ValidationStatus.VALID,
            notes=merged_notes,
        )

    match_common = _COMMON_PATH_RE.match(path)
    if match_common:
        field_name = match_common.group(1)
        if field_name not in CommonInvoiceFields.model_fields:
            raise ValidationRequestError(f"Unknown common field '{field_name}' in '{path}'.")
        existing = getattr(updated.common_fields, field_name)
        previous_value = existing.raw_value if existing is not None else None
        setattr(updated.common_fields, field_name, _build_field(field_name, existing))
        return updated, previous_value

    match_item = _LINE_ITEM_PATH_RE.match(path)
    if match_item:
        idx = int(match_item.group(1))
        field_name = match_item.group(2)
        if field_name not in LineItem.model_fields:
            raise ValidationRequestError(f"Unknown line item field '{field_name}' in '{path}'.")
        if idx < 0 or idx >= len(updated.line_items):
            raise ValidationRequestError(
                f"Line item index {idx} out of range (count={len(updated.line_items)})."
            )
        item = updated.line_items[idx]
        existing = getattr(item, field_name)
        previous_value = existing.raw_value if existing is not None else None
        setattr(item, field_name, _build_field(field_name, existing))
        return updated, previous_value

    match_activity = _ACTIVITY_PATH_RE.match(path)
    if match_activity:
        idx = int(match_activity.group(1))
        field_name = match_activity.group(2)
        if idx < 0 or idx >= len(updated.activity_records):
            raise ValidationRequestError(
                f"Activity record index {idx} out of range "
                f"(count={len(updated.activity_records)})."
            )
        record = updated.activity_records[idx]
        existing = record.fields.get(field_name)
        previous_value = existing.raw_value if existing is not None else None
        record.fields[field_name] = _build_field(field_name, existing)
        return updated, previous_value

    raise ValidationRequestError(
        f"Unsupported correction field_path '{path}'. Expected "
        "'common_fields.<name>', 'line_items[<i>].<name>', or "
        "'activity_records[<i>].fields.<name>'."
    )


def _compute_document_status(
    validated_requires_review: bool,
    classification: StoredClassificationBundle | None,
) -> DocumentStatus:
    needs_review = validated_requires_review
    if classification is not None:
        needs_review = (
            needs_review
            or classification.document_classification.requires_review
            or any(act.requires_review for act in classification.activities)
            or any(scope.requires_review for scope in classification.scope_results)
        )
    return DocumentStatus.NEEDS_REVIEW if needs_review else DocumentStatus.COMPLETED


class DocumentPipelineService:
    """Coordinates document upload, remote AI inference, review, classification, and emissions."""

    def __init__(
        self,
        settings: BackendSettings,
        store: CarbonStore,
        *,
        inference_client: RemoteInferenceClient | None = None,
        extraction_config: ExtractionConfig | None = None,
        validation_config: ValidationConfig | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.inference_client = inference_client
        self.extraction_config = extraction_config
        self.validation_config = validation_config

    def _audit(
        self,
        event_type: str,
        *,
        document_id: str | None = None,
        actor: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.store.append_audit_log(
            AuditLogEntry(
                document_id=document_id,
                event_type=event_type,
                actor=actor,
                details=details or {},
            )
        )

    def _require_document(self, document_id: str) -> StoredDocument:
        doc = self.store.get_document(document_id)
        if doc is None:
            raise DocumentNotFoundError(f"Document '{document_id}' not found.")
        return doc

    def _collect_known_fingerprints(self, *, exclude_document_id: str) -> dict[str, str]:
        known: dict[str, str] = {}
        for doc in self.store.list_documents(limit=1000):
            if (
                doc.document_id != exclude_document_id
                and doc.duplicate_fingerprint
                and doc.duplicate_fingerprint not in known
            ):
                known[doc.duplicate_fingerprint] = doc.document_id
        return known

    def seed_emission_factors_from_path(self, path: Path | str) -> int:
        """Idempotently load verified emission factors from a JSON file into ``store``."""
        registry = EmissionFactorRegistry.load_json(path)
        added = 0
        for factor in registry.list_factors():
            try:
                self.store.add_emission_factor(factor)
                self._audit(
                    "emission_factor_registered",
                    details={
                        "factor_id": factor.factor_id,
                        "source": str(path),
                        "activity_type": factor.activity_type.value,
                    },
                )
                added += 1
            except DuplicateRecordError:
                continue
        return added

    def upload_document(self, filename: str, content: bytes) -> StoredDocument:
        """Validate and persist an uploaded invoice file without running heavy ML."""
        safe_name = Path(filename or "").name.strip()
        if not safe_name:
            raise ValidationRequestError("Uploaded filename must not be empty.")
        suffix = Path(safe_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValidationRequestError(
                f"Unsupported file format '{suffix or '<none>'}'. Supported formats: {supported}."
            )
        if not content:
            raise ValidationRequestError("Uploaded file is empty.")
        if len(content) > self.settings.max_upload_size_bytes:
            raise ValidationRequestError(
                f"File size ({len(content)} bytes) exceeds limit "
                f"({self.settings.max_upload_size_bytes} bytes)."
            )

        document_id = str(uuid4())
        self.settings.upload_storage_dir.mkdir(parents=True, exist_ok=True)
        dest_path = self.settings.upload_storage_dir / f"{document_id}{suffix}"
        dest_path.write_bytes(content)

        try:
            validate_document_file(
                dest_path,
                max_file_size_bytes=self.settings.max_upload_size_bytes,
            )
        except DocumentProcessingError as exc:
            dest_path.unlink(missing_ok=True)
            raise ValidationRequestError(str(exc)) from exc

        now = utc_now_iso()
        doc = StoredDocument(
            document_id=document_id,
            source_filename=safe_name,
            file_type=suffix.lstrip("."),
            file_size_bytes=len(content),
            file_sha256=hashlib.sha256(content).hexdigest(),
            storage_path=str(dest_path),
            status=DocumentStatus.UPLOADED,
            uploaded_at=now,
            updated_at=now,
        )
        saved = self.store.save_document(doc)
        self._audit(
            "document_uploaded",
            document_id=document_id,
            details={
                "source_filename": safe_name,
                "file_type": doc.file_type,
                "file_size_bytes": doc.file_size_bytes,
            },
        )
        return saved

    def _fail_document(
        self,
        document_id: str,
        stage: str,
        message: str,
    ) -> StoredDocument:
        updated = self.store.update_document(
            document_id,
            {
                "status": DocumentStatus.FAILED,
                "error_stage": stage,
                "error_message": message,
                "updated_at": utc_now_iso(),
            },
        )
        self._audit(
            "processing_failed",
            document_id=document_id,
            details={"stage": stage, "error_message": message},
        )
        if updated is None:
            raise DocumentNotFoundError(f"Document '{document_id}' not found.")
        return updated

    def process_document(self, document_id: str) -> StoredDocument:
        """Run document loading → remote OCR/LayoutLMv3 → extraction → validation → classification."""
        doc = self._require_document(document_id)
        self.store.update_document(
            document_id,
            {
                "status": DocumentStatus.PROCESSING,
                "error_stage": None,
                "error_message": None,
                "updated_at": utc_now_iso(),
            },
        )
        self._audit("processing_started", document_id=document_id)

        if self.inference_client is None:
            return self._fail_document(
                document_id,
                "inference",
                "Remote inference API is not configured. Set ACT_INFERENCE_BASE_URL "
                "(e.g., from Colab Notebook 03) before processing documents.",
            )

        # 1. Lightweight PDF/image loading (local).
        try:
            loaded_doc = load_document(
                doc.storage_path,
                document_id=document_id,
                pdf_dpi=self.settings.pdf_dpi,
                max_file_size_bytes=self.settings.max_upload_size_bytes,
                max_pages=self.settings.max_pdf_pages,
            )
            loaded_doc.source_filename = doc.source_filename
        except DocumentProcessingError as exc:
            return self._fail_document(document_id, "document_loading", str(exc))
        except Exception as exc:
            return self._fail_document(document_id, "document_loading", f"Unexpected load error: {exc}")

        # 2. Remote PaddleOCR via RemoteInferenceClient.
        try:
            ocr_result = self.inference_client.run_ocr(loaded_doc)
            self.store.save_ocr_result(ocr_result)
        except RemoteInferenceError as exc:
            return self._fail_document(document_id, "ocr", str(exc))
        except Exception as exc:
            return self._fail_document(document_id, "ocr", f"Unexpected OCR error: {exc}")

        # 3. Remote LayoutLMv3 token prediction.
        try:
            prediction = self.inference_client.predict(loaded_doc, ocr_result)
        except RemoteInferenceError as exc:
            return self._fail_document(document_id, "layoutlmv3_inference", str(exc))
        except Exception as exc:
            return self._fail_document(
                document_id, "layoutlmv3_inference", f"Unexpected inference error: {exc}"
            )

        # 4. Structured extraction (local, pure Python/Pydantic).
        try:
            raw_extraction = extract_structured_document(
                prediction,
                config=self.extraction_config,
            )
        except Exception as exc:
            return self._fail_document(document_id, "extraction", f"Extraction failed: {exc}")

        # 5. Phase 2 validation & normalization (local).
        try:
            known_fps = self._collect_known_fingerprints(exclude_document_id=document_id)
            validated = validate_extraction_result(
                raw_extraction,
                config=self.validation_config,
                known_fingerprints=known_fps,
            )
            now = utc_now_iso()
            self.store.save_extraction_bundle(
                StoredExtractionBundle(
                    document_id=document_id,
                    raw_extraction=raw_extraction,
                    manual_corrections=[],
                    validated_result=validated,
                    updated_at=now,
                )
            )
        except Exception as exc:
            return self._fail_document(document_id, "validation", f"Validation failed: {exc}")

        # 6. Decoupled document, activity, and context-aware Scope classification.
        try:
            ocr_texts = [
                word.text for page in ocr_result.pages for word in page.words
            ]
            doc_cls = classify_document(validated, extra_text=ocr_texts)
            activities = classify_activities(validated, document_classification=doc_cls)
            scope_results = [classify_scope(activity) for activity in activities]
            classification_bundle = StoredClassificationBundle(
                document_id=document_id,
                document_classification=doc_cls,
                activities=activities,
                scope_results=scope_results,
                scope_contexts={},
                updated_at=now,
            )
            self.store.save_classification_bundle(classification_bundle)
        except Exception as exc:
            return self._fail_document(
                document_id, "classification", f"Classification failed: {exc}"
            )

        final_status = _compute_document_status(
            validated.requires_review,
            classification_bundle,
        )
        updated = self.store.update_document(
            document_id,
            {
                "status": final_status,
                "page_count": loaded_doc.page_count,
                "duplicate_fingerprint": validated.duplicate_fingerprint,
                "is_potential_duplicate": validated.is_potential_duplicate,
                "matching_document_id": validated.matching_document_id,
                "error_stage": None,
                "error_message": None,
                "processed_at": now,
                "updated_at": now,
            },
        )
        self._audit(
            "processing_completed",
            document_id=document_id,
            details={
                "status": final_status.value,
                "page_count": loaded_doc.page_count,
                "document_type": doc_cls.document_type.value,
                "activity_count": len(activities),
            },
        )
        if updated is None:
            raise DocumentNotFoundError(f"Document '{document_id}' not found.")
        return updated

    def apply_manual_correction(
        self,
        document_id: str,
        request: ExtractionCorrectionRequest,
    ) -> StoredExtractionBundle:
        """Record human corrections separately, preserving immutable ``raw_extraction``."""
        self._require_document(document_id)
        bundle = self.store.get_extraction_bundle(document_id)
        if bundle is None:
            raise StageNotReadyError(
                f"Extraction result for document '{document_id}' is not available yet."
            )

        # Replay existing + new corrections on a deep copy so raw_extraction is never altered.
        working = bundle.raw_extraction.model_copy(deep=True)
        for existing_corr in bundle.manual_corrections:
            working, _ = _apply_single_correction(working, existing_corr)

        new_records: list[ManualCorrection] = []
        for item in request.corrections:
            if not item.corrected_raw_value.strip():
                raise ValidationRequestError("corrected_raw_value must not be whitespace-only.")
            candidate = ManualCorrection(
                field_path=item.field_path,
                corrected_raw_value=item.corrected_raw_value,
                corrected_unit=item.corrected_unit,
                reason=item.reason,
                reviewer=request.reviewer,
            )
            working, previous_value = _apply_single_correction(working, candidate)
            new_records.append(
                candidate.model_copy(update={"previous_raw_value": previous_value})
            )

        known_fps = self._collect_known_fingerprints(exclude_document_id=document_id)
        validated = validate_extraction_result(
            working,
            config=self.validation_config,
            known_fingerprints=known_fps,
        )
        now = utc_now_iso()
        updated_bundle = StoredExtractionBundle(
            document_id=document_id,
            raw_extraction=bundle.raw_extraction,
            manual_corrections=[*bundle.manual_corrections, *new_records],
            validated_result=validated,
            updated_at=now,
        )
        saved_bundle = self.store.save_extraction_bundle(updated_bundle)

        # Re-classify using the corrected validated fields while keeping saved Scope contexts.
        ocr_result = self.store.get_ocr_result(document_id)
        ocr_texts = (
            [word.text for page in ocr_result.pages for word in page.words]
            if ocr_result is not None
            else []
        )
        existing_cls = self.store.get_classification_bundle(document_id)
        saved_contexts = existing_cls.scope_contexts if existing_cls is not None else {}

        doc_cls = classify_document(validated, extra_text=ocr_texts)
        activities = classify_activities(validated, document_classification=doc_cls)
        scope_results = [
            classify_scope(activity, context=saved_contexts.get(activity.activity_id))
            for activity in activities
        ]
        updated_cls = StoredClassificationBundle(
            document_id=document_id,
            document_classification=doc_cls,
            activities=activities,
            scope_results=scope_results,
            scope_contexts=saved_contexts,
            updated_at=now,
        )
        self.store.save_classification_bundle(updated_cls)

        final_status = _compute_document_status(validated.requires_review, updated_cls)
        self.store.update_document(
            document_id,
            {
                "status": final_status,
                "duplicate_fingerprint": validated.duplicate_fingerprint,
                "is_potential_duplicate": validated.is_potential_duplicate,
                "matching_document_id": validated.matching_document_id,
                "updated_at": now,
            },
        )
        self._audit(
            "extraction_corrected",
            document_id=document_id,
            actor=request.reviewer,
            details={
                "correction_count": len(new_records),
                "field_paths": [c.field_path for c in new_records],
            },
        )
        return saved_bundle

    def confirm_scope(
        self,
        document_id: str,
        request: ScopeConfirmRequest,
    ) -> StoredClassificationBundle:
        """Apply organizational ownership/control context and re-run Scope 1/2/3."""
        self._require_document(document_id)
        cls_bundle = self.store.get_classification_bundle(document_id)
        if cls_bundle is None:
            raise StageNotReadyError(
                f"Classification result for document '{document_id}' is not available yet."
            )

        activity_ids = [act.activity_id for act in cls_bundle.activities]
        if request.activity_id is not None and request.activity_id not in activity_ids:
            raise ValidationRequestError(
                f"Activity '{request.activity_id}' not found on document '{document_id}'."
            )

        contexts = dict(cls_bundle.scope_contexts)
        if request.activity_id is not None:
            contexts[request.activity_id] = request.context
        else:
            for act_id in activity_ids:
                contexts[act_id] = request.context

        scope_results = [
            classify_scope(activity, context=contexts.get(activity.activity_id))
            for activity in cls_bundle.activities
        ]
        now = utc_now_iso()
        updated_cls = cls_bundle.model_copy(
            update={
                "scope_results": scope_results,
                "scope_contexts": contexts,
                "updated_at": now,
            }
        )
        saved_cls = self.store.save_classification_bundle(updated_cls)

        extraction_bundle = self.store.get_extraction_bundle(document_id)
        ext_review = (
            extraction_bundle.validated_result.requires_review
            if extraction_bundle is not None
            else True
        )
        final_status = _compute_document_status(ext_review, saved_cls)
        self.store.update_document(
            document_id,
            {"status": final_status, "updated_at": now},
        )
        self._audit(
            "scope_confirmed",
            document_id=document_id,
            actor=request.reviewer,
            details={
                "activity_id": request.activity_id or "all",
                "scopes": [
                    {"activity_id": s.activity_id, "scope": s.scope.value}
                    for s in scope_results
                ],
            },
        )
        return saved_cls

    def calculate_document_emissions(
        self,
        document_id: str,
        request: CalculateEmissionsRequest,
    ) -> list[EmissionCalculationResult]:
        """Run Phase 3 emission calculations using factors stored in ``store``."""
        self._require_document(document_id)
        cls_bundle = self.store.get_classification_bundle(document_id)
        if cls_bundle is None:
            raise StageNotReadyError(
                f"Classification result for document '{document_id}' is not available yet."
            )

        scope_by_activity = {s.activity_id: s for s in cls_bundle.scope_results}
        registry = self.store.build_factor_registry()
        results: list[EmissionCalculationResult] = []

        for activity in cls_bundle.activities:
            scope_result = scope_by_activity.get(activity.activity_id)
            if scope_result is None:
                continue
            calc_req = CalculationRequest(
                activity=activity,
                scope_result=scope_result,
                region=request.region,
                reporting_year=request.reporting_year,
                scope2_method=request.scope2_method,
                output_unit=request.output_unit,
                allow_unreviewed=request.allow_unreviewed,
                allow_global_fallback=request.allow_global_fallback,
            )
            if request.scope2_dual and scope_result.scope == EmissionScope.SCOPE_2:
                dual = calculate_scope2_dual(calc_req, registry)
                results.extend([dual["location_based"], dual["market_based"]])
            else:
                results.append(calculate_emissions(calc_req, registry))

        saved = self.store.save_emission_results(
            document_id,
            results,
            replace_for_document=True,
        )
        status_counts: dict[str, int] = {}
        for item in saved:
            status_counts[item.status.value] = status_counts.get(item.status.value, 0) + 1
        self._audit(
            "emissions_calculated",
            document_id=document_id,
            details={
                "region": request.region,
                "reporting_year": request.reporting_year,
                "status_counts": status_counts,
            },
        )
        return saved

    def register_emission_factor(
        self,
        factor: EmissionFactor,
        *,
        actor: str | None = None,
    ) -> EmissionFactor:
        saved = self.store.add_emission_factor(factor)
        self._audit(
            "emission_factor_registered",
            actor=actor,
            details={
                "factor_id": saved.factor_id,
                "activity_type": saved.activity_type.value,
                "region": saved.region,
                "reporting_year": saved.reporting_year,
            },
        )
        return saved

    def get_emissions_summary(
        self,
        *,
        document_id: str | None = None,
    ) -> EmissionsSummary:
        if document_id is not None:
            self._require_document(document_id)
        results = self.store.list_emission_results(document_id=document_id)
        return aggregate_emissions(results)

    def get_document_detail(self, document_id: str) -> DocumentDetailResponse:
        doc = self._require_document(document_id)
        return DocumentDetailResponse(
            document=doc,
            has_ocr=self.store.get_ocr_result(document_id) is not None,
            has_extraction=self.store.get_extraction_bundle(document_id) is not None,
            has_classification=self.store.get_classification_bundle(document_id) is not None,
            emission_result_count=len(
                self.store.list_emission_results(document_id=document_id)
            ),
            audit_logs=self.store.list_audit_logs(document_id=document_id, limit=50),
        )
