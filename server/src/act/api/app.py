"""FastAPI application factory for the local Carbon Bridge / ACT backend."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from act.api.config import BackendSettings
from act.api.service import (
    CalculateEmissionsRequest,
    DocumentDetailResponse,
    DocumentNotFoundError,
    DocumentPipelineService,
    ExtractionCorrectionRequest,
    ScopeConfirmRequest,
    ServiceUnavailableError,
    StageNotReadyError,
    ValidationRequestError,
)
from act.carbon_calculation import EmissionCalculationResult, EmissionsSummary
from act.emission_factors import EmissionFactor
from act.inference_client import RemoteInferenceClient, RemoteInferenceConfig
from act.schemas.ocr import OCRDocumentResult
from act.storage import (
    CarbonStore,
    DocumentStatus,
    DuplicateRecordError,
    InMemoryCarbonStore,
    MongoCarbonStore,
    StorageError,
    StoredClassificationBundle,
    StoredDocument,
    StoredExtractionBundle,
)

logger = logging.getLogger(__name__)


class BackendHealthResponse(BaseModel):
    """Health and readiness status of the local backend API."""

    status: str
    version: str = "1.0.0"
    database_backend: str
    database_ready: bool
    database_error: str | None = None
    inference_configured: bool
    emission_factor_count: int = 0


def _build_default_inference_client(
    settings: BackendSettings,
) -> RemoteInferenceClient | None:
    if not settings.inference_base_url:
        return None
    return RemoteInferenceClient(
        RemoteInferenceConfig(
            base_url=settings.inference_base_url,
            api_key=settings.inference_api_key,
            timeout_seconds=settings.inference_timeout_seconds,
        )
    )


def create_api_app(
    *,
    settings: BackendSettings | None = None,
    store: CarbonStore | None = None,
    inference_client: RemoteInferenceClient | None = None,
) -> FastAPI:
    """Create the lightweight local FastAPI app backed by MongoDB or an injected store."""
    cfg = settings if settings is not None else BackendSettings.from_env()
    resolved_inference = (
        inference_client
        if inference_client is not None
        else _build_default_inference_client(cfg)
    )

    state: dict[str, Any] = {
        "store": store,
        "service": None,
        "owns_store": store is None,
        "db_error": None,
    }

    def _init_store_if_needed() -> CarbonStore:
        existing = state["store"]
        if existing is not None:
            return existing
        if cfg.store_backend == "memory":
            created: CarbonStore = InMemoryCarbonStore()
        else:
            if not cfg.mongodb_uri:
                msg = (
                    "MONGODB_URI is not configured. Set MONGODB_URI to a MongoDB Atlas "
                    "(mongodb+srv://...) or local MongoDB URI, or set "
                    "ACT_STORE_BACKEND=memory for temporary local testing."
                )
                state["db_error"] = msg
                raise ServiceUnavailableError(msg)
            created = MongoCarbonStore(
                cfg.mongodb_uri,
                database_name=cfg.mongodb_db_name,
            )
        state["store"] = created
        state["db_error"] = None
        return created

    def _get_service() -> DocumentPipelineService:
        if state["service"] is not None:
            return state["service"]
        active_store = _init_store_if_needed()
        svc = DocumentPipelineService(
            cfg,
            active_store,
            inference_client=resolved_inference,
        )
        state["service"] = svc
        return svc

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            active_store = _init_store_if_needed()
            if active_store.ping():
                active_store.ensure_indexes()
                svc = _get_service()
                if cfg.emission_factors_path:
                    try:
                        count = svc.seed_emission_factors_from_path(
                            cfg.emission_factors_path
                        )
                        logger.info(
                            "Seeded %d emission factors from %s",
                            count,
                            cfg.emission_factors_path,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Could not seed emission factors from %s: %s",
                            cfg.emission_factors_path,
                            exc,
                        )
                state["db_error"] = None
            else:
                state["db_error"] = (
                    f"Could not ping {cfg.store_backend} database '{cfg.mongodb_db_name}'."
                )
                logger.warning("%s", state["db_error"])
        except Exception as exc:
            state["db_error"] = str(exc)
            logger.warning("Database initialization deferred: %s", exc)
        yield
        if state["owns_store"] and state["store"] is not None:
            state["store"].close()

    app = FastAPI(
        title="Carbon Bridge API (ACT)",
        version="1.0.0",
        description=(
            "Lightweight local FastAPI + MongoDB backend coordinating document upload, "
            "remote GPU OCR/LayoutLMv3 inference, validation, human review, "
            "context-aware Scope classification, and decoupled emission calculation. "
            "Single-tenant local dev mode (authentication/RBAC arrives in Phase 6)."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _service_or_503() -> DocumentPipelineService:
        try:
            return _get_service()
        except ServiceUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/health", response_model=BackendHealthResponse)
    def health() -> BackendHealthResponse:
        active_store = state["store"]
        db_ready = False
        db_error = state["db_error"]
        factor_count = 0
        if active_store is not None:
            db_ready = active_store.ping()
            if db_ready:
                db_error = None
                try:
                    factor_count = len(active_store.list_emission_factors())
                except Exception as exc:
                    db_error = str(exc)
            elif db_error is None:
                db_error = "Database ping failed."
        return BackendHealthResponse(
            status="ok",
            database_backend=cfg.store_backend if store is None else type(store).__name__,
            database_ready=db_ready,
            database_error=db_error,
            inference_configured=resolved_inference is not None,
            emission_factor_count=factor_count,
        )

    @app.post("/api/documents", response_model=StoredDocument, status_code=202)
    async def upload_document(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        process_immediately: bool = Query(default=True),
    ) -> StoredDocument:
        svc = _service_or_503()
        max_bytes = cfg.max_upload_size_bytes
        content = await file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"File exceeds maximum allowed size ({cfg.max_upload_size_mb} MB).",
            )
        try:
            doc = svc.upload_document(file.filename or "", content)
        except ValidationRequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except DuplicateRecordError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        if process_immediately:
            background_tasks.add_task(svc.process_document, doc.document_id)
        return doc

    @app.get("/api/documents", response_model=list[StoredDocument])
    def list_documents(
        status: DocumentStatus | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        skip: int = Query(default=0, ge=0),
    ) -> list[StoredDocument]:
        svc = _service_or_503()
        return svc.store.list_documents(status=status, limit=limit, skip=skip)

    @app.get("/api/documents/{document_id}", response_model=DocumentDetailResponse)
    def get_document(document_id: str) -> DocumentDetailResponse:
        svc = _service_or_503()
        try:
            return svc.get_document_detail(document_id)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/documents/{document_id}/process", response_model=StoredDocument, status_code=202)
    def trigger_processing(
        document_id: str,
        background_tasks: BackgroundTasks,
    ) -> StoredDocument:
        svc = _service_or_503()
        doc = svc.store.get_document(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
        background_tasks.add_task(svc.process_document, document_id)
        return doc

    @app.get("/api/documents/{document_id}/ocr", response_model=OCRDocumentResult)
    def get_ocr(document_id: str) -> OCRDocumentResult:
        svc = _service_or_503()
        if svc.store.get_document(document_id) is None:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
        ocr = svc.store.get_ocr_result(document_id)
        if ocr is None:
            raise HTTPException(
                status_code=409,
                detail=f"OCR output for document '{document_id}' is not available yet.",
            )
        return ocr

    @app.get("/api/documents/{document_id}/extraction", response_model=StoredExtractionBundle)
    def get_extraction(document_id: str) -> StoredExtractionBundle:
        svc = _service_or_503()
        if svc.store.get_document(document_id) is None:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
        bundle = svc.store.get_extraction_bundle(document_id)
        if bundle is None:
            raise HTTPException(
                status_code=409,
                detail=f"Extraction result for document '{document_id}' is not available yet.",
            )
        return bundle

    @app.patch("/api/documents/{document_id}/extraction", response_model=StoredExtractionBundle)
    def patch_extraction(
        document_id: str,
        request: ExtractionCorrectionRequest,
    ) -> StoredExtractionBundle:
        svc = _service_or_503()
        try:
            return svc.apply_manual_correction(document_id, request)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except StageNotReadyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValidationRequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get(
        "/api/documents/{document_id}/classification",
        response_model=StoredClassificationBundle,
    )
    def get_classification(document_id: str) -> StoredClassificationBundle:
        svc = _service_or_503()
        if svc.store.get_document(document_id) is None:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
        bundle = svc.store.get_classification_bundle(document_id)
        if bundle is None:
            raise HTTPException(
                status_code=409,
                detail=f"Classification result for document '{document_id}' is not available yet.",
            )
        return bundle

    @app.post(
        "/api/documents/{document_id}/scope/confirm",
        response_model=StoredClassificationBundle,
    )
    def confirm_scope(
        document_id: str,
        request: ScopeConfirmRequest,
    ) -> StoredClassificationBundle:
        svc = _service_or_503()
        try:
            return svc.confirm_scope(document_id, request)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except StageNotReadyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValidationRequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/documents/{document_id}/calculate",
        response_model=list[EmissionCalculationResult],
    )
    def calculate_emissions_endpoint(
        document_id: str,
        request: CalculateEmissionsRequest,
    ) -> list[EmissionCalculationResult]:
        svc = _service_or_503()
        try:
            return svc.calculate_document_emissions(document_id, request)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except StageNotReadyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get(
        "/api/documents/{document_id}/emissions",
        response_model=list[EmissionCalculationResult],
    )
    def get_document_emissions(document_id: str) -> list[EmissionCalculationResult]:
        svc = _service_or_503()
        if svc.store.get_document(document_id) is None:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
        return svc.store.list_emission_results(document_id=document_id)

    @app.get("/api/reports/summary", response_model=EmissionsSummary)
    def get_reports_summary(
        document_id: str | None = Query(default=None),
    ) -> EmissionsSummary:
        svc = _service_or_503()
        try:
            return svc.get_emissions_summary(document_id=document_id)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/emission-factors", response_model=list[EmissionFactor])
    def list_emission_factors() -> list[EmissionFactor]:
        svc = _service_or_503()
        return svc.store.list_emission_factors()

    @app.post("/api/emission-factors", response_model=EmissionFactor, status_code=201)
    def create_emission_factor(factor: EmissionFactor) -> EmissionFactor:
        svc = _service_or_503()
        try:
            return svc.register_emission_factor(factor)
        except DuplicateRecordError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


def create_default_app() -> FastAPI:
    """Create the default FastAPI application driven by environment variables."""
    return create_api_app()
