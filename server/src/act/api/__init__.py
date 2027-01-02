"""FastAPI backend API package for Carbon Bridge / ACT (Phase 4)."""

from act.api.app import BackendHealthResponse, create_api_app, create_default_app
from act.api.config import BackendSettings
from act.api.service import (
    CalculateEmissionsRequest,
    DocumentDetailResponse,
    DocumentNotFoundError,
    DocumentPipelineService,
    ExtractionCorrectionRequest,
    FieldCorrectionItem,
    ScopeConfirmRequest,
    ServiceUnavailableError,
    StageNotReadyError,
    ValidationRequestError,
)

__all__ = [
    "BackendHealthResponse",
    "BackendSettings",
    "CalculateEmissionsRequest",
    "DocumentDetailResponse",
    "DocumentNotFoundError",
    "DocumentPipelineService",
    "ExtractionCorrectionRequest",
    "FieldCorrectionItem",
    "ScopeConfirmRequest",
    "ServiceUnavailableError",
    "StageNotReadyError",
    "ValidationRequestError",
    "create_api_app",
    "create_default_app",
]
