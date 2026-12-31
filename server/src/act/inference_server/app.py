"""FastAPI inference server factory intended for Google Colab / hosted GPU runtimes.

FastAPI is imported lazily inside ``create_inference_app`` so local laptops
never need FastAPI, PyTorch, or PaddleOCR installed to import this package.
"""

from __future__ import annotations

import hmac
from typing import Any

from act.inference_client.client import (
    HealthResponse,
    OCRRequestPayload,
    PredictRequestPayload,
    decode_image_base64,
)
from act.information_extraction import extract_structured_document
from act.schemas.ocr import OCRDocumentResult


def create_inference_app(
    *,
    ocr_engine: Any | None = None,
    predictor: Any | None = None,
    api_key: str | None = None,
    labels_version: str | None = None,
    device: str | None = None,
    model_name: str | None = None,
) -> Any:
    """Create a FastAPI app exposing ``/health``, ``/ocr``, ``/predict``, and ``/extract``."""
    from fastapi import Depends, FastAPI, Header, HTTPException

    app = FastAPI(
        title="Carbon Bridge AI Inference API",
        version="1.0.0",
        description="Hosted GPU inference wrapper around existing ACT OCR and LayoutLMv3 modules.",
    )

    def _verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if api_key is None:
            return
        if x_api_key is None or not hmac.compare_digest(x_api_key, api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        resolved_labels = labels_version
        if resolved_labels is None and predictor is not None:
            schema = getattr(predictor, "label_schema", None)
            resolved_labels = getattr(schema, "version", None)
        resolved_device = device or getattr(predictor, "device", None)
        resolved_model = model_name or getattr(predictor, "model_name", None)
        return HealthResponse(
            status="ok",
            ocr_ready=ocr_engine is not None,
            model_ready=predictor is not None,
            labels_version=resolved_labels,
            device=resolved_device,
            model_name=resolved_model,
        )

    @app.post("/ocr", dependencies=[Depends(_verify_api_key)])
    def run_ocr(payload: OCRRequestPayload) -> dict[str, Any]:
        if ocr_engine is None:
            raise HTTPException(status_code=503, detail="PaddleOCR engine is not loaded.")
        pages = []
        for page_payload in payload.pages:
            try:
                image = decode_image_base64(page_payload)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            ocr_page = ocr_engine.extract_image(image, page_number=page_payload.page_number)
            pages.append(ocr_page)
        doc_result = OCRDocumentResult(
            document_id=payload.document_id,
            source_filename=payload.source_filename,
            pages=pages,
        )
        return doc_result.model_dump()

    @app.post("/predict", dependencies=[Depends(_verify_api_key)])
    def run_predict(payload: PredictRequestPayload) -> dict[str, Any]:
        if predictor is None:
            raise HTTPException(status_code=503, detail="LayoutLMv3 predictor is not loaded.")
        image_pages = []
        for page_payload, ocr_page in zip(payload.pages, payload.ocr_document.pages):
            try:
                image = decode_image_base64(page_payload)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            image_pages.append((image, ocr_page))
        prediction = predictor.predict_document(
            image_pages,
            document_id=payload.document_id,
            source_filename=payload.source_filename,
        )
        return prediction.model_dump()

    @app.post("/extract", dependencies=[Depends(_verify_api_key)])
    def run_extract(payload: OCRRequestPayload) -> dict[str, Any]:
        if ocr_engine is None or predictor is None:
            raise HTTPException(
                status_code=503,
                detail="Both PaddleOCR engine and LayoutLMv3 predictor must be loaded.",
            )
        image_pages = []
        for page_payload in payload.pages:
            try:
                image = decode_image_base64(page_payload)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            ocr_page = ocr_engine.extract_image(image, page_number=page_payload.page_number)
            image_pages.append((image, ocr_page))
        prediction = predictor.predict_document(
            image_pages,
            document_id=payload.document_id,
            source_filename=payload.source_filename,
        )
        extraction = extract_structured_document(prediction)
        return extraction.model_dump()

    return app
