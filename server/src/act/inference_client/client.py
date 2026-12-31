"""Lightweight HTTP client and shared payloads for remote Carbon Bridge AI API.

Runs on the local laptop using only Python's standard library and Pydantic —
zero ``torch``, ``transformers``, or ``paddleocr`` imports required.
"""

from __future__ import annotations

import base64
import io
import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field, field_validator, model_validator

from act.document_processing import LoadedDocument
from act.information_extraction import ExtractionConfig, extract_structured_document
from act.layoutlmv3.infer import DocumentPrediction
from act.schemas.extraction import ExtractionResult
from act.schemas.ocr import OCRDocumentResult


class RemoteInferenceError(Exception):
    """Raised when communication with the remote AI inference API fails."""


class RemoteInferenceConfig(BaseModel):
    """Connection settings for the Colab/hosted GPU inference endpoint."""

    base_url: str = Field(min_length=1)
    api_key: str | None = Field(default=None, repr=False)
    timeout_seconds: float = Field(default=60.0, gt=0.0)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'.")
        return cleaned


class PageImagePayload(BaseModel):
    """Base64-encoded single document page image."""

    page_number: int = Field(ge=1)
    image_base64: str = Field(min_length=1)
    mime_type: str = Field(default="image/png", min_length=1)


class OCRRequestPayload(BaseModel):
    """Request body for ``POST /ocr`` and ``POST /extract``."""

    document_id: str = Field(min_length=1)
    source_filename: str | None = None
    pages: list[PageImagePayload] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_pages(self) -> OCRRequestPayload:
        numbers = [page.page_number for page in self.pages]
        if len(numbers) != len(set(numbers)):
            raise ValueError("page_number values must be unique in request payload.")
        return self


class PredictRequestPayload(BaseModel):
    """Request body for ``POST /predict`` combining images with OCR output."""

    document_id: str = Field(min_length=1)
    source_filename: str | None = None
    pages: list[PageImagePayload] = Field(min_length=1)
    ocr_document: OCRDocumentResult

    @model_validator(mode="after")
    def _validate_page_alignment(self) -> PredictRequestPayload:
        img_pages = [page.page_number for page in self.pages]
        ocr_pages = [page.page_number for page in self.ocr_document.pages]
        if len(img_pages) != len(set(img_pages)):
            raise ValueError("page_number values must be unique in request payload.")
        if img_pages != ocr_pages:
            raise ValueError(
                f"Page number mismatch between images {img_pages} and OCR pages {ocr_pages}."
            )
        return self


class HealthResponse(BaseModel):
    """Response body for ``GET /health``."""

    status: str = Field(min_length=1)
    ocr_ready: bool
    model_ready: bool
    labels_version: str | None = None
    device: str | None = None
    model_name: str | None = None


def encode_pil_image_base64(
    image: Image.Image,
    *,
    page_number: int = 1,
    image_format: str = "PNG",
) -> PageImagePayload:
    """Serialize a PIL image to a base64 ``PageImagePayload``."""
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    buffer = io.BytesIO()
    fmt = image_format.upper()
    rgb.save(buffer, format=fmt)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt in ("JPG", "JPEG") else f"image/{fmt.lower()}"
    return PageImagePayload(
        page_number=page_number,
        image_base64=encoded,
        mime_type=mime,
    )


def decode_image_base64(payload: PageImagePayload) -> Image.Image:
    """Decode a ``PageImagePayload`` back into an RGB PIL image."""
    try:
        raw_bytes = base64.b64decode(payload.image_base64, validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid base64 image data for page {payload.page_number}: {exc}") from exc
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        rgb.load()
    return rgb


def _build_page_payloads(loaded_doc: LoadedDocument) -> list[PageImagePayload]:
    return [
        encode_pil_image_base64(page.image, page_number=page.page_number)
        for page in loaded_doc.pages
    ]


TransportFn = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]


def _urllib_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()
    except urllib.error.URLError as exc:
        raise RemoteInferenceError(f"Failed to reach inference API at '{url}': {exc.reason}") from exc
    except TimeoutError as exc:
        raise RemoteInferenceError(f"Inference API request timed out after {timeout}s.") from exc


class RemoteInferenceClient:
    """Calls a Colab/hosted GPU Carbon Bridge AI API without local ML weights."""

    def __init__(
        self,
        config: RemoteInferenceConfig,
        *,
        transport: TransportFn | None = None,
    ) -> None:
        self.config = config
        self._transport = transport if transport is not None else _urllib_transport

    def _request_json(
        self,
        method: str,
        path: str,
        payload: BaseModel | None = None,
    ) -> dict[str, Any]:
        url = f"{self.config.base_url}{path}"
        headers = {"Accept": "application/json"}
        if self.config.api_key:
            headers["X-API-Key"] = self.config.api_key

        body: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = payload.model_dump_json().encode("utf-8")

        status_code, raw_bytes = self._transport(
            method, url, headers, body, self.config.timeout_seconds
        )
        text = raw_bytes.decode("utf-8", errors="replace")
        if status_code < 200 or status_code >= 300:
            raise RemoteInferenceError(
                f"Inference API {method} {path} returned HTTP {status_code}: {text[:500]}"
            )
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RemoteInferenceError(
                f"Inference API {method} {path} returned invalid JSON: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise RemoteInferenceError(
                f"Inference API {method} {path} must return a JSON object."
            )
        return data

    def health(self) -> HealthResponse:
        """Check remote server readiness."""
        data = self._request_json("GET", "/health")
        try:
            return HealthResponse.model_validate(data)
        except Exception as exc:
            raise RemoteInferenceError(f"Invalid /health response schema: {exc}") from exc

    def run_ocr(self, loaded_doc: LoadedDocument) -> OCRDocumentResult:
        """Send document page images to remote ``POST /ocr``."""
        if not loaded_doc.pages:
            raise ValueError("Cannot send a document with zero pages to remote OCR.")
        req = OCRRequestPayload(
            document_id=loaded_doc.document_id,
            source_filename=loaded_doc.source_filename,
            pages=_build_page_payloads(loaded_doc),
        )
        data = self._request_json("POST", "/ocr", req)
        try:
            return OCRDocumentResult.model_validate(data)
        except Exception as exc:
            raise RemoteInferenceError(f"Invalid /ocr response schema: {exc}") from exc

    def predict(
        self,
        loaded_doc: LoadedDocument,
        ocr_document: OCRDocumentResult,
    ) -> DocumentPrediction:
        """Send page images and OCR output to remote ``POST /predict``."""
        req = PredictRequestPayload(
            document_id=loaded_doc.document_id,
            source_filename=loaded_doc.source_filename,
            pages=_build_page_payloads(loaded_doc),
            ocr_document=ocr_document,
        )
        data = self._request_json("POST", "/predict", req)
        try:
            return DocumentPrediction.model_validate(data)
        except Exception as exc:
            raise RemoteInferenceError(f"Invalid /predict response schema: {exc}") from exc

    def extract(self, loaded_doc: LoadedDocument) -> ExtractionResult:
        """Run remote end-to-end ``POST /extract`` returning ``ExtractionResult``."""
        if not loaded_doc.pages:
            raise ValueError("Cannot send a document with zero pages to remote extraction.")
        req = OCRRequestPayload(
            document_id=loaded_doc.document_id,
            source_filename=loaded_doc.source_filename,
            pages=_build_page_payloads(loaded_doc),
        )
        data = self._request_json("POST", "/extract", req)
        try:
            return ExtractionResult.model_validate(data)
        except Exception as exc:
            raise RemoteInferenceError(f"Invalid /extract response schema: {exc}") from exc

    def run_ocr_and_extract_locally(
        self,
        loaded_doc: LoadedDocument,
        *,
        extraction_config: ExtractionConfig | None = None,
    ) -> ExtractionResult:
        """Run OCR + LayoutLMv3 remotely, then reconstruct structured JSON locally."""
        ocr_doc = self.run_ocr(loaded_doc)
        prediction = self.predict(loaded_doc, ocr_doc)
        return extract_structured_document(prediction, config=extraction_config)
