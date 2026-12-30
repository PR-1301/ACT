"""Lightweight offline unit tests for RemoteInferenceClient (zero torch/paddle imports)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from act.document_processing import LoadedDocument, PageImage
from act.inference_client import (
    HealthResponse,
    PageImagePayload,
    PredictRequestPayload,
    RemoteInferenceClient,
    RemoteInferenceConfig,
    RemoteInferenceError,
    decode_image_base64,
    encode_pil_image_base64,
)
from act.layoutlmv3.infer import DocumentPrediction, PagePrediction, WordPrediction
from act.schemas.extraction import ExtractionResult, ValidationStatus
from act.schemas.ocr import BoundingBox, OCRDocumentResult, OCRPageResult, OCRWord


def _make_loaded_doc(page_count: int = 1) -> LoadedDocument:
    pages = [
        PageImage(
            page_number=i + 1,
            image=Image.new("RGB", (40, 30), color=(10 * (i + 1), 100, 200)),
            original_width=40,
            original_height=30,
        )
        for i in range(page_count)
    ]
    return LoadedDocument(
        document_id="doc-remote-1",
        source_path=Path("invoice.png"),
        source_filename="invoice.png",
        file_type="png",
        pages=pages,
    )


def _sample_ocr_doc() -> OCRDocumentResult:
    return OCRDocumentResult(
        document_id="doc-remote-1",
        source_filename="invoice.png",
        pages=[
            OCRPageResult(
                page_number=1,
                image_width=40,
                image_height=30,
                words=[
                    OCRWord(
                        text="TOTAL",
                        bbox=BoundingBox(x0=1, y0=1, x1=15, y1=10),
                        confidence=0.95,
                    ),
                    OCRWord(
                        text="99.50",
                        bbox=BoundingBox(x0=20, y0=1, x1=38, y1=10),
                        confidence=0.98,
                    ),
                ],
            )
        ],
    )


def _sample_prediction() -> DocumentPrediction:
    return DocumentPrediction(
        document_id="doc-remote-1",
        source_filename="invoice.png",
        model_name="layoutlmv3-act-best",
        pages=[
            PagePrediction(
                page_number=1,
                image_width=40,
                image_height=30,
                model_name="layoutlmv3-act-best",
                words=[
                    WordPrediction(
                        word_index=0,
                        page_number=1,
                        text="TOTAL",
                        bbox=BoundingBox(x0=1, y0=1, x1=15, y1=10),
                        label="O",
                        confidence=0.99,
                        ocr_confidence=0.95,
                    ),
                    WordPrediction(
                        word_index=1,
                        page_number=1,
                        text="99.50",
                        bbox=BoundingBox(x0=20, y0=1, x1=38, y1=10),
                        label="B-TOTAL_AMOUNT",
                        confidence=0.94,
                        ocr_confidence=0.98,
                    ),
                ],
            )
        ],
    )


class TestPayloadsAndConfig:
    def test_config_validation_and_repr_hides_api_key(self) -> None:
        cfg = RemoteInferenceConfig(base_url="https://example.com/api/", api_key="secret-123")
        assert cfg.base_url == "https://example.com/api"
        assert "secret-123" not in repr(cfg)

        with pytest.raises(ValidationError, match="http://"):
            RemoteInferenceConfig(base_url="ftp://example.com")

    def test_image_base64_roundtrip_and_invalid_data(self) -> None:
        img = Image.new("RGBA", (32, 24), color=(12, 34, 56, 255))
        payload = encode_pil_image_base64(img, page_number=2)
        assert payload.page_number == 2
        assert payload.mime_type == "image/png"

        decoded = decode_image_base64(payload)
        assert decoded.mode == "RGB"
        assert decoded.size == (32, 24)
        assert decoded.getpixel((0, 0)) == (12, 34, 56)

        with pytest.raises(ValueError, match="Invalid base64"):
            decode_image_base64(PageImagePayload(page_number=1, image_base64="!!!bad!!!"))

    def test_predict_payload_rejects_page_mismatch(self) -> None:
        page = encode_pil_image_base64(Image.new("RGB", (10, 10)), page_number=2)
        with pytest.raises(ValidationError, match="Page number mismatch"):
            PredictRequestPayload(
                document_id="doc-remote-1",
                pages=[page],
                ocr_document=_sample_ocr_doc(),
            )


class TestRemoteInferenceClient:
    def test_health_ocr_predict_extract_and_local_reconstruction(self) -> None:
        ocr_doc = _sample_ocr_doc()
        prediction = _sample_prediction()
        calls: list[tuple[str, str, dict[str, str]]] = []

        def fake_transport(
            method: str,
            url: str,
            headers: dict[str, str],
            body: bytes | None,
            timeout: float,
        ) -> tuple[int, bytes]:
            calls.append((method, url, headers))
            if url.endswith("/health"):
                payload: dict[str, Any] = HealthResponse(
                    status="ok",
                    ocr_ready=True,
                    model_ready=True,
                    labels_version="1.0.0",
                    device="cuda",
                ).model_dump()
                return 200, json.dumps(payload).encode("utf-8")
            if url.endswith("/ocr"):
                return 200, ocr_doc.model_dump_json().encode("utf-8")
            if url.endswith("/predict"):
                parsed = json.loads(body.decode("utf-8"))
                assert parsed["ocr_document"]["document_id"] == "doc-remote-1"
                return 200, prediction.model_dump_json().encode("utf-8")
            if url.endswith("/extract"):
                ext = ExtractionResult(document_id="doc-remote-1", requires_review=True)
                return 200, ext.model_dump_json().encode("utf-8")
            return 404, b'{"detail":"not found"}'

        client = RemoteInferenceClient(
            RemoteInferenceConfig(base_url="https://colab.test", api_key="k-123"),
            transport=fake_transport,
        )
        doc = _make_loaded_doc()

        health = client.health()
        assert health.status == "ok" and health.model_ready is True

        remote_ext = client.extract(doc)
        assert remote_ext.document_id == "doc-remote-1"

        local_ext = client.run_ocr_and_extract_locally(doc)
        assert local_ext.common_fields.total_amount is not None
        assert local_ext.common_fields.total_amount.raw_value == "99.50"
        assert local_ext.common_fields.total_amount.validation_status == ValidationStatus.VALID
        assert local_ext.requires_review is False

        assert all(headers.get("X-API-Key") == "k-123" for _, _, headers in calls)

    def test_error_handling_http_invalid_json_and_schema(self) -> None:
        def http_err(method, url, headers, body, timeout):
            return 401, b'{"detail":"unauthorized"}'

        client = RemoteInferenceClient(
            RemoteInferenceConfig(base_url="https://colab.test"),
            transport=http_err,
        )
        with pytest.raises(RemoteInferenceError, match="HTTP 401"):
            client.health()

        def bad_json(method, url, headers, body, timeout):
            return 200, b"not-json"

        client_bad = RemoteInferenceClient(
            RemoteInferenceConfig(base_url="https://colab.test"),
            transport=bad_json,
        )
        with pytest.raises(RemoteInferenceError, match="invalid JSON"):
            client_bad.health()

        def bad_schema(method, url, headers, body, timeout):
            return 200, b'{"unexpected": true}'

        client_schema = RemoteInferenceClient(
            RemoteInferenceConfig(base_url="https://colab.test"),
            transport=bad_schema,
        )
        with pytest.raises(RemoteInferenceError, match="Invalid /health response"):
            client_schema.health()

    def test_rejects_empty_document(self) -> None:
        client = RemoteInferenceClient(
            RemoteInferenceConfig(base_url="https://colab.test"),
            transport=lambda *args: (200, b"{}"),
        )
        empty_doc = LoadedDocument(
            document_id="empty",
            source_path=Path("empty.pdf"),
            source_filename="empty.pdf",
            file_type="pdf",
            pages=[],
        )
        with pytest.raises(ValueError, match="zero pages"):
            client.run_ocr(empty_doc)
        with pytest.raises(ValueError, match="zero pages"):
            client.extract(empty_doc)

    def test_real_loopback_http_roundtrip(self) -> None:
        expected = HealthResponse(status="ok", ocr_ready=True, model_ready=False)

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = expected.model_dump_json().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = RemoteInferenceClient(
                RemoteInferenceConfig(base_url=f"http://127.0.0.1:{port}", timeout_seconds=5.0)
            )
            assert client.health() == expected
        finally:
            server.shutdown()
            server.server_close()

    def test_inference_server_module_imports_lazily_without_fastapi(self) -> None:
        from act.inference_server import create_inference_app

        assert callable(create_inference_app)

    def test_cli_health_and_extract_hybrid_and_remote(self, tmp_path: Path, capsys) -> None:
        from act.inference_client.cli import main as cli_main

        img_path = tmp_path / "bill.png"
        Image.new("RGB", (40, 30), color="white").save(img_path)
        ocr_doc = _sample_ocr_doc()
        prediction = _sample_prediction()

        def fake_transport(method, url, headers, body, timeout):
            if url.endswith("/health"):
                return 200, HealthResponse(status="ok", ocr_ready=True, model_ready=True).model_dump_json().encode("utf-8")
            if url.endswith("/ocr"):
                return 200, ocr_doc.model_dump_json().encode("utf-8")
            if url.endswith("/predict"):
                return 200, prediction.model_dump_json().encode("utf-8")
            if url.endswith("/extract"):
                return 200, ExtractionResult(document_id="remote-doc", requires_review=True).model_dump_json().encode("utf-8")
            return 404, b"{}"

        fake_client = RemoteInferenceClient(
            RemoteInferenceConfig(base_url="https://colab.test"),
            transport=fake_transport,
        )

        rc_health = cli_main(["health", "--base-url", "https://colab.test"], client=fake_client)
        assert rc_health == 0
        assert '"status": "ok"' in capsys.readouterr().out

        out_json = tmp_path / "out.json"
        rc_extract = cli_main(
            ["extract", "--base-url", "https://colab.test", "--file", str(img_path), "--output", str(out_json)],
            client=fake_client,
        )
        assert rc_extract == 0
        reloaded = ExtractionResult.model_validate_json(out_json.read_text(encoding="utf-8"))
        assert reloaded.common_fields.total_amount.raw_value == "99.50"

        rc_remote = cli_main(
            ["extract", "--base-url", "https://colab.test", "--file", str(img_path), "--mode", "remote"],
            client=fake_client,
        )
        assert rc_remote == 0
        assert '"document_id": "remote-doc"' in capsys.readouterr().out
