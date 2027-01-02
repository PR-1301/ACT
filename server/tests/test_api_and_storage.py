"""Offline unit and integration tests for Phase 4 storage and FastAPI backend."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from act.activity_classification import ActivityType
from act.api import BackendSettings, create_api_app
from act.carbon_calculation import CalculationStatus, EmissionCalculationResult
from act.emission_factors import EmissionFactor
from act.layoutlmv3.infer import DocumentPrediction, PagePrediction, WordPrediction
from act.schemas.ocr import BoundingBox, OCRDocumentResult, OCRPageResult, OCRWord
from act.scope_classification import EmissionScope
from act.storage import (
    AuditLogEntry,
    DocumentStatus,
    DuplicateRecordError,
    InMemoryCarbonStore,
    MongoCarbonStore,
    StoredDocument,
)


def _make_png_bytes(width: int = 200, height: int = 120) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    page.insert_text((20, 40), "Test Diesel Invoice")
    data = doc.tobytes()
    doc.close()
    return data


class _FakeInferenceClient:
    """Deterministic fake RemoteInferenceClient for offline API tests."""

    def __init__(self, *, fuel_qty: str = "95", fuel_unit: str = "L", invoice_no: str = "INV-101") -> None:
        self.fuel_qty = fuel_qty
        self.fuel_unit = fuel_unit
        self.invoice_no = invoice_no

    def _tokens(self) -> list[tuple[str, str, list[int]]]:
        return [
            ("Apex", "B-SUPPLIER_NAME", [10, 10, 50, 25]),
            ("Fuel", "I-SUPPLIER_NAME", [55, 10, 90, 25]),
            (self.invoice_no, "B-INVOICE_NUMBER", [10, 30, 80, 45]),
            ("01", "B-INVOICE_DATE", [10, 50, 30, 65]),
            ("Nov", "I-INVOICE_DATE", [35, 50, 65, 65]),
            ("2026", "I-INVOICE_DATE", [70, 50, 105, 65]),
            ("Diesel", "B-FUEL_TYPE", [10, 70, 60, 85]),
            (self.fuel_qty, "B-FUEL_QUANTITY", [65, 70, 95, 85]),
            (self.fuel_unit, "B-FUEL_UNIT", [100, 70, 115, 85]),
            ("9500.00", "B-TOTAL_AMOUNT", [10, 90, 70, 105]),
        ]

    def run_ocr(self, loaded_doc: Any) -> OCRDocumentResult:
        page = loaded_doc.pages[0]
        words = [
            OCRWord(
                text=text,
                bbox=BoundingBox(x0=box[0], y0=box[1], x1=box[2], y1=box[3]),
                confidence=0.98,
                line_index=idx // 3,
            )
            for idx, (text, _, box) in enumerate(self._tokens())
        ]
        return OCRDocumentResult(
            document_id=loaded_doc.document_id,
            source_filename=loaded_doc.source_filename,
            pages=[
                OCRPageResult(
                    page_number=1,
                    image_width=page.original_width,
                    image_height=page.original_height,
                    words=words,
                    ocr_engine="fake-paddleocr",
                )
            ],
        )

    def predict(self, loaded_doc: Any, ocr_document: OCRDocumentResult) -> DocumentPrediction:
        tokens = self._tokens()
        ocr_page = ocr_document.pages[0]
        word_preds = [
            WordPrediction(
                word_index=idx,
                page_number=1,
                text=word.text,
                bbox=word.bbox,
                label=tokens[idx][1],
                confidence=0.96,
                ocr_confidence=word.confidence,
            )
            for idx, word in enumerate(ocr_page.words)
        ]
        return DocumentPrediction(
            document_id=loaded_doc.document_id,
            source_filename=loaded_doc.source_filename,
            model_name="fake-layoutlmv3",
            pages=[
                PagePrediction(
                    page_number=1,
                    image_width=ocr_page.image_width,
                    image_height=ocr_page.image_height,
                    model_name="fake-layoutlmv3",
                    words=word_preds,
                )
            ],
        )


def _test_diesel_factor(factor_id: str = "TEST-DIESEL-2026") -> EmissionFactor:
    return EmissionFactor(
        factor_id=factor_id,
        activity_type=ActivityType.FUEL_COMBUSTION_DIESEL,
        factor_value=2.5,
        output_unit="kg CO2e",
        activity_unit="L",
        region="IN",
        reporting_year=2026,
        source_organization="TEST_FIXTURE_NOT_FOR_PRODUCTION",
        source_reference="UNIT-TEST-ONLY",
        methodology="Synthetic test factor for offline API verification",
    )


def _make_settings(tmp_path: Path, **overrides: Any) -> BackendSettings:
    defaults: dict[str, Any] = {
        "store_backend": "memory",
        "upload_storage_dir": tmp_path / "uploads",
        "max_upload_size_mb": 5,
        "max_pdf_pages": 5,
    }
    defaults.update(overrides)
    return BackendSettings(**defaults)


class _FakeMongoCursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = list(rows)

    def sort(self, key_or_list: Any, direction: int | None = None) -> _FakeMongoCursor:
        if isinstance(key_or_list, list):
            for key, dir_val in reversed(key_or_list):
                self._rows.sort(key=lambda r: r.get(key) or "", reverse=(dir_val < 0))
        else:
            self._rows.sort(key=lambda r: r.get(key_or_list) or "", reverse=((direction or 1) < 0))
        return self

    def skip(self, count: int) -> _FakeMongoCursor:
        self._rows = self._rows[count:]
        return self

    def limit(self, count: int) -> _FakeMongoCursor:
        self._rows = self._rows[:count]
        return self

    def __iter__(self) -> Any:
        return iter(self._rows)


class _FakeDuplicateError(Exception):
    code = 11000


class _FakeMongoCollection:
    def __init__(self, name: str) -> None:
        self.name = name
        self.indexes: list[tuple[Any, dict[str, Any]]] = []
        self.rows: list[dict[str, Any]] = []

    def create_index(self, keys: Any, **kwargs: Any) -> None:
        self.indexes.append((keys, kwargs))

    def _matches(self, row: dict[str, Any], query: dict[str, Any]) -> bool:
        for key, val in query.items():
            if isinstance(val, dict) and "$ne" in val:
                if row.get(key) == val["$ne"]:
                    return False
            elif row.get(key) != val:
                return False
        return True

    def insert_one(self, payload: dict[str, Any]) -> None:
        for unique_key in ("document_id", "factor_id", "calculation_id", "log_id"):
            if unique_key in payload and any(r.get(unique_key) == payload[unique_key] for r in self.rows):
                raise _FakeDuplicateError(f"Duplicate {unique_key}")
        stored = dict(payload)
        stored["_id"] = f"oid-{len(self.rows) + 1}"
        self.rows.append(stored)

    def insert_many(self, payloads: list[dict[str, Any]]) -> None:
        for payload in payloads:
            self.insert_one(payload)

    def find_one(self, query: dict[str, Any], sort: Any = None) -> dict[str, Any] | None:
        matches = [r for r in self.rows if self._matches(r, query)]
        if sort:
            cursor = _FakeMongoCursor(matches).sort(sort)
            matches = list(cursor)
        return dict(matches[0]) if matches else None

    def find(self, query: dict[str, Any]) -> _FakeMongoCursor:
        return _FakeMongoCursor([dict(r) for r in self.rows if self._matches(r, query)])

    def update_one(self, query: dict[str, Any], update: dict[str, Any]) -> Any:
        for row in self.rows:
            if self._matches(row, query):
                row.update(update.get("$set", {}))
                return type("Res", (), {"matched_count": 1})()
        return type("Res", (), {"matched_count": 0})()

    def replace_one(self, query: dict[str, Any], payload: dict[str, Any], upsert: bool = False) -> None:
        for idx, row in enumerate(self.rows):
            if self._matches(row, query):
                replaced = dict(payload)
                replaced["_id"] = row["_id"]
                self.rows[idx] = replaced
                return
        if upsert:
            self.insert_one(payload)

    def delete_many(self, query: dict[str, Any]) -> None:
        self.rows = [r for r in self.rows if not self._matches(r, query)]


class _FakeMongoAdmin:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def command(self, name: str) -> dict[str, int]:
        if self.should_fail:
            raise RuntimeError("mock ping failure")
        return {"ok": 1}


class _FakeMongoClient:
    def __init__(self, *, ping_fails: bool = False) -> None:
        self.admin = _FakeMongoAdmin(should_fail=ping_fails)
        self.dbs: dict[str, dict[str, _FakeMongoCollection]] = {}

    def __getitem__(self, db_name: str) -> dict[str, _FakeMongoCollection]:
        if db_name not in self.dbs:
            class _FakeDB(dict[str, _FakeMongoCollection]):
                def __getitem__(self, name: str) -> _FakeMongoCollection:
                    if name not in self:
                        self[name] = _FakeMongoCollection(name)
                    return super().__getitem__(name)

            self.dbs[db_name] = _FakeDB()
        return self.dbs[db_name]

    def close(self) -> None:
        return None


def test_in_memory_store_crud_and_constraints() -> None:
    store = InMemoryCarbonStore()
    doc1 = StoredDocument(
        document_id="doc-1",
        source_filename="a.png",
        file_type="png",
        file_size_bytes=100,
        file_sha256="abc",
        storage_path="/tmp/a.png",
        uploaded_at="2026-01-01T00:00:00+00:00",
    )
    doc2 = StoredDocument(
        document_id="doc-2",
        source_filename="b.png",
        file_type="png",
        file_size_bytes=100,
        file_sha256="def",
        storage_path="/tmp/b.png",
        status=DocumentStatus.NEEDS_REVIEW,
        uploaded_at="2026-01-02T00:00:00+00:00",
    )
    store.save_document(doc1)
    store.save_document(doc2)
    with pytest.raises(DuplicateRecordError):
        store.save_document(doc1)

    listed = store.list_documents()
    assert [d.document_id for d in listed] == ["doc-2", "doc-1"]
    assert [d.document_id for d in store.list_documents(status=DocumentStatus.NEEDS_REVIEW)] == ["doc-2"]

    factor = _test_diesel_factor()
    store.add_emission_factor(factor)
    with pytest.raises(DuplicateRecordError):
        store.add_emission_factor(factor)
    assert len(store.build_factor_registry()) == 1

    r1 = EmissionCalculationResult(
        calculation_id="c1",
        activity_id="doc-1:act-1",
        document_id="doc-1",
        activity_type=ActivityType.FUEL_COMBUSTION_DIESEL,
        scope=EmissionScope.SCOPE_1,
        status=CalculationStatus.SKIPPED_MISSING_FACTOR,
        calculated_at="2026-01-01T00:00:00+00:00",
    )
    r2 = r1.model_copy(update={"calculation_id": "c2", "status": CalculationStatus.CALCULATED, "emissions_kg_co2e": 10.0})
    store.save_emission_results("doc-1", [r1])
    store.save_emission_results("doc-1", [r2], replace_for_document=True)
    assert [r.calculation_id for r in store.list_emission_results(document_id="doc-1")] == ["c2"]

    store.append_audit_log(AuditLogEntry(document_id="doc-1", event_type="e1", timestamp="2026-01-01T00:00:00+00:00"))
    store.append_audit_log(AuditLogEntry(document_id="doc-2", event_type="e2", timestamp="2026-01-02T00:00:00+00:00"))
    assert [e.event_type for e in store.list_audit_logs(document_id="doc-1")] == ["e1"]


def test_mongo_store_indexes_serialization_and_duplicate_mapping() -> None:
    fake_client = _FakeMongoClient()
    store = MongoCarbonStore("mongodb://unused", database_name="carbon_iq_test", client=fake_client)
    assert store.ping() is True
    store.ensure_indexes()

    db = fake_client["carbon_iq_test"]
    assert ("document_id", {"unique": True}) in db["documents"].indexes
    assert ("factor_id", {"unique": True}) in db["emission_factors"].indexes
    assert ("calculation_id", {"unique": True}) in db["emission_results"].indexes
    assert any(isinstance(keys, list) for keys, _ in db["emission_factors"].indexes)

    doc = StoredDocument(
        document_id="mongo-1",
        source_filename="bill.png",
        file_type="png",
        file_size_bytes=42,
        file_sha256="hash1",
        storage_path="uploads/mongo-1.png",
    )
    store.save_document(doc)
    loaded = store.get_document("mongo-1")
    assert loaded is not None and loaded.document_id == "mongo-1"
    with pytest.raises(DuplicateRecordError):
        store.save_document(doc)

    updated = store.update_document("mongo-1", {"status": DocumentStatus.COMPLETED})
    assert updated is not None and updated.status == DocumentStatus.COMPLETED

    factor = _test_diesel_factor("MONGO-DIESEL-2026")
    store.add_emission_factor(factor)
    assert store.get_emission_factor("MONGO-DIESEL-2026") is not None
    with pytest.raises(DuplicateRecordError):
        store.add_emission_factor(factor)

    failing_store = MongoCarbonStore("mongodb://unused", client=_FakeMongoClient(ping_fails=True))
    assert failing_store.ping() is False


def test_api_end_to_end_pipeline_review_scope_and_emissions(tmp_path: Path) -> None:
    store = InMemoryCarbonStore()
    app = create_api_app(
        settings=_make_settings(tmp_path),
        store=store,
        inference_client=_FakeInferenceClient(fuel_qty="95", fuel_unit="L"),  # type: ignore[arg-type]
    )

    with TestClient(app) as client:
        # 1. Health check (empty factor registry)
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["database_ready"] is True
        assert h_data["inference_configured"] is True
        assert h_data["emission_factor_count"] == 0

        # 2. Validation failures
        assert client.post("/api/documents", files={"file": ("bad.txt", b"hello", "text/plain")}).status_code == 400
        assert client.post("/api/documents", files={"file": ("empty.png", b"", "image/png")}).status_code == 400
        assert client.get("/api/documents/does-not-exist").status_code == 404

        # 3. Upload & background processing
        upload = client.post(
            "/api/documents",
            files={"file": ("diesel_bill.png", _make_png_bytes(), "image/png")},
        )
        assert upload.status_code == 202
        doc_id = upload.json()["document_id"]

        detail = client.get(f"/api/documents/{doc_id}")
        assert detail.status_code == 200
        d_data = detail.json()
        # Diesel invoice without org ownership context MUST stay needs_review.
        assert d_data["document"]["status"] == "needs_review"
        assert d_data["has_ocr"] is True
        assert d_data["has_extraction"] is True
        assert d_data["has_classification"] is True
        assert len(d_data["audit_logs"]) >= 3

        # 4. OCR & Extraction (immutable raw output)
        ocr = client.get(f"/api/documents/{doc_id}/ocr")
        assert ocr.status_code == 200
        assert len(ocr.json()["pages"][0]["words"]) == 10

        ext = client.get(f"/api/documents/{doc_id}/extraction")
        assert ext.status_code == 200
        ext_data = ext.json()
        assert ext_data["manual_corrections"] == []
        assert ext_data["raw_extraction"]["activity_records"][0]["fields"]["fuel_quantity"]["raw_value"] == "95"

        # 5. Manual correction preserves raw_extraction unchanged
        bad_patch = client.patch(
            f"/api/documents/{doc_id}/extraction",
            json={"corrections": [{"field_path": "invalid.path", "corrected_raw_value": "10"}]},
        )
        assert bad_patch.status_code == 400

        patch = client.patch(
            f"/api/documents/{doc_id}/extraction",
            json={
                "reviewer": "reviewer-1",
                "corrections": [
                    {
                        "field_path": "activity_records[0].fields.fuel_quantity",
                        "corrected_raw_value": "100",
                        "reason": "OCR misread digit",
                    }
                ],
            },
        )
        assert patch.status_code == 200
        patched = patch.json()
        assert patched["raw_extraction"]["activity_records"][0]["fields"]["fuel_quantity"]["raw_value"] == "95"
        assert patched["validated_result"]["extraction"]["activity_records"][0]["fields"]["fuel_quantity"]["normalized_value"] == 100.0
        assert patched["manual_corrections"][0]["previous_raw_value"] == "95"
        assert patched["manual_corrections"][0]["reviewer"] == "reviewer-1"

        # 6. Classification must stay unclassified until organizational context provided
        cls_res = client.get(f"/api/documents/{doc_id}/classification")
        assert cls_res.status_code == 200
        cls_data = cls_res.json()
        assert cls_data["document_classification"]["document_type"] == "diesel_invoice"
        assert cls_data["scope_results"][0]["scope"] == "unclassified"
        activity_id = cls_data["activities"][0]["activity_id"]

        bad_scope = client.post(
            f"/api/documents/{doc_id}/scope/confirm",
            json={"activity_id": "non-existent", "context": {"asset_control": "owned_or_controlled"}},
        )
        assert bad_scope.status_code == 400

        confirmed = client.post(
            f"/api/documents/{doc_id}/scope/confirm",
            json={
                "activity_id": activity_id,
                "reviewer": "reviewer-1",
                "context": {"asset_control": "owned_or_controlled"},
            },
        )
        assert confirmed.status_code == 200
        assert confirmed.json()["scope_results"][0]["scope"] == "scope_1"
        assert client.get(f"/api/documents/{doc_id}").json()["document"]["status"] == "completed"

        # 7. Calculate with empty registry -> skipped_missing_factor (no invented numbers)
        skipped_calc = client.post(
            f"/api/documents/{doc_id}/calculate",
            json={"region": "IN", "reporting_year": 2026},
        )
        assert skipped_calc.status_code == 200
        assert skipped_calc.json()[0]["status"] == "skipped_missing_factor"
        assert skipped_calc.json()[0]["emissions_kg_co2e"] is None

        # 8. Register factor & recalculate
        factor_payload = _test_diesel_factor().model_dump()
        created_factor = client.post("/api/emission-factors", json=factor_payload)
        assert created_factor.status_code == 201
        assert client.post("/api/emission-factors", json=factor_payload).status_code == 409
        assert len(client.get("/api/emission-factors").json()) == 1

        calc = client.post(
            f"/api/documents/{doc_id}/calculate",
            json={"region": "IN", "reporting_year": 2026},
        )
        assert calc.status_code == 200
        calc_item = calc.json()[0]
        assert calc_item["status"] == "calculated"
        assert calc_item["emissions_kg_co2e"] == pytest.approx(250.0)
        assert "100 L" in calc_item["formula"]

        em_list = client.get(f"/api/documents/{doc_id}/emissions")
        assert em_list.status_code == 200
        assert len(em_list.json()) == 1

        summary = client.get("/api/reports/summary")
        assert summary.status_code == 200
        s_data = summary.json()
        assert s_data["calculated_count"] == 1
        assert s_data["skipped_count"] == 0
        assert s_data["total_kg_co2e"] == pytest.approx(250.0)
        assert s_data["by_scope_kg_co2e"] == {"scope_1": 250.0}

        # 9. PDF upload + duplicate fingerprint detection
        dup_upload = client.post(
            "/api/documents",
            files={"file": ("diesel_bill_copy.pdf", _make_pdf_bytes(), "application/pdf")},
        )
        assert dup_upload.status_code == 202
        dup_id = dup_upload.json()["document_id"]
        dup_detail = client.get(f"/api/documents/{dup_id}").json()
        assert dup_detail["document"]["page_count"] == 1
        assert dup_detail["document"]["is_potential_duplicate"] is True
        assert dup_detail["document"]["matching_document_id"] == doc_id

    # Verify zero heavy ML frameworks were imported during backend tests.
    for forbidden in ("torch", "transformers", "paddle", "paddleocr"):
        assert forbidden not in sys.modules


def test_api_handles_missing_inference_and_missing_mongodb_uri(tmp_path: Path) -> None:
    # Missing inference URL fails document cleanly without crashing background task.
    store = InMemoryCarbonStore()
    app_no_inf = create_api_app(settings=_make_settings(tmp_path), store=store, inference_client=None)
    with TestClient(app_no_inf) as client:
        res = client.post(
            "/api/documents",
            files={"file": ("bill.png", _make_png_bytes(), "image/png")},
        )
        assert res.status_code == 202
        doc_id = res.json()["document_id"]
        detail = client.get(f"/api/documents/{doc_id}").json()["document"]
        assert detail["status"] == "failed"
        assert detail["error_stage"] == "inference"
        assert "ACT_INFERENCE_BASE_URL" in detail["error_message"]

    # Missing MONGODB_URI reports database_ready=False and 503 on API routes.
    mongo_settings = BackendSettings(
        store_backend="mongo",
        mongodb_uri=None,
        upload_storage_dir=tmp_path / "mongo_uploads",
    )
    app_no_db = create_api_app(settings=mongo_settings)
    with TestClient(app_no_db) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["database_ready"] is False
        assert "MONGODB_URI" in (health.json()["database_error"] or "")
        assert client.get("/api/documents").status_code == 503
