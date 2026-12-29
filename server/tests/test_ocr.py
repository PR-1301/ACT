"""Offline unit tests for the PaddleOCR wrapper using a real raw fixture."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytest
from PIL import Image

from act.ocr import (
    OCRConfig,
    OCRError,
    PaddleOCREngine,
    load_ocr_result,
    save_ocr_result,
)
from act.preprocessing import PreprocessConfig
from act.schemas.ocr import OCRDocumentResult, OCRPageResult

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "paddleocr_raw_sample.json"


class _StubOCR:
    def __init__(self, response: Any = None, exc: Exception | None = None) -> None:
        self.response = response
        self.exc = exc
        self.calls: list[tuple[np.ndarray, bool]] = []

    def ocr(self, img: np.ndarray, cls: bool = True) -> Any:
        self.calls.append((img, cls))
        if self.exc is not None:
            raise self.exc
        return self.response


def _load_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


class TestOCRConfig:
    def test_defaults_are_cpu_safe(self) -> None:
        cfg = OCRConfig()
        assert cfg.lang == "en"
        assert cfg.use_angle_cls is True
        assert cfg.use_gpu is False
        assert cfg.enable_mkldnn is False
        assert cfg.min_confidence == 0.0
        assert cfg.det_limit_side_len == 960
        assert cfg.split_lines_to_words is True

    def test_validates_config_bounds(self) -> None:
        with pytest.raises(ValueError, match="lang"):
            OCRConfig(lang="  ")
        with pytest.raises(ValueError, match="min_confidence"):
            OCRConfig(min_confidence=-0.1)
        with pytest.raises(ValueError, match="min_confidence"):
            OCRConfig(min_confidence=1.1)
        with pytest.raises(ValueError, match="det_limit_side_len"):
            OCRConfig(det_limit_side_len=0)


class TestPaddleOCRInitialization:
    def test_forwards_mkldnn_drop_score_and_det_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        class _FakePaddleOCR:
            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def ocr(self, img: np.ndarray, cls: bool = True) -> Any:
                return [None]

        fake_module = types.ModuleType("paddleocr")
        fake_module.__version__ = "2.10.0-test"
        fake_module.PaddleOCR = _FakePaddleOCR  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "paddleocr", fake_module)

        cfg = OCRConfig(
            lang="en",
            use_angle_cls=False,
            enable_mkldnn=False,
            min_confidence=0.65,
            det_limit_side_len=1440,
        )
        engine = PaddleOCREngine(config=cfg)
        result = engine.extract_image(Image.new("RGB", (100, 100), color="white"))

        assert captured["enable_mkldnn"] is False
        assert captured["drop_score"] == pytest.approx(0.65)
        assert captured["det_limit_side_len"] == 1440
        assert captured["use_angle_cls"] is False
        assert captured["use_gpu"] is False
        assert result.ocr_version == "2.10.0-test"
        assert result.words == []

    def test_omits_det_limit_when_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, Any] = {}

        class _FakePaddleOCR:
            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def ocr(self, img: np.ndarray, cls: bool = True) -> Any:
                return [None]

        fake_module = types.ModuleType("paddleocr")
        fake_module.PaddleOCR = _FakePaddleOCR  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "paddleocr", fake_module)

        engine = PaddleOCREngine(config=OCRConfig(det_limit_side_len=None))
        engine.extract_image(Image.new("RGB", (50, 50), color="white"))
        assert "det_limit_side_len" not in captured


class TestPaddleOCRExtraction:
    def test_parses_real_fixture_and_splits_words(self) -> None:
        fixture = _load_fixture()
        img = Image.new("RGB", (fixture["image_width"], fixture["image_height"]), "white")
        engine = PaddleOCREngine(
            config=OCRConfig(min_confidence=0.0, split_lines_to_words=True),
            ocr_instance=_StubOCR(fixture["raw_result"]),
        )

        result = engine.extract_image(img, page_number=1)
        assert isinstance(result, OCRPageResult)
        assert result.image_width == fixture["image_width"]
        assert result.image_height == fixture["image_height"]
        assert result.word_texts[:2] == ["Bharat", "Petroleum"]
        assert "PRODUCT:PETROL" in result.word_texts
        assert "CON" in result.word_texts  # conf 0.413 retained at min_confidence=0.0

        for word in result.words:
            assert word.bbox.x1 > word.bbox.x0
            assert word.bbox.y1 > word.bbox.y0
            assert 0 <= word.bbox.x0 < word.bbox.x1 <= fixture["image_width"]
            assert 0 <= word.bbox.y0 < word.bbox.y1 <= fixture["image_height"]
            assert 0.0 <= word.confidence <= 1.0
            assert word.line_index is not None

        # Multi-word line keeps shared line_index across split tokens
        addr_words = [w for w in result.words if w.text in {"Madurai", "Tamil", "Nadu", "India"}]
        assert len({w.line_index for w in addr_words}) == 1

    def test_real_fixture_respects_min_confidence_and_line_mode(self) -> None:
        fixture = _load_fixture()
        img = Image.new("RGB", (fixture["image_width"], fixture["image_height"]), "white")
        engine = PaddleOCREngine(
            config=OCRConfig(min_confidence=0.5, split_lines_to_words=False),
            ocr_instance=_StubOCR(fixture["raw_result"]),
        )

        result = engine.extract_image(img)
        assert len(result.words) == 22  # 24 raw lines minus 0.413 and 0.470
        assert all(w.confidence >= 0.5 for w in result.words)
        assert "Ep Madurai Tamil Nadu India" in result.word_texts

    @pytest.mark.parametrize("raw_output", [None, [], [[]], [None]])
    def test_handles_empty_and_none_results(self, raw_output: Any) -> None:
        engine = PaddleOCREngine(ocr_instance=_StubOCR(raw_output))
        result = engine.extract_image(Image.new("RGB", (200, 200), "white"))
        assert result.words == []

    def test_groups_lines_before_sorting_across_grid_boundary(self) -> None:
        # Both detections sit on the same visual row straddling y=100,
        # provided out of left-to-right and top-to-bottom order.
        raw = [
            [
                [
                    [[300, 200], [400, 200], [400, 224], [300, 224]],
                    ("500.00", 0.99),
                ],
                [
                    [[220, 96], [360, 96], [360, 120], [220, 120]],
                    ("Invoice", 0.98),
                ],
                [
                    [[40, 102], [180, 102], [180, 126], [40, 126]],
                    ("Tax", 0.97),
                ],
                [
                    [[40, 202], [160, 202], [160, 226], [40, 226]],
                    ("Total", 0.99),
                ],
            ]
        ]
        engine = PaddleOCREngine(ocr_instance=_StubOCR(raw))
        result = engine.extract_image(Image.new("RGB", (500, 400), "white"))

        assert result.word_texts == ["Tax", "Invoice", "Total", "500.00"]
        assert [w.line_index for w in result.words] == [0, 0, 1, 1]

    def test_drops_degenerate_and_collapsed_boxes(self) -> None:
        raw = [
            [
                # Zero-width polygon
                [[[10, 10], [10, 10], [10, 30], [10, 30]], ("ZeroW", 0.99)],
                # Zero-height polygon
                [[[10, 20], [50, 20], [50, 20], [10, 20]], ("ZeroH", 0.99)],
                # Clamped completely past right edge -> zero width
                [[[600, 10], [700, 10], [700, 30], [600, 30]], ("Outside", 0.99)],
                # Valid box
                [[[20, 40], [120, 40], [120, 60], [20, 60]], ("Valid", 0.95)],
                # Blank text and non-finite confidence
                [[[20, 80], [120, 80], [120, 100], [20, 100]], ("   ", 0.99)],
                [[[20, 110], [120, 110], [120, 130], [20, 130]], ("NaN", float("nan"))],
                None,
            ]
        ]
        engine = PaddleOCREngine(ocr_instance=_StubOCR(raw))
        result = engine.extract_image(Image.new("RGB", (500, 400), "white"))
        assert result.word_texts == ["Valid"]

    def test_maps_boxes_back_to_original_space_after_resize(self) -> None:
        # Original 1000x2000 resized with target_max_side=1000 -> 500x1000 (0.5x).
        raw = [
            [
                [
                    [[100, 200], [300, 200], [300, 240], [100, 240]],
                    ("1250", 0.99),
                ]
            ]
        ]
        stub = _StubOCR(raw)
        engine = PaddleOCREngine(
            config=OCRConfig(preprocess_config=PreprocessConfig(target_max_side=1000)),
            ocr_instance=stub,
        )
        result = engine.extract_image(Image.new("RGB", (1000, 2000), "white"))

        assert stub.calls[0][0].shape == (1000, 500, 3)
        assert result.image_width == 1000
        assert result.image_height == 2000
        assert result.words[0].bbox.to_list() == [200, 400, 600, 480]

    def test_converts_rgb_image_to_bgr_for_paddleocr(self) -> None:
        stub = _StubOCR([None])
        engine = PaddleOCREngine(ocr_instance=stub)
        engine.extract_image(Image.new("RGB", (10, 10), color=(255, 10, 20)))
        bgr_pixel = tuple(int(v) for v in stub.calls[0][0][0, 0])
        assert bgr_pixel == (20, 10, 255)

    def test_extract_file_multipage_pdf(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "invoice.pdf"
        doc = pymupdf.open()
        for idx in range(2):
            page = doc.new_page(width=200, height=300)
            page.insert_text((20, 40), f"Page {idx + 1}")
        doc.save(pdf_path)
        doc.close()

        raw = [
            [[[[10, 10], [80, 10], [80, 30], [10, 30]], ("Hello", 0.98)]]
        ]
        engine = PaddleOCREngine(ocr_instance=_StubOCR(raw))
        result = engine.extract_file(pdf_path, document_id="doc-pdf-1", pdf_dpi=72)

        assert isinstance(result, OCRDocumentResult)
        assert result.document_id == "doc-pdf-1"
        assert result.source_filename == "invoice.pdf"
        assert [p.page_number for p in result.pages] == [1, 2]
        assert all(p.word_texts == ["Hello"] for p in result.pages)

    def test_wraps_engine_failure_and_validates_page_number(self) -> None:
        engine = PaddleOCREngine(ocr_instance=_StubOCR(exc=RuntimeError("boom")))
        with pytest.raises(OCRError, match="boom"):
            engine.extract_image(Image.new("RGB", (50, 50), "white"))
        with pytest.raises(ValueError, match="page_number"):
            engine.extract_image(Image.new("RGB", (50, 50), "white"), page_number=0)


class TestOCRPersistence:
    def test_save_and_load_page_and_document_results(self, tmp_path: Path) -> None:
        fixture = _load_fixture()
        engine = PaddleOCREngine(ocr_instance=_StubOCR(fixture["raw_result"]))
        page = engine.extract_image(
            Image.new("RGB", (fixture["image_width"], fixture["image_height"]), "white")
        )
        page_path = save_ocr_result(page, tmp_path / "nested" / "page1.json")
        loaded_page = load_ocr_result(page_path)
        assert isinstance(loaded_page, OCRPageResult)
        assert loaded_page == page

        doc = OCRDocumentResult(document_id="doc-1", source_filename="a.png", pages=[page])
        doc_path = save_ocr_result(doc, tmp_path / "doc1.json")
        loaded_doc = load_ocr_result(doc_path)
        assert isinstance(loaded_doc, OCRDocumentResult)
        assert loaded_doc == doc

        bad_path = tmp_path / "bad.json"
        bad_path.write_text('{"foo": "bar"}', encoding="utf-8")
        with pytest.raises(ValueError, match="Unrecognized"):
            load_ocr_result(bad_path)
