"""Unit tests for document validation, image loading, and PDF rendering."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from act.document_processing import (
    DocumentProcessingError,
    load_document,
    validate_document_file,
)


def _create_sample_pdf(path: Path, page_count: int = 2) -> Path:
    doc = pymupdf.open()
    for idx in range(page_count):
        page = doc.new_page(width=400, height=600)
        page.insert_text((50, 80), f"Invoice Page {idx + 1}")
    doc.save(path)
    doc.close()
    return path


class TestValidateDocumentFile:
    def test_accepts_supported_extensions(self, tmp_path: Path) -> None:
        png = tmp_path / "invoice.png"
        Image.new("RGB", (20, 20), color="white").save(png)
        assert validate_document_file(png) == png

        pdf = _create_sample_pdf(tmp_path / "invoice.pdf", page_count=1)
        assert validate_document_file(pdf) == pdf

    def test_rejects_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(DocumentProcessingError, match="not found"):
            validate_document_file(tmp_path / "missing.pdf")

    def test_rejects_unsupported_extension(self, tmp_path: Path) -> None:
        txt = tmp_path / "notes.txt"
        txt.write_text("hello", encoding="utf-8")
        with pytest.raises(DocumentProcessingError, match="Unsupported file format"):
            validate_document_file(txt)

    def test_rejects_empty_file(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.png"
        empty.write_bytes(b"")
        with pytest.raises(DocumentProcessingError, match="empty"):
            validate_document_file(empty)

    def test_rejects_file_exceeding_max_size(self, tmp_path: Path) -> None:
        png = tmp_path / "big.png"
        Image.new("RGB", (200, 200), color="blue").save(png)
        with pytest.raises(DocumentProcessingError, match="exceeds limit"):
            validate_document_file(png, max_file_size_bytes=10)


class TestLoadDocument:
    def test_loads_png_and_converts_rgba_to_rgb(self, tmp_path: Path) -> None:
        path = tmp_path / "receipt.png"
        Image.new("RGBA", (120, 80), color=(255, 0, 0, 128)).save(path)

        doc = load_document(path)
        assert doc.document_id
        assert doc.file_type == "png"
        assert doc.source_filename == "receipt.png"
        assert doc.page_count == 1
        page = doc.pages[0]
        assert page.page_number == 1
        assert page.image.mode == "RGB"
        assert (page.original_width, page.original_height) == (120, 80)
        assert page.dpi is None

    def test_loads_jpg_with_custom_document_id(self, tmp_path: Path) -> None:
        path = tmp_path / "fuel.jpg"
        Image.new("L", (60, 100), color=200).save(path)

        doc = load_document(path, document_id="doc-fuel-1")
        assert doc.document_id == "doc-fuel-1"
        assert doc.file_type == "jpg"
        assert doc.pages[0].image.mode == "RGB"

    def test_loads_multipage_pdf_independently(self, tmp_path: Path) -> None:
        path = _create_sample_pdf(tmp_path / "electricity.pdf", page_count=3)

        doc = load_document(path, pdf_dpi=144)
        assert doc.file_type == "pdf"
        assert doc.page_count == 3
        assert [p.page_number for p in doc.pages] == [1, 2, 3]
        for page in doc.pages:
            assert page.image.mode == "RGB"
            assert page.dpi == 144
            # 400x600 pt at 144 dpi (2x zoom) -> 800x1200 px
            assert page.original_width == 800
            assert page.original_height == 1200

    def test_rejects_pdf_exceeding_max_pages(self, tmp_path: Path) -> None:
        path = _create_sample_pdf(tmp_path / "long.pdf", page_count=3)
        with pytest.raises(DocumentProcessingError, match="max_pages=2"):
            load_document(path, max_pages=2)

    def test_rejects_corrupted_pdf(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.pdf"
        path.write_bytes(b"not a real pdf")
        with pytest.raises(DocumentProcessingError, match="Failed to open PDF"):
            load_document(path)

    def test_rejects_corrupted_image(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.png"
        path.write_bytes(b"not a real image")
        with pytest.raises(DocumentProcessingError, match="Failed to load image"):
            load_document(path)

    def test_generates_unique_document_ids(self, tmp_path: Path) -> None:
        path = tmp_path / "doc.png"
        Image.new("RGB", (10, 10), color="white").save(path)
        assert load_document(path).document_id != load_document(path).document_id

    def test_transparent_rgba_composites_onto_white(self, tmp_path: Path) -> None:
        path = tmp_path / "transparent.png"
        Image.new("RGBA", (20, 20), color=(0, 0, 0, 0)).save(path)

        doc = load_document(path)
        pixel = doc.pages[0].image.getpixel((10, 10))
        assert pixel == (255, 255, 255)

    def test_rejects_password_protected_pdf(self, tmp_path: Path) -> None:
        path = tmp_path / "encrypted.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=200, height=200)
        page.insert_text((20, 40), "Secret")
        doc.save(
            path,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="user123",
            owner_pw="owner123",
        )
        doc.close()

        with pytest.raises(DocumentProcessingError, match="password-protected"):
            load_document(path)

    def test_wraps_decompression_bomb_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "bomb.png"
        Image.new("RGB", (10, 10), color="white").save(path)

        def _raise_bomb(_path: Path) -> Image.Image:
            raise Image.DecompressionBombError("Image size exceeds limit")

        monkeypatch.setattr(Image, "open", _raise_bomb)
        with pytest.raises(DocumentProcessingError, match="Failed to load image"):
            load_document(path)
