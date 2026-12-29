"""Document loading, validation, and PDF-to-image conversion (FR-001, FR-002)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import pymupdf
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})
SUPPORTED_EXTENSIONS = frozenset({".pdf"}) | SUPPORTED_IMAGE_EXTENSIONS
DEFAULT_PDF_DPI = 200


class DocumentProcessingError(Exception):
    """Raised when an input document cannot be validated or loaded."""


@dataclass
class PageImage:
    """Single document page image with original source dimensions."""

    page_number: int
    image: Image.Image
    original_width: int
    original_height: int
    dpi: int | None = None


@dataclass
class LoadedDocument:
    """Validated document metadata and per-page images."""

    document_id: str
    source_path: Path
    source_filename: str
    file_type: str
    pages: list[PageImage] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        """Total number of loaded pages."""
        return len(self.pages)


def validate_document_file(
    file_path: Path | str,
    *,
    max_file_size_bytes: int | None = None,
) -> Path:
    """Validate that a document path exists, is non-empty, and has a supported extension."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentProcessingError(f"Document file not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentProcessingError(
            f"Unsupported file format '{suffix or '<none>'}'. Supported formats: {supported}."
        )

    file_size = path.stat().st_size
    if file_size == 0:
        raise DocumentProcessingError(f"Document file is empty: {path}")

    if max_file_size_bytes is not None and file_size > max_file_size_bytes:
        raise DocumentProcessingError(
            f"Document file size ({file_size} bytes) exceeds limit ({max_file_size_bytes} bytes)."
        )

    return path


def _render_pdf_pages(
    path: Path,
    *,
    dpi: int,
    max_pages: int | None,
) -> list[PageImage]:
    if dpi <= 0:
        raise ValueError("dpi must be a positive integer.")

    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    try:
        pdf = pymupdf.open(path)
    except Exception as exc:
        raise DocumentProcessingError(f"Failed to open PDF '{path}': {exc}") from exc

    pages: list[PageImage] = []
    try:
        if pdf.needs_pass:
            raise DocumentProcessingError(f"PDF is password-protected: {path}")
        if pdf.page_count == 0:
            raise DocumentProcessingError(f"PDF contains no pages: {path}")
        if max_pages is not None and pdf.page_count > max_pages:
            raise DocumentProcessingError(
                f"PDF has {pdf.page_count} pages, exceeding max_pages={max_pages}."
            )

        for idx in range(pdf.page_count):
            page = pdf.load_page(idx)
            pixmap = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB, alpha=False)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            pages.append(
                PageImage(
                    page_number=idx + 1,
                    image=image,
                    original_width=pixmap.width,
                    original_height=pixmap.height,
                    dpi=dpi,
                )
            )
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError(f"Failed to render PDF '{path}': {exc}") from exc
    finally:
        pdf.close()

    return pages


def _convert_to_rgb(image: Image.Image) -> Image.Image:
    """Convert an image to RGB, compositing any alpha channel onto white."""
    has_transparency = image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if has_transparency:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def _load_image_page(path: Path) -> PageImage:
    try:
        with Image.open(path) as img:
            transposed = ImageOps.exif_transpose(img)
            rgb_image = _convert_to_rgb(transposed)
            rgb_image.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise DocumentProcessingError(f"Failed to load image '{path}': {exc}") from exc

    width, height = rgb_image.size
    return PageImage(
        page_number=1,
        image=rgb_image,
        original_width=width,
        original_height=height,
        dpi=None,
    )


def load_document(
    file_path: Path | str,
    *,
    document_id: str | None = None,
    pdf_dpi: int = DEFAULT_PDF_DPI,
    max_file_size_bytes: int | None = None,
    max_pages: int | None = None,
) -> LoadedDocument:
    """Validate and load a PDF or image document into independent RGB page images."""
    path = validate_document_file(file_path, max_file_size_bytes=max_file_size_bytes)
    suffix = path.suffix.lower()
    doc_id = document_id if document_id is not None else str(uuid4())

    if suffix == ".pdf":
        pages = _render_pdf_pages(path, dpi=pdf_dpi, max_pages=max_pages)
        file_type = "pdf"
    else:
        pages = [_load_image_page(path)]
        file_type = suffix.lstrip(".")

    return LoadedDocument(
        document_id=doc_id,
        source_path=path,
        source_filename=path.name,
        file_type=file_type,
        pages=pages,
    )
