"""Document loading, validation, and PDF-to-image conversion."""

from act.document_processing.loader import (
    DEFAULT_PDF_DPI,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    DocumentProcessingError,
    LoadedDocument,
    PageImage,
    load_document,
    validate_document_file,
)

__all__ = [
    "DEFAULT_PDF_DPI",
    "DocumentProcessingError",
    "LoadedDocument",
    "PageImage",
    "SUPPORTED_EXTENSIONS",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "load_document",
    "validate_document_file",
]
