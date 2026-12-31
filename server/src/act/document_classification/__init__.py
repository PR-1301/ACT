"""Document category classification decoupled from Scope assignment."""

from act.document_classification.classifier import (
    DocumentCategory,
    DocumentClassificationResult,
    classify_document,
)

__all__ = [
    "DocumentCategory",
    "DocumentClassificationResult",
    "classify_document",
]
