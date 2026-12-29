"""External OCR engine integration (PaddleOCR)."""

from act.ocr.paddle_ocr import (
    OCRConfig,
    OCRError,
    PaddleOCREngine,
    load_ocr_result,
    save_ocr_result,
)

__all__ = [
    "OCRConfig",
    "OCRError",
    "PaddleOCREngine",
    "load_ocr_result",
    "save_ocr_result",
]
