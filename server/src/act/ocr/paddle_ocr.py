"""PaddleOCR wrapper producing standardized ACT OCR schemas (FR-003)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from act.document_processing import (
    DEFAULT_PDF_DPI,
    LoadedDocument,
    PageImage,
    load_document,
)
from act.preprocessing import PreprocessConfig, TransformMetadata, preprocess_image
from act.schemas.ocr import BoundingBox, OCRDocumentResult, OCRPageResult, OCRWord

_WORD_PATTERN = re.compile(r"\S+")


class OCRError(Exception):
    """Raised when PaddleOCR initialization or inference fails."""


@dataclass(frozen=True)
class OCRConfig:
    """Configuration for ``PaddleOCREngine``.

    Defaults are CPU-safe (``use_gpu=False``, ``enable_mkldnn=False``) so the
    module runs reliably on both GPU and non-GPU laptops.
    """

    lang: str = "en"
    use_angle_cls: bool = True
    use_gpu: bool = False
    enable_mkldnn: bool = False
    min_confidence: float = 0.0
    det_limit_side_len: int | None = 960
    split_lines_to_words: bool = True
    show_log: bool = False
    preprocess_config: PreprocessConfig | None = None

    def __post_init__(self) -> None:
        if not self.lang or not self.lang.strip():
            raise ValueError("lang must be a non-empty string.")
        if not (0.0 <= self.min_confidence <= 1.0):
            raise ValueError("min_confidence must be between 0.0 and 1.0.")
        if self.det_limit_side_len is not None and self.det_limit_side_len <= 0:
            raise ValueError("det_limit_side_len must be a positive integer or None.")


@dataclass(frozen=True)
class _RawDetection:
    """Intermediate detection in processed-image pixel space."""

    text: str
    bbox: BoundingBox
    confidence: float

    @property
    def height(self) -> int:
        return self.bbox.y1 - self.bbox.y0

    @property
    def y_center(self) -> float:
        return (self.bbox.y0 + self.bbox.y1) / 2.0


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _is_degenerate(bbox: BoundingBox) -> bool:
    """Return True if a bounding box has zero width or zero height."""
    return bbox.x1 <= bbox.x0 or bbox.y1 <= bbox.y0


def _polygon_to_bbox(
    polygon: Sequence[Sequence[float]],
    image_width: int,
    image_height: int,
) -> BoundingBox | None:
    """Convert a 4-point (or N-point) OCR polygon to a clamped axis-aligned box."""
    if not polygon:
        return None
    xs = [float(point[0]) for point in polygon]
    ys = [float(point[1]) for point in polygon]
    if not all(math.isfinite(val) for val in (*xs, *ys)):
        return None

    x0 = _clamp(round(min(xs)), 0, image_width)
    y0 = _clamp(round(min(ys)), 0, image_height)
    x1 = _clamp(round(max(xs)), x0, image_width)
    y1 = _clamp(round(max(ys)), y0, image_height)

    bbox = BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)
    if _is_degenerate(bbox):
        return None
    return bbox


def _parse_raw_detections(
    raw_result: Any,
    *,
    image_width: int,
    image_height: int,
    min_confidence: float,
) -> list[_RawDetection]:
    """Parse PaddleOCR's nested output, handling None, [None], and empty pages."""
    if not raw_result:
        return []

    page_items = raw_result[0]
    if not page_items:
        return []

    detections: list[_RawDetection] = []
    for entry in page_items:
        if entry is None or len(entry) != 2:
            continue
        polygon, rec = entry
        if polygon is None or rec is None or len(rec) != 2:
            continue

        raw_text, raw_conf = rec
        if not isinstance(raw_text, str):
            continue
        text = raw_text.strip()
        if not text:
            continue

        try:
            confidence = float(raw_conf)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(confidence):
            continue
        confidence = max(0.0, min(1.0, confidence))
        if confidence < min_confidence:
            continue

        bbox = _polygon_to_bbox(polygon, image_width, image_height)
        if bbox is None:
            continue

        detections.append(_RawDetection(text=text, bbox=bbox, confidence=confidence))

    return detections


def _group_and_sort_lines(detections: list[_RawDetection]) -> list[list[_RawDetection]]:
    """Group detections into visual text lines before sorting into reading order.

    Grouping uses vertical overlap and center proximity against each existing
    line cluster's running average so boxes straddling fixed grid boundaries
    remain on the same line. Lines are then sorted top-to-bottom and tokens
    within each line left-to-right.
    """
    if not detections:
        return []

    # Process detections roughly top-to-bottom (left-to-right on ties).
    ordered = sorted(detections, key=lambda d: (d.y_center, d.bbox.x0))

    lines: list[list[_RawDetection]] = []
    line_stats: list[tuple[float, float, float, float]] = []
    # Each stat tuple: (mean_y0, mean_y1, mean_cy, mean_height)

    for det in ordered:
        best_idx: int | None = None
        best_dist = float("inf")

        for idx, (mean_y0, mean_y1, mean_cy, mean_h) in enumerate(line_stats):
            overlap = min(det.bbox.y1, mean_y1) - max(det.bbox.y0, mean_y0)
            min_h = min(float(det.height), mean_h)
            if min_h <= 0:
                continue
            center_dist = abs(det.y_center - mean_cy)
            if (overlap / min_h >= 0.4 or center_dist <= 0.5 * min_h) and center_dist < best_dist:
                best_idx = idx
                best_dist = center_dist

        if best_idx is None:
            lines.append([det])
            line_stats.append(
                (float(det.bbox.y0), float(det.bbox.y1), det.y_center, float(det.height))
            )
        else:
            line = lines[best_idx]
            line.append(det)
            count = len(line)
            mean_y0 = sum(item.bbox.y0 for item in line) / count
            mean_y1 = sum(item.bbox.y1 for item in line) / count
            mean_cy = sum(item.y_center for item in line) / count
            mean_h = sum(item.height for item in line) / count
            line_stats[best_idx] = (mean_y0, mean_y1, mean_cy, mean_h)

    # Sort each line left-to-right, then lines top-to-bottom (tie-break by left edge).
    for line in lines:
        line.sort(key=lambda d: (d.bbox.x0, d.bbox.y0))
    lines.sort(
        key=lambda line: (
            sum(item.y_center for item in line) / len(line),
            line[0].bbox.x0,
        )
    )
    return lines


def _split_detection_to_words(
    detection: _RawDetection,
    *,
    split_lines_to_words: bool,
) -> list[tuple[str, BoundingBox, float]]:
    """Split a line-level detection into word-level tokens with proportional boxes."""
    if not split_lines_to_words:
        return [(detection.text, detection.bbox, detection.confidence)]

    matches = list(_WORD_PATTERN.finditer(detection.text))
    if not matches:
        return []
    if len(matches) == 1:
        return [(matches[0].group(0), detection.bbox, detection.confidence)]

    total_len = len(detection.text)
    box = detection.bbox
    width = box.x1 - box.x0

    words: list[tuple[str, BoundingBox, float]] = []
    for match in matches:
        wx0 = _clamp(round(box.x0 + width * (match.start() / total_len)), box.x0, box.x1)
        wx1 = _clamp(round(box.x0 + width * (match.end() / total_len)), wx0, box.x1)
        word_box = BoundingBox(x0=wx0, y0=box.y0, x1=wx1, y1=box.y1)
        if _is_degenerate(word_box):
            continue
        words.append((match.group(0), word_box, detection.confidence))
    return words


def _build_page_words(
    raw_result: Any,
    *,
    transform: TransformMetadata,
    min_confidence: float,
    split_lines_to_words: bool,
) -> list[OCRWord]:
    """Convert raw PaddleOCR output into sorted, non-degenerate original-space words."""
    detections = _parse_raw_detections(
        raw_result,
        image_width=transform.processed_width,
        image_height=transform.processed_height,
        min_confidence=min_confidence,
    )
    grouped_lines = _group_and_sort_lines(detections)

    words: list[OCRWord] = []
    line_index = 0
    for line in grouped_lines:
        line_emitted = False
        for det in line:
            for token_text, proc_box, confidence in _split_detection_to_words(
                det,
                split_lines_to_words=split_lines_to_words,
            ):
                orig_box = transform.transform_bbox(proc_box, inverse=True)
                if _is_degenerate(orig_box):
                    continue
                words.append(
                    OCRWord(
                        text=token_text,
                        bbox=orig_box,
                        confidence=confidence,
                        line_index=line_index,
                    )
                )
                line_emitted = True
        if line_emitted:
            line_index += 1

    return words


class PaddleOCREngine:
    """Lazy-initialized wrapper around PaddleOCR emitting ACT OCR schemas."""

    def __init__(
        self,
        config: OCRConfig | None = None,
        *,
        ocr_instance: Any | None = None,
    ) -> None:
        self.config = config if config is not None else OCRConfig()
        self._ocr = ocr_instance
        self._ocr_version: str | None = None

    def _get_engine(self) -> Any:
        if self._ocr is not None:
            return self._ocr

        try:
            import paddleocr
            from paddleocr import PaddleOCR

            self._ocr_version = getattr(paddleocr, "__version__", None)
            kwargs: dict[str, Any] = {
                "lang": self.config.lang,
                "use_angle_cls": self.config.use_angle_cls,
                "use_gpu": self.config.use_gpu,
                "enable_mkldnn": self.config.enable_mkldnn,
                "drop_score": self.config.min_confidence,
                "show_log": self.config.show_log,
            }
            if self.config.det_limit_side_len is not None:
                kwargs["det_limit_side_len"] = self.config.det_limit_side_len

            self._ocr = PaddleOCR(**kwargs)
        except Exception as exc:
            raise OCRError(f"Failed to initialize PaddleOCR: {exc}") from exc

        return self._ocr

    def extract_image(
        self,
        image: Image.Image,
        *,
        page_number: int = 1,
        preprocess_config: PreprocessConfig | None = None,
    ) -> OCRPageResult:
        """Run OCR on a single PIL image and return coordinates in original pixel space."""
        if page_number < 1:
            raise ValueError("page_number must be >= 1.")

        active_preprocess = (
            preprocess_config
            if preprocess_config is not None
            else self.config.preprocess_config
        )
        preprocessed = preprocess_image(image, active_preprocess)
        # Convert RGB PIL image to contiguous BGR numpy array expected by PaddleOCR.
        bgr_array = np.asarray(preprocessed.image)[:, :, ::-1].copy()

        engine = self._get_engine()
        try:
            raw_result = engine.ocr(bgr_array, cls=self.config.use_angle_cls)
        except Exception as exc:
            raise OCRError(f"PaddleOCR inference failed on page {page_number}: {exc}") from exc

        words = _build_page_words(
            raw_result,
            transform=preprocessed.transform,
            min_confidence=self.config.min_confidence,
            split_lines_to_words=self.config.split_lines_to_words,
        )

        return OCRPageResult(
            page_number=page_number,
            image_width=preprocessed.transform.original_width,
            image_height=preprocessed.transform.original_height,
            words=words,
            ocr_engine="paddleocr",
            ocr_version=self._ocr_version,
        )

    def extract_page(
        self,
        page: PageImage,
        *,
        preprocess_config: PreprocessConfig | None = None,
    ) -> OCRPageResult:
        """Run OCR on a ``PageImage`` from ``act.document_processing``."""
        return self.extract_image(
            page.image,
            page_number=page.page_number,
            preprocess_config=preprocess_config,
        )

    def extract_document(
        self,
        document: LoadedDocument,
        *,
        preprocess_config: PreprocessConfig | None = None,
    ) -> OCRDocumentResult:
        """Run OCR across all pages of a ``LoadedDocument`` independently."""
        pages = [
            self.extract_page(page, preprocess_config=preprocess_config)
            for page in document.pages
        ]
        return OCRDocumentResult(
            document_id=document.document_id,
            source_filename=document.source_filename,
            pages=pages,
        )

    def extract_file(
        self,
        file_path: Path | str,
        *,
        document_id: str | None = None,
        pdf_dpi: int = DEFAULT_PDF_DPI,
        max_file_size_bytes: int | None = None,
        max_pages: int | None = None,
        preprocess_config: PreprocessConfig | None = None,
    ) -> OCRDocumentResult:
        """Load a PDF or image file and run OCR across all pages."""
        document = load_document(
            file_path,
            document_id=document_id,
            pdf_dpi=pdf_dpi,
            max_file_size_bytes=max_file_size_bytes,
            max_pages=max_pages,
        )
        return self.extract_document(document, preprocess_config=preprocess_config)


def save_ocr_result(
    result: OCRPageResult | OCRDocumentResult,
    path: Path | str,
) -> Path:
    """Persist an OCR page or document result as UTF-8 JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def load_ocr_result(path: Path | str) -> OCRPageResult | OCRDocumentResult:
    """Load a persisted ``OCRPageResult`` or ``OCRDocumentResult`` from JSON."""
    input_path = Path(path)
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "pages" in payload:
        return OCRDocumentResult.model_validate(payload)
    if isinstance(payload, dict) and "page_number" in payload:
        return OCRPageResult.model_validate(payload)
    raise ValueError(f"Unrecognized OCR result JSON structure in '{input_path}'.")
