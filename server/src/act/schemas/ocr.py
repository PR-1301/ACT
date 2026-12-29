"""Standardized Pydantic schemas for OCR output."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box in [x0, y0, x1, y1] format."""

    x0: int = Field(ge=0, description="Left x-coordinate in pixels.")
    y0: int = Field(ge=0, description="Top y-coordinate in pixels.")
    x1: int = Field(ge=0, description="Right x-coordinate in pixels.")
    y1: int = Field(ge=0, description="Bottom y-coordinate in pixels.")

    @model_validator(mode="after")
    def _validate_order(self) -> BoundingBox:
        if self.x1 < self.x0:
            raise ValueError(f"x1 ({self.x1}) must be >= x0 ({self.x0}).")
        if self.y1 < self.y0:
            raise ValueError(f"y1 ({self.y1}) must be >= y0 ({self.y0}).")
        return self

    def to_list(self) -> list[int]:
        """Return coordinates as [x0, y0, x1, y1]."""
        return [self.x0, self.y0, self.x1, self.y1]

    def normalize_to_1000(self, image_width: int, image_height: int) -> list[int]:
        """Normalize box coordinates to LayoutLMv3's [0, 1000] integer range."""
        if image_width <= 0 or image_height <= 0:
            raise ValueError("image_width and image_height must be positive integers.")
        return [
            _clamp(int(1000 * (self.x0 / image_width)), 0, 1000),
            _clamp(int(1000 * (self.y0 / image_height)), 0, 1000),
            _clamp(int(1000 * (self.x1 / image_width)), 0, 1000),
            _clamp(int(1000 * (self.y1 / image_height)), 0, 1000),
        ]


class OCRWord(BaseModel):
    """Single word-level OCR token with bounding box and confidence."""

    text: str = Field(min_length=1, description="Recognized token text.")
    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0, description="OCR recognition confidence.")
    line_index: int | None = Field(default=None, ge=0, description="Optional OCR line index.")

    @field_validator("text")
    @classmethod
    def _reject_whitespace_only(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("OCR word text must not be empty or whitespace-only.")
        return value


class OCRPageResult(BaseModel):
    """Standardized OCR output for a single document page."""

    page_number: int = Field(ge=1, description="1-indexed page number.")
    image_width: int = Field(gt=0, description="Page image width in pixels.")
    image_height: int = Field(gt=0, description="Page image height in pixels.")
    words: list[OCRWord] = Field(default_factory=list)
    ocr_engine: str = Field(default="paddleocr", min_length=1)
    ocr_version: str | None = None

    @property
    def word_texts(self) -> list[str]:
        """Return ordered word texts for LayoutLMv3 input."""
        return [word.text for word in self.words]

    @property
    def boxes(self) -> list[list[int]]:
        """Return pixel-space [x0, y0, x1, y1] boxes."""
        return [word.bbox.to_list() for word in self.words]

    @property
    def normalized_boxes(self) -> list[list[int]]:
        """Return [0, 1000]-normalized boxes for LayoutLMv3Processor."""
        return [
            word.bbox.normalize_to_1000(self.image_width, self.image_height)
            for word in self.words
        ]


class OCRDocumentResult(BaseModel):
    """OCR output container across all pages of a document."""

    document_id: str = Field(min_length=1)
    source_filename: str | None = None
    pages: list[OCRPageResult] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_pages(self) -> OCRDocumentResult:
        page_numbers = [page.page_number for page in self.pages]
        if len(page_numbers) != len(set(page_numbers)):
            raise ValueError("page_number values must be unique within a document.")
        return self
