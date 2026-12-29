"""Image preprocessing with consistent bounding-box transform tracking."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from act.schemas.ocr import BoundingBox


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


@dataclass(frozen=True)
class PreprocessConfig:
    """Optional preprocessing operations applied to page images.

    Provide at most one of ``target_max_side`` (aspect-ratio preserving) or
    ``target_size`` (exact ``(width, height)``).
    """

    target_max_side: int | None = None
    target_size: tuple[int, int] | None = None
    denoise: bool = False
    enhance_contrast: bool = False

    def __post_init__(self) -> None:
        if self.target_max_side is not None and self.target_size is not None:
            raise ValueError("Specify either target_max_side or target_size, not both.")
        if self.target_max_side is not None and self.target_max_side <= 0:
            raise ValueError("target_max_side must be a positive integer.")
        if self.target_size is not None:
            width, height = self.target_size
            if width <= 0 or height <= 0:
                raise ValueError("target_size dimensions must be positive integers.")


@dataclass(frozen=True)
class TransformMetadata:
    """Tracks image dimension scaling so bounding boxes stay aligned."""

    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    scale_x: float
    scale_y: float
    operations: tuple[str, ...] = field(default_factory=tuple)

    def transform_bbox(self, bbox: BoundingBox, *, inverse: bool = False) -> BoundingBox:
        """Transform a bounding box between original and processed pixel spaces.

        When ``inverse=False``, maps from original image coordinates to processed
        image coordinates. When ``inverse=True``, maps back to original coordinates.
        """
        if inverse:
            sx = 1.0 / self.scale_x
            sy = 1.0 / self.scale_y
            max_w = self.original_width
            max_h = self.original_height
        else:
            sx = self.scale_x
            sy = self.scale_y
            max_w = self.processed_width
            max_h = self.processed_height

        x0 = _clamp(round(bbox.x0 * sx), 0, max_w)
        y0 = _clamp(round(bbox.y0 * sy), 0, max_h)
        x1 = _clamp(round(bbox.x1 * sx), x0, max_w)
        y1 = _clamp(round(bbox.y1 * sy), y0, max_h)
        return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


@dataclass
class PreprocessedImage:
    """Preprocessed RGB image paired with its coordinate transform metadata."""

    image: Image.Image
    transform: TransformMetadata


def _apply_denoise(rgb_array: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    denoised = cv2.fastNlMeansDenoisingColored(bgr, None, 5, 5, 7, 21)
    return cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)


def _apply_contrast_enhancement(rgb_array: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def _compute_resize_target(
    width: int,
    height: int,
    config: PreprocessConfig,
) -> tuple[int, int] | None:
    if config.target_size is not None:
        return config.target_size
    if config.target_max_side is not None:
        max_side = max(width, height)
        if max_side <= config.target_max_side:
            return None
        scale = config.target_max_side / max_side
        return max(1, round(width * scale)), max(1, round(height * scale))
    return None


def preprocess_image(
    image: Image.Image,
    config: PreprocessConfig | None = None,
) -> PreprocessedImage:
    """Preprocess a page image while recording exact bbox transform metadata."""
    cfg = config if config is not None else PreprocessConfig()
    operations: list[str] = []

    original_width, original_height = image.size
    if original_width <= 0 or original_height <= 0:
        raise ValueError("Image dimensions must be positive.")

    if image.mode != "RGB":
        has_transparency = image.mode in ("RGBA", "LA", "PA") or (
            image.mode == "P" and "transparency" in image.info
        )
        if has_transparency:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            processed = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            processed = image.convert("RGB")
        operations.append(f"convert_rgb(from={image.mode})")
    else:
        processed = image.copy()

    if cfg.denoise or cfg.enhance_contrast:
        rgb_array = np.array(processed)
        if cfg.denoise:
            rgb_array = _apply_denoise(rgb_array)
            operations.append("denoise")
        if cfg.enhance_contrast:
            rgb_array = _apply_contrast_enhancement(rgb_array)
            operations.append("enhance_contrast")
        processed = Image.fromarray(rgb_array, mode="RGB")

    target = _compute_resize_target(original_width, original_height, cfg)
    if target is not None and target != (original_width, original_height):
        processed = processed.resize(target, resample=Image.Resampling.LANCZOS)
        operations.append(f"resize({target[0]}x{target[1]})")

    processed_width, processed_height = processed.size
    transform = TransformMetadata(
        original_width=original_width,
        original_height=original_height,
        processed_width=processed_width,
        processed_height=processed_height,
        scale_x=processed_width / original_width,
        scale_y=processed_height / original_height,
        operations=tuple(operations),
    )
    return PreprocessedImage(image=processed, transform=transform)
