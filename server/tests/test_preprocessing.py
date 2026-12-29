"""Unit tests for image preprocessing and bounding-box transform tracking."""

from __future__ import annotations

import pytest
from PIL import Image

from act.preprocessing import PreprocessConfig, preprocess_image
from act.schemas.ocr import BoundingBox


class TestPreprocessConfig:
    def test_rejects_conflicting_resize_options(self) -> None:
        with pytest.raises(ValueError, match="not both"):
            PreprocessConfig(target_max_side=1024, target_size=(224, 224))

    def test_rejects_non_positive_dimensions(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            PreprocessConfig(target_max_side=0)
        with pytest.raises(ValueError, match="positive"):
            PreprocessConfig(target_size=(224, -1))


class TestPreprocessImage:
    def test_converts_grayscale_to_rgb_and_preserves_size(self) -> None:
        img = Image.new("L", (400, 600), color=180)
        result = preprocess_image(img)

        assert result.image.mode == "RGB"
        assert result.image.size == (400, 600)
        assert result.transform.scale_x == 1.0
        assert result.transform.scale_y == 1.0
        assert "convert_rgb(from=L)" in result.transform.operations

    def test_aspect_preserving_resize_and_bbox_roundtrip(self) -> None:
        img = Image.new("RGB", (1000, 2000), color="white")
        cfg = PreprocessConfig(target_max_side=1000)
        result = preprocess_image(img, cfg)

        assert result.image.size == (500, 1000)
        assert result.transform.scale_x == pytest.approx(0.5)
        assert result.transform.scale_y == pytest.approx(0.5)
        assert "resize(500x1000)" in result.transform.operations

        original_box = BoundingBox(x0=200, y0=400, x1=600, y1=800)
        scaled = result.transform.transform_bbox(original_box)
        assert scaled.to_list() == [100, 200, 300, 400]

        restored = result.transform.transform_bbox(scaled, inverse=True)
        assert restored.to_list() == [200, 400, 600, 800]

    def test_does_not_upscale_when_within_max_side(self) -> None:
        img = Image.new("RGB", (300, 400), color="white")
        result = preprocess_image(img, PreprocessConfig(target_max_side=1024))
        assert result.image.size == (300, 400)
        assert result.transform.operations == ()

    def test_exact_target_size_for_model_input(self) -> None:
        img = Image.new("RGB", (896, 448), color="white")
        result = preprocess_image(img, PreprocessConfig(target_size=(224, 224)))

        assert result.image.size == (224, 224)
        assert result.transform.scale_x == pytest.approx(0.25)
        assert result.transform.scale_y == pytest.approx(0.5)

        box = BoundingBox(x0=400, y0=200, x1=800, y1=400)
        assert result.transform.transform_bbox(box).to_list() == [100, 100, 200, 200]

    def test_denoise_and_contrast_enhancement_preserve_dimensions(self) -> None:
        img = Image.new("RGB", (128, 128), color=(120, 130, 140))
        cfg = PreprocessConfig(denoise=True, enhance_contrast=True)
        result = preprocess_image(img, cfg)

        assert result.image.mode == "RGB"
        assert result.image.size == (128, 128)
        assert "denoise" in result.transform.operations
        assert "enhance_contrast" in result.transform.operations

    def test_transform_bbox_clamps_to_image_bounds(self) -> None:
        img = Image.new("RGB", (100, 100), color="white")
        result = preprocess_image(img, PreprocessConfig(target_size=(50, 50)))
        out_of_bounds = BoundingBox(x0=80, y0=80, x1=150, y1=150)
        clamped = result.transform.transform_bbox(out_of_bounds)
        assert clamped.to_list() == [40, 40, 50, 50]

    def test_transparent_rgba_composites_onto_white(self) -> None:
        img = Image.new("RGBA", (20, 20), color=(0, 0, 0, 0))
        result = preprocess_image(img)
        assert result.image.mode == "RGB"
        assert result.image.getpixel((10, 10)) == (255, 255, 255)
        assert "convert_rgb(from=RGBA)" in result.transform.operations

    def test_palette_transparency_composites_onto_white(self) -> None:
        img = Image.new("P", (20, 20), color=0)
        img.info["transparency"] = 0
        result = preprocess_image(img)
        assert result.image.mode == "RGB"
        assert result.image.getpixel((10, 10)) == (255, 255, 255)
        assert "convert_rgb(from=P)" in result.transform.operations
