"""Offline unit tests for the ACT single-command demo runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from act.demo import (
    DemoError,
    HISTORY_FILENAME,
    format_demo_summary,
    render_annotated_image,
    reset_used_history,
    run_demo,
    select_next_image,
)
from act.layoutlmv3.infer import DocumentPrediction, PagePrediction, WordPrediction
from act.schemas.extraction import (
    CommonInvoiceFields,
    ExtractedField,
    ExtractionResult,
    ValidationStatus,
)
from act.schemas.ocr import BoundingBox, OCRPageResult, OCRWord


class _StubOCREngine:
    def extract_document(self, loaded):
        from act.schemas.ocr import OCRDocumentResult

        page = loaded.pages[0]
        return OCRDocumentResult(
            document_id=loaded.document_id,
            source_filename=loaded.source_filename,
            pages=[
                OCRPageResult(
                    page_number=1,
                    image_width=page.original_width,
                    image_height=page.original_height,
                    words=[
                        OCRWord(
                            text="ACME",
                            bbox=BoundingBox(x0=10, y0=5, x1=90, y1=25),
                            confidence=0.98,
                            line_index=0,
                        ),
                        OCRWord(
                            text="123.45",
                            bbox=BoundingBox(x0=10, y0=40, x1=90, y1=60),
                            confidence=0.97,
                            line_index=1,
                        ),
                    ],
                )
            ],
        )


class _StubPredictor:
    def predict_document(self, pages, *, document_id, source_filename=None):
        image, ocr_page = pages[0]
        return DocumentPrediction(
            document_id=document_id,
            source_filename=source_filename,
            model_name="stub-layoutlmv3",
            pages=[
                PagePrediction(
                    page_number=1,
                    image_width=image.size[0],
                    image_height=image.size[1],
                    model_name="stub-layoutlmv3",
                    words=[
                        WordPrediction(
                            word_index=0,
                            page_number=1,
                            text="ACME",
                            bbox=ocr_page.words[0].bbox,
                            label="B-SUPPLIER_NAME",
                            confidence=0.96,
                            ocr_confidence=0.98,
                        ),
                        WordPrediction(
                            word_index=1,
                            page_number=1,
                            text="123.45",
                            bbox=ocr_page.words[1].bbox,
                            label="B-TOTAL_AMOUNT",
                            confidence=0.95,
                            ocr_confidence=0.97,
                        ),
                    ],
                )
            ],
        )


def _setup_fake_datasets(tmp_path: Path) -> tuple[Path, Path]:
    ds_root = tmp_path / "datasets"
    sroie_dir = ds_root / "SROIE2019" / "test" / "img"
    cord_dir = ds_root / "cord-1000" / "CORD" / "CORD" / "test" / "image"
    sroie_dir.mkdir(parents=True)
    cord_dir.mkdir(parents=True)

    img1 = sroie_dir / "s1.jpg"
    img2 = sroie_dir / "s2.jpg"
    img3 = cord_dir / "c1.png"
    for idx, path in enumerate((img1, img2, img3)):
        Image.new("RGB", (200, 120), color=(240 - idx * 10, 240, 240)).save(path)

    samples_path = ds_root / "processed" / "test" / "samples.jsonl"
    samples_path.parent.mkdir(parents=True)
    records = [
        {
            "document_id": "sroie2019:test:s1",
            "source_dataset": "sroie2019",
            "source_split": "test",
            "image_path": "SROIE2019/test/img/s1.jpg",
            "image_width": 200,
            "image_height": 120,
            "image_sha256": "hash-s1",
            "words": ["ACME"],
            "boxes": [[50, 50, 250, 200]],
            "pixel_boxes": [[10, 6, 50, 24]],
            "labels": ["B-SUPPLIER_NAME"],
            "metadata": {"raw_entities": {"company": "ACME"}},
        },
        {
            "document_id": "sroie2019:test:s2",
            "source_dataset": "sroie2019",
            "source_split": "test",
            "image_path": "SROIE2019/test/img/s2.jpg",
            "image_width": 200,
            "image_height": 120,
            "image_sha256": "hash-s2",
            "words": ["BETA"],
            "boxes": [[50, 50, 250, 200]],
            "pixel_boxes": [[10, 6, 50, 24]],
            "labels": ["B-SUPPLIER_NAME"],
            "metadata": {"raw_entities": {"company": "BETA"}},
        },
        {
            "document_id": "cord-1000:test:c1",
            "source_dataset": "cord-1000",
            "source_split": "test",
            "image_path": "cord-1000/CORD/CORD/test/image/c1.png",
            "image_width": 200,
            "image_height": 120,
            "image_sha256": "hash-c1",
            "words": ["10.00"],
            "boxes": [[50, 50, 250, 200]],
            "pixel_boxes": [[10, 6, 50, 24]],
            "labels": ["B-TOTAL_AMOUNT"],
            "metadata": {},
        },
    ]
    samples_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    return ds_root, samples_path


def test_selects_new_image_every_run_and_exhausts_cleanly(tmp_path: Path) -> None:
    ds_root, samples_path = _setup_fake_datasets(tmp_path)
    out_dir = tmp_path / "demo_out"

    seen: list[str] = []
    for expected_used in range(3):
        artifacts = run_demo(
            source="both",
            datasets_root=ds_root,
            test_samples_path=samples_path,
            output_dir=out_dir,
            seed=42,
            ocr_engine=_StubOCREngine(),
            predictor=_StubPredictor(),
        )
        assert artifacts.candidate.document_id not in seen
        seen.append(artifacts.candidate.document_id)
        assert artifacts.used_count == expected_used + 1
        assert artifacts.pool_size == 3
        assert artifacts.ocr_json_path.is_file()
        assert artifacts.extraction_json_path.is_file()
        assert artifacts.validation_json_path.is_file()
        assert artifacts.annotated_image_paths[0].is_file()

    assert set(seen) == {
        "sroie2019:test:s1",
        "sroie2019:test:s2",
        "cord-1000:test:c1",
    }

    with pytest.raises(DemoError, match="already been used"):
        select_next_image(
            source="both",
            datasets_root=ds_root,
            test_samples_path=samples_path,
            output_dir=out_dir,
        )

    reset_used_history(out_dir)
    candidate, used_before, pool_size = select_next_image(
        source="both",
        datasets_root=ds_root,
        test_samples_path=samples_path,
        output_dir=out_dir,
        seed=7,
    )
    assert used_before == 0
    assert pool_size == 3
    assert candidate.document_id in set(seen)


def test_source_filter_and_explicit_image_do_not_consume_history(tmp_path: Path) -> None:
    ds_root, samples_path = _setup_fake_datasets(tmp_path)
    out_dir = tmp_path / "demo_out"

    candidate, _, pool_size = select_next_image(
        source="cord",
        datasets_root=ds_root,
        test_samples_path=samples_path,
        output_dir=out_dir,
    )
    assert pool_size == 1
    assert candidate.source == "cord-1000"

    explicit = ds_root / "SROIE2019" / "test" / "img" / "s1.jpg"
    artifacts = run_demo(
        image_path=explicit,
        output_dir=out_dir,
        ocr_engine=_StubOCREngine(),
        predictor=_StubPredictor(),
    )
    assert artifacts.candidate.source == "explicit"
    assert not (out_dir / HISTORY_FILENAME).exists()
    summary = format_demo_summary(artifacts)
    assert "ACME" in summary
    assert "123.45" in summary


def test_render_annotated_image_handles_top_edge_boxes(tmp_path: Path) -> None:
    img = Image.new("RGB", (240, 100), color="white")
    ext = ExtractionResult(
        document_id="doc-ann",
        common_fields=CommonInvoiceFields(
            supplier_name=ExtractedField(
                field_name="supplier_name",
                raw_value="ACME",
                confidence=0.99,
                page_number=1,
                bbox=BoundingBox(x0=2, y0=0, x1=120, y1=18),
                validation_status=ValidationStatus.VALID,
            )
        ),
        raw_fields=[
            ExtractedField(
                field_name="supplier_name",
                raw_value="ACME",
                confidence=0.99,
                page_number=1,
                bbox=BoundingBox(x0=2, y0=0, x1=120, y1=18),
                validation_status=ValidationStatus.VALID,
            )
        ],
    )
    out_path = render_annotated_image(img, ext, tmp_path / "annotated.png")
    assert out_path.is_file()
    with Image.open(out_path) as saved:
        assert saved.size == (240, 100)
        assert saved.mode == "RGB"
        # Ensure pixels actually changed (box + label drawn)
        assert saved.getextrema() != ((255, 255), (255, 255), (255, 255))
