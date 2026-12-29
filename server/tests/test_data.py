"""Unit tests for ACT dataset schemas, converters, splitting, and BIO alignment."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from act.data import (
    ACTLayoutLMv3Dataset,
    CORD_TO_ACT_ENTITY,
    LeakageError,
    SROIE_TO_ACT_ENTITY,
    TrainingSample,
    align_labels_with_word_ids,
    check_no_leakage,
    compute_dataset_stats,
    convert_cord_dataset,
    convert_sroie_dataset,
    deduplicate_samples,
    encode_sample_windows,
    find_cord_root,
    find_sroie_root,
    load_samples_jsonl,
    sanitize_presplit_datasets,
    save_samples_jsonl,
    split_samples,
    validate_bio_sequence,
)
from act.data.prepare import prepare_processed_datasets
from act.schemas.labels import load_label_schema


def _make_sample(
    doc_id: str,
    *,
    sha256: str | None = None,
    words: list[str] | None = None,
    labels: list[str] | None = None,
    source_dataset: str = "sroie2019",
) -> TrainingSample:
    w = words if words is not None else ["TOTAL", "9.00"]
    lbl = labels if labels is not None else ["O", "B-TOTAL_AMOUNT"]
    boxes = [[10 * i, 10, 10 * i + 9, 20] for i in range(len(w))]
    return TrainingSample(
        document_id=doc_id,
        source_dataset=source_dataset,
        source_split="train",
        image_path=f"{doc_id}.jpg",
        image_width=100,
        image_height=100,
        image_sha256=sha256,
        words=w,
        boxes=boxes,
        labels=lbl,
    )


def _create_synthetic_sroie(root: Path) -> Path:
    for split, items in (
        (
            "train",
            [
                (
                    "doc1",
                    (255, 0, 0),
                    "\n".join(
                        [
                            "10,10,200,10,200,30,10,30,ACME FUEL SDN BHD",
                            "10,40,300,40,300,60,10,60,NO. 12, JALAN MAJU, 81100",
                            "10,70,150,70,150,90,10,90,DATE: 25/12/2026",
                            "10,100,120,100,120,120,10,120,ITEM 9.00",
                            "10,150,150,150,150,170,10,170,TOTAL RM9.00",
                        ]
                    ),
                    {
                        "company": "ACME FUEL SDN BHD",
                        "address": "NO. 12, JALAN MAJU, 81100",
                        "date": "25/12/2026",
                        "total": "9.00",
                    },
                ),
                (
                    "doc2",
                    (0, 255, 0),
                    "\n".join(
                        [
                            "10,10,200,10,200,30,10,30,BETA POWER CO",
                            "10,150,150,150,150,170,10,170,TOTAL 42.50",
                        ]
                    ),
                    {
                        "company": "BETA POWER CO",
                        "address": "MISSING ADDRESS TEXT",
                        "date": "01/01/2026",
                        "total": "42.50",
                    },
                ),
            ],
        ),
        (
            "test",
            [
                (
                    "doc_dup",
                    (255, 0, 0),  # Intentional SHA-256 duplicate of train doc1
                    "10,10,200,10,200,30,10,30,ACME FUEL SDN BHD\n10,150,150,150,150,170,10,170,TOTAL 9.00",
                    {"company": "ACME FUEL SDN BHD", "total": "9.00"},
                )
            ],
        ),
    ):
        (root / split / "img").mkdir(parents=True, exist_ok=True)
        (root / split / "box").mkdir(parents=True, exist_ok=True)
        (root / split / "entities").mkdir(parents=True, exist_ok=True)
        for stem, color, box_text, entities in items:
            Image.new("RGB", (400, 300), color=color).save(root / split / "img" / f"{stem}.jpg")
            (root / split / "box" / f"{stem}.txt").write_text(box_text, encoding="utf-8")
            (root / split / "entities" / f"{stem}.txt").write_text(
                json.dumps(entities), encoding="utf-8"
            )
    return root


def _create_synthetic_cord(root: Path) -> Path:
    # Mimic nested CORD/CORD/ layout produced by kagglehub extraction.
    inner = root / "CORD" / "CORD"
    for split in ("train", "dev", "test"):
        (inner / split / "image").mkdir(parents=True, exist_ok=True)
        (inner / split / "json").mkdir(parents=True, exist_ok=True)
        color = {"train": (10, 20, 30), "dev": (40, 50, 60), "test": (70, 80, 90)}[split]
        Image.new("RGB", (500, 800), color=color).save(
            inner / split / "image" / "receipt_00001.png"
        )
        payload = {
            "meta": {"image_size": {"width": 500, "height": 800}},
            "valid_line": [
                {
                    "category": "menu.nm",
                    "group_id": 1,
                    "words": [
                        {
                            "text": "Coffee",
                            "is_key": 0,
                            "quad": {"x1": 20, "y1": 100, "x2": 100, "y2": 100, "x3": 100, "y3": 120, "x4": 20, "y4": 120},
                        },
                        {
                            "text": "Latte",
                            "is_key": 0,
                            "quad": {"x1": 110, "y1": 100, "x2": 180, "y2": 100, "x3": 180, "y3": 120, "x4": 110, "y4": 120},
                        },
                    ],
                },
                {
                    "category": "menu.nm",
                    "group_id": 2,
                    "words": [
                        {
                            "text": "Tea",
                            "is_key": 0,
                            "quad": {"x1": 20, "y1": 140, "x2": 80, "y2": 140, "x3": 80, "y3": 160, "x4": 20, "y4": 160},
                        }
                    ],
                },
                {
                    "category": "total.total_price",
                    "group_id": 9,
                    "words": [
                        {
                            "text": "Total",
                            "is_key": 1,
                            "quad": {"x1": 20, "y1": 300, "x2": 90, "y2": 300, "x3": 90, "y3": 325, "x4": 20, "y4": 325},
                        },
                        {
                            "text": "50,000",
                            "is_key": 0,
                            "quad": {"x1": 350, "y1": 300, "x2": 450, "y2": 300, "x3": 450, "y3": 325, "x4": 350, "y4": 325},
                        },
                    ],
                },
                {
                    "category": "total.cashprice",
                    "group_id": 10,
                    "words": [
                        {
                            "text": "100,000",
                            "is_key": 0,
                            "quad": {"x1": 350, "y1": 340, "x2": 460, "y2": 340, "x3": 460, "y3": 365, "x4": 350, "y4": 365},
                        }
                    ],
                },
            ],
        }
        (inner / split / "json" / "receipt_00001.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    return root


class TestFrozenLabelSchemaContract:
    def test_labels_json_remains_frozen_v1(self) -> None:
        schema = load_label_schema()
        assert schema.version == "1.0.0"
        assert len(schema.entity_types) == 57
        assert schema.num_labels == 115
        assert not any(e.startswith("REFRIGERANT_") for e in schema.entity_types)
        assert "STEAM_UNIT" not in schema.entity_types
        assert "STEAM_CONSUMPTION" in schema.entity_types
        assert "ENERGY_UNIT" in schema.entity_types
        for target in SROIE_TO_ACT_ENTITY.values():
            assert target in schema.entity_types
        for target in CORD_TO_ACT_ENTITY.values():
            assert target in schema.entity_types


class TestTrainingSampleAndBIO:
    def test_jsonl_roundtrip(self, tmp_path: Path) -> None:
        sample = _make_sample("doc-1", sha256="abc123")
        path = tmp_path / "samples.jsonl"
        save_samples_jsonl([sample], path)
        loaded = load_samples_jsonl(path)
        assert loaded == [sample]

    def test_rejects_length_mismatch(self) -> None:
        with pytest.raises(ValidationError, match="Length mismatch"):
            TrainingSample(
                document_id="bad",
                source_dataset="test",
                image_path="a.jpg",
                image_width=100,
                image_height=100,
                words=["A", "B"],
                boxes=[[0, 0, 10, 10]],
                labels=["O", "O"],
            )

    def test_rejects_out_of_range_box(self) -> None:
        with pytest.raises(ValidationError, match="out of \\[0, 1000\\]"):
            TrainingSample(
                document_id="bad",
                source_dataset="test",
                image_path="a.jpg",
                image_width=100,
                image_height=100,
                words=["A"],
                boxes=[[0, 0, 1001, 10]],
                labels=["O"],
            )

    def test_rejects_invalid_bio_transitions(self) -> None:
        with pytest.raises(ValueError, match="Invalid BIO transition"):
            validate_bio_sequence(["I-TOTAL_AMOUNT"])
        with pytest.raises(ValueError, match="Invalid BIO transition"):
            validate_bio_sequence(["B-SUPPLIER_NAME", "I-TOTAL_AMOUNT"])
        with pytest.raises(ValueError, match="Unknown BIO label"):
            validate_bio_sequence(["B-REFRIGERANT_TYPE"], label_schema=load_label_schema())


class TestConverters:
    def test_sroie_converter_alignment_and_unmatched_tracking(self, tmp_path: Path) -> None:
        root = _create_synthetic_sroie(tmp_path / "SROIE2019")
        assert find_sroie_root(tmp_path) == root

        splits = convert_sroie_dataset(root, root_for_relpath=tmp_path)
        doc1 = splits["train"][0]
        assert doc1.image_path == "SROIE2019/train/img/doc1.jpg"
        assert doc1.metadata["unmatched_entities"] == {}

        word_labels = dict(zip(doc1.words, doc1.labels))
        assert word_labels["ACME"] == "B-SUPPLIER_NAME"
        assert word_labels["FUEL"] == "I-SUPPLIER_NAME"
        assert word_labels["25/12/2026"] == "B-INVOICE_DATE"
        # Bottom-up TOTAL_AMOUNT matching should tag the bottom RM9.00, not item 9.00.
        assert word_labels["9.00"] == "O"
        assert word_labels["RM9.00"] == "B-TOTAL_AMOUNT"
        # Address containing commas must be preserved.
        assert word_labels["NO."] == "B-SUPPLIER_ADDRESS"
        assert word_labels["81100"] == "I-SUPPLIER_ADDRESS"

        doc2 = splits["train"][1]
        assert "address" in doc2.metadata["unmatched_entities"]
        assert "date" in doc2.metadata["unmatched_entities"]

    def test_cord_converter_nested_root_is_key_and_groups(self, tmp_path: Path) -> None:
        root = _create_synthetic_cord(tmp_path / "cord-1000")
        assert find_cord_root(root) == root / "CORD" / "CORD"

        splits = convert_cord_dataset(root, root_for_relpath=tmp_path)
        sample = splits["train"][0]
        assert sample.words == ["Coffee", "Latte", "Tea", "Total", "50,000", "100,000"]
        assert sample.labels == [
            "B-LINE_ITEM_DESCRIPTION",
            "I-LINE_ITEM_DESCRIPTION",
            "B-LINE_ITEM_DESCRIPTION",
            "O",  # is_key == 1 caption must remain O
            "B-TOTAL_AMOUNT",
            "O",  # unmapped category total.cashprice -> O
        ]
        assert sample.metadata["unmapped_categories"] == ["total.cashprice"]

        stats = compute_dataset_stats(splits["train"])
        assert stats["num_documents"] == 1
        assert stats["entity_span_counts"] == {
            "LINE_ITEM_DESCRIPTION": 2,
            "TOTAL_AMOUNT": 1,
        }

    def test_prepare_pipeline_eliminates_cross_split_leakage(self, tmp_path: Path) -> None:
        _create_synthetic_sroie(tmp_path / "SROIE2019")
        _create_synthetic_cord(tmp_path / "cord-1000")

        out_dir = tmp_path / "processed"
        manifest = prepare_processed_datasets(
            datasets_root=tmp_path,
            output_dir=out_dir,
            sroie_val_ratio=0.5,
            seed=42,
        )
        assert manifest["labels_version"] == "1.0.0"
        assert manifest["num_labels"] == 115
        assert manifest["final_leakage_report"]["has_leakage"] is False
        assert manifest["raw_checks"]["sroie2019_raw"]["has_leakage"] is True
        # Duplicate doc1 was dropped from SROIE train while test kept doc_dup.
        assert manifest["raw_checks"]["sroie2019_dropped_duplicates"]["train"] == 1
        assert (out_dir / "manifest.json").is_file()
        assert (out_dir / "train" / "samples.jsonl").is_file()


class TestSplittingAndLeakage:
    def test_check_no_leakage_detects_hash_and_id_overlap(self) -> None:
        s1 = _make_sample("a", sha256="same")
        s2 = _make_sample("b", sha256="same")
        report = check_no_leakage({"train": [s1], "test": [s2]})
        assert report.has_leakage is True
        assert report.overlapping_image_hashes == {"same": ["test", "train"]}

        with pytest.raises(LeakageError):
            check_no_leakage({"train": [s1], "test": [s1]}, raise_on_leakage=True)

    def test_deduplicate_and_sanitize_keep_test_priority(self) -> None:
        tr = [_make_sample("t1", sha256="h1"), _make_sample("t2", sha256="h2")]
        te = [_make_sample("e1", sha256="h1")]
        cleaned, dropped = sanitize_presplit_datasets(
            {"train": tr, "test": te}, keep_priority=("test", "train")
        )
        assert [s.document_id for s in cleaned["test"]] == ["e1"]
        assert [s.document_id for s in cleaned["train"]] == ["t2"]
        assert dropped["train"] == ["t1"]
        assert check_no_leakage(cleaned).has_leakage is False

        kept, dupes = deduplicate_samples(tr + te)
        assert len(kept) == 2
        assert dupes == ["e1"]

    def test_split_samples_deterministic_and_grouped(self) -> None:
        samples = [_make_sample(f"doc-{i}", sha256=f"h-{i % 5}") for i in range(10)]
        a = split_samples(
            samples, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=7, deduplicate=False
        )
        b = split_samples(
            samples, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=7, deduplicate=False
        )
        assert a == b
        assert check_no_leakage(a).has_leakage is False

        with pytest.raises(ValueError, match="sum to 1.0"):
            split_samples(samples, train_ratio=0.5, val_ratio=0.2, test_ratio=0.1)


class TestAlignmentAndDataset:
    def test_align_labels_with_word_ids(self) -> None:
        label2id = {"O": 0, "B-TOTAL_AMOUNT": 1, "I-TOTAL_AMOUNT": 2}
        word_labels = ["O", "B-TOTAL_AMOUNT"]
        word_ids = [None, 0, 1, 1, None]

        assert align_labels_with_word_ids(
            word_labels, word_ids, label2id, label_all_tokens=False
        ) == [-100, 0, 1, -100, -100]

        assert align_labels_with_word_ids(
            word_labels, word_ids, label2id, label_all_tokens=True
        ) == [-100, 0, 1, 2, -100]

    def test_rejects_processor_with_apply_ocr_true(self) -> None:
        schema = load_label_schema()
        sample = _make_sample("doc-1")
        bad_processor = SimpleNamespace(image_processor=SimpleNamespace(apply_ocr=True))
        with pytest.raises(ValueError, match="apply_ocr=False"):
            ACTLayoutLMv3Dataset([sample], bad_processor, schema)

    def test_encode_sample_windows_with_fake_processor(self, tmp_path: Path) -> None:
        img_path = tmp_path / "doc.png"
        Image.new("RGB", (100, 100), color="white").save(img_path)
        sample = TrainingSample(
            document_id="doc-1",
            source_dataset="test",
            image_path=str(img_path),
            image_width=100,
            image_height=100,
            words=["TOTAL", "9.00"],
            boxes=[[10, 10, 40, 20], [50, 10, 90, 20]],
            labels=["O", "B-TOTAL_AMOUNT"],
        )

        class _FakeEncoding(dict):
            def word_ids(self, batch_index: int = 0) -> list[int | None]:
                return [[None, 0, 1, 1, None], [None, 1, None]][batch_index]

        class _FakeProcessor:
            image_processor = SimpleNamespace(apply_ocr=False)

            def __call__(self, *args, **kwargs):
                assert kwargs["word_labels"] is None
                return _FakeEncoding(
                    input_ids=[[0, 10, 20, 21, 2], [0, 21, 2]],
                    attention_mask=[[1, 1, 1, 1, 1], [1, 1, 1]],
                    bbox=[[[0, 0, 0, 0]] * 5, [[0, 0, 0, 0]] * 3],
                    pixel_values=["img_w0", "img_w1"],
                )

        schema = load_label_schema()
        windows = encode_sample_windows(sample, _FakeProcessor(), schema)
        assert len(windows) == 2
        assert windows[0]["labels"] == [-100, 0, schema.label2id["B-TOTAL_AMOUNT"], -100, -100]
        assert windows[1]["labels"] == [-100, schema.label2id["B-TOTAL_AMOUNT"], -100]

        dataset = ACTLayoutLMv3Dataset([sample], _FakeProcessor(), schema)
        assert len(dataset) == 1
        assert dataset[0]["labels"] == windows[0]["labels"]


class TestRealDatasetsSmoke:
    def test_real_sroie_and_cord_small_slice(self) -> None:
        datasets_root = Path(__file__).resolve().parents[1] / "src" / "datasets"
        sroie_dir = datasets_root / "SROIE2019"
        cord_dir = datasets_root / "cord-1000"
        if not sroie_dir.is_dir() or not cord_dir.is_dir():
            pytest.skip("Local SROIE2019/cord-1000 datasets not present.")

        schema = load_label_schema()
        sroie_samples = convert_sroie_dataset(
            sroie_dir, splits=("train",), label_schema=schema, limit_per_split=5
        )["train"]
        cord_samples = convert_cord_dataset(
            cord_dir, splits=("train",), label_schema=schema, limit_per_split=5
        )["train"]

        assert len(sroie_samples) == 5
        assert len(cord_samples) == 5
        assert all(sample.image_sha256 for sample in sroie_samples + cord_samples)
