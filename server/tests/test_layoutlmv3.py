"""Offline unit tests for ACT LayoutLMv3 config, model, eval, train, and infer."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from pydantic import ValidationError

from act.data.samples import TrainingSample
from act.layoutlmv3 import (
    DEFAULT_TRAIN_CONFIG_PATH,
    LayoutLMv3PipelineConfig,
    LayoutLMv3Predictor,
    ModelConfig,
    align_predictions_to_labels,
    collate_layoutlmv3_batch,
    compute_token_classification_metrics,
    enforce_apply_ocr_false,
    evaluate_model,
    extract_bio_spans,
    load_training_config,
    merge_window_word_predictions,
    prune_old_checkpoints,
    resolve_runtime_device,
    save_checkpoint,
    train_layoutlmv3,
)
from act.schemas.labels import load_label_schema
from act.schemas.ocr import BoundingBox, OCRPageResult, OCRWord


class _FakeEncoding(dict):
    def __init__(self, data: dict[str, Any], word_ids_list: list[list[int | None]]) -> None:
        super().__init__(data)
        self._word_ids_list = word_ids_list

    def word_ids(self, batch_index: int = 0) -> list[int | None]:
        return self._word_ids_list[batch_index]


class _FakeProcessor:
    def __init__(self, *, apply_ocr: bool = False, max_seq: int = 6) -> None:
        self.image_processor = SimpleNamespace(apply_ocr=apply_ocr)
        self.max_seq = max_seq

    def __call__(
        self,
        image: Image.Image,
        words: list[str],
        *,
        boxes: list[list[int]],
        truncation: bool = True,
        padding: str = "max_length",
        max_length: int = 6,
        stride: int = 0,
        return_overflowing_tokens: bool = True,
        word_labels: Any = None,
        return_tensors: Any = None,
    ) -> _FakeEncoding:
        seq_len = min(self.max_seq, max_length)
        token_ids: list[int] = [0]
        box_list: list[list[int]] = [[0, 0, 0, 0]]
        word_ids: list[int | None] = [None]
        for idx, word in enumerate(words):
            if len(token_ids) >= seq_len - 1:
                break
            token_ids.append((idx % 50) + 1)
            box_list.append(boxes[idx])
            word_ids.append(idx)
        token_ids.append(2)
        box_list.append([0, 0, 0, 0])
        word_ids.append(None)

        mask = [1] * len(token_ids)
        while len(token_ids) < seq_len:
            token_ids.append(1)
            mask.append(0)
            box_list.append([0, 0, 0, 0])
            word_ids.append(None)

        return _FakeEncoding(
            {
                "input_ids": [token_ids],
                "attention_mask": [mask],
                "bbox": [box_list],
                "pixel_values": [np.zeros((3, 4, 4), dtype=np.float32)],
            },
            [word_ids],
        )

    def save_pretrained(self, path: str) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / "preprocessor_config.json").write_text(
            json.dumps({"apply_ocr": False}), encoding="utf-8"
        )


class _TinyTokenClassifier(nn.Module):
    def __init__(self, num_labels: int, vocab_size: int = 64, hidden: int = 16) -> None:
        super().__init__()
        self.num_labels = num_labels
        self.emb = nn.Embedding(vocab_size, hidden)
        self.head = nn.Linear(hidden, num_labels)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        bbox: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        x = self.emb(input_ids)
        logits = self.head(x)
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits.view(-1, self.num_labels), labels.view(-1))
        return SimpleNamespace(loss=loss, logits=logits)

    def save_pretrained(self, path: str) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), target / "model.pt")
        (target / "config.json").write_text(
            json.dumps({"num_labels": self.num_labels}), encoding="utf-8"
        )


def _make_sample(tmp_path: Path, doc_id: str, color: tuple[int, int, int]) -> TrainingSample:
    img_path = tmp_path / f"{doc_id}.png"
    Image.new("RGB", (200, 200), color=color).save(img_path)
    return TrainingSample(
        document_id=doc_id,
        source_dataset="synthetic",
        source_split="train",
        image_path=str(img_path),
        image_width=200,
        image_height=200,
        words=["ACME", "FUEL", "TOTAL", "9.00"],
        boxes=[[10, 10, 50, 30], [60, 10, 100, 30], [10, 50, 60, 70], [70, 50, 120, 70]],
        labels=["B-SUPPLIER_NAME", "I-SUPPLIER_NAME", "O", "B-TOTAL_AMOUNT"],
    )


class TestConfigAndDevice:
    def test_loads_real_train_layoutlmv3_yaml(self) -> None:
        assert DEFAULT_TRAIN_CONFIG_PATH.is_file()
        cfg = load_training_config()
        assert cfg.model.base_checkpoint == "microsoft/layoutlmv3-base"
        assert cfg.model.apply_ocr is False
        assert cfg.model.max_length == 512
        assert cfg.model.doc_stride == 128
        assert cfg.training.per_device_train_batch_size == 1
        assert cfg.training.gradient_accumulation_steps == 8

    def test_rejects_apply_ocr_true_and_bad_stride(self) -> None:
        with pytest.raises(ValidationError, match="apply_ocr must be false"):
            ModelConfig(apply_ocr=True)
        with pytest.raises(ValidationError, match="doc_stride"):
            ModelConfig(max_length=128, doc_stride=128)

    def test_resolve_runtime_device_cpu_and_cuda(self) -> None:
        cpu_rt = resolve_runtime_device(requested_fp16=True, cuda_available=False)
        assert cpu_rt.device == "cpu"
        assert cpu_rt.use_fp16 is False
        assert cpu_rt.fallback_reason is not None

        cuda_rt = resolve_runtime_device(requested_fp16=True, cuda_available=True)
        assert cuda_rt.device == "cuda"
        assert cuda_rt.use_fp16 is True
        assert cuda_rt.fallback_reason is None

        forced_cpu = resolve_runtime_device(
            requested_fp16=True, force_cpu=True, cuda_available=True
        )
        assert forced_cpu.device == "cpu"
        assert forced_cpu.use_fp16 is False


class TestModelHelpers:
    def test_enforce_apply_ocr_false_rejects_bad_processor(self) -> None:
        with pytest.raises(ValueError, match="apply_ocr=False"):
            enforce_apply_ocr_false(_FakeProcessor(apply_ocr=True))
        with pytest.raises(ValueError, match="apply_ocr=False"):
            enforce_apply_ocr_false(SimpleNamespace(apply_ocr=True))

    def test_save_checkpoint_and_prune(self, tmp_path: Path) -> None:
        schema = load_label_schema()
        model = _TinyTokenClassifier(schema.num_labels)
        processor = _FakeProcessor()

        ckpt_dir = save_checkpoint(
            model, processor, schema, tmp_path / "checkpoint-1", metadata={"epoch": 1}
        )
        assert (ckpt_dir / "model.pt").is_file()
        assert (ckpt_dir / "labels.json").is_file()
        assert (ckpt_dir / "preprocessor_config.json").is_file()
        assert (ckpt_dir / "checkpoint_metadata.json").is_file()

        for epoch in (2, 3, 4):
            (tmp_path / f"checkpoint-{epoch}").mkdir()
        removed = prune_old_checkpoints(tmp_path, save_total_limit=2)
        assert [p.name for p in removed] == ["checkpoint-1", "checkpoint-2"]
        remaining = sorted(p.name for p in tmp_path.glob("checkpoint-*"))
        assert remaining == ["checkpoint-3", "checkpoint-4"]


class TestEvaluationMetrics:
    def test_extract_bio_spans_handles_malformed_i_tags(self) -> None:
        labels = ["O", "B-SUPPLIER_NAME", "I-SUPPLIER_NAME", "I-TOTAL_AMOUNT", "O", "I-INVOICE_DATE"]
        assert extract_bio_spans(labels) == [
            ("SUPPLIER_NAME", 1, 3),
            ("TOTAL_AMOUNT", 3, 4),
            ("INVOICE_DATE", 5, 6),
        ]

    def test_align_and_compute_metrics(self) -> None:
        id2label = {
            0: "O",
            1: "B-SUPPLIER_NAME",
            2: "I-SUPPLIER_NAME",
            3: "B-TOTAL_AMOUNT",
            4: "I-TOTAL_AMOUNT",
        }
        true_ids = [[-100, 1, 2, -100, 0, 3, -100]]
        pred_ids = [[0, 1, 2, 3, 0, 0, 0]]

        true_seq, pred_seq = align_predictions_to_labels(true_ids, true_ids, id2label)
        perfect = compute_token_classification_metrics(true_seq, pred_seq)
        assert perfect["f1"] == pytest.approx(1.0)
        assert perfect["field_exact_match"] == pytest.approx(1.0)
        assert perfect["document_exact_match"] == pytest.approx(1.0)

        t_seq, p_seq = align_predictions_to_labels(pred_ids, true_ids, id2label)
        metrics = compute_token_classification_metrics(t_seq, p_seq)
        assert metrics["precision"] == pytest.approx(1.0)
        assert metrics["recall"] == pytest.approx(0.5)
        assert metrics["field_exact_match"] == pytest.approx(0.5)
        assert metrics["document_exact_match"] == pytest.approx(0.0)
        assert metrics["token_accuracy"] == pytest.approx(0.75)
        assert "SUPPLIER_NAME" in metrics["per_entity"]
        assert "TOTAL_AMOUNT" in metrics["per_entity"]

    def test_evaluate_model_with_tiny_classifier(self) -> None:
        schema = load_label_schema()
        model = _TinyTokenClassifier(schema.num_labels)
        batch = collate_layoutlmv3_batch(
            [
                {
                    "input_ids": [0, 1, 2, 2],
                    "attention_mask": [1, 1, 1, 1],
                    "bbox": [[0, 0, 0, 0]] * 4,
                    "pixel_values": np.zeros((3, 4, 4), dtype=np.float32),
                    "labels": [-100, 0, schema.label2id["B-TOTAL_AMOUNT"], -100],
                }
            ]
        )
        metrics = evaluate_model(
            model, [batch], id2label_int=schema.id2label_int, device="cpu", use_fp16=False
        )
        assert metrics["loss"] > 0.0
        assert metrics["num_sequences"] == 1
        assert metrics["num_tokens"] == 2
        assert metrics["num_gold_spans"] == 1


class TestTrainingLoopOffline:
    def test_train_layoutlmv3_runs_and_saves_artifacts(self, tmp_path: Path) -> None:
        schema = load_label_schema()
        train_samples = [
            _make_sample(tmp_path, "tr1", (255, 0, 0)),
            _make_sample(tmp_path, "tr2", (0, 255, 0)),
        ]
        val_samples = [_make_sample(tmp_path, "val1", (0, 0, 255))]
        test_samples = [_make_sample(tmp_path, "te1", (255, 255, 0))]

        out_dir = tmp_path / "models" / "layoutlmv3-test"
        config = LayoutLMv3PipelineConfig.model_validate(
            {
                "model": {
                    "base_checkpoint": "fake-local",
                    "apply_ocr": False,
                    "max_length": 6,
                    "doc_stride": 2,
                },
                "training": {
                    "output_dir": str(out_dir),
                    "num_train_epochs": 2,
                    "per_device_train_batch_size": 1,
                    "per_device_eval_batch_size": 1,
                    "gradient_accumulation_steps": 2,
                    "learning_rate": 1e-2,
                    "warmup_ratio": 0.5,
                    "fp16": True,  # Should safely fall back to CPU fp32 here
                    "gradient_checkpointing": False,
                    "save_total_limit": 1,
                },
            }
        )

        summary = train_layoutlmv3(
            config,
            server_root=tmp_path,
            force_cpu=True,
            model=_TinyTokenClassifier(schema.num_labels),
            processor=_FakeProcessor(max_seq=6),
            label_schema=schema,
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
        )
        assert summary["runtime"]["device"] == "cpu"
        assert summary["runtime"]["use_fp16"] is False
        assert summary["best_epoch"] in (1, 2)
        assert summary["final_test_metrics"] is not None
        assert len(summary["history"]) == 2
        assert (out_dir / "best" / "model.pt").is_file()
        assert (out_dir / "best" / "labels.json").is_file()
        assert (out_dir / "training_config.json").is_file()
        assert (out_dir / "metrics.json").is_file()
        # save_total_limit=1 keeps only the latest epoch checkpoint.
        assert [p.name for p in out_dir.glob("checkpoint-*")] == ["checkpoint-2"]


class TestInferenceAndWindowMerging:
    def test_merge_window_word_predictions_first_subword_and_highest_conf(self) -> None:
        id2label = {0: "O", 1: "B-TOTAL_AMOUNT", 2: "I-TOTAL_AMOUNT"}
        # Window 0 sees words 0, 1 (with two subwords for word 1); window 1 overlaps word 1
        # with higher confidence and also covers word 2; word 3 is uncovered.
        merged = merge_window_word_predictions(
            num_words=4,
            window_word_ids=[[None, 0, 1, 1, None], [None, 1, 2, None]],
            window_pred_ids=[[0, 0, 0, 2, 0], [0, 1, 0, 0]],
            window_confidences=[[1.0, 0.9, 0.55, 0.99, 1.0], [1.0, 0.88, 0.77, 1.0]],
            id2label_int=id2label,
        )
        assert merged == [
            ("O", pytest.approx(0.9)),
            ("B-TOTAL_AMOUNT", pytest.approx(0.88)),
            ("O", pytest.approx(0.77)),
            ("O", pytest.approx(0.0)),
        ]

    def test_predictor_handles_empty_and_populated_pages(self) -> None:
        schema = load_label_schema()
        predictor = LayoutLMv3Predictor(
            _TinyTokenClassifier(schema.num_labels),
            _FakeProcessor(max_seq=8),
            schema,
            device="cpu",
            model_name="tiny-test",
            max_length=8,
            doc_stride=2,
        )
        img = Image.new("RGB", (200, 200), color="white")
        empty_page = OCRPageResult(page_number=1, image_width=200, image_height=200, words=[])
        empty_pred = predictor.predict_page(img, empty_page)
        assert empty_pred.words == []

        ocr_page = OCRPageResult(
            page_number=2,
            image_width=200,
            image_height=200,
            words=[
                OCRWord(
                    text="TOTAL",
                    bbox=BoundingBox(x0=10, y0=10, x1=60, y1=30),
                    confidence=0.95,
                ),
                OCRWord(
                    text="9.00",
                    bbox=BoundingBox(x0=70, y0=10, x1=120, y1=30),
                    confidence=0.99,
                ),
            ],
        )
        doc_pred = predictor.predict_document(
            [(img, empty_page), (img, ocr_page)],
            document_id="doc-001",
            source_filename="invoice.pdf",
        )
        assert doc_pred.document_id == "doc-001"
        assert len(doc_pred.pages) == 2
        assert len(doc_pred.pages[1].words) == 2
        assert doc_pred.pages[1].words[0].ocr_confidence == pytest.approx(0.95)
        assert 0.0 <= doc_pred.pages[1].words[0].confidence <= 1.0
        assert schema.is_valid_bio_label(doc_pred.pages[1].words[0].label)

    def test_predictor_rejects_apply_ocr_true(self) -> None:
        schema = load_label_schema()
        with pytest.raises(ValueError, match="apply_ocr=False"):
            LayoutLMv3Predictor(
                _TinyTokenClassifier(schema.num_labels),
                _FakeProcessor(apply_ocr=True),
                schema,
                device="cpu",
            )
