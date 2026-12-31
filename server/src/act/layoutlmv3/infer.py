"""LayoutLMv3 token classification inference with sliding-window merging."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from act.layoutlmv3.config import resolve_runtime_device
from act.layoutlmv3.model import enforce_apply_ocr_false, load_checkpoint
from act.schemas.labels import LabelSchema
from act.schemas.ocr import BoundingBox, OCRPageResult


class WordPrediction(BaseModel):
    """Predicted BIO label and provenance for a single OCR word."""

    word_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    text: str = Field(min_length=1)
    bbox: BoundingBox
    label: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    ocr_confidence: float = Field(ge=0.0, le=1.0)


class PagePrediction(BaseModel):
    """Token classification predictions for one document page."""

    page_number: int = Field(ge=1)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    model_name: str | None = None
    words: list[WordPrediction] = Field(default_factory=list)


class DocumentPrediction(BaseModel):
    """Token classification predictions across all pages of a document."""

    document_id: str = Field(min_length=1)
    source_filename: str | None = None
    model_name: str | None = None
    pages: list[PagePrediction] = Field(default_factory=list)


def merge_window_word_predictions(
    num_words: int,
    window_word_ids: Sequence[Sequence[int | None]],
    window_pred_ids: Sequence[Sequence[int]],
    window_confidences: Sequence[Sequence[float]],
    id2label_int: Mapping[int, str],
) -> list[tuple[str, float]]:
    """Merge sliding-window subword predictions back to word-level BIO labels.

    For each window, only the **first subword** of each word is considered
    (matching ``label_all_tokens=False`` training alignment). When a word appears
    in multiple overlapping windows, the prediction with the highest softmax
    confidence is retained. Uncovered words default to ``("O", 0.0)``.
    """
    best_by_word: list[tuple[str, float] | None] = [None] * num_words

    for word_ids, pred_ids, confs in zip(
        window_word_ids, window_pred_ids, window_confidences
    ):
        seen_in_window: set[int] = set()
        for word_id, pred_id, conf in zip(word_ids, pred_ids, confs):
            if word_id is None or word_id in seen_in_window:
                continue
            if not (0 <= word_id < num_words):
                continue
            seen_in_window.add(word_id)
            label = id2label_int[int(pred_id)]
            score = max(0.0, min(1.0, float(conf)))
            existing = best_by_word[word_id]
            if existing is None or score > existing[1]:
                best_by_word[word_id] = (label, score)

    return [entry if entry is not None else ("O", 0.0) for entry in best_by_word]


class LayoutLMv3Predictor:
    """Runs LayoutLMv3 token classification over PaddleOCR page outputs."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        label_schema: LabelSchema,
        *,
        device: str | None = None,
        use_fp16: bool = False,
        model_name: str | None = None,
        max_length: int = 512,
        doc_stride: int = 128,
    ) -> None:
        enforce_apply_ocr_false(processor)
        if max_length <= 0:
            raise ValueError("max_length must be positive.")
        if doc_stride < 0 or doc_stride >= max_length:
            raise ValueError("doc_stride must satisfy 0 <= doc_stride < max_length.")

        runtime = resolve_runtime_device(
            requested_fp16=use_fp16,
            force_cpu=(device == "cpu"),
        )
        self.device = device if device is not None else runtime.device
        self.use_fp16 = runtime.use_fp16 if device != "cpu" else False
        self.model = model
        self.processor = processor
        self.label_schema = label_schema
        self.model_name = model_name
        self.max_length = max_length
        self.doc_stride = doc_stride

        if hasattr(self.model, "to"):
            self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: Path | str,
        *,
        device: str | None = None,
        use_fp16: bool = False,
        max_length: int = 512,
        doc_stride: int = 128,
        labels_path: Path | str | None = None,
    ) -> LayoutLMv3Predictor:
        """Instantiate a predictor directly from a saved ACT checkpoint directory."""
        runtime = resolve_runtime_device(
            requested_fp16=use_fp16,
            force_cpu=(device == "cpu"),
        )
        resolved_device = device if device is not None else runtime.device
        model, processor, schema = load_checkpoint(
            checkpoint_dir,
            device=resolved_device,
            labels_path=labels_path,
        )
        return cls(
            model,
            processor,
            schema,
            device=resolved_device,
            use_fp16=runtime.use_fp16,
            model_name=str(checkpoint_dir),
            max_length=max_length,
            doc_stride=doc_stride,
        )

    def predict_page(
        self,
        image: Image.Image,
        ocr_page: OCRPageResult,
    ) -> PagePrediction:
        """Predict BIO tags for every OCR word on a single document page."""
        import torch

        if not ocr_page.words:
            return PagePrediction(
                page_number=ocr_page.page_number,
                image_width=ocr_page.image_width,
                image_height=ocr_page.image_height,
                model_name=self.model_name,
                words=[],
            )

        rgb_image = image.convert("RGB") if image.mode != "RGB" else image
        encoding = self.processor(
            rgb_image,
            ocr_page.word_texts,
            boxes=ocr_page.normalized_boxes,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            stride=self.doc_stride,
            return_overflowing_tokens=True,
            return_tensors=None,
        )

        input_ids = encoding["input_ids"]
        if input_ids and isinstance(input_ids[0], int):
            num_windows = 1
            get_field = lambda key, idx: encoding[key]
            get_word_ids = lambda idx: encoding.word_ids()
        else:
            num_windows = len(input_ids)
            get_field = lambda key, idx: encoding[key][idx]
            get_word_ids = lambda idx: encoding.word_ids(batch_index=idx)

        window_word_ids: list[Sequence[int | None]] = []
        window_pred_ids: list[list[int]] = []
        window_confidences: list[list[float]] = []

        with torch.no_grad():
            for window_idx in range(num_windows):
                tensors: dict[str, Any] = {}
                for key in ("input_ids", "attention_mask", "bbox", "pixel_values"):
                    if key not in encoding:
                        continue
                    value = get_field(key, window_idx)
                    if key == "pixel_values":
                        arr = np.asarray(value, dtype=np.float32)
                        tensors[key] = torch.from_numpy(arr).unsqueeze(0).to(self.device)
                    else:
                        tensors[key] = torch.tensor([value], dtype=torch.long).to(self.device)

                with torch.amp.autocast(
                    "cuda", enabled=self.use_fp16 and self.device == "cuda"
                ):
                    outputs = self.model(**tensors)

                probs = torch.softmax(outputs.logits.detach().cpu()[0], dim=-1)
                confs, pred_ids = probs.max(dim=-1)
                window_word_ids.append(get_word_ids(window_idx))
                window_pred_ids.append(pred_ids.tolist())
                window_confidences.append(confs.tolist())

        merged = merge_window_word_predictions(
            len(ocr_page.words),
            window_word_ids,
            window_pred_ids,
            window_confidences,
            self.label_schema.id2label_int,
        )

        predictions = [
            WordPrediction(
                word_index=idx,
                page_number=ocr_page.page_number,
                text=word.text,
                bbox=word.bbox,
                label=label,
                confidence=confidence,
                ocr_confidence=word.confidence,
            )
            for idx, (word, (label, confidence)) in enumerate(zip(ocr_page.words, merged))
        ]
        return PagePrediction(
            page_number=ocr_page.page_number,
            image_width=ocr_page.image_width,
            image_height=ocr_page.image_height,
            model_name=self.model_name,
            words=predictions,
        )

    def predict_document(
        self,
        pages: Sequence[tuple[Image.Image, OCRPageResult]],
        *,
        document_id: str,
        source_filename: str | None = None,
    ) -> DocumentPrediction:
        """Predict BIO tags independently across all pages of a document."""
        page_predictions = [
            self.predict_page(image, ocr_page) for image, ocr_page in pages
        ]
        return DocumentPrediction(
            document_id=document_id,
            source_filename=source_filename,
            model_name=self.model_name,
            pages=page_predictions,
        )
