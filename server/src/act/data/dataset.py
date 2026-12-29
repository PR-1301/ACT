"""Word-to-subword BIO label alignment and PyTorch Dataset for LayoutLMv3."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from act.data.samples import TrainingSample
from act.schemas.labels import LabelSchema


def _ensure_apply_ocr_disabled(processor: Any) -> None:
    """Reject any processor configured with internal OCR enabled."""
    if getattr(processor, "apply_ocr", False):
        raise ValueError(
            "LayoutLMv3 processor must use apply_ocr=False; "
            "external OCR is strictly handled by PaddleOCR."
        )
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and getattr(image_processor, "apply_ocr", False):
        raise ValueError(
            "LayoutLMv3 image_processor must use apply_ocr=False; "
            "external OCR is strictly handled by PaddleOCR."
        )


def align_labels_with_word_ids(
    word_labels: Sequence[str],
    word_ids: Sequence[int | None],
    label2id: dict[str, int],
    *,
    ignore_label_id: int = -100,
    label_all_tokens: bool = False,
) -> list[int]:
    """Align word-level BIO labels to tokenizer subword tokens.

    - Special tokens and padding (``word_id is None``) receive ``ignore_label_id``.
    - The first subword of each word receives that word's label ID.
    - Subsequent subwords receive ``ignore_label_id`` when ``label_all_tokens=False``,
      or the corresponding ``I-<ENTITY>`` label ID when ``label_all_tokens=True``.
    """
    aligned: list[int] = []
    previous_word_id: int | None = None

    for word_id in word_ids:
        if word_id is None:
            aligned.append(ignore_label_id)
        elif word_id < 0 or word_id >= len(word_labels):
            raise IndexError(
                f"word_id {word_id} out of bounds for {len(word_labels)} word labels."
            )
        elif word_id != previous_word_id:
            label = word_labels[word_id]
            if label not in label2id:
                raise KeyError(f"Label '{label}' not found in label2id mapping.")
            aligned.append(label2id[label])
        elif label_all_tokens:
            label = word_labels[word_id]
            if label.startswith("B-"):
                cont_label = f"I-{label[2:]}"
                label = cont_label if cont_label in label2id else label
            if label not in label2id:
                raise KeyError(f"Label '{label}' not found in label2id mapping.")
            aligned.append(label2id[label])
        else:
            aligned.append(ignore_label_id)
        previous_word_id = word_id

    return aligned


def resolve_sample_image_path(
    sample: TrainingSample,
    *,
    images_root: Path | str | None = None,
) -> Path:
    """Resolve a sample's image path against an optional root directory."""
    raw_path = Path(sample.image_path)
    if raw_path.is_absolute() or images_root is None:
        return raw_path
    return Path(images_root) / raw_path


def encode_sample_windows(
    sample: TrainingSample,
    processor: Any,
    label_schema: LabelSchema,
    *,
    images_root: Path | str | None = None,
    max_length: int = 512,
    doc_stride: int = 128,
    label_all_tokens: bool = False,
) -> list[dict[str, Any]]:
    """Encode a ``TrainingSample`` into one or more sliding-window feature dicts.

    Strictly enforces ``apply_ocr=False`` on ``processor`` so only supplied
    words and bounding boxes enter LayoutLMv3.
    """
    _ensure_apply_ocr_disabled(processor)
    if max_length <= 0:
        raise ValueError("max_length must be positive.")
    if doc_stride < 0 or doc_stride >= max_length:
        raise ValueError("doc_stride must satisfy 0 <= doc_stride < max_length.")

    image_path = resolve_sample_image_path(sample, images_root=images_root)
    with Image.open(image_path) as img:
        rgb_image = img.convert("RGB")
        rgb_image.load()

    encoding = processor(
        rgb_image,
        sample.words,
        boxes=sample.boxes,
        word_labels=None,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_tensors=None,
    )

    # Normalize single-example vs batched return shapes from Hugging Face processors.
    input_ids = encoding["input_ids"]
    if input_ids and isinstance(input_ids[0], int):
        num_windows = 1
        get_field = lambda key, idx: encoding[key]
        get_word_ids = lambda idx: encoding.word_ids()
    else:
        num_windows = len(input_ids)
        get_field = lambda key, idx: encoding[key][idx]
        get_word_ids = lambda idx: encoding.word_ids(batch_index=idx)

    windows: list[dict[str, Any]] = []
    for window_idx in range(num_windows):
        word_ids = get_word_ids(window_idx)
        aligned_labels = align_labels_with_word_ids(
            sample.labels,
            word_ids,
            label_schema.label2id,
            ignore_label_id=label_schema.ignore_label_id,
            label_all_tokens=label_all_tokens,
        )
        item: dict[str, Any] = {
            key: get_field(key, window_idx)
            for key in ("input_ids", "attention_mask", "bbox", "pixel_values")
            if key in encoding
        }
        item["labels"] = aligned_labels
        windows.append(item)

    return windows


class ACTLayoutLMv3Dataset:
    """Indexable dataset wrapping ``TrainingSample`` entries for LayoutLMv3."""

    def __init__(
        self,
        samples: Sequence[TrainingSample],
        processor: Any,
        label_schema: LabelSchema,
        *,
        images_root: Path | str | None = None,
        max_length: int = 512,
        doc_stride: int = 128,
        label_all_tokens: bool = False,
    ) -> None:
        _ensure_apply_ocr_disabled(processor)
        self.samples = list(samples)
        self.processor = processor
        self.label_schema = label_schema
        self.images_root = Path(images_root) if images_root is not None else None
        self.max_length = max_length
        self.doc_stride = doc_stride
        self.label_all_tokens = label_all_tokens

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        windows = encode_sample_windows(
            self.samples[index],
            self.processor,
            self.label_schema,
            images_root=self.images_root,
            max_length=self.max_length,
            doc_stride=self.doc_stride,
            label_all_tokens=self.label_all_tokens,
        )
        return windows[0]
