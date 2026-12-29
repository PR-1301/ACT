"""Canonical BIO training sample schema and validation helpers."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from act.schemas.labels import LabelSchema


def validate_bio_sequence(
    labels: Sequence[str],
    *,
    label_schema: LabelSchema | None = None,
) -> None:
    """Validate that a sequence of BIO tags is well-formed.

    Checks that every label is recognized (when ``label_schema`` is given) and
    that every ``I-<ENTITY>`` immediately follows ``B-<ENTITY>`` or ``I-<ENTITY>``.
    """
    prev_entity: str | None = None
    for idx, label in enumerate(labels):
        if label_schema is not None and not label_schema.is_valid_bio_label(label):
            raise ValueError(
                f"Unknown BIO label '{label}' at index {idx} "
                f"(not in label schema v{label_schema.version})."
            )
        if label == "O":
            prev_entity = None
        elif label.startswith("B-"):
            entity = label[2:]
            if not entity:
                raise ValueError(f"Empty entity name in BIO label '{label}' at index {idx}.")
            prev_entity = entity
        elif label.startswith("I-"):
            entity = label[2:]
            if not entity:
                raise ValueError(f"Empty entity name in BIO label '{label}' at index {idx}.")
            if prev_entity != entity:
                raise ValueError(
                    f"Invalid BIO transition at index {idx}: '{label}' cannot follow "
                    f"entity '{prev_entity or 'O'}'."
                )
        else:
            raise ValueError(
                f"Invalid BIO label '{label}' at index {idx}: "
                "expected 'O', 'B-<ENTITY>', or 'I-<ENTITY>'."
            )


class TrainingSample(BaseModel):
    """Single document page ready for LayoutLMv3 token classification."""

    document_id: str = Field(min_length=1)
    source_dataset: str = Field(min_length=1)
    source_split: str | None = None
    image_path: str = Field(min_length=1)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    image_sha256: str | None = None
    words: list[str] = Field(default_factory=list)
    boxes: list[list[int]] = Field(
        default_factory=list,
        description="Normalized [0, 1000] axis-aligned [x0, y0, x1, y1] boxes.",
    )
    pixel_boxes: list[list[int]] | None = None
    labels: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("words")
    @classmethod
    def _validate_non_blank_words(cls, words: list[str]) -> list[str]:
        for idx, word in enumerate(words):
            if not isinstance(word, str) or not word.strip():
                raise ValueError(f"Word at index {idx} must be non-empty text.")
        return words

    @field_validator("boxes")
    @classmethod
    def _validate_normalized_boxes(cls, boxes: list[list[int]]) -> list[list[int]]:
        for idx, box in enumerate(boxes):
            if len(box) != 4:
                raise ValueError(f"Box at index {idx} must have 4 coordinates, got {len(box)}.")
            x0, y0, x1, y1 = box
            if not all(isinstance(v, int) and not isinstance(v, bool) for v in box):
                raise ValueError(f"Box at index {idx} coordinates must be integers.")
            if not (0 <= x0 <= 1000 and 0 <= y0 <= 1000 and 0 <= x1 <= 1000 and 0 <= y1 <= 1000):
                raise ValueError(
                    f"Normalized box at index {idx} out of [0, 1000] range: {box}."
                )
            if x1 < x0 or y1 < y0:
                raise ValueError(
                    f"Normalized box at index {idx} has inverted coordinates: {box}."
                )
        return boxes

    @model_validator(mode="after")
    def _validate_lengths_and_bio(self) -> TrainingSample:
        n_words = len(self.words)
        if len(self.boxes) != n_words:
            raise ValueError(
                f"Length mismatch: {n_words} words vs {len(self.boxes)} boxes."
            )
        if len(self.labels) != n_words:
            raise ValueError(
                f"Length mismatch: {n_words} words vs {len(self.labels)} labels."
            )
        if self.pixel_boxes is not None and len(self.pixel_boxes) != n_words:
            raise ValueError(
                f"Length mismatch: {n_words} words vs {len(self.pixel_boxes)} pixel_boxes."
            )
        validate_bio_sequence(self.labels)
        return self


def validate_samples_against_schema(
    samples: Sequence[TrainingSample],
    label_schema: LabelSchema,
) -> None:
    """Validate that every label in all samples belongs to ``label_schema``."""
    for sample in samples:
        try:
            validate_bio_sequence(sample.labels, label_schema=label_schema)
        except ValueError as exc:
            raise ValueError(
                f"Sample '{sample.document_id}' failed label schema validation: {exc}"
            ) from exc


def save_samples_jsonl(samples: Iterable[TrainingSample], path: Path | str) -> Path:
    """Write training samples to a UTF-8 JSONL file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(sample.model_dump_json())
            fh.write("\n")
    return output_path


def load_samples_jsonl(path: Path | str) -> list[TrainingSample]:
    """Read and validate training samples from a UTF-8 JSONL file."""
    input_path = Path(path)
    samples: list[TrainingSample] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                samples.append(TrainingSample.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(
                    f"Failed to parse TrainingSample at {input_path}:{line_no}: {exc}"
                ) from exc
    return samples
