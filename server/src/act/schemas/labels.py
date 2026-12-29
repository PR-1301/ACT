"""Loader and validator for the canonical ACT BIO label schema."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

# server/src/act/schemas/labels.py -> server/configs/labels.json
DEFAULT_LABELS_PATH = Path(__file__).resolve().parents[3] / "configs" / "labels.json"


class LabelSchema(BaseModel):
    """Validated BIO token classification label schema."""

    version: str = Field(default="1.0.0", min_length=1)
    description: str | None = None
    ignore_label_id: int = -100
    entity_types: list[str]
    labels: list[str]
    label2id: dict[str, int]
    id2label: dict[str, str]

    @model_validator(mode="after")
    def _validate_bio_consistency(self) -> LabelSchema:
        if not self.labels:
            raise ValueError("labels must not be empty.")
        if self.labels[0] != "O":
            raise ValueError("The first label (ID 0) must be 'O'.")
        if len(self.labels) != len(set(self.labels)):
            raise ValueError("labels must not contain duplicate entries.")
        if len(self.entity_types) != len(set(self.entity_types)):
            raise ValueError("entity_types must not contain duplicate entries.")

        b_entities: set[str] = set()
        i_entities: set[str] = set()

        for label in self.labels:
            if label == "O":
                continue
            if label.startswith("B-"):
                entity = label[2:]
                if not entity:
                    raise ValueError(f"Invalid BIO label with empty entity name: '{label}'.")
                b_entities.add(entity)
            elif label.startswith("I-"):
                entity = label[2:]
                if not entity:
                    raise ValueError(f"Invalid BIO label with empty entity name: '{label}'.")
                i_entities.add(entity)
            else:
                raise ValueError(
                    f"Invalid label '{label}': expected 'O', 'B-<ENTITY>', or 'I-<ENTITY>'."
                )

        missing_i = sorted(b_entities - i_entities)
        missing_b = sorted(i_entities - b_entities)
        if missing_i or missing_b:
            details = []
            if missing_i:
                details.append(f"missing I- labels for {missing_i}")
            if missing_b:
                details.append(f"missing B- labels for {missing_b}")
            raise ValueError(f"Unpaired BIO labels: {'; '.join(details)}.")

        declared_entities = set(self.entity_types)
        if declared_entities != b_entities:
            extra_declared = sorted(declared_entities - b_entities)
            undeclared = sorted(b_entities - declared_entities)
            details = []
            if extra_declared:
                details.append(f"declared without BIO labels: {extra_declared}")
            if undeclared:
                details.append(f"present in BIO labels but undeclared: {undeclared}")
            raise ValueError(f"entity_types mismatch: {'; '.join(details)}.")

        expected_label2id = {label: idx for idx, label in enumerate(self.labels)}
        expected_id2label = {str(idx): label for idx, label in enumerate(self.labels)}

        if self.label2id != expected_label2id:
            raise ValueError("label2id does not match the ordered labels list.")
        if self.id2label != expected_id2label:
            raise ValueError("id2label does not match the ordered labels list.")

        return self

    @property
    def num_labels(self) -> int:
        """Total number of BIO labels including 'O'."""
        return len(self.labels)

    @property
    def id2label_int(self) -> dict[int, str]:
        """Integer-keyed id2label mapping expected by Hugging Face models."""
        return {int(k): v for k, v in self.id2label.items()}

    def is_valid_bio_label(self, label: str) -> bool:
        """Return True if label is defined in this schema."""
        return label in self.label2id

    @staticmethod
    def strip_bio_prefix(label: str) -> str:
        """Strip leading B-/I- prefix from a BIO label (returns 'O' unchanged)."""
        if label.startswith(("B-", "I-")):
            return label[2:]
        return label


def load_label_schema(path: Path | str | None = None) -> LabelSchema:
    """Load and validate labels.json from disk."""
    target = Path(path) if path is not None else DEFAULT_LABELS_PATH
    with target.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return LabelSchema.model_validate(payload)
