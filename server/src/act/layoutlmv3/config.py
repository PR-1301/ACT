"""Configuration schema and runtime device resolution for LayoutLMv3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

# server/src/act/layoutlmv3/config.py -> server/configs/train_layoutlmv3.yaml
DEFAULT_TRAIN_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "train_layoutlmv3.yaml"
)


class ModelConfig(BaseModel):
    """Model and tokenizer/processor configuration."""

    base_checkpoint: str = Field(default="microsoft/layoutlmv3-base", min_length=1)
    apply_ocr: bool = False
    max_length: int = Field(default=512, gt=0)
    doc_stride: int = Field(default=128, ge=0)
    label_all_tokens: bool = False

    @field_validator("apply_ocr")
    @classmethod
    def _enforce_external_ocr_only(cls, value: bool) -> bool:
        if value:
            raise ValueError(
                "model.apply_ocr must be false; external OCR is strictly handled by PaddleOCR."
            )
        return value

    @model_validator(mode="after")
    def _validate_stride(self) -> ModelConfig:
        if self.doc_stride >= self.max_length:
            raise ValueError(
                f"model.doc_stride ({self.doc_stride}) must be < model.max_length ({self.max_length})."
            )
        return self


class DataConfig(BaseModel):
    """Dataset and label schema paths."""

    labels_config: str = Field(default="configs/labels.json", min_length=1)
    train_dir: str = Field(default="src/datasets/processed/train", min_length=1)
    val_dir: str = Field(default="src/datasets/processed/val", min_length=1)
    test_dir: str = Field(default="src/datasets/processed/test", min_length=1)
    images_root: str | None = None


class TrainingConfig(BaseModel):
    """Fine-tuning hyperparameters (defaults sized for 4 GB VRAM RTX 3050)."""

    output_dir: str = Field(default="models/layoutlmv3-act", min_length=1)
    num_train_epochs: int = Field(default=10, gt=0)
    per_device_train_batch_size: int = Field(default=1, gt=0)
    per_device_eval_batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=8, gt=0)
    learning_rate: float = Field(default=5.0e-5, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    fp16: bool = True
    gradient_checkpointing: bool = True
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    seed: int = 42
    save_total_limit: int = Field(default=2, gt=0)
    max_train_samples: int | None = Field(default=None, gt=0)
    max_eval_samples: int | None = Field(default=None, gt=0)


class LayoutLMv3PipelineConfig(BaseModel):
    """Top-level configuration mirroring ``server/configs/train_layoutlmv3.yaml``."""

    model: ModelConfig = Field(default_factory=ModelConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)


@dataclass(frozen=True)
class RuntimeDevice:
    """Resolved execution device and mixed-precision setting."""

    device: str
    use_fp16: bool
    fallback_reason: str | None = None


def resolve_runtime_device(
    *,
    requested_fp16: bool,
    force_cpu: bool = False,
    cuda_available: bool | None = None,
) -> RuntimeDevice:
    """Select CUDA or CPU cleanly and disable fp16 when running without CUDA."""
    if cuda_available is None:
        import torch

        cuda_available = torch.cuda.is_available()

    if force_cpu:
        reason = "CPU execution explicitly requested; fp16 disabled." if requested_fp16 else None
        return RuntimeDevice(device="cpu", use_fp16=False, fallback_reason=reason)

    if cuda_available:
        return RuntimeDevice(device="cuda", use_fp16=requested_fp16, fallback_reason=None)

    reason = (
        "CUDA is unavailable; falling back to CPU with fp16 disabled."
        if requested_fp16
        else "CUDA is unavailable; using CPU."
    )
    return RuntimeDevice(device="cpu", use_fp16=False, fallback_reason=reason)


def resolve_server_path(raw_path: str, *, server_root: Path | None = None) -> Path:
    """Resolve a relative config path against ``server/`` (or keep absolute paths)."""
    path = Path(raw_path)
    if path.is_absolute():
        return path
    root = (
        server_root
        if server_root is not None
        else Path(__file__).resolve().parents[3]
    )
    return root / path


def load_training_config(
    path: Path | str | None = None,
) -> LayoutLMv3PipelineConfig:
    """Load and validate a YAML LayoutLMv3 training configuration."""
    target = Path(path) if path is not None else DEFAULT_TRAIN_CONFIG_PATH
    with target.open("r", encoding="utf-8") as fh:
        raw_data: Any = yaml.safe_load(fh) or {}
    if not isinstance(raw_data, dict):
        raise ValueError(f"Training config '{target}' must be a YAML mapping.")
    return LayoutLMv3PipelineConfig.model_validate(raw_data)
