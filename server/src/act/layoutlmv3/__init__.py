"""LayoutLMv3 configuration, loading, fine-tuning, evaluation, and inference."""

from act.layoutlmv3.config import (
    DEFAULT_TRAIN_CONFIG_PATH,
    DataConfig,
    LayoutLMv3PipelineConfig,
    ModelConfig,
    RuntimeDevice,
    TrainingConfig,
    load_training_config,
    resolve_runtime_device,
    resolve_server_path,
)
from act.layoutlmv3.evaluate import (
    align_predictions_to_labels,
    compute_token_classification_metrics,
    evaluate_model,
    extract_bio_spans,
)
from act.layoutlmv3.infer import (
    DocumentPrediction,
    LayoutLMv3Predictor,
    PagePrediction,
    WordPrediction,
    merge_window_word_predictions,
)
from act.layoutlmv3.model import (
    DEFAULT_MODEL_CHECKPOINT,
    enforce_apply_ocr_false,
    load_checkpoint,
    load_processor,
    load_token_classification_model,
    prune_old_checkpoints,
    save_checkpoint,
)
from act.layoutlmv3.train import (
    build_windowed_features,
    collate_layoutlmv3_batch,
    set_seed,
    train_layoutlmv3,
)

__all__ = [
    "DEFAULT_MODEL_CHECKPOINT",
    "DEFAULT_TRAIN_CONFIG_PATH",
    "DataConfig",
    "DocumentPrediction",
    "LayoutLMv3PipelineConfig",
    "LayoutLMv3Predictor",
    "ModelConfig",
    "PagePrediction",
    "RuntimeDevice",
    "TrainingConfig",
    "WordPrediction",
    "align_predictions_to_labels",
    "build_windowed_features",
    "collate_layoutlmv3_batch",
    "compute_token_classification_metrics",
    "enforce_apply_ocr_false",
    "evaluate_model",
    "extract_bio_spans",
    "load_checkpoint",
    "load_processor",
    "load_token_classification_model",
    "load_training_config",
    "merge_window_word_predictions",
    "prune_old_checkpoints",
    "resolve_runtime_device",
    "resolve_server_path",
    "save_checkpoint",
    "set_seed",
    "train_layoutlmv3",
]
