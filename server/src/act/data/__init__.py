"""Dataset loading, conversion, BIO alignment, and leak-free splitting."""

from act.data.annotation import (
    AnnotationImportReport,
    export_label_studio_config,
    export_ocr_documents_to_label_studio_tasks,
    export_ocr_json_dir_to_label_studio,
    export_ocr_page_to_label_studio_task,
    import_label_studio_annotations,
)
from act.data.converters import (
    CORD_TO_ACT_ENTITY,
    SROIE_TO_ACT_ENTITY,
    compute_dataset_stats,
    convert_cord_dataset,
    convert_cord_document,
    convert_sroie_dataset,
    convert_sroie_document,
    find_cord_root,
    find_sroie_root,
)
from act.data.dataset import (
    ACTLayoutLMv3Dataset,
    align_labels_with_word_ids,
    encode_sample_windows,
    resolve_sample_image_path,
)
from act.data.samples import (
    TrainingSample,
    load_samples_jsonl,
    save_samples_jsonl,
    validate_bio_sequence,
    validate_samples_against_schema,
)
from act.data.split import (
    LeakageError,
    LeakageReport,
    check_no_leakage,
    deduplicate_samples,
    sanitize_presplit_datasets,
    split_samples,
)

__all__ = [
    "ACTLayoutLMv3Dataset",
    "AnnotationImportReport",
    "CORD_TO_ACT_ENTITY",
    "LeakageError",
    "LeakageReport",
    "SROIE_TO_ACT_ENTITY",
    "TrainingSample",
    "align_labels_with_word_ids",
    "check_no_leakage",
    "compute_dataset_stats",
    "convert_cord_dataset",
    "convert_cord_document",
    "convert_sroie_dataset",
    "convert_sroie_document",
    "deduplicate_samples",
    "encode_sample_windows",
    "export_label_studio_config",
    "export_ocr_documents_to_label_studio_tasks",
    "export_ocr_json_dir_to_label_studio",
    "export_ocr_page_to_label_studio_task",
    "find_cord_root",
    "find_sroie_root",
    "import_label_studio_annotations",
    "load_samples_jsonl",
    "resolve_sample_image_path",
    "sanitize_presplit_datasets",
    "save_samples_jsonl",
    "split_samples",
    "validate_bio_sequence",
    "validate_samples_against_schema",
]
