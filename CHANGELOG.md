# Changelog

All notable changes to ACT (Automated Carbon Tracking) will be documented in this file.

## [Unreleased]

### Fixed
- Replaced deprecated `import fitz` with `import pymupdf` in `server/src/act/document_processing/loader.py` and `server/tests/test_document_processing.py` (clears `FutureWarning`).
- Composited transparent images (`RGBA`, `LA`, `PA`, and palette `P` with transparency) onto a white background before converting to RGB in `loader.py` and `server/src/act/preprocessing/image.py`.
- Added explicit `pdf.needs_pass` check for password-protected PDFs and wrapped `Image.DecompressionBombError` in `DocumentProcessingError` in `loader.py`.
- Rejected `validation_status="valid"` when `raw_value is None` in `server/src/act/schemas/extraction.py`.
- Added 6 unit tests covering these edge cases (46 total tests passing, 0 warnings).

### Added
- Structured information extraction module under `server/src/act/information_extraction/` (`reconstructor.py`, `extractor.py`):
  - `compute_union_bbox`, `ReconstructedSpan`, `reconstruct_page_spans`, and `reconstruct_document_spans` (page-isolated span reconstruction, malformed predicted `I-` recovery, model + OCR confidence aggregation).
  - `extract_structured_document`, `extract_from_ocr_and_model`, and `save_extraction_result` producing validated `ExtractionResult` JSON routing all 57 frozen `labels.json` v1.0.0 entities (12 common, 5 visual-row-grouped line-item, 40 per-page activity-specific with `activity_type=None`), flagging low confidence / malformed BIO as `REQUIRES_REVIEW`, conflicting duplicates as `AMBIGUOUS`, preserving every span in `raw_fields`, never inventing missing values, and keeping Scope/emissions decoupled.
- Offline unit tests in `server/tests/test_information_extraction.py` (99 total tests passing across `server/tests/`, 0 warnings).
- LayoutLMv3 pipeline under `server/src/act/layoutlmv3/` (`config.py`, `model.py`, `evaluate.py`, `train.py`, `infer.py`):
  - Pydantic YAML config loader matching `server/configs/train_layoutlmv3.yaml` (`apply_ocr=False` strictly enforced) with automatic CPU/GPU runtime device and `fp16` fallback.
  - Processor/model loading, frozen `labels.json` checkpoint snapshotting, and `save_total_limit` checkpoint pruning.
  - Pure-Python `seqeval` entity-level precision/recall/F1, token/entity accuracy, field exact match, and document exact match evaluation (`evaluate.py`), plus malformed predicted `I-` handling.
  - Pure PyTorch fine-tuning loop (`train.py`) supporting sliding-window expansion, `AdamW` weight-decay grouping, linear warmup/decay, gradient accumulation, gradient clipping, AMP `GradScaler`, and best-checkpoint restoration before test evaluation.
  - Token classification inference (`infer.py`) with first-subword, highest-confidence sliding-window merging (`merge_window_word_predictions`) and `WordPrediction` / `PagePrediction` / `DocumentPrediction` schemas.
- Offline unit tests in `server/tests/test_layoutlmv3.py` (90 total tests passing across `server/tests/`, 0 warnings).
- Dataset pipeline under `server/src/act/data/` (`samples.py`, `split.py`, `converters.py`, `dataset.py`, `prepare.py`) targeting frozen `server/configs/labels.json` v1.0.0 (57 entity types / 115 labels; `REFRIGERANT_*` and `STEAM_UNIT` deferred):
  - `TrainingSample` Pydantic schema with BIO transition validation and JSONL read/write helpers.
  - `SROIE2019` converter (document-level entity alignment with comma-safe box parsing and bottom-up `TOTAL_AMOUNT` matching including alpha-prefixed currency tokens like `RM9.00`; unmatched entities tracked per sample).
  - `CORD-1000` converter (auto-detects nested `CORD/CORD/`, maps `is_key=1` captions to `O`, preserves `group_id` span boundaries, tags unmapped categories as `O`).
  - Document-level deduplication and SHA-256 leakage checks (`check_no_leakage`, `sanitize_presplit_datasets`, `split_samples`).
  - `align_labels_with_word_ids`, `encode_sample_windows` (sliding window), and `ACTLayoutLMv3Dataset` enforcing `apply_ocr=False`.
  - CLI `python -m act.data.prepare` producing deduplicated `server/src/datasets/processed/{train,val,test}/samples.jsonl` (1,351 / 161 / 444 docs, 0 leakage, 17 duplicate images removed) and `manifest.json`.
- Unit tests in `server/tests/test_data.py` (78 total tests passing across `server/tests/`, 0 warnings).
- PaddleOCR wrapper module (`server/src/act/ocr/paddle_ocr.py`, exported from `act.ocr`) with lazy initialization, CPU-safe defaults (`use_gpu=False`, `enable_mkldnn=False`), `drop_score` wired from `min_confidence`, configurable `det_limit_side_len`, `[None]`/empty page handling, vertical-overlap line grouping before reading-order sorting, degenerate box filtering (after polygon clamping, word splitting, and inverse resize), inverse bbox mapping back to original page coordinates, and JSON persistence (`save_ocr_result` / `load_ocr_result`).
- Real PaddleOCR raw output fixture saved from `server/src/datasets/fuel_bill/receipt_001.png` at `server/tests/fixtures/paddleocr_raw_sample.json` (verified `paddleocr 2.10.0` + `paddlepaddle 3.3.1` inference with `enable_mkldnn=False`).
- Offline unit tests in `server/tests/test_ocr.py` covering config, constructor forwarding, real fixture parsing, empty/`[None]` results, line grouping across boundaries, degenerate box dropping, inverse resize transforms, BGR conversion, multi-page PDF OCR, error wrapping, and persistence (63 total tests passing, 0 warnings).
- Document processing module (`server/src/act/document_processing/loader.py`) supporting file validation (`.pdf`, `.png`, `.jpg`, `.jpeg`), unique `document_id` generation, EXIF-aware image loading, and independent multi-page PDF rendering via `pymupdf`.
- Image preprocessing module (`server/src/act/preprocessing/image.py`) supporting RGB conversion, optional OpenCV denoising and CLAHE contrast enhancement, aspect-preserving or exact resizing, and forward/inverse `BoundingBox` transform tracking (`TransformMetadata`).
- Unit tests in `server/tests/test_document_processing.py` and `server/tests/test_preprocessing.py` (40 total tests passing across `server/tests/`).
- Canonical BIO label schema in `server/configs/labels.json` (57 entity types, 115 BIO labels covering common and activity-specific invoice fields, `ignore_label_id = -100`).
- Shared Pydantic v2 schemas under `server/src/act/schemas/`: `ocr.py` (`BoundingBox`, `OCRWord`, `OCRPageResult`, `OCRDocumentResult`), `extraction.py` (`ValidationStatus`, `ExtractedField`, `LineItem`, `CommonInvoiceFields`, `ActivityRecord`, `ExtractionResult`), and `labels.py` (`LabelSchema`, `load_label_schema`).
- Unit tests in `server/tests/test_schemas.py` (20 tests passing via `pytest`).
- Configured `[tool.pytest.ini_options]` (`pythonpath = ["src"]`, `testpaths = ["tests"]`) in `server/pyproject.toml`.
- Root [requirements.txt](requirements.txt) mirroring `server/pyproject.toml` Phase 1 dependencies, with CPU-only / non-GPU laptop installation instructions (`--extra-index-url https://download.pytorch.org/whl/cpu`) and cross-platform compatibility.
- Phase 1 Deep Learning directory structure under `server/src/act/` with modular packages for `schemas`, `document_processing`, `preprocessing`, `ocr`, `data`, `layoutlmv3`, `information_extraction`, and placeholders for Phases 2–3 (`data_validation`, `document_classification`, `activity_classification`, `scope_classification`, `emission_factors`, `carbon_calculation`).
- `server/configs/`, `server/models/` (gitignored), and `server/tests/` directories.
- Phase 1 ML/OCR dependencies in `server/pyproject.toml` (`torch`, `transformers`, `paddlepaddle`, `paddleocr`, `pillow`, `opencv-python-headless`, `pymupdf`, `pydantic`, `pyyaml`, `numpy`, `seqeval`, `scikit-learn`, `tqdm`, `accelerate`, and dev dependency `pytest`).
- Updated `server/.gitignore` to ignore `models/`, `outputs/`, and model weight files (`*.pt`, `*.pth`, `*.bin`, `*.safetensors`).

### Changed
- Pinned `server/.python-version` to `3.12` and `requires-python` to `>=3.12,<3.13` for PyTorch and PaddlePaddle/PaddleOCR wheel compatibility.
