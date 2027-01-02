# Changelog

All notable changes to ACT (Automated Carbon Tracking) will be documented in this file.

## [Unreleased]

### Fixed
- Fixed Colab Python 3.13 install hang in `notebooks/01_paddleocr_tuning_and_batch_ocr.ipynb` and `notebooks/03_colab_inference_api.ipynb` (select `numpy>=2.0,<3.0` on Python 3.13+ instead of compiling `numpy<2.0` from source, keep `numpy>=1.26,<2.0` on Python `<3.13`, use `--prefer-binary --progress-bar off` with a 300s timeout, and catch `TimeoutExpired` on `paddlepaddle-gpu` fallback). Cleared stale `KeyboardInterrupt` run outputs and restored canonical top-level notebook metadata ordering in Notebook `01`.
- Replaced deprecated `import fitz` with `import pymupdf` in `server/src/act/document_processing/loader.py` and `server/tests/test_document_processing.py` (clears `FutureWarning`).
- Composited transparent images (`RGBA`, `LA`, `PA`, and palette `P` with transparency) onto a white background before converting to RGB in `loader.py` and `server/src/act/preprocessing/image.py`.
- Added explicit `pdf.needs_pass` check for password-protected PDFs and wrapped `Image.DecompressionBombError` in `DocumentProcessingError` in `loader.py`.
- Rejected `validation_status="valid"` when `raw_value is None` in `server/src/act/schemas/extraction.py`.
- Added 6 unit tests covering these edge cases (46 total tests passing, 0 warnings).

### Added
- Phase 4 lightweight FastAPI + MongoDB backend integration (zero heavy ML dependencies loaded locally):
  - Declared optional `backend` dependencies (`fastapi>=0.115`, `uvicorn>=0.30`, `pymongo>=4.10`, `dnspython>=2.6`, `python-multipart>=0.0.9`) and dev dependency `httpx>=0.27` in `server/pyproject.toml`; installed backend packages into `server/.venv` and added `uploads/` to `server/.gitignore`.
  - Added `server/src/act/storage/` (`base.py`, `memory.py`, `mongo.py`, `__init__.py`) implementing `CarbonStore` across 7 collections (`documents`, `ocr_results`, `extraction_results`, `classification_results`, `emission_factors`, `emission_results`, `audit_logs`) with lazy `pymongo` import, Atlas SRV + local MongoDB support, idempotent index creation, `_id` stripping, and duplicate-key error mapping.
  - Added `server/src/act/api/` (`config.py`, `service.py`, `app.py`, `__init__.py`), wired `server/src/main.py`, and created `server/.env.example`. Coordinates upload validation, background processing via `RemoteInferenceClient`, immutable `raw_extraction` with separate `manual_corrections` audit trail, context-aware Scope confirmation, decoupled emission calculations (empty registry returns `skipped_missing_factor`), factor management, and summary aggregation.
  - Added offline unit/integration tests in `server/tests/test_api_and_storage.py` (48 passed across Phase 4, Phases 2–3, and schema tests; verified zero `torch`/`transformers`/`paddle`/`paddleocr` imports).
- Single-command faculty demo runner (`server/src/act/demo.py`, `python -m act.demo`) running `PaddleOCR -> LayoutLMv3 -> Extraction -> Phase 2 Validation`, auto-selecting a previously unseen held-out test image each run (`server/outputs/demo/used_images.json`, `--source {both,sroie,cord,fuel_bill}`, `--image`, `--reset-history`), saving `ocr.json`, `extraction.json`, `validation.json`, and bounding-box-annotated `annotated.png`, plus offline unit tests in `server/tests/test_demo.py` (3 passed).
- Ran live end-to-end inference check (`PaddleOCREngine → LayoutLMv3Predictor → extract_from_ocr_and_model`) using `server/models/layoutlmv3-act/best/` on held-out `SROIE2019/test/X00016469670.jpg` (4/4 fields extracted), `cord-1000/test/receipt_00000.png` (6 spans; exposed `TOTAL` miss, 2-row line-item split, and `E0.000` OCR typo), and `fuel_bill/receipt_001.png` (0 spans, `requires_review=True` due to domain shift and `KEY:VALUE` OCR gluing). Deleted disposable `smoke/`, `checkpoint-9/`, and `checkpoint-10/` folders (`server/models/` now `485 MB`).
- Completed first baseline `microsoft/layoutlmv3-base` fine-tuning run locally on RTX 3050 A (4 GB VRAM, CUDA `fp16`, 10 epochs, batch 1 / grad accum 8; artifacts gitignored under `server/models/layoutlmv3-act/`). Held-out 444-doc `SROIE2019` + `CORD-1000` test metrics (`metrics.json`): `seqeval` F1 `0.9350` (`P=0.9166`, `R=0.9542`), `field_exact_match=0.9542`, `document_exact_match=0.7197` (10 of 57 ACT entity types, ground-truth OCR boxes).
- Phase 3 lightweight emission factor registry and carbon calculation engine (zero heavy ML deps, no fabricated official emission factors hardcoded):
  - `server/src/act/emission_factors/registry.py` (`EmissionFactor`, `EmissionFactorQuery`, `EmissionFactorMatch`, `EmissionFactorRegistry` with JSON load/save, duplicate ID rejection, exact region/year/Scope 2 method matching, explicit `allow_global_fallback` warnings, and `AmbiguousEmissionFactorError`).
  - `server/src/act/carbon_calculation/units.py` (explicit same-dimension unit conversions for energy, volume, mass, distance, emissions, and passenger count; rejects cross-dimension conversions).
  - `server/src/act/carbon_calculation/calculator.py` (`calculate_emissions`, `calculate_scope2_dual`, `aggregate_emissions` with strict refusal on review-required/unclassified/missing-data/missing-factor/unit-mismatch inputs, exact formula strings, UTC timestamps, and full source provenance).
  - Offline unit tests in `server/tests/test_carbon_calculation.py` (23 passed across Phase 2–3 tests in 0.53s, 0 warnings).
- Phase 2 lightweight classification layers (zero heavy ML deps):
  - `server/src/act/document_classification/classifier.py` (16 categories + `UNKNOWN`, conflict detection when `second_score >= 0.7` or within `ambiguity_margin`, no Scope field).
  - `server/src/act/activity_classification/classifier.py` (`ActivityType` enum, field-first classification with low-confidence document fallback marked `requires_review`, no Scope field).
  - `server/src/act/scope_classification/classifier.py` (context-aware Scope 1/2/3 via `OrganizationalContext`, returning `UNCLASSIFIED` + `requires_review=True` when control/energy/water methodology context is missing, plus auditable manual overrides).
  - Lightweight offline unit tests in `server/tests/test_classification.py` (16 passed across Phase 2 tests in 0.39s, 0 warnings).
- Phase 2 lightweight data validation and normalization module under `server/src/act/data_validation/` (`parsers.py`, `validator.py`):
  - Date parser (ISO, unambiguous DMY/MDY, text months, flags ambiguous numeric dates like `03/04/2026`), US/EU/currency-prefixed number parser, explicit unit alias registry (flags ambiguous `"Units"` unless overridden by approved rule), and ISO 4217 currency normalizer (never guesses bare `"$"`).
  - `validate_extraction_result` and `compute_duplicate_fingerprint` producing immutable `ValidatedDocumentResult` reports with mandatory field checks, billing-period ordering, `subtotal + tax ≈ total`, line-item math, meter reading reversal/delta checks, duplicate detection, and raw-value preservation.
  - Lightweight offline tests in `server/tests/test_data_validation.py` (8 passed in 0.39s, 0 warnings).
- Label Studio annotation workflow bridge (`server/src/act/data/annotation.py`) connecting Notebook 01 OCR JSON outputs to manual annotation of all 57 frozen `labels.json` v1.0.0 entities and back into validated `TrainingSample` JSONLs (`labels` text spans + `rectanglelabels` boxes, skipping unannotated tasks, rejecting unknown labels).
- Lightweight local remote-inference CLI (`server/src/act/inference_client/cli.py`, `python -m act.inference_client.cli health|extract`) reading `ACT_INFERENCE_API_KEY` from env vars with zero local `torch`/`paddleocr` imports.
- Offline unit tests in `server/tests/test_annotation.py` and CLI tests in `server/tests/test_inference_client.py` (13 passed in 3.00s, 0 warnings).
- Remote AI inference API bridge for Carbon Bridge (zero local `torch`, `paddleocr`, or `fastapi` required on the laptop):
  - `server/src/act/inference_client/client.py` (`RemoteInferenceConfig`, shared `PageImagePayload` / `OCRRequestPayload` / `PredictRequestPayload` / `HealthResponse`, base64 image helpers, stdlib `urllib.request` `RemoteInferenceClient` with `X-API-Key` support, and `run_ocr_and_extract_locally`).
  - `server/src/act/inference_server/app.py` (`create_inference_app` lazy-importing FastAPI to expose `/health`, `/ocr`, `/predict`, and `/extract` with constant-time API key verification).
  - `notebooks/03_colab_inference_api.ipynb` (Colab GPU FastAPI server launcher with Drive checkpoint loading, health check, and optional Cloudflare quick tunnel instructions).
  - Lightweight offline unit tests in `server/tests/test_inference_client.py` (8 passed in 2.48s, 0 warnings).
- Google Colab GPU workflow for Carbon Bridge (keeping all heavy AI/ML off the local i7-1255U / 16 GB RAM / no-NVIDIA-GPU laptop while leaving existing `act` modules and `train_layoutlmv3.yaml` unchanged):
  - `server/configs/train_layoutlmv3_colab.yaml` tuned for Colab T4 (16 GB VRAM: `per_device_train_batch_size: 4`, `gradient_accumulation_steps: 2`, Google Drive paths, `apply_ocr: false`).
  - `notebooks/01_paddleocr_tuning_and_batch_ocr.ipynb` reusing `act.ocr.PaddleOCREngine` and `act.preprocessing.PreprocessConfig` to benchmark `det_limit_side_len=960`, `1440`, and `1440 + CLAHE` on `fuel_bill/`, save standardized `OCRDocumentResult` JSONs to Drive, and export a zip archive.
  - `notebooks/02_layoutlmv3_train_eval_export.ipynb` reusing `act.data`, `act.layoutlmv3`, and `act.information_extraction` for GPU check, Drive mount, leakage-checked data verification, smoke-test toggle, fine-tuning, `seqeval` + field exact-match reporting, real-checkpoint `ExtractionResult` verification, and Drive model export with SHA-256 checksum.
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
