# ACT – Project Development Status

## Current Phase

Phase 1 – Colab GPU Validation Pending; Phases 2–3 Local Modules Implemented (Offline-Tested).

## Overall Progress

Project planning and architecture definition.

## Confirmed Technical Direction

- OCR: PaddleOCR
- Document understanding: LayoutLMv3
- Framework: PyTorch
- Model task: Token Classification
- Label format: BIO
- Frontend: React + Vite

## Current Development Focus

Complete the Deep Learning pipeline before developing the carbon calculation engine and full application integration.

## Completed Tasks

- [x] Project objective defined.
- [x] Initial system architecture defined.
- [x] Document categories identified.
- [x] Initial extraction fields identified.
- [x] PaddleOCR + LayoutLMv3 architecture selected.
- [x] Initial BIO label schema drafted.
- [x] Existing repository inspected and assessed.
- [x] Server Python version pinned to 3.12 for PyTorch/PaddleOCR compatibility.
- [x] Phase 1 modular package structure created under `server/src/act/`, `server/configs/`, `server/models/`, and `server/tests/`.
- [x] Phase 1 dependencies installed via `uv sync` and import/CUDA verified (`torch 2.16.0+cu132`, `transformers 5.27.1`, `paddlepaddle 3.3.1`, `paddleocr 2.10.0`).
- [x] `CHANGELOG.md` created and `server/.gitignore` updated for model outputs.
- [x] Canonical BIO label schema created (`server/configs/labels.json`, 57 entity types / 115 labels).
- [x] Pydantic schemas implemented for OCR output (`ocr.py`), structured extraction (`extraction.py`), and BIO label validation/loading (`labels.py`) under `server/src/act/schemas/`.
- [x] Schema unit tests added and passing (`server/tests/test_schemas.py`, 20 passed).
- [x] `cord-1000` and `SROIE2019` datasets downloaded locally to `server/src/datasets/` (gitignored).
- [x] Document processing implemented (`server/src/act/document_processing/loader.py`: file validation, EXIF-safe image loading, multi-page PDF rendering via `pymupdf`).
- [x] Image preprocessing implemented (`server/src/act/preprocessing/image.py`: RGB conversion, optional OpenCV denoise/CLAHE contrast, resize with forward/inverse bbox transform tracking).
- [x] Unit tests for schemas, document processing, preprocessing, and OCR passing (`server/tests/`, 63 passed, 0 warnings).
- [x] Hardening fixes applied (`import pymupdf`, white-background alpha compositing, password-protected PDF check, `DecompressionBombError` wrapping, `raw_value=None` + `VALID` rejection).
- [x] PaddleOCR wrapper implemented (`server/src/act/ocr/paddle_ocr.py`) with CPU-safe defaults (`use_gpu=False`, `enable_mkldnn=False`), `drop_score` mapped from `min_confidence`, configurable `det_limit_side_len`, `[None]`/empty page handling, line grouping before sorting, degenerate box filtering, inverse coordinate mapping, and JSON persistence.
- [x] Real one-image PaddleOCR inference verified (`paddleocr 2.10.0` + `paddlepaddle 3.3.1`, `enable_mkldnn=False`) on `fuel_bill/receipt_001.png` and saved as `server/tests/fixtures/paddleocr_raw_sample.json`.
- [x] Dataset pipeline implemented under `server/src/act/data/` (`samples.py`, `split.py`, `converters.py`, `dataset.py`, `prepare.py`) keeping `server/configs/labels.json` v1.0.0 frozen at 57 entity types / 115 labels.
- [x] Processed deduplicated, leakage-checked BIO JSONL splits generated under `server/src/datasets/processed/` (`train`: 1,351 docs, `val`: 161 docs, `test`: 444 docs; `has_leakage: false`; 17 exact-image duplicates removed across SROIE2019 and CORD-1000).
- [x] Unit tests for schemas, document processing, preprocessing, OCR, data, LayoutLMv3, and information extraction passing (`server/tests/`, 99 passed, 0 warnings).
- [x] LayoutLMv3 pipeline implemented under `server/src/act/layoutlmv3/` (`config.py`, `model.py`, `evaluate.py`, `train.py`, `infer.py`) with `apply_ocr=False` enforcement, CPU/GPU `fp16` fallback, sliding-window training/inference, `seqeval` + field/document exact-match metrics, best-checkpoint test evaluation, and checkpoint pruning.
- [x] BIO span reconstruction and structured extraction implemented under `server/src/act/information_extraction/` (`reconstructor.py`, `extractor.py`) producing validated `ExtractionResult` JSON with union bboxes, model/OCR review flags, row-grouped line items, per-page activity records (`activity_type=None`), and full `raw_fields` provenance (no invented values, no normalization, no Scope assignment).
- [x] Google Colab GPU workflow prepared for Carbon Bridge (preserving local i7-1255U / 16 GB RAM / no-NVIDIA-GPU laptop for lightweight work only):
  - `server/configs/train_layoutlmv3_colab.yaml` (T4 16 GB VRAM profile: batch 4, grad accum 2, Drive paths, `apply_ocr=false`).
  - `notebooks/01_paddleocr_tuning_and_batch_ocr.ipynb` (Drive mount, PaddleOCR 2.10.0 tuning benchmark on `fuel_bill/`, batch OCR JSON export).
  - `notebooks/02_layoutlmv3_train_eval_export.ipynb` (GPU check, Drive mount, leakage-checked dataset prep/verify, smoke-test toggle, `train_layoutlmv3`, `seqeval` + field EM metrics, sample `LayoutLMv3Predictor` + `extract_structured_document` verification, Drive zip export).
  - Remote inference API bridge: `server/src/act/inference_client/client.py` (stdlib HTTP + Pydantic client, zero `torch`/`paddleocr` imports locally), `server/src/act/inference_client/cli.py` (local CLI reading `ACT_INFERENCE_API_KEY`), `server/src/act/inference_server/app.py` (lazy-imported FastAPI server exposing `/health`, `/ocr`, `/predict`, `/extract`), `notebooks/03_colab_inference_api.ipynb`, and `server/tests/test_inference_client.py` (9 lightweight offline tests passing).
  - Annotation workflow bridge: `server/src/act/data/annotation.py` (Label Studio XML config for all 57 frozen `labels.json` v1.0.0 entities, OCR JSON → task export, and `labels` + `rectanglelabels` import into validated `TrainingSample`s) with `server/tests/test_annotation.py` (4 lightweight offline tests passing).
- [x] Annotation pipeline code implemented (Label Studio export/import bridge; tool choice/actual labeling of domain-specific carbon invoices still pending).
- [x] Phase 2 data validation & normalization implemented locally (`server/src/act/data_validation/`: `parsers.py`, `validator.py`) with 8 lightweight offline tests passing in 0.39s.
- [x] Phase 2 classification layers implemented locally (`document_classification/`, `activity_classification/`, `scope_classification/` — strictly decoupled with context-aware Scope 1/2/3 rules and explicit water methodology) with 8 lightweight offline tests passing (16 total Phase 2 tests in 0.39s).
- [x] Phase 3 emission factor registry & carbon calculation engine implemented locally (`emission_factors/registry.py`, `carbon_calculation/units.py`, `carbon_calculation/calculator.py` — no hardcoded official factor values, explicit dimensional unit conversions, Scope 2 location/market dual support, strict refusal guards, traceable aggregation) with 7 lightweight offline tests passing (23 Phase 2–3 tests in 0.53s).
- [ ] Dataset collection finalized (domain-specific carbon invoices still needed; `fuel_bill/` has 252 unlabeled synthetic single-template PNGs).
- [ ] Model fine-tuned.
- [ ] Model evaluated.
- [ ] Inference pipeline completed.
- [ ] Structured extraction validated.

## Pending Tasks

1. Push the Colab notebooks, config, and inference API bridge to branch `praveen`, and upload datasets (`processed/`, `SROIE2019/`, `cord-1000/`, `fuel_bill/`) to Google Drive under `MyDrive/carbon-bridge/datasets/`.
2. Execute `notebooks/01_paddleocr_tuning_and_batch_ocr.ipynb` in Google Colab to tune PaddleOCR (`det_limit_side_len=960` vs `1440` vs `1440 + CLAHE`) on dot-matrix `fuel_bill/` receipts.
3. Execute `notebooks/02_layoutlmv3_train_eval_export.ipynb` in Google Colab (T4 GPU) — smoke test first, then full 10-epoch run — and record baseline `seqeval` F1 and field exact match.
4. Execute `notebooks/03_colab_inference_api.ipynb` in Google Colab to verify live remote calls from the local laptop via `RemoteInferenceClient` (without loading models locally).
5. Finalize document type taxonomy and collect/annotate domain-specific carbon invoice datasets (electricity, fuel, gas, steam, water, freight, waste, materials).

## Known Decisions

- Use PaddleOCR separately for OCR (`apply_ocr=False` in `LayoutLMv3Processor`).
- Use LayoutLMv3 (`microsoft/layoutlmv3-base`) for semantic document understanding (ignore bundled LayoutLM v1 inside `SROIE2019`).
- Keep extraction and carbon calculation separate.
- Process PDF pages independently.
- Support variable-size source documents.
- Keep Scope classification dependent on activity context.
- Pin Python `3.12` (`>=3.12,<3.13`) in `server/`.
- Keep `server/configs/labels.json` v1.0.0 frozen at 57 entity types / 115 labels (deferring/omitting `REFRIGERANT_*` and dedicated `STEAM_UNIT` labels; `STEAM_CONSUMPTION` reuses `ENERGY_UNIT`).

## Known Limitations / Open Decisions

- Dataset size and domain-specific invoice sources not finalized (`SROIE2019`/`cord-1000` are retail receipts; `fuel_bill/` contains 252 unlabeled synthetic single-template receipts).
- At `det_limit_side_len=960`, PaddleOCR on `fuel_bill/receipt_001.png` (660×1348 dot-matrix) produced minor recognition errors (e.g., `VOLUME LTR]:4.831` instead of `VOLUME (LTR) : 4.83 lt`, `DATE:2026-01-0107:00`, `RECEIPT N0:5409`, `Ep Madurai`); higher `det_limit_side_len` or contrast enhancement should be evaluated before weak-labeling.
- Annotation tool not finalized.
- GPU VRAM is 4 GB (RTX 3050 A Laptop GPU); training config uses batch size 1, gradient accumulation 8, fp16, and gradient checkpointing.
- Primary development laptop has Intel Core i7-1255U, 16 GB RAM, Intel Iris Xe Graphics, and no dedicated NVIDIA GPU — all heavy AI/ML workloads (PaddleOCR tuning/batches, LayoutLMv3 training/evaluation/inference) run exclusively on Google Colab GPU (or hosted GPU API), not locally.
- Final backend framework not finalized.
- Database not finalized.
- Final emission factor sources not finalized.
- Production deployment strategy not finalized.

## Next Development Task

Choose Phase 4 backend API framework + database (e.g., FastAPI + SQLite for local dev, or check `server/pyproject.toml` before adding dependencies) and integrate the full local pipeline (`loader → RemoteInferenceClient → information_extraction → data_validation → document/activity/scope classification → carbon_calculation`) with async job tracking, plus a real verified emission factor dataset. In parallel on Google Colab GPU: run Notebooks `01 → 02 → 03` and paste back OCR previews and `metrics.json` to close Phase 1 validation.
