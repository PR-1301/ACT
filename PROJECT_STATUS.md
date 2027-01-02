# ACT – Project Development Status

## Current Phase

Phase 4 – Lightweight FastAPI + MongoDB Backend Implemented & Offline-Tested (Live MongoDB Atlas & Colab Remote Inference Connection Pending); Domain-Specific Carbon Invoice Data & Phase 5 Frontend Pending.

## Overall Progress

Baseline `microsoft/layoutlmv3-base` token classification model fine-tuned and evaluated on RTX 3050 A (4 GB VRAM) achieving **`0.9350` `seqeval` F1** on the 444-doc held-out test set (`SROIE2019` + `CORD-1000`, 10 of 57 ACT entity types, ground-truth OCR boxes). Phases 2–3 offline modules are implemented and unit-tested. **Phase 4** backend API (`FastAPI + Uvicorn + PyMongo` via `CarbonStore` with `MongoCarbonStore` and `InMemoryCarbonStore`) is now implemented and offline-tested (`48 passed` across Phase 4, Phase 2–3, and schema tests; zero local `torch`/`transformers`/`paddleocr` loaded). Still pending: live MongoDB Atlas / local MongoDB connection verification, Colab Notebook `03` end-to-end API wiring, live PaddleOCR → LayoutLMv3 domain-invoice eval, annotated carbon-domain invoices, verified official emission factor dataset, Phase 5 React + Vite frontend UI, and Phase 6 auth/RBAC/deployment.

## Confirmed Technical Direction

- OCR: PaddleOCR (`paddleocr==2.10.0`, CPU wheel locally; `use_gpu` auto-detected in Colab)
- Document understanding: LayoutLMv3 (`microsoft/layoutlmv3-base`)
- Framework: PyTorch
- Model task: Token Classification
- Label format: BIO (`labels.json` v1.0.0 frozen at 57 entity types / 115 labels)
- Backend API: FastAPI + Uvicorn + `python-multipart` (local lightweight server delegating heavy AI to `RemoteInferenceClient`)
- Database: MongoDB via PyMongo (`dnspython` installed for Atlas `mongodb+srv://...` or local `mongodb://127.0.0.1:27017`; `InMemoryCarbonStore` for offline testing)
- Frontend: React + Vite (scaffold only)

## Current Development Focus

Phase 4 FastAPI + MongoDB backend is implemented and offline-tested. Next immediate work splits into connecting live MongoDB Atlas (`server/.env`) + Colab Notebook `03` (`ACT_INFERENCE_BASE_URL`), building **Phase 5** (React + Vite frontend under `client/`), and continuing the AI/Data track (tuning `fuel_bill/` OCR & `KEY:VALUE` splitting, annotating real carbon-domain invoices, and sourcing verified official emission factors).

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
- [x] Processed deduplicated, leakage-checked BIO JSONL splits generated locally under `server/src/datasets/processed/` (`has_leakage: false`; reproduced via `python -m act.data.prepare` on 2026-12-31):
  - `train`: 1,351 docs (`798` `cord-1000`, `553` `sroie2019`), 83,640 tokens (`25.09%` labeled); SROIE unmatched: `{address: 33, company: 17, date: 7, total: 2}`
  - `val`: 161 docs (`100` `cord-1000`, `61` `sroie2019`), 9,003 tokens (`25.44%` labeled); SROIE unmatched: `{address: 4, date: 1}`
  - `test`: 444 docs (`100` `cord-1000`, `344` `sroie2019`), 41,673 tokens (`17.19%` labeled); SROIE unmatched: `{address: 19, company: 13, date: 12, total: 1}`
- [x] Colab Notebooks `01` and `03` Step 4 fixed for Python 3.13+ (`numpy>=2.0,<3.0` on 3.13+ instead of hanging on `numpy<2.0` source build, `--prefer-binary`, visible pip output, install timeout; stale `KeyboardInterrupt` outputs cleared from Notebook `01`).
- [x] Latest local full test run (`server/.venv/bin/pytest -q server/tests`, 2027-01-01): `137 passed, 1 failed` (`138` total, `3.51s`) — sole failure is `test_inference_client.py::TestRemoteInferenceClient::test_real_loopback_http_roundtrip` caused by sandbox `http_proxy` intercepting `127.0.0.1` (HTTP 400 `Direct IP access is not allowed`).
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
- [x] Phase 4 lightweight backend & MongoDB persistence layer implemented locally (zero `torch`/`transformers`/`paddleocr` installed or loaded on the i7-1255U / 16 GB laptop):
  - Optional `backend` extra in `server/pyproject.toml` (`fastapi`, `uvicorn`, `pymongo`, `dnspython`, `python-multipart`) installed into `server/.venv`; `httpx` listed under `dev`.
  - `server/src/act/storage/` (`base.py`, `mongo.py`, `memory.py`) covering 7 collections (`documents`, `ocr_results`, `extraction_results`, `classification_results`, `emission_factors`, `emission_results`, `audit_logs`) with unique/query indexes, lazy `pymongo` import, `_id` stripping, and duplicate-key error mapping.
  - `server/src/act/api/` (`config.py`, `service.py`, `app.py`) + `server/src/main.py` + `server/.env.example` exposing `/health`, `/api/documents` (upload, list, detail, re-process), `/ocr`, `/extraction` (`GET`/`PATCH` with immutable `raw_extraction` and separate `manual_corrections`), `/classification`, `/scope/confirm`, `/calculate`, `/emissions`, `/api/reports/summary`, and `/api/emission-factors` (starts empty; cleanly returns `skipped_missing_factor` until verified factors are loaded).
  - `server/.gitignore` updated to ignore `uploads/`.
  - Offline verification (`server/tests/test_api_and_storage.py` + Phases 2–3 + schemas, 2027-01-02): **`48 passed in 21.08s`** (zero heavy ML imports verified; `main.py` import smoke check passed).
- [ ] Live MongoDB Atlas / local MongoDB connection verification (awaiting `MONGODB_URI` in `server/.env`).
- [ ] Live end-to-end backend ↔ Colab Notebook `03` remote inference check (`ACT_INFERENCE_BASE_URL`).
- [x] Model fine-tuned (`server/models/layoutlmv3-act/`, `microsoft/layoutlmv3-base`, 10 epochs on RTX 3050 A 4 GB VRAM, CUDA `fp16`, batch 1 / grad accum 8; best epoch `10`).
- [x] Model evaluated on held-out 444-doc `SROIE2019` + `CORD-1000` test set (`server/models/layoutlmv3-act/metrics.json`: **`final_test_metrics` `seqeval` F1 = `0.9350`**, `P = 0.9166`, `R = 0.9542`, `field_EM = 0.9542`, `doc_EM = 0.7197` — covers 10 of 57 ACT entity types using dataset ground-truth boxes).
- [x] Cleaned disposable checkpoints (`smoke/`, `checkpoint-9/`, `checkpoint-10/` deleted); `server/models/` reduced from `3.0 GB` to `485 MB` (`layoutlmv3-act/best/`, `metrics.json`, `training_config.json` retained).
- [x] Live end-to-end pipeline verified (`PaddleOCREngine → LayoutLMv3Predictor → extract_from_ocr_and_model`) on 3 sample images (`cuda`, `fp16=False` at inference):
  - `SROIE2019/test/img/X00016469670.jpg`: 4/4 fields extracted (`supplier_name`, `supplier_address`, `invoice_date` glued w/ timestamp, `total_amount`; `0.977–0.991` conf, `requires_review=False`).
  - `cord-1000/test/image/receipt_00000.png`: 6 spans extracted (`subtotal`, `tax_amount`, 2 split `line_items`); missed `TOTAL 60.000`, OCR misread `60.000 → E0.000` & `2 → 2-`.
  - `fuel_bill/receipt_001.png`: `0` spans extracted, `requires_review=True` (expected domain shift + PP-OCRv3 key:value gluing like `AMOUNT:500.00`, `DATE:2026-01-0107:00`).
- [x] Single-command faculty demo runner added (`server/src/act/demo.py`, `python -m act.demo`) selecting a fresh unseen test image per run (`used_images.json`), saving `ocr.json`, `extraction.json`, `validation.json`, and `annotated.png` (verified across 2 live consecutive runs: `X51005268275`, `X51007846266` + 3 unit tests passing in `test_demo.py`).
- [ ] Dataset collection finalized (domain-specific carbon invoices still needed; `fuel_bill/` has 252 unlabeled synthetic single-template PNGs).
- [ ] Inference pipeline completed (still needs tuning/validation on real carbon-domain invoices).
- [ ] Structured extraction validated (on real carbon-domain invoices with live PaddleOCR).

## Pending Tasks

1. Tune PaddleOCR on `fuel_bill/` (`det_limit_side_len=1440` + CLAHE) and handle glued `KEY:VALUE` tokens (e.g., `AMOUNT:500.00`, `DATE:2026-01-0107:00`) via Colab Notebook `01` or local CLI.
2. Share `server/models/layoutlmv3-act/` (`485 MB`, gitignored) with teammate (e.g., Hugging Face Hub private repo or Google Drive) so both laptops can run `python -m act.demo`.
3. Optionally re-run Colab Notebook `02` (T4 GPU) for faster future re-training once domain-specific invoices are added *(baseline `SROIE2019` + `CORD-1000` run is already completed locally on RTX 3050 A)*.
4. Execute `notebooks/03_colab_inference_api.ipynb` in Google Colab if remote GPU inference is needed for the CPU-only teammate laptop.
5. Finalize document type taxonomy, collect/annotate real domain-specific carbon invoices (electricity, fuel, gas, steam, water, freight, waste, materials), and prepare a verified emission factor dataset.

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
- GPU workstation laptop: NVIDIA GeForce RTX 3050 A Laptop GPU (4 GB VRAM); `server/configs/train_layoutlmv3.yaml` uses batch size 1, gradient accumulation 8, fp16, and `gradient_checkpointing: false`.
- Teammate laptop: Intel Core i7-1255U, 16 GB RAM, Intel Iris Xe Graphics (no dedicated NVIDIA GPU); Google Colab T4 GPU notebooks (`notebooks/01–03`) offload heavy OCR tuning, LayoutLMv3 training/eval, and optional hosted inference.
- Google Colab currently runs Python `3.13.18` by default; `paddlepaddle-gpu` wheels may be unavailable on 3.13 / CUDA 13.0 (falling back to CPU `paddlepaddle`). Notebooks `01` and `03` use `numpy>=2.0,<3.0` on Python 3.13+ and `numpy>=1.26,<2.0` on Python `<3.13`. **Untested:** `paddleocr==2.10.0` + `numpy>=2.0` has not yet been verified live inside Colab Python 3.13.
- Notebook repo URL currently points to `https://github.com/PRAVEEN-D194/Carbon-IQ.git` (`branch: praveen`); confirm alignment if both teammates push to different remotes/branches.
- Backend API framework selected: **FastAPI + Uvicorn + `python-multipart`** (lightweight local entrypoint `server/src/main.py`; heavy OCR/LayoutLMv3 delegated via `RemoteInferenceClient`).
- Database selected: **MongoDB** via PyMongo (`dnspython` enables Atlas `mongodb+srv://...` SRV URIs or local `mongodb://127.0.0.1:27017`; `InMemoryCarbonStore` for offline testing).
- Final emission factor sources not finalized (Phase 3 registry & Phase 4 `/api/emission-factors` intentionally ship empty with no fabricated factors; `/calculate` returns `skipped_missing_factor` until official factors are loaded).
- Phase 4 backend currently runs in single-tenant local dev mode (authentication, RBAC, organization isolation, and object storage migration are deferred to Phase 6).
- Live MongoDB Atlas connectivity and `uploads/` persistence under real remote traffic are untested until the user configures `server/.env` (`MONGODB_URI`, `ACT_INFERENCE_BASE_URL`).
- Production deployment strategy not finalized.

## Baseline Model Metrics

| Run | Environment | Best Epoch | Precision (`seqeval`) | Recall (`seqeval`) | F1 (`seqeval`) | Token Acc | Field EM | Doc EM | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Smoke test (2 epochs, 64/32/32) | RTX 3050 A 4 GB (CUDA `fp16`) | 2 | 0.0000 | 0.0000 | 0.0000 | 0.8481 (val) / 0.8612 (test) | 0.0000 | 0.0000 | `smoke/` artifacts later deleted (verified pipeline runs cleanly) |
| Full baseline — **Val** (161 docs, 1,160 spans) | RTX 3050 A 4 GB (CUDA `fp16`, bs=1, ga=8) | 10 | 0.9546 | 0.9612 | 0.9579 | 0.9851 | 0.9612 | 0.7640 | `val_loss=0.1143` (lowest `val_loss=0.1013`, peak `doc_EM=0.8012` at epoch 6) |
| Full baseline — **Test** (444 docs, 2,337 spans) | RTX 3050 A 4 GB (CUDA `fp16`, bs=1, ga=8) | 10 | 0.9166 | 0.9542 | **0.9350** | 0.9870 | 0.9542 | 0.7197 | `server/models/layoutlmv3-act/metrics.json`; `loss=0.0820`; 10/57 entities, GT boxes |

### Per-Entity Test Breakdown (`final_test_metrics`, `server/models/layoutlmv3-act/metrics.json`)

| Entity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `INVOICE_DATE` | 0.9794 | 1.0000 | 0.9896 | 333 |
| `LINE_ITEM_QUANTITY` | 0.9604 | 0.9909 | 0.9754 | 220 |
| `LINE_ITEM_AMOUNT` | 0.9354 | 0.9801 | 0.9572 | 251 |
| `SUPPLIER_NAME` | 0.9306 | 0.9728 | 0.9513 | 331 |
| `SUBTOTAL` | 0.9275 | 0.9697 | 0.9481 | 66 |
| `TAX_AMOUNT` | 0.9130 | 0.9545 | 0.9333 | 44 |
| `SUPPLIER_ADDRESS` | 0.8739 | 0.9385 | 0.9050 | 325 |
| `LINE_ITEM_DESCRIPTION` | 0.8973 | 0.9077 | 0.9025 | 260 |
| `TOTAL_AMOUNT` | 0.8710 | 0.9205 | 0.8950 | 440 |
| `LINE_ITEM_UNIT_PRICE` | 0.9077 | 0.8806 | 0.8939 | 67 |

*(Caveats: all remaining 47 carbon-specific ACT entity types have 0 training examples so far; metrics use dataset ground-truth boxes rather than live PaddleOCR output; `val_loss` rose slightly after epoch 6 indicating mild late-epoch overfitting.)*

## Next Development Task

1. Configure `server/.env` from `server/.env.example` with a MongoDB Atlas (free tier) or local MongoDB `MONGODB_URI` and verify `GET /health` reports `database_ready: true` (plus optionally connect `ACT_INFERENCE_BASE_URL` from Colab Notebook `03`).
2. Start **Phase 5**: build the React + Vite frontend under `client/` (document upload, status tracking, extraction review/corrections, Scope context confirmation, emission factor management, Scope 1/2/3 dashboard, and summary reports).
3. In parallel on the AI/Data track: benchmark `fuel_bill/` OCR settings (`det_limit_side_len=1440` + `enhance_contrast=True`) and `KEY:VALUE` splitting, collect/annotate real domain-specific carbon invoices via Label Studio (`act/data/annotation.py`), and load a verified official emission factor JSON dataset via `EMISSION_FACTORS_PATH` or `POST /api/emission-factors`.
