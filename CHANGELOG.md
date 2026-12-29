# Changelog

All notable changes to ACT (Automated Carbon Tracking) will be documented in this file.

## [Unreleased]

### Added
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
