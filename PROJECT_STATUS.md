# ACT – Project Development Status

## Current Phase

Phase 1 – Deep Learning and Document Intelligence.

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
- [x] Unit tests for schemas, document processing, and preprocessing passing (`server/tests/`, 46 passed, 0 warnings).
- [x] Hardening fixes applied (`import pymupdf`, white-background alpha compositing, password-protected PDF check, `DecompressionBombError` wrapping, `raw_value=None` + `VALID` rejection).
- [ ] Dataset collection finalized (domain-specific carbon invoices still needed).
- [ ] Annotation pipeline implemented.
- [ ] Training pipeline implemented.
- [ ] Model fine-tuned.
- [ ] Model evaluated.
- [ ] Inference pipeline completed.
- [ ] Structured extraction validated.

## Pending Tasks

1. Finalize document type taxonomy and collect/select domain-specific carbon invoice datasets (evaluating `IDSEM` and `invoice-extraction-benchmark` alongside local `SROIE2019`/`cord-1000`).
2. Implement PaddleOCR wrapper (`server/src/act/ocr/`).
3. Build dataset preparation / annotation workflow and converters.
4. Fine-tune LayoutLMv3 (`microsoft/layoutlmv3-base`).
5. Evaluate field-level extraction performance and validate structured extraction.

## Known Decisions

- Use PaddleOCR separately for OCR (`apply_ocr=False` in `LayoutLMv3Processor`).
- Use LayoutLMv3 (`microsoft/layoutlmv3-base`) for semantic document understanding (ignore bundled LayoutLM v1 inside `SROIE2019`).
- Keep extraction and carbon calculation separate.
- Process PDF pages independently.
- Support variable-size source documents.
- Keep Scope classification dependent on activity context.
- Pin Python `3.12` (`>=3.12,<3.13`) in `server/`.

## Known Limitations / Open Decisions

- Dataset size and domain-specific invoice sources not finalized (`SROIE2019`/`cord-1000` are retail receipts).
- Annotation tool not finalized.
- GPU VRAM is 4 GB (RTX 3050 A Laptop GPU); training config uses batch size 1, gradient accumulation 8, fp16, and gradient checkpointing.
- Final backend framework not finalized.
- Database not finalized.
- Final emission factor sources not finalized.
- Production deployment strategy not finalized.

## Next Development Task

Implement the PaddleOCR wrapper under `server/src/act/ocr/` returning standardized `OCRPageResult` / `OCRDocumentResult` outputs (word-level tokens, bounding boxes, recognition confidence, page metadata), with mocked unit tests and a smoke test.
