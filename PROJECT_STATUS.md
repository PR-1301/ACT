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
- [ ] Dataset collection finalized.
- [ ] Annotation pipeline implemented.
- [ ] Training pipeline implemented.
- [ ] Model fine-tuned.
- [ ] Model evaluated.
- [ ] Inference pipeline completed.
- [ ] Structured extraction validated.

## Pending Tasks

1. Finalize document type taxonomy and canonical BIO label schema (`server/configs/labels.json`).
2. Finalize Pydantic schemas for OCR output and structured extraction (`server/src/act/schemas/`).
3. Collect/select representative invoice datasets (evaluating `IDSEM` and `invoice-extraction-benchmark` alongside `SROIE2019`/`cord-1000`).
4. Implement document processing & image preprocessing (`server/src/act/document_processing/`, `server/src/act/preprocessing/`).
5. Implement PaddleOCR wrapper (`server/src/act/ocr/`).
6. Build dataset preparation / annotation workflow.
7. Fine-tune LayoutLMv3 (`microsoft/layoutlmv3-base`).
8. Evaluate field-level extraction performance and validate structured extraction.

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

Finalize `server/configs/labels.json` (canonical BIO label mapping) and Pydantic schemas under `server/src/act/schemas/` for OCR page output and structured extraction output, with unit tests.
