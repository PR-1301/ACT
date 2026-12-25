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
- [ ] Dataset collection finalized.
- [ ] Annotation pipeline implemented.
- [ ] Training pipeline implemented.
- [ ] Model fine-tuned.
- [ ] Model evaluated.
- [ ] Inference pipeline completed.
- [ ] Structured extraction validated.

## Pending Tasks

1. Inspect existing repository.
2. Finalize document type taxonomy.
3. Finalize extraction schema.
4. Collect representative invoice datasets.
5. Implement OCR preprocessing.
6. Build annotation workflow.
7. Prepare LayoutLMv3 training data.
8. Fine-tune the model.
9. Evaluate field-level extraction performance.

## Known Decisions

- Use PaddleOCR separately for OCR.
- Use LayoutLMv3 for semantic document understanding.
- Keep extraction and carbon calculation separate.
- Process PDF pages independently.
- Support variable-size source documents.
- Keep Scope classification dependent on activity context.

## Known Limitations / Open Decisions

- Dataset size not finalized.
- Annotation tool not finalized.
- Final backend framework not finalized.
- Database not finalized.
- Final emission factor sources not finalized.
- Production deployment strategy not finalized.

## Next Development Task

Inspect the existing repository and establish the initial Deep Learning project structure without disrupting existing files.
