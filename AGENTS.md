# AGENTS.md – ACT Project Instructions

## 1. Project Identity

Project Name: ACT – Automated Carbon Tracking.

Project Description:

ACT is an AI-powered carbon tracking platform that uses Optical Character Recognition (OCR), Deep Learning, and document intelligence to automatically extract relevant information from business invoices, classify activities into carbon accounting categories, and calculate organizational carbon emissions.

The primary goal is to automate manual carbon data collection and carbon footprint calculation.

## 2. Primary Development Objective

The system must:

1. Accept invoice documents.
2. Identify document types.
3. Extract text and bounding boxes using OCR.
4. Understand document content using LayoutLMv3.
5. Extract structured information.
6. Classify carbon-related activities.
7. Assign appropriate Scope 1, Scope 2, or Scope 3 categories.
8. Calculate carbon emissions using appropriate emission factors.
9. Present structured results and reports.

## 3. Technology Decisions

Initial Deep Learning architecture:

- Python
- PyTorch
- Hugging Face Transformers
- LayoutLMv3
- PaddleOCR
- Pillow
- OpenCV

Frontend:

- React
- Vite
- JavaScript / JSX

Backend, database, deployment and API framework must be finalized after inspecting the existing repository and requirements.

## 4. Deep Learning Architecture

The initial document understanding pipeline is:

Invoice Image
→ Image Preprocessing
→ PaddleOCR
→ OCR Tokens and Bounding Boxes
→ LayoutLMv3 Processor
→ Fine-tuned LayoutLMv3
→ Token Classification
→ Structured Information Extraction
→ Data Validation

Use LayoutLMv3 for token-level semantic field classification.

Use PaddleOCR as the external OCR engine.

Do not mix duplicate OCR outputs from the processor and PaddleOCR.

## 5. Supported Document Categories

Scope 1:
- Petrol invoices
- Diesel invoices
- LPG invoices
- Natural gas invoices
- Other fuel invoices
- Refrigerant and HVAC maintenance records

Scope 2:
- Electricity invoices
- Steam invoices
- Purchased heating invoices
- Purchased cooling invoices

Scope 3:
- Transportation invoices
- Freight invoices
- Business travel documents
- Water invoices
- Waste management invoices
- Purchased goods and materials invoices

Scope classification must consider the actual activity and organizational ownership or control. Document type alone must not determine the Scope.

## 6. Extraction Requirements

Extract common fields:

- Invoice number
- Invoice date
- Billing period
- Supplier name
- Customer name
- Total amount
- Tax amount
- Currency
- Line items

Extract activity-specific fields:

- Electricity consumption
- Fuel type
- Fuel quantity
- Gas consumption
- Steam quantity
- Transport mode
- Vehicle type
- Distance
- Cargo weight
- Water consumption
- Waste type
- Waste quantity
- Disposal method
- Material description

Preserve raw values, normalized values, units, confidence scores and source locations.

Never invent missing information.

## 7. Development Priority

Follow this implementation order:

Phase 1: Deep Learning and document extraction.

Phase 2: Data validation and carbon activity classification.

Phase 3: Carbon emission calculation engine.

Phase 4: Backend and model integration.

Phase 5: Frontend integration.

Phase 6: Authentication, security and deployment.

Do not prioritize authentication or unrelated frontend features before the Deep Learning pipeline is validated.

## 8. Model Training Requirements

- Use supervised token classification.
- Use BIO labels.
- Maintain a consistent label mapping.
- Annotate all supervised training and validation documents.
- Separate training, validation and testing documents.
- Avoid data leakage.
- Evaluate precision, recall, F1-score and field-level extraction accuracy.
- Save model checkpoints and training configurations.

## 9. Engineering Rules

- Inspect the existing repository before modifications.
- Preserve existing working functionality.
- Follow modular architecture.
- Write reusable components.
- Maintain consistent naming conventions.
- Do not duplicate existing functionality.
- Write tests for important components.
- Document significant architectural decisions.
- Avoid unnecessary dependencies.
- Never silently change major technology decisions.

## 10. Persistent Memory Rules

At the beginning of each development session:

1. Read AGENTS.md.
2. Read PROJECT_STATUS.md.
3. Read the relevant technical documentation.
4. Inspect the current repository.
5. Identify the current development phase.
6. Continue from the last completed task.

After each meaningful implementation:

1. Update PROJECT_STATUS.md.
2. Update CHANGELOG.md.
3. Update relevant technical documentation.
4. Record important architectural decisions.
5. Record incomplete tasks and known issues.
6. Identify the next logical task.

Do not claim that a feature is complete unless it has been implemented and tested.

Do not overwrite project decisions without documenting the reason.

## 11. Development Communication

Before implementing a major feature:

- Explain the proposed approach.
- Identify the files that will be created or modified.
- Explain dependencies.
- Identify possible limitations.

After implementation:

- Explain what was implemented.
- List modified files.
- Describe tests performed.
- Report actual test results.
- Mention known limitations.
- Identify the next task.

## Documentation Maintenance Rules

Before starting any development task:
1. Read `AGENTS.md`.
2. Read `PROJECT_STATUS.md`.
3. Refer to `docs/PROJECT_OVERVIEW.md`, `docs/REQUIREMENTS.md`, and `docs/SYSTEM_ARCHITECTURE.md` whenever relevant.

After completing a development task:
1. Update `PROJECT_STATUS.md` with completed work, pending work, issues, and the next task.
2. Update `REQUIREMENTS.md` if any project requirement has changed.
3. Update `SYSTEM_ARCHITECTURE.md` if the implementation architecture or data flow has changed.
4. Update `PROJECT_OVERVIEW.md` only if the project's overall scope, objectives, or technology direction has changed.
5. Update `AGENTS.md` only if persistent development instructions or conventions have changed.

Important:
- Never silently change the agreed project scope, requirements, extraction schema, model architecture, or development priorities.
- Do not document planned features as completed features.
- Keep documentation consistent with the actual code.
- Do not create additional documentation files unless required or explicitly requested.

Always prioritize correctness, modularity, reproducibility and maintainability.