# ACT – System Architecture

## 1. Introduction

This document describes the technical architecture of ACT (Automated Carbon Tracking).

It defines the major system components, their responsibilities, data flow, Deep Learning pipeline, information extraction process, classification architecture, and carbon calculation workflow.

The architecture follows a modular design in which OCR, document understanding, extraction, classification, carbon calculations, and application services operate as separate components.

## 2. High-Level Architecture

ACT consists of the following major layers:

1. Client Layer.
2. Document Processing Layer.
3. OCR Layer.
4. Deep Learning Layer.
5. Information Extraction Layer.
6. Classification Layer.
7. Carbon Calculation Layer.
8. Data Management Layer.
9. Reporting Layer.

### 2.1 Overall Architecture

User
↓
React Frontend
↓
Backend API
↓
Document Upload and Validation
↓
Document Preprocessing
↓
PaddleOCR
↓
OCR Tokens and Bounding Boxes
↓
LayoutLMv3
↓
Token Classification
↓
Structured Information Extraction
↓
Data Validation and Normalization
↓
Carbon Activity Classification
↓
Scope Classification
↓
Carbon Calculation Engine
↓
Database Storage
↓
Dashboard and Reporting

## 3. Client Layer

### Technology

- React.
- Vite.
- JavaScript.
- CSS.

### Responsibilities

The client layer provides the user interface for ACT.

Its responsibilities include:

- Document upload.
- Displaying processing status.
- Displaying extracted invoice information.
- Reviewing and correcting extracted values.
- Displaying document classification.
- Displaying carbon activity classification.
- Displaying carbon emission results.
- Displaying reports and analytics.

The frontend communicates with the backend through APIs.

The frontend must not independently implement OCR, document understanding, or carbon calculation logic.

## 4. Backend Layer

### Technology

Python — **FastAPI + Uvicorn + `python-multipart`** (entrypoint: `server/src/main.py`, modular package: `server/src/act/api/`).

On CPU-only developer laptops, the local backend coordinates lightweight upload, validation, classification, persistence, and calculation tasks and delegates heavy PaddleOCR/LayoutLMv3 execution to a remote GPU server via `act.inference_client.RemoteInferenceClient`.

### Responsibilities

The backend acts as the central application layer.

It is responsible for:

- Receiving document uploads.
- Validating uploaded documents.
- Coordinating document processing.
- Invoking preprocessing and OCR modules.
- Invoking the trained LayoutLMv3 model.
- Managing extraction results.
- Running validation and classification.
- Invoking the carbon calculation engine.
- Managing database operations.
- Returning processing results to the frontend.

The backend should coordinate independent modules rather than contain all business logic in a single file.

## 5. Document Processing Layer

This layer prepares uploaded documents for OCR and Deep Learning inference.

### 5.1 Input Formats

- PDF.
- PNG.
- JPG.
- JPEG.

### 5.2 Processing Workflow

1. Receive uploaded document.
2. Validate file type and size.
3. Assign a unique document identifier.
4. Preserve the original document.
5. Determine whether the input is PDF or image.
6. Convert PDF pages into images.
7. Preprocess each page.
8. Pass processed pages to the OCR layer.

### 5.3 Image Preprocessing

Possible preprocessing operations:

- RGB conversion.
- Orientation correction.
- Deskewing.
- Noise reduction.
- Contrast enhancement.
- Image resizing.
- Resolution handling.

Preprocessing operations should be applied only when necessary.

The original document and page-level information must be preserved.

### 5.4 Variable Document Dimensions

The system must accept documents with different dimensions.

LayoutLMv3 uses a configured visual input size, initially 224 × 224 for the selected standard checkpoint.

The preprocessing pipeline must resize or otherwise prepare the image according to the model processor configuration.

For large or complex invoices, investigate high-resolution processing or region-based processing to avoid losing important text.

Bounding boxes must be transformed consistently whenever image dimensions change.

## 6. OCR Layer

### Selected Technology: PaddleOCR

PaddleOCR is responsible for recognizing text from document images.

### 6.1 Input

- Preprocessed document image.
- Individual PDF page images.

### 6.2 Processing

PaddleOCR performs:

- Text detection.
- Text recognition.
- Bounding-box generation.

### 6.3 Output

The OCR layer should produce:

- Recognized text.
- Word-level tokens.
- Bounding boxes.
- Recognition confidence.
- Page number.
- Original page dimensions.

Example OCR output:

{
  "page_number": 1,
  "words": [
    "Invoice",
    "Date",
    "15/12/2026",
    "Consumption",
    "1250",
    "kWh"
  ],
  "boxes": [
    [100, 100, 180, 130],
    [190, 100, 250, 130],
    [260, 100, 360, 130],
    [100, 200, 220, 230],
    [230, 200, 290, 230],
    [300, 200, 350, 230]
  ]
}

The example is illustrative. Actual bounding boxes must come from OCR output.

OCR output must be preserved so that it can be inspected independently of model predictions.

## 7. Deep Learning Layer

### Selected Model: LayoutLMv3

LayoutLMv3 is responsible for understanding the content and structure of invoices.

### 7.1 Architecture

The model uses three information sources:

- Text.
- Two-dimensional document layout.
- Visual document information.

The model will be fine-tuned using the ACT invoice dataset.

### 7.2 Model Task

Initial training task:

Token Classification.

Each OCR token receives a predefined semantic label.

### 7.3 Input Data

The LayoutLMv3 model receives:

1. Document image.
2. OCR-extracted words.
3. Corresponding bounding boxes.

The LayoutLMv3 processor prepares:

- Token IDs.
- Attention masks.
- Bounding-box representations.
- Image pixel values.

Bounding boxes must be normalized to the model's expected coordinate range.

### 7.4 Labeling Strategy

Use BIO tagging.

B represents the beginning of a field.

I represents continuation of a field.

O represents tokens outside relevant fields.

Example:

Invoice → O

Date → O

15/12/2026 → B-INVOICE_DATE

1250 → B-CONSUMPTION

kWh → B-CONSUMPTION_UNIT

### 7.5 Model Output

The model produces token-level classification predictions.

Post-processing reconstructs the original field values from predicted tokens.

The system must account for tokenizer subwords, special tokens, padding, and word-to-token alignment when mapping predictions back to OCR words.

### 7.6 Training Workflow

Dataset Collection
↓
Document Preprocessing
↓
PaddleOCR
↓
Ground-Truth Annotation
↓
Training Dataset Preparation
↓
LayoutLMv3 Fine-Tuning
↓
Validation
↓
Model Evaluation
↓
Model Checkpoint Saving
↓
Inference

### 7.7 Evaluation

The model should be evaluated using:

- Precision.
- Recall.
- F1-score.
- Token-level performance.
- Entity-level performance.
- Field-level exact match.
- Document-level extraction performance.

Use an independent test dataset with document-level separation.

## 8. Information Extraction Layer

This layer converts token classification results into structured invoice information.

### 8.1 Responsibilities

- Reconstruct multi-token field values.
- Identify field boundaries.
- Group related tokens.
- Extract common invoice fields.
- Extract activity-specific fields.
- Handle multiple line items.
- Preserve source references.
- Generate structured JSON.

### 8.2 Extraction Categories

Common fields:

- Invoice number.
- Invoice date.
- Billing period.
- Supplier.
- Customer.
- Total amount.
- Tax amount.
- Currency.

Activity-specific fields:

- Consumption.
- Quantity.
- Measurement unit.
- Fuel type.
- Distance.
- Vehicle type.
- Transportation mode.
- Waste type.
- Disposal method.
- Material description.

### 8.3 Output

The extraction layer must produce a standardized document representation independent of the original invoice layout.

Each extracted field should retain:

- Raw value.
- Normalized value.
- Unit where applicable.
- Confidence.
- Page number.
- Bounding-box reference.
- Validation status.

The extraction layer must not calculate carbon emissions.

## 9. Document Classification Layer

This layer identifies the type of uploaded document.

Examples:

- Electricity invoice.
- Diesel invoice.
- Petrol invoice.
- Water invoice.
- Transportation invoice.
- Waste invoice.

Document classification should be implemented as a separate component from token-level field extraction.

The initial implementation approach may use extracted text and document-level features with deterministic rules or a dedicated classifier.

The final classification model and training strategy will be decided based on the available dataset.

The output should include:

- Predicted document type.
- Classification confidence.
- Classification status.
- Review requirement.

Unsupported documents should be identified rather than forced into an existing category.

## 10. Data Validation and Normalization Layer

This layer ensures that extracted values are suitable for subsequent processing.

### Responsibilities

- Validate dates.
- Validate numeric values.
- Normalize measurement units.
- Normalize quantities.
- Validate currency.
- Identify missing information.
- Detect inconsistent values.
- Preserve original OCR text.
- Flag uncertain fields.

Example:

Raw value: "1,250 Units"

Normalized value: 1250

Unit: kWh

The normalized unit should only be assigned when supported by the document context or an explicitly approved conversion rule.

Validation must distinguish between:

- Valid.
- Invalid.
- Missing.
- Ambiguous.
- Requires manual review.

## 11. Carbon Activity Classification Layer

This layer determines the actual activity represented by the extracted information.

It is separate from document classification.

Example:

Document type: Diesel invoice.

Extracted information:
- Fuel type: Diesel.
- Quantity: 100 litres.

Activity classification:
- Activity: Diesel combustion.
- Potential category: Mobile combustion or stationary combustion.

Additional contextual information must establish whether the fuel is used in an organization-controlled source or purchased third-party transportation.

The final classification may be:

- Scope 1.
- Scope 2.
- Scope 3.

The classification process should use:

- Extracted activity data.
- Document context.
- Organizational ownership or control.
- Supplier and service information.
- Applicable accounting methodology.
- Additional user-provided information where required.

The output should contain:

- Activity type.
- Activity category.
- Scope.
- Classification confidence.
- Classification explanation.
- Review status.

Ambiguous activities must not be assigned a definitive Scope without sufficient evidence.

## 12. Carbon Calculation Layer

This layer calculates greenhouse gas emissions using validated activity records.

### 12.1 Calculation Formula

Emissions = Activity Data × Emission Factor

### 12.2 Responsibilities

- Identify the appropriate emission factor.
- Match activity categories.
- Match geographical region.
- Match reporting year.
- Validate measurement units.
- Convert activity units.
- Calculate emissions.
- Store calculation metadata.

### 12.3 Emission Factor Management

Emission factor records should contain:

- Emission factor identifier.
- Activity category.
- Factor value.
- Factor unit.
- Geographical applicability.
- Reporting year.
- Source organization.
- Source reference.
- Calculation methodology.

### 12.4 Calculation Output

Each calculation should contain:

- Activity quantity.
- Activity unit.
- Emission factor value.
- Emission factor unit.
- Conversion details.
- Calculation formula.
- Calculated emissions.
- Output unit.
- Emission factor source.
- Calculation timestamp.

### 12.5 Scope 2 Calculation

Support applicable:

- Location-based method.
- Market-based method.

The applicable method and emission factor must be explicitly recorded.

### 12.6 Calculation Separation

Carbon calculation logic must remain independent of OCR and LayoutLMv3.

The calculation engine should consume validated structured activity records.

It should not directly process invoice images or OCR text.

## 13. Data Management Layer

The data management layer stores and organizes application information via the `CarbonStore` interface (`server/src/act/storage/`), implemented by `MongoCarbonStore` (**MongoDB** via PyMongo + `dnspython`, supporting MongoDB Atlas `mongodb+srv://...` or local `mongodb://127.0.0.1:27017`) and `InMemoryCarbonStore` (offline testing).

Implemented collections:
- `documents` (metadata, SHA-256 hash, original file path, status, duplicate links, errors, timestamps)
- `ocr_results` (`OCRDocumentResult` keyed by `document_id`)
- `extraction_results` (immutable `raw_extraction`, separate `manual_corrections` audit trail, and recomputed `validated_result`)
- `classification_results` (`document_classification`, `activities`, `scope_results`, persisted `scope_contexts`)
- `emission_factors` (unique `factor_id` + compound index on `(activity_type, region, reporting_year, scope2_method)`)
- `emission_results` (`EmissionCalculationResult` linked to `document_id`, `activity_id`, and `factor_id`)
- `audit_logs` (timestamped history of uploads, processing events, manual corrections, Scope confirmations, factor registrations, and calculations)

### Expected Data Entities

#### Document
- Document ID.
- Original file reference.
- File type.
- Upload timestamp.
- Processing status.

#### OCR Result
- Document ID.
- Page number.
- Recognized text.
- Bounding boxes.
- OCR confidence.

#### Extraction Result
- Document ID.
- Extracted fields.
- Raw values.
- Normalized values.
- Field confidence.
- Source references.

#### Classification Result
- Document ID.
- Document category.
- Activity category.
- Scope.
- Classification confidence.
- Review status.

#### Activity Record
- Activity ID.
- Document ID.
- Activity type.
- Quantity.
- Unit.
- Reporting period.

#### Emission Factor
- Factor ID.
- Activity category.
- Factor value.
- Unit.
- Region.
- Reporting year.
- Source.

#### Emission Result
- Calculation ID.
- Activity ID.
- Emission factor ID.
- Calculated emissions.
- Output unit.
- Calculation metadata.

#### User and Organization
- User ID.
- Organization ID.
- Role.
- Access permissions.

### Data Relationships

A document may contain multiple pages.

A document may contain multiple extracted fields and activity records.

An activity record may produce one or more emission calculation results depending on the applicable accounting method.

An emission calculation must reference the activity data and emission factor used.

## 14. Application API Layer

The FastAPI backend (`server/src/act/api/app.py`) exposes REST endpoints connecting the frontend with document processing, human review, classification, and decoupled carbon calculation services. Long-running document processing runs asynchronously via FastAPI `BackgroundTasks` with status tracking.

Implemented endpoints (single-tenant local dev mode; auth/RBAC arrives in Phase 6):

- `GET /health`
- `POST /api/documents`, `GET /api/documents`, `GET /api/documents/{document_id}`, `POST /api/documents/{document_id}/process`
- `GET /api/documents/{document_id}/ocr`
- `GET /api/documents/{document_id}/extraction`, `PATCH /api/documents/{document_id}/extraction`
- `GET /api/documents/{document_id}/classification`, `POST /api/documents/{document_id}/scope/confirm`
- `POST /api/documents/{document_id}/calculate`, `GET /api/documents/{document_id}/emissions`
- `GET /api/reports/summary`
- `GET /api/emission-factors`, `POST /api/emission-factors`

## 15. Frontend and Reporting Layer

The frontend provides access to the complete ACT workflow.

### Main Interface Components

#### Document Management
- Upload documents.
- View uploaded documents.
- Track processing status.

#### Extraction Review
- View extracted fields.
- Review uncertain values.
- Correct extracted information.
- Confirm activity records.

#### Classification
- View document categories.
- View carbon activity categories.
- View Scope assignments.
- Review uncertain classifications.

#### Carbon Dashboard
- Total carbon emissions.
- Scope 1 emissions.
- Scope 2 emissions.
- Scope 3 emissions.
- Activity-wise breakdown.
- Historical trends.

#### Reporting
- Reporting-period selection.
- Emission summaries.
- Calculation references.
- Downloadable reports.

## 16. End-to-End Data Flow

The complete workflow is:

1. User uploads an invoice.
2. Backend validates the document.
3. Original document is stored.
4. PDF pages are converted into images if required.
5. Image preprocessing is performed.
6. PaddleOCR extracts text and bounding boxes.
7. OCR output is passed to the LayoutLMv3 processor.
8. Fine-tuned LayoutLMv3 predicts semantic field labels.
9. Post-processing reconstructs field values.
10. Information extraction generates structured JSON.
11. Extracted values are validated and normalized.
12. Document classification identifies the document category.
13. Carbon activity classification identifies the underlying activity.
14. Scope classification determines the applicable emission category.
15. Uncertain or incomplete information is sent for review.
16. Validated activity data is passed to the carbon calculation engine.
17. Appropriate emission factors are selected.
18. Carbon emissions are calculated.
19. Extraction, classification, and calculation results are stored.
20. Results are presented through the frontend dashboard and reports.

## 17. Error Handling and Human Review

The system must handle failures at individual processing stages.

Examples:

- Unsupported file format.
- Corrupted document.
- PDF conversion failure.
- OCR recognition failure.
- Model inference failure.
- Missing extraction fields.
- Invalid measurement units.
- Ambiguous activity classification.
- Missing emission factor.

Each processing stage should return a meaningful status and error information.

The system should support human review when:

- Extraction confidence is low.
- Important fields are missing.
- Values are inconsistent.
- Document classification is uncertain.
- Scope classification requires additional context.
- An applicable emission factor cannot be identified.

Manual corrections must be recorded separately from original model predictions.

## 18. Security and Data Protection

The system should implement:

- Secure document upload.
- File validation.
- Access control.
- User authentication.
- Organization-level data separation.
- Secure storage of uploaded invoices.
- Protection of sensitive information.
- Secure API communication.
- Audit logging.

The final security implementation will be established during backend and authentication development.

## 19. Modularity and Extensibility

Each major component must be independently maintainable.

Recommended logical modules:

- document_processing
- preprocessing
- ocr
- document_classification
- layoutlmv3
- information_extraction
- data_validation
- activity_classification
- scope_classification
- emission_factors
- carbon_calculation
- reporting

The implementation may organize these modules into packages or services according to the existing server structure.

The architecture should allow future replacement of OCR engines, model checkpoints, and emission factor sources without requiring a complete application redesign.

## 20. Development Order

Implementation shall follow this sequence:

### Phase 1: Deep Learning
- Dataset preparation.
- OCR implementation.
- Annotation.
- LayoutLMv3 fine-tuning.
- Evaluation.
- Inference.
- Structured extraction.

### Phase 2: Validation and Classification
- Field validation.
- Value normalization.
- Document classification.
- Activity classification.
- Scope classification.

### Phase 3: Carbon Calculation
- Emission factor management.
- Unit conversion.
- Calculation engine.
- Calculation validation.

### Phase 4: Backend Integration
- API development.
- Model integration.
- Data persistence.
- Processing management.

### Phase 5: Frontend Integration
- Document upload.
- Extraction review.
- Classification display.
- Carbon dashboard.
- Reporting.

### Phase 6: Authentication and Deployment
- Authentication.
- Organization management.
- Access control.
- Security.
- Deployment.

## 21. Architectural Principles

The following principles must be maintained throughout development:

1. Separation of concerns between OCR, Deep Learning, extraction, classification, and calculation.
2. Modular and reusable implementation.
3. Preservation of original document information.
4. Standardized structured data output.
5. Independent testing of individual components.
6. Traceable extraction and calculation results.
7. Human review for uncertain information.
8. No invented or assumed invoice values.
9. Scope classification based on actual activity and accounting methodology.
10. Reproducible model training and carbon calculations.
11. Backward compatibility when modifying established schemas.
12. Documentation of significant architectural changes.