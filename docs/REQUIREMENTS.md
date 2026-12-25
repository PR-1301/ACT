# ACT – System Requirements

## 1. Introduction

This document defines the functional and non-functional requirements of ACT (Automated Carbon Tracking).

It specifies the expected system behavior, document processing requirements, Deep Learning requirements, information extraction requirements, classification requirements, carbon calculation requirements, and reporting requirements.

## 2. Functional Requirements

Functional requirements describe the operations and features that ACT must provide.

### FR-001: Document Upload

The system shall allow users to upload supported invoice documents.

Supported formats:

- PDF
- PNG
- JPG
- JPEG

Requirements:

- Support digital and scanned PDF documents.
- Support multi-page PDFs.
- Validate file format.
- Validate file size.
- Reject unsupported or corrupted files.
- Preserve the original uploaded document.
- Assign a unique document identifier.

### FR-002: Document Preprocessing

The system shall preprocess uploaded documents before OCR processing.

Requirements:

- Convert PDF pages into images.
- Convert images into RGB format where required.
- Detect and correct document orientation.
- Support image resizing.
- Apply noise reduction when necessary.
- Apply image enhancement when necessary.
- Handle different document dimensions.
- Preserve page-level document information.

Preprocessing must not unnecessarily remove important invoice information.

### FR-003: OCR Processing

The system shall use PaddleOCR to extract text from uploaded documents.

Requirements:

- Recognize text from document images.
- Extract word-level text information.
- Generate corresponding bounding boxes.
- Preserve the relationship between words and their coordinates.
- Support multiple pages.
- Handle different invoice layouts.
- Provide OCR processing results for subsequent model inference.

OCR output should retain page numbers and original coordinate information.

### FR-004: Document Classification

The system shall identify the type of uploaded document.

Initial document categories:

Scope 1-related:
- Petrol invoice.
- Diesel invoice.
- LPG invoice.
- Natural gas invoice.
- Other fuel invoice.
- Refrigerant and HVAC maintenance record.

Scope 2-related:
- Electricity invoice.
- Steam invoice.
- Purchased heating invoice.
- Purchased cooling invoice.

Scope 3-related:
- Transportation invoice.
- Freight invoice.
- Business travel document.
- Water invoice.
- Waste management invoice.
- Purchased goods and materials invoice.

Requirements:

- Predict the document category.
- Provide classification confidence.
- Support an unknown or unsupported document category.
- Allow uncertain classifications to be reviewed.
- Do not automatically assign an emission Scope based only on document type.

### FR-005: Document Understanding

The system shall use a fine-tuned LayoutLMv3 model to understand invoice content.

Requirements:

- Use document text.
- Use two-dimensional bounding boxes.
- Use document visual information.
- Perform token-level classification.
- Identify relevant invoice fields.
- Support different invoice layouts.
- Handle multi-token field values.
- Produce token-level predictions and confidence information where available.

Initial model task: Token Classification using BIO tagging.

### FR-006: Common Information Extraction

The system shall extract common information from supported invoices.

Required fields:

#### Invoice Details
- Invoice number.
- Invoice date.
- Billing period start date.
- Billing period end date.

#### Supplier Details
- Supplier name.
- Supplier address.

#### Customer Details
- Customer name.
- Customer address.

#### Financial Details
- Subtotal.
- Tax amount.
- Total amount.
- Currency.

#### Line Items
- Item description.
- Quantity.
- Unit.
- Unit price.
- Line-item amount.

The system shall support missing fields and multiple line items.

### FR-007: Activity-Specific Information Extraction

The system shall extract activity-specific information depending on the document category.

#### Electricity Invoices
- Electricity consumption.
- Consumption unit.
- Meter number.
- Previous meter reading.
- Current meter reading.
- Billing period.

#### Fuel Invoices
- Fuel type.
- Fuel quantity.
- Quantity unit.
- Unit price.
- Total amount.

#### LPG and Natural Gas Invoices
- Gas type.
- Gas quantity.
- Volume or weight.
- Measurement unit.
- Energy consumption where available.

#### Steam, Heating and Cooling Invoices
- Energy type.
- Consumption quantity.
- Measurement unit.
- Billing period.

#### Transportation and Freight Invoices
- Transportation mode.
- Vehicle type.
- Fuel type where available.
- Distance.
- Cargo weight.
- Origin.
- Destination.
- Service date.

#### Business Travel Documents
- Travel mode.
- Origin.
- Destination.
- Travel date.
- Distance where available.
- Passenger count.
- Trip details.

#### Water Invoices
- Water consumption.
- Measurement unit.
- Billing period.
- Supplier.

#### Waste Management Invoices
- Waste type.
- Waste quantity.
- Measurement unit.
- Treatment or disposal method.
- Collection date.

#### Purchased Goods and Materials
- Material description.
- Material category where identifiable.
- Quantity.
- Measurement unit.
- Weight where available.
- Supplier.

The system shall not assume that every activity-specific field is present in every document.

### FR-008: Structured Information Output

The system shall convert extracted information into a standardized JSON structure.

Requirements:

- Maintain a consistent output schema.
- Preserve original extracted text.
- Store normalized values separately.
- Store measurement units.
- Store extraction confidence.
- Store source page numbers.
- Store bounding-box coordinates.
- Represent missing values appropriately.
- Support multiple activity records.
- Support multiple line items.

### FR-009: Data Validation and Normalization

The system shall validate extracted information before carbon calculations.

Requirements:

- Validate date formats.
- Validate numerical values.
- Validate measurement units.
- Normalize quantity representations.
- Normalize currency representations.
- Handle decimal and thousands separators.
- Identify missing mandatory fields.
- Identify inconsistent values.
- Detect possible duplicate documents.
- Flag uncertain information for human review.

The system must never invent missing invoice information.

Raw OCR and extraction values must be retained even when normalization is unsuccessful.

### FR-010: Carbon Activity Classification

The system shall identify the carbon-related activity represented by the extracted information.

Examples:

- Petrol combustion.
- Diesel combustion.
- Electricity consumption.
- Purchased steam.
- Third-party freight transportation.
- Water consumption.
- Waste disposal.
- Purchased materials.

Requirements:

- Identify the activity type.
- Identify the relevant activity category.
- Determine the applicable Scope.
- Consider organizational ownership or control where relevant.
- Consider contextual information.
- Provide classification confidence.
- Flag ambiguous classifications for review.

The classification process must follow the applicable greenhouse gas accounting methodology.

### FR-011: Scope Classification

The system shall categorize validated activities into:

- Scope 1 – Direct emissions.
- Scope 2 – Indirect emissions from purchased energy.
- Scope 3 – Other indirect value-chain emissions.

Classification requirements:

Scope 1:
- Direct fuel combustion.
- Direct refrigerant leakage.
- Other applicable controlled emission sources.

Scope 2:
- Purchased electricity.
- Purchased steam.
- Purchased heating.
- Purchased cooling.

Scope 3:
- Applicable upstream and downstream value-chain activities.
- Third-party transportation.
- Business travel.
- Purchased goods and materials.
- Waste-related activities.
- Other applicable indirect activities.

Water-related activities must be classified according to the applicable accounting methodology rather than automatically assigned to Scope 3.

The system shall support manual correction of uncertain Scope classifications.

### FR-012: Carbon Emission Calculation

The system shall calculate greenhouse gas emissions using validated activity data and appropriate emission factors.

General formula:

Emissions = Activity Data × Emission Factor

Requirements:

- Support activity-specific emission factors.
- Support geographical variations.
- Support reporting-year variations.
- Support unit conversion.
- Support different emission factor units.
- Store emission factor source.
- Store emission factor version or reporting year.
- Store calculation details.
- Return calculated emissions.
- Support kg CO2e and tonnes CO2e.

Scope 2 shall support applicable location-based and market-based calculation methods.

Calculations shall not proceed when essential activity information or emission factor information is missing or invalid.

### FR-013: Extraction Review

The system shall support reviewing extracted information before calculation.

Requirements:

- Display extracted fields.
- Display original document references.
- Highlight uncertain fields.
- Allow authorized users to correct extracted values.
- Allow missing information to be entered where appropriate.
- Record manual corrections.
- Maintain an audit trail.

### FR-014: Carbon Reporting

The system shall present calculated carbon emissions.

Requirements:

- Display total emissions.
- Display Scope 1 emissions.
- Display Scope 2 emissions.
- Display Scope 3 emissions.
- Display activity-wise emissions.
- Display reporting-period information.
- Display emission factor references.
- Support historical comparisons.
- Generate downloadable reports in supported formats.

Reporting must distinguish calculated results from estimates or incomplete records.

### FR-015: Document and Processing Management

The system shall maintain document processing information.

Requirements:

- Assign unique document identifiers.
- Track processing status.
- Store extraction results.
- Store classification results.
- Store calculation results.
- Handle processing failures.
- Support document reprocessing.
- Maintain processing timestamps.
- Preserve the relationship between original documents and their extracted records.

## 3. Non-Functional Requirements

### NFR-001: Accuracy

The system should provide reliable OCR, field extraction, classification, and carbon calculations.

Accuracy must be evaluated independently for each processing component.

### NFR-002: Performance

The system should process supported documents within a practical time.

Processing time should be measured across document types, page counts, and document complexity.

### NFR-003: Scalability

The architecture should support increasing numbers of documents, users, and processing requests.

### NFR-004: Reliability

The system should handle OCR errors, invalid documents, missing fields, and model inference failures without causing inconsistent results.

### NFR-005: Maintainability

The application should use modular components with clearly defined responsibilities.

### NFR-006: Security

The system should protect uploaded invoices, extracted information, user accounts, and organizational data.

### NFR-007: Reproducibility

Model training and carbon calculations should be reproducible using stored configurations, dataset versions, model versions, and emission factor references.

### NFR-008: Extensibility

The system should allow additional document categories, extraction fields, classification rules, and emission factors to be introduced without major architectural changes.

### NFR-009: Auditability

The system should preserve the original document, extraction results, manual corrections, classification decisions, and calculation details.

### NFR-010: Usability

The application should provide a clear workflow for document upload, extraction review, classification, and carbon reporting.

## 4. Input Requirements

The system shall accept:

- PDF documents.
- PNG images.
- JPG/JPEG images.

Input documents may contain:

- Different page dimensions.
- Different invoice layouts.
- Tables and line items.
- Scanned or digitally generated text.
- Multiple pages.
- Rotated or low-quality images.

The maximum upload size and page-count limits will be finalized during implementation.

## 5. Output Requirements

The system shall generate three major outputs.

### 5.1 Extraction Output

Structured invoice information containing:

- Invoice details.
- Supplier and customer details.
- Financial information.
- Activity data.
- Line items.
- Extraction confidence.
- Source information.

### 5.2 Classification Output

Structured classification information containing:

- Document type.
- Activity type.
- Activity category.
- Scope.
- Classification confidence.
- Review status.

### 5.3 Carbon Calculation Output

Structured calculation information containing:

- Activity quantity.
- Activity unit.
- Emission factor.
- Emission factor source.
- Calculation method.
- Calculated emissions.
- Reporting unit.
- Calculation status.

## 6. User Roles

The planned application may support the following roles:

### Administrator
- Manage users.
- Manage organizations.
- Configure system settings.
- Manage supported categories.
- Manage emission factor data.

### Organization User
- Upload invoices.
- Review extracted information.
- Correct extraction errors.
- View carbon emission results.
- Access organization reports.

The final role and permission structure will be defined during application integration.

## 7. Acceptance Criteria

The following criteria define the expected completion of major system capabilities.

### Document Processing
- Supported PDF and image files can be uploaded.
- Invalid files are rejected appropriately.
- Multi-page PDFs are processed page by page.

### OCR
- Text is extracted from supported documents.
- Bounding boxes are generated.
- Page-level information is preserved.

### Deep Learning
- LayoutLMv3 accepts OCR tokens, bounding boxes, and document images.
- The trained model predicts the configured field labels.
- Multi-token fields can be reconstructed.
- Model performance is evaluated on an independent test dataset.

### Information Extraction
- Common invoice fields can be extracted.
- Activity-specific fields can be extracted.
- Structured JSON output is generated.
- Raw values and normalized values are preserved.

### Classification
- Document categories are identified.
- Carbon activities are classified.
- Scope assignment uses relevant contextual information.
- Uncertain classifications can be reviewed.

### Carbon Calculation
- Appropriate emission factors are selected.
- Units are validated and converted.
- Emissions are calculated correctly.
- Calculation results are traceable to their inputs and emission factors.

### Reporting
- Total and Scope-wise emissions are displayed.
- Activity-wise information is available.
- Calculation references are retained.

## 8. Requirements Traceability

Each functional requirement should be linked to its implementation module and corresponding test.

Example:

| Requirement | Implementation component | Test |
|---|---|---|
| FR-001 | Document upload | File validation test |
| FR-002 | Preprocessing | Image preprocessing test |
| FR-003 | PaddleOCR | OCR extraction test |
| FR-005 | LayoutLMv3 | Token classification test |
| FR-008 | Extraction module | JSON schema validation |
| FR-010 | Classification module | Activity classification test |
| FR-012 | Calculation engine | Emission calculation test |
| FR-014 | Reporting module | Report generation test |

## 9. Implementation Priority

Development shall follow this priority:

1. Deep Learning and document extraction.
2. Extraction validation and classification.
3. Carbon calculation engine.
4. Backend integration.
5. Frontend integration.
6. Authentication and deployment.

Requirements should be implemented and tested incrementally.

Features that are not yet implemented must not be marked as completed.