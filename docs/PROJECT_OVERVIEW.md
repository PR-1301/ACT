# ACT – Automated Carbon Tracking

## 1. Project Introduction

ACT (Automated Carbon Tracking) is an AI-powered carbon tracking and intelligence platform designed to automate the extraction, classification, and calculation of carbon-related information from organizational invoices and supporting documents.

Organizations generate numerous invoices related to electricity consumption, fuel purchases, transportation, water consumption, waste management, business travel, and other operational activities.

Extracting relevant information from these documents and calculating their associated carbon emissions manually is time-consuming, error-prone, and difficult to manage at scale.

ACT addresses this problem by combining Optical Character Recognition (OCR), Deep Learning, document understanding, and carbon accounting methodologies to automate the process.

The system processes uploaded documents, identifies relevant information, classifies the underlying activities into appropriate carbon accounting categories, and calculates the corresponding greenhouse gas emissions.

## 2. Problem Statement

Organizations need to monitor and report their greenhouse gas emissions to understand their environmental impact and support sustainability initiatives.

However, collecting carbon-related activity data from invoices and other business documents presents several challenges:

- Manual inspection and extraction of invoice information.
- Different invoice layouts and formats across suppliers.
- Difficulty identifying relevant activity data from unstructured documents.
- Inconsistent data entry and classification.
- Difficulty distinguishing Scope 1, Scope 2, and Scope 3 activities.
- Manual calculation of carbon emissions.
- Errors caused by incorrect quantities, units, and emission factors.
- Lack of a centralized and automated carbon tracking process.

These challenges make carbon accounting more difficult, particularly for organizations that process large volumes of documents.

## 3. Proposed Solution

ACT proposes an automated document intelligence system that combines OCR and Deep Learning to extract structured carbon-related information from business documents.

The proposed solution consists of the following stages:

1. Document Upload: Accept invoices and supporting documents in supported formats.
2. Document Preprocessing: Convert documents into suitable images and improve their quality.
3. OCR Processing: Use PaddleOCR to recognize text and generate word-level bounding boxes.
4. Document Understanding: Use LayoutLMv3 to understand document text, visual information, and spatial relationships.
5. Information Extraction: Identify and extract relevant invoice fields.
6. Document Classification: Identify the type of uploaded document.
7. Carbon Activity Classification: Categorize extracted activities into appropriate emission categories and scopes.
8. Data Validation: Validate extracted values, quantities, dates, and units.
9. Carbon Calculation: Calculate emissions using appropriate emission factors.
10. Reporting: Present emission results and relevant insights.

## 4. Project Objectives

The primary objectives of ACT are:

- Develop an automated invoice processing system.
- Implement OCR-based text and bounding-box extraction.
- Fine-tune LayoutLMv3 for document information extraction.
- Identify and extract common and activity-specific invoice fields.
- Support multiple invoice formats and document categories.
- Classify documents and carbon-related activities.
- Categorize activities into Scope 1, Scope 2, and Scope 3.
- Validate extracted information before calculation.
- Calculate greenhouse gas emissions using appropriate emission factors.
- Generate structured carbon emission reports.
- Reduce manual effort and improve the consistency of carbon data collection.

## 5. Project Scope

The project focuses on automating carbon-related information extraction and carbon emission calculations from organizational documents.

### 5.1 Scope 1 – Direct Emissions

Scope 1 includes direct emissions from sources owned or controlled by the organization.

Supported document categories:

- Petrol invoices.
- Diesel invoices.
- LPG invoices.
- Natural gas invoices.
- Other fuel purchase invoices.
- Refrigerant and HVAC maintenance records.

Relevant information:

- Fuel or refrigerant type.
- Quantity consumed or replenished.
- Measurement unit.
- Invoice date.
- Billing period.
- Supplier information.
- Relevant equipment or vehicle information.

### 5.2 Scope 2 – Purchased Energy

Scope 2 includes indirect emissions associated with purchased electricity, steam, heating, and cooling consumed by the organization.

Supported document categories:

- Electricity invoices.
- Steam invoices.
- Purchased heating invoices.
- Purchased cooling invoices.

Relevant information:

- Energy consumption.
- Consumption unit.
- Meter readings.
- Meter number.
- Billing period.
- Energy supplier.
- Purchased energy details.

### 5.3 Scope 3 – Other Indirect Emissions

Scope 3 includes other indirect emissions across the organization's value chain.

Supported document categories:

- Transportation and freight invoices.
- Business travel documents.
- Water invoices.
- Waste management invoices.
- Purchased goods and materials invoices.

Relevant information:

- Transportation mode.
- Distance travelled.
- Vehicle type.
- Cargo weight.
- Origin and destination.
- Water consumption.
- Waste type and quantity.
- Waste treatment or disposal method.
- Purchased material description and quantity.

Note: The final Scope classification depends on the actual activity, organizational ownership or control, and applicable greenhouse gas accounting methodology. A document category alone must not determine its Scope.

## 6. Deep Learning Approach

The primary Deep Learning component of ACT is based on LayoutLMv3.

LayoutLMv3 is a multimodal document understanding model that combines:

- Text information.
- Two-dimensional document layout.
- Visual document information.

The proposed OCR and document understanding pipeline uses PaddleOCR and LayoutLMv3.

### 6.1 PaddleOCR

PaddleOCR is responsible for:

- Text recognition.
- Word-level text extraction.
- Bounding-box generation.
- Providing text coordinates.

### 6.2 LayoutLMv3

LayoutLMv3 is responsible for:

- Understanding document content.
- Learning spatial relationships between text elements.
- Identifying semantic field labels.
- Performing token-level information classification.

### 6.3 Model Training

The initial model fine-tuning approach uses supervised token classification with BIO tagging.

The training dataset will contain:

- Invoice images.
- OCR-extracted words.
- Corresponding bounding boxes.
- Ground-truth token labels.

The fine-tuned model will identify relevant invoice fields and provide information for structured data reconstruction.

## 7. Information Extraction

ACT will extract two main categories of information.

### 7.1 Common Invoice Information

- Invoice number.
- Invoice date.
- Billing period.
- Supplier name.
- Supplier address.
- Customer name.
- Customer address.
- Subtotal.
- Tax amount.
- Total amount.
- Currency.
- Line-item details.

### 7.2 Activity-Specific Information

Depending on the document type, the system will extract:

- Electricity consumption.
- Fuel type and quantity.
- Gas consumption.
- Steam quantity.
- Transportation mode.
- Distance travelled.
- Vehicle type.
- Cargo weight.
- Water consumption.
- Waste type and quantity.
- Disposal method.
- Material description and quantity.

Extracted information will be converted into a standardized structured format.

## 8. Carbon Emission Calculation

After extraction, validated activity data will be passed to a separate carbon calculation engine.

The general calculation formula is:

Emissions = Activity Data × Emission Factor

The calculation engine will:

- Identify the applicable activity category.
- Select an appropriate emission factor.
- Validate and convert measurement units.
- Calculate emissions in kg CO2e or tonnes CO2e.
- Store emission factor references.
- Maintain calculation metadata.

Emission factors must be selected according to the relevant geography, reporting year, activity type, and applicable accounting methodology.

## 9. Expected Outcomes

The expected outcomes of ACT include:

- Automated extraction of invoice information.
- Reduced manual data entry.
- Consistent document classification.
- Structured carbon activity records.
- Automated Scope classification with contextual validation.
- Reliable carbon emission calculations.
- Centralized carbon data management.
- Improved carbon reporting and monitoring.

## 10. Technology Stack

| Component | Technology |
|---|---|
| Frontend | React |
| Frontend tooling | Vite |
| Programming language | JavaScript |
| Backend and ML | Python |
| OCR | PaddleOCR |
| Deep Learning framework | PyTorch |
| Document understanding | LayoutLMv3 |
| Model ecosystem | Hugging Face Transformers |
| Image processing | Pillow / OpenCV |
| Data validation | Pydantic |

The final backend framework, database, deployment infrastructure, and other supporting technologies will be determined during implementation.

## 11. Project Development Priorities

Development will follow this sequence:

### Phase 1 – Deep Learning and Document Intelligence
- Dataset collection.
- Image preprocessing.
- OCR implementation.
- Dataset annotation.
- LayoutLMv3 fine-tuning.
- Model evaluation.
- Structured information extraction.

### Phase 2 – Data Validation and Classification
- Extracted field validation.
- Value normalization.
- Document classification.
- Carbon activity classification.
- Scope classification.

### Phase 3 – Carbon Calculation
- Emission factor management.
- Unit conversion.
- Carbon emission calculations.
- Calculation validation.

### Phase 4 – Backend Integration
- Model integration.
- Document processing APIs.
- Database integration.
- Processing status management.

### Phase 5 – Frontend Integration
- Document upload.
- Extraction review.
- Classification display.
- Carbon reporting.
- Dashboard and analytics.

### Phase 6 – Authentication and Deployment
- User authentication.
- Organization management.
- Access control.
- Security.
- Deployment.

## 12. Project Limitations

The project may face the following limitations:

- Variations in invoice layouts and document structures.
- Poor-quality scanned documents.
- OCR recognition errors.
- Difficulty identifying ambiguous or missing fields.
- Limited availability of annotated invoice datasets.
- Performance variations across different document categories.
- Incorrect or incomplete source activity data.
- Dependence on accurate and relevant emission factors.
- Need for contextual information to classify certain activities correctly.
- Complexities in accounting for all Scope 3 categories.

The system should provide validation and human review mechanisms for uncertain or incomplete results.

## 13. Future Enhancements

Potential future improvements include:

- Support for additional document categories.
- Multilingual invoice processing.
- Advanced document classification.
- Improved model accuracy using larger datasets.
- Automated document anomaly detection.
- Integration with organizational accounting systems.
- Advanced carbon analytics and visualization.
- Automated sustainability reporting.
- Support for additional greenhouse gas accounting frameworks.