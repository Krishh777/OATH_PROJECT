# OATH Document Processing System

## Overview

The OATH Document Processing System is an automated document extraction pipeline designed to process OATH PDF documents and extract inventor-related information using template matching and Optical Character Recognition (OCR).

The system converts PDF files into images, identifies predefined document patterns using template matching, extracts relevant text regions, and generates structured JSON outputs for downstream processing.

---

## Features

* Automated PDF to image conversion
* Template-based document layout detection
* OCR-based text extraction using PaddleOCR
* Inventor information extraction
* Structured JSON output generation
* Batch document processing
* Configurable processing pipeline
* Error logging and exception handling
* Support for multiple OATH document formats

---

## Processing Workflow

1. PDF Upload
2. PDF to Image Conversion
3. Template Detection
4. Region of Interest (ROI) Identification
5. OCR Extraction
6. Data Validation
7. JSON Generation
8. Document Archiving

---

## Technology Stack

### Core Libraries

* Python
* OpenCV
* NumPy
* PaddleOCR
* pdf2image
* JSON

### OCR Engine

PaddleOCR is used for text recognition due to its high accuracy, multilingual support, and efficient inference performance.

### Image Processing

OpenCV is used for:

* Template matching
* ROI extraction
* Image preprocessing
* Pattern recognition

---

## Project Structure

```text
project/
│
├── input/
│   └── PDF files
│
├── model/
│   └── Template images
│
├── output/
│   ├── JSON results
│   ├── preprocess/
│   └── upload/
│
├── logs/
│
├── config.py
│
└── oath_run.py
```

---

## Output Format

```json
{
  "filename": "sample.pdf",
  "total_pages": 10,
  "inventors": {
    "inventor_1": "John Doe",
    "inventor_2": "Jane Doe"
  }
}
```

---

## Performance Improvements (Planned)

* OCR instance reuse
* Template caching
* Reduced disk I/O
* Improved memory management
* Better logging and monitoring
* Failure isolation
* Config-driven architecture

---

## Future Enhancements

* FastAPI microservice architecture
* Parallel document processing
* GPU acceleration
* Template auto-discovery
* Database integration
* Docker deployment
* Monitoring dashboard

---

## Author

Developed as part of an internship project focused on optimizing large-scale document processing workflows and OCR-based information extraction systems.
