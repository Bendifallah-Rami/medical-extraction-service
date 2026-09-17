# Medical Extraction Service (MS1)

Microservice 1 (MS1) is a specialized document processing API built with FastAPI. It handles native PDF extraction and OCR to extract structured data (text, layout, labels, and values) from medical documents.

## Project Structure

```
medical-extraction-service/
├── app/
│   ├── __init__.py
│   ├── api/          # FastAPI routes
│   ├── models/       # Pydantic schemas for request/response validation
│   ├── ocr/          # OCR integrations (Tesseract, EasyOCR)
│   └── parsing/      # Native PDF parsing logic (PyMuPDF, pdfplumber)
├── tests/            # Unit and integration tests (pytest)
├── API_CONTRACT.md   # Detailed API specifications
├── main.py           # Application entry point
├── pyproject.toml    # Dependency configuration
└── README.md
```

## Features
- **Native Extraction**: Extracts text natively from standard PDFs using tools like `PyMuPDF` or `pdfplumber`.
- **OCR Processing**: Utilizes `EasyOCR` or `pytesseract` to handle scanned images or image-based PDFs.
- **Structured Output**: Formats extracted data into structured JSON with standard typing and confidence scores.

## Installation & Setup

1. Make sure you have [uv](https://github.com/astral-sh/uv) installed (the ultra-fast Python package manager).
2. Install the project dependencies:
   ```bash
   uv sync
   ```

## Running the Server

Start the development server with live-reloading:

```bash
uv run fastapi dev
```

The API will be available at `http://127.0.0.1:8000`.
- **Swagger Documentation (Interactive API)**: `http://127.0.0.1:8000/docs`
- **ReDoc Documentation**: `http://127.0.0.1:8000/redoc`

## Running Tests

To run the test suite:

```bash
uv run pytest tests/ -v
```

## Core API Endpoints

### 1. `GET /health`
Provides a simple health check to ensure the microservice is running.

### 2. `POST /extract`
Extracts text and structure directly from a text string or raw payload. Used primarily for simple extraction checks.

### 3. `POST /extract/document`
The primary endpoint for file uploads. Accepts multipart form data (PDFs or images) and returns structured JSON output describing the parsed layout and fields.

*(See `API_CONTRACT.md` for exact request/response schemas.)*