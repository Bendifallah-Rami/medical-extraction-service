# MS1 API Contract

## Overview
Microservice 1 (MS1) is responsible for reading and extracting data from medical documents (PDFs, scans, images) using native extraction and OCR. It outputs structured JSON.

## Output Standard Format (MS1 -> MS2)
Any successful extraction must return this standard format:
```json
{
  "request_id": "uuid-string",
  "data_type": "structured",
  "language": "fr",
  "document_id": "optional-uuid",
  "content": {
    "type": "label",
    "label": "Name",
    "value": "Ahmed",
    "confidence": 0.98,
    "source": "native"
  }
}
```
*Note: `content` can be a list or a nested dictionary depending on the document structure, but must follow the label/value paradigm.*

## Endpoints

### 1. `GET /health`
Health check endpoint.

**Response:**
```json
{
  "status": "ok"
}
```

### 2. `POST /extract`
Extracts text and structure from a raw payload or string (mostly for testing).

**Request:**
```json
{
  "request_id": "uuid-string",
  "text": "..."
}
```

**Response:**
Standard Output Format.

### 3. `POST /extract/document`
Extracts text and structure from an uploaded file (PDF or image).

**Request (Multipart):**
- `file`: The document file.
- `request_id`: (form data) UUID string.

**Response:**
Standard Output Format.

### Error Handling
Errors should be standard:
```json
{
  "success": false,
  "request_id": "uuid-string",
  "error": {
    "code": "UNSUPPORTED_FORMAT",
    "message": "The uploaded file format is not supported."
  }
}
```
*Common error codes: `UNSUPPORTED_FORMAT`, `OCR_LOW_CONFIDENCE`, `DOCUMENT_UNREADABLE`, `OCR_EXTRACTION_FAILED`, `TEXT_NOT_FOUND`.*
