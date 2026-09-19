"""
Tests for MS1 Phase 1a — DEV B (endpoint + schemas).

Covers:
- Health check
- Document upload (success, auto request_id, unsupported format, empty file)
- Text extraction
- Error envelope structure
"""

import io

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class TestHealth:
    def test_health_returns_ok(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# POST /extract/document
# ---------------------------------------------------------------------------


class TestExtractDocument:
    def test_success_returns_standard_envelope(self):
        """Upload a .pdf → 200 with success=True and content list."""
        fake_pdf = io.BytesIO(b"%PDF-1.4 fake content")
        response = client.post(
            "/extract/document",
            files={"file": ("report.pdf", fake_pdf, "application/pdf")},
            data={"request_id": "test-001"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["request_id"] == "test-001"
        assert body["data_type"] == "structured"
        assert body["language"] == "fr"
        assert isinstance(body["content"], list)
        assert len(body["content"]) > 0
        # Each content item must have the expected keys
        item = body["content"][0]
        assert "type" in item
        assert "label" in item
        assert "value" in item
        assert "confidence" in item
        assert "source" in item

    def test_auto_generates_request_id(self):
        """Omit request_id → should auto-generate a UUID."""
        fake_pdf = io.BytesIO(b"%PDF-1.4 fake content")
        response = client.post(
            "/extract/document",
            files={"file": ("report.pdf", fake_pdf, "application/pdf")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["request_id"]  # non-empty
        assert len(body["request_id"]) > 0

    def test_unsupported_format_returns_error(self):
        """Upload a .docx → 400 with UNSUPPORTED_FORMAT error."""
        fake_docx = io.BytesIO(b"not a pdf")
        response = client.post(
            "/extract/document",
            files={"file": ("scan.docx", fake_docx, "application/octet-stream")},
            data={"request_id": "err-001"},
        )
        assert response.status_code == 400
        body = response.json()
        assert body["success"] is False
        assert body["request_id"] == "err-001"
        assert body["error"]["code"] == "UNSUPPORTED_FORMAT"
        assert "message" in body["error"]

    def test_empty_file_returns_error(self):
        """Upload an empty .pdf → 400 with DOCUMENT_UNREADABLE error."""
        empty_pdf = io.BytesIO(b"")
        response = client.post(
            "/extract/document",
            files={"file": ("empty.pdf", empty_pdf, "application/pdf")},
            data={"request_id": "err-002"},
        )
        assert response.status_code == 400
        body = response.json()
        assert body["success"] is False
        assert body["request_id"] == "err-002"
        assert body["error"]["code"] == "DOCUMENT_UNREADABLE"

    def test_no_extension_returns_error(self):
        """Upload a file with no extension → 400 UNSUPPORTED_FORMAT."""
        fake_file = io.BytesIO(b"some bytes")
        response = client.post(
            "/extract/document",
            files={"file": ("noext", fake_file, "application/octet-stream")},
            data={"request_id": "err-003"},
        )
        assert response.status_code == 400
        body = response.json()
        assert body["success"] is False
        assert body["error"]["code"] == "UNSUPPORTED_FORMAT"

    def test_response_contains_extraction_metadata(self):
        """Successful response includes pages_count and extraction_method."""
        fake_pdf = io.BytesIO(b"%PDF-1.4 fake content")
        response = client.post(
            "/extract/document",
            files={"file": ("lab.pdf", fake_pdf, "application/pdf")},
            data={"request_id": "meta-001"},
        )
        assert response.status_code == 200
        body = response.json()
        assert "pages_count" in body
        assert "extraction_method" in body


# ---------------------------------------------------------------------------
# POST /extract  (text utility endpoint)
# ---------------------------------------------------------------------------


class TestExtractText:
    def test_extract_text_returns_standard_format(self):
        response = client.post("/extract", params={"text": "Patient: Ahmed"})
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["data_type"] == "structured"
        assert isinstance(body["content"], list)

    def test_extract_with_custom_request_id(self):
        response = client.post(
            "/extract",
            params={"text": "Patient: Ahmed", "request_id": "txt-123"},
        )
        assert response.status_code == 200
        assert response.json()["request_id"] == "txt-123"

    def test_extract_generates_request_id_when_missing(self):
        response = client.post("/extract", params={"text": "some text"})
        assert response.status_code == 200
        assert response.json()["request_id"] != ""
