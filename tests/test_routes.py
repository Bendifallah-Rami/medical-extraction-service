"""
Tests for MS1 Phase 1a — DEV B (endpoint + schemas).

Covers:
- Health check
- Document upload (success, auto request_id, unsupported format, empty file)
- Text extraction
- Error envelope structure
"""

import io
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.models.schemas import ContentItem, ExtractionResult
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
    @patch("app.api.routes.extract_document")
    def test_success_returns_standard_envelope(self, mock_extract):
        """Upload a .pdf → 200 with success=True and content list."""
        mock_extract.return_value = ExtractionResult(
            pages_count=1,
            extraction_method="mock",
            content=[
                ContentItem(
                    type="label",
                    text="Mocked", page=0, bbox=(0,0,10,10),
                    confidence=1.0,
                    source="mock"
                )
            ]
        )
        fake_pdf = io.BytesIO(b"%PDF-1.4 fake content")
        response = client.post(
            "/extract/document",
            files={"file": ("report.pdf", fake_pdf, "application/pdf")},
            data={"request_id": "test-001"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["request_id"] == "test-001"
        assert body["data_type"] == "structured"
        assert body["source_language"] == "fr"
        assert "content" in body
        assert "_metadata" in body
        assert isinstance(body["_metadata"]["blocks"], list)
        assert len(body["_metadata"]["blocks"]) > 0
        # Each content item must have the expected keys
        item = body["_metadata"]["blocks"][0]
        assert "type" in item
        assert "page" in item
        assert "text" in item
        assert "confidence" in item
        assert "source" in item

    @patch("app.api.routes.extract_document")
    def test_auto_generates_request_id(self, mock_extract):
        """Omit request_id → should auto-generate a UUID."""
        mock_extract.return_value = ExtractionResult(
            pages_count=1, extraction_method="mock", content=[]
        )
        fake_pdf = io.BytesIO(b"%PDF-1.4 fake content")
        response = client.post(
            "/extract/document",
            files={"file": ("report.pdf", fake_pdf, "application/pdf")},
        )
        assert response.status_code == 200
        body = response.json()
        assert "request_id" in body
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

    def test_file_exceeding_10mb_returns_413_file_too_large(self):
        """Upload a file > 10 Mo → 413 with FILE_TOO_LARGE error."""
        # 10 MB + 10 bytes
        oversized_data = b"0" * (10 * 1024 * 1024 + 10)
        oversized_file = io.BytesIO(oversized_data)
        response = client.post(
            "/extract/document",
            files={"file": ("large_report.pdf", oversized_file, "application/pdf")},
            data={"request_id": "err-large-001"},
        )
        assert response.status_code == 413
        body = response.json()
        assert body["success"] is False
        assert body["request_id"] == "err-large-001"
        assert body["error"]["code"] == "FILE_TOO_LARGE"
        assert "10 MB" in body["error"]["message"]

    @patch("app.api.routes.extract_document")
    def test_response_contains_extraction_metadata(self, mock_extract):
        """Successful response includes pages_count and extraction_method."""
        mock_extract.return_value = ExtractionResult(
            pages_count=3, extraction_method="mock_method", content=[]
        )
        fake_pdf = io.BytesIO(b"%PDF-1.4 fake content")
        response = client.post(
            "/extract/document",
            files={"file": ("lab.pdf", fake_pdf, "application/pdf")},
            data={"request_id": "meta-001"},
        )
        assert response.status_code == 200
        body = response.json()
        assert "_metadata" in body
        assert "pages_count" in body["_metadata"]
        assert "extraction_method" in body["_metadata"]

    @patch("app.api.routes.extract_document")
    def test_endpoint_handwritten_mode_with_arabic(self, mock_extract):
        """Endpoint accepts mode='handwritten' and lang='ar', setting source_language to 'ar'."""
        mock_extract.return_value = ExtractionResult(
            pages_count=1,
            extraction_method="ocr_trocr",
            content=[
                ContentItem(
                    type="value",
                    text="أموكسيسيلين 500 مغ كبسولة",
                    page=0,
                    bbox=(10, 10, 100, 30),
                    confidence=0.92,
                    source="ocr_trocr",
                )
            ],
        )
        fake_img = io.BytesIO(b"fake image bytes")
        response = client.post(
            "/extract/document",
            files={"file": ("prescription_arabe.png", fake_img, "image/png")},
            data={"request_id": "ar-001", "mode": "handwritten", "lang": "ar"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["source_language"] == "ar"
        assert body["_metadata"]["extraction_method"] == "ocr_trocr"
        assert "prescription" in body["content"]
        assert "أموكسيسيلين" in body["content"]["prescription"]
        mock_extract.assert_called_once()
        _, kwargs = mock_extract.call_args
        assert kwargs["mode"] == "handwritten"
        assert kwargs["lang"] == "ar"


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
