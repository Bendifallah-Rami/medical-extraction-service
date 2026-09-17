"""
Unit tests for MS1 Phase 0 — routes: /health, /extract, /extract/document
"""
from fastapi.testclient import TestClient
from main import app
import io

client = TestClient(app)


class TestHealth:
    def test_health_returns_ok(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestExtract:
    def test_extract_returns_standard_format(self):
        response = client.post("/extract", params={"text": "Patient: Ahmed"})
        assert response.status_code == 200
        body = response.json()
        assert "request_id" in body
        assert body["data_type"] == "structured"
        assert "language" in body
        assert "content" in body

    def test_extract_with_custom_request_id(self):
        response = client.post(
            "/extract",
            params={"text": "Patient: Ahmed", "request_id": "test-123"},
        )
        assert response.status_code == 200
        assert response.json()["request_id"] == "test-123"

    def test_extract_generates_request_id_when_missing(self):
        response = client.post("/extract", params={"text": "some text"})
        assert response.status_code == 200
        assert response.json()["request_id"] != ""


class TestExtractDocument:
    def test_extract_document_returns_standard_format(self):
        fake_file = io.BytesIO(b"fake pdf content")
        response = client.post(
            "/extract/document",
            files={"file": ("test.pdf", fake_file, "application/pdf")},
            data={"request_id": "doc-test-456"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["request_id"] == "doc-test-456"
        assert body["data_type"] == "structured"
        assert "content" in body
