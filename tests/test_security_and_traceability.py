"""
Tests de Sécurité, Validation Stricte et Traçabilité de Bout en Bout
Fichier : tests/test_security_and_traceability.py

Couvre :
1. Limite de taille de fichier (10 Mo) :
   - Fichiers <= 10 Mo acceptés
   - Fichiers > 10 Mo rejetés avec HTTP 413 et code FILE_TOO_LARGE
2. Validation stricte des types acceptés et détection des fichiers piégés / déguisés :
   - Extensions non autorisées (.docx, .exe, .sh, .zip) rejetées avec HTTP 400 UNSUPPORTED_FORMAT
   - Fichiers déguisés (.pdf ou .png avec signature PE/MZ, ELF, shell script, HTML, ZIP) rejetés
3. Confidentialité médicale dans les logs (RGPD / HIPAA) :
   - Aucun contenu de document (nom du patient, diagnostic, posologie, texte OCR) dans les logs
   - Seuls le request_id, le nombre de pages/blocs et les métriques temporelles sont logués
4. Traçabilité complète du request_id et simulation de reconstruction MS3 :
   - Propagation du request_id sur toute la chaîne MS1 -> MS2 -> mock MS3
   - Préservation de l'ordre original et du layout pour MS3
"""

from __future__ import annotations

import io
import logging
from unittest.mock import patch

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.api.routes import MAX_FILE_SIZE_BYTES
from app.models.schemas import ContentItem, ErrorCode, ExtractionResult
from main import app
from tests.mock_ms3 import app as ms3_app

client = TestClient(app)
ms3_client = TestClient(ms3_app)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_dummy_pdf(text: str = "Diagnostic : Rhinite allergique") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), text)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Limite de taille de fichier (10 Mo)
# ---------------------------------------------------------------------------


class TestFileSizeLimit:

    def test_file_within_10mb_limit_is_accepted(self):
        """Un fichier de taille inférieure ou égale à 10 Mo est traité."""
        pdf_bytes = _make_dummy_pdf("Observation : Consultation générale")
        response = client.post(
            "/extract/document",
            files={"file": ("dossier.pdf", pdf_bytes, "application/pdf")},
            data={"request_id": "REQ-SIZE-OK"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["request_id"] == "REQ-SIZE-OK"
        assert body["data_type"] == "structured"

    def test_file_exceeding_10mb_limit_returns_413(self):
        """Un fichier dépassant 10 Mo est immédiatement rejeté avec HTTP 413 et FILE_TOO_LARGE."""
        oversized_data = b"0" * (MAX_FILE_SIZE_BYTES + 1024)  # 10 Mo + 1 Ko
        response = client.post(
            "/extract/document",
            files={"file": ("volumineux.pdf", oversized_data, "application/pdf")},
            data={"request_id": "REQ-SIZE-TOO-LARGE"},
        )
        assert response.status_code == 413
        body = response.json()
        assert body["success"] is False
        assert body["request_id"] == "REQ-SIZE-TOO-LARGE"
        assert body["error"]["code"] == ErrorCode.FILE_TOO_LARGE
        assert "10 MB" in body["error"]["message"]

    def test_empty_file_returns_400_document_unreadable(self):
        """Un fichier de 0 octet est rejeté avec HTTP 400 et DOCUMENT_UNREADABLE."""
        response = client.post(
            "/extract/document",
            files={"file": ("vide.pdf", b"", "application/pdf")},
            data={"request_id": "REQ-SIZE-EMPTY"},
        )
        assert response.status_code == 400
        body = response.json()
        assert body["success"] is False
        assert body["request_id"] == "REQ-SIZE-EMPTY"
        assert body["error"]["code"] == ErrorCode.DOCUMENT_UNREADABLE


# ---------------------------------------------------------------------------
# 2. Validation stricte des types acceptés et sécurité des contenus
# ---------------------------------------------------------------------------


class TestStrictFormatValidation:

    @pytest.mark.parametrize(
        "invalid_filename",
        [
            "script.sh",
            "rapport.docx",
            "programme.exe",
            "archive.zip",
            "data.csv",
            "document.html",
        ],
    )
    def test_unsupported_extensions_are_rejected(self, invalid_filename: str):
        """Les extensions non autorisées sont rejetées avec HTTP 400 et UNSUPPORTED_FORMAT."""
        response = client.post(
            "/extract/document",
            files={"file": (invalid_filename, b"dummy content", "application/octet-stream")},
            data={"request_id": "REQ-EXT-INVALID"},
        )
        assert response.status_code == 400
        body = response.json()
        assert body["success"] is False
        assert body["request_id"] == "REQ-EXT-INVALID"
        assert body["error"]["code"] == ErrorCode.UNSUPPORTED_FORMAT

    @pytest.mark.parametrize(
        "filename, disguised_payload",
        [
            ("scan.pdf", b"MZ\x90\x00\x03\x00\x00\x00executable content"),
            ("prescription.png", b"MZ\x90\x00\x03\x00\x00\x00executable content"),
            ("rapport.pdf", b"PK\x03\x04\x14\x00\x06\x00zip or docx file masquerading"),
            ("ordonnance.jpg", b"#!/bin/bash\nrm -rf /"),
            ("radio.png", b"<!DOCTYPE html><html><body>malicious</body></html>"),
        ],
    )
    def test_disguised_malicious_files_are_rejected(self, filename: str, disguised_payload: bytes):
        """Les fichiers piégés avec extensions autorisées mais signatures binaires interdites sont rejetés."""
        response = client.post(
            "/extract/document",
            files={"file": (filename, disguised_payload, "application/octet-stream")},
            data={"request_id": "REQ-SECURITY-DISGUISED"},
        )
        assert response.status_code == 400
        body = response.json()
        assert body["success"] is False
        assert body["request_id"] == "REQ-SECURITY-DISGUISED"
        assert body["error"]["code"] == ErrorCode.UNSUPPORTED_FORMAT


# ---------------------------------------------------------------------------
# 3. Confidentialité des données dans les logs (Aucun contenu médical logué)
# ---------------------------------------------------------------------------


class TestPrivacyZeroContentLogging:

    def test_no_medical_content_logged_during_extraction(self, caplog):
        """
        Vérifie qu'aucun texte médical sensible n'apparaît dans les logs de MS1.
        Seuls le request_id, les métriques et les métadonnées techniques sont autorisés.
        """
        secret_patient = "Jean-Pierre Vaudeville"
        secret_diag = "Carcinome hepatocellulaire invasif"
        secret_medic = "Morphine sulfate 30 mg"

        medical_text = (
            f"Patient : {secret_patient}\n"
            f"Diagnostic : {secret_diag}\n"
            f"Traitement : {secret_medic}\n"
        )
        pdf_bytes = _make_dummy_pdf(medical_text)
        request_id = "REQ-PRIVACY-AUDIT-999"

        with caplog.at_level(logging.DEBUG):
            response = client.post(
                "/extract/document",
                files={"file": ("dossier_confidentiel.pdf", pdf_bytes, "application/pdf")},
                data={"request_id": request_id},
            )

        assert response.status_code == 200
        body = response.json()
        assert body["request_id"] == request_id

        # Concaténer tous les messages enregistrés dans les logs
        all_logs = " ".join(r.getMessage() for r in caplog.records)

        # 1. Le request_id DOIT être présent pour la traçabilité
        assert request_id in all_logs

        # 2. AUCUN terme médical ou nominatif ne doit fuiter dans les logs
        assert secret_patient not in all_logs
        assert "Jean-Pierre" not in all_logs
        assert "Vaudeville" not in all_logs
        assert secret_diag not in all_logs
        assert "Carcinome" not in all_logs
        assert "hepatocellulaire" not in all_logs
        assert secret_medic not in all_logs
        assert "Morphine" not in all_logs


# ---------------------------------------------------------------------------
# 4. Traçabilité request_id et Simulation de Reconstruction MS3
# ---------------------------------------------------------------------------


class TestEndToEndTraceabilityAndMS3Reconstruction:

    def test_request_id_propagates_through_ms1_and_mock_ms3(self, caplog):
        """
        Simule la chaîne complète :
          Client -> MS1 (extraction) -> payload MS2 -> [Mock MS3 (reconstruction)]
        Vérifie :
          - Préservation stricte du request_id à chaque étape
          - Respect de l'ordonnancement des blocs pour la reconstruction MS3
          - Absence de fuite de contenu dans les logs de MS3
        """
        request_id = "REQ-TRACE-E2E-777"
        pdf_bytes = _make_dummy_pdf(
            "Diagnostic : Bronchite aigue\nTraitement : Amoxicilline 1 g"
        )

        # Étape 1 : Appel MS1
        response = client.post(
            "/extract/document",
            files={"file": ("prescription.pdf", pdf_bytes, "application/pdf")},
            data={"request_id": request_id},
        )
        assert response.status_code == 200
        ms1_payload = response.json()

        # Vérification MS1
        assert ms1_payload["request_id"] == request_id
        assert "_metadata" in ms1_payload
        assert "blocks" in ms1_payload["_metadata"]
        blocks = ms1_payload["_metadata"]["blocks"]
        assert len(blocks) > 0

        # Étape 2 : Simulation de la réponse traduite MS2 (contrat translated_content)
        translated_content = [
            {
                "page": b["page"],
                "type": b["type"],
                "original": b["text"],
                "translated": f"TRANSLATED_{b['text']}",
            }
            for b in blocks
        ]

        # Étape 3 : Appel du Mock MS3 avec le request_id de MS1
        with caplog.at_level(logging.INFO, logger="mock_ms3"):
            ms3_response = ms3_client.post(
                "/reconstruct",
                json={
                    "request_id": ms1_payload["request_id"],
                    "translated_content": translated_content,
                },
            )

        assert ms3_response.status_code == 200
        ms3_out = ms3_response.json()

        # Vérifications MS3
        assert ms3_out["success"] is True
        assert ms3_out["mock"] is True
        assert ms3_out["request_id"] == request_id

        # Préservation de l'ordre original des blocs
        elements = ms3_out["document"]["elements"]
        assert len(elements) == len(translated_content)
        assert [e["text"] for e in elements] == [t["translated"] for t in translated_content]
        assert [e["index"] for e in elements] == list(range(len(translated_content)))

        # Traçabilité dans les logs MS3 sans contenu médical
        ms3_logs = " ".join(r.getMessage() for r in caplog.records)
        assert request_id in ms3_logs
        for t in translated_content:
            assert t["original"] not in ms3_logs
            assert t["translated"] not in ms3_logs
