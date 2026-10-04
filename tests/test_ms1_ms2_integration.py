"""
Tests d'intégration MS1 -> MS2 (Phase 3 — Dev A).
Fichier : tests/test_ms1_ms2_integration.py

Chaîne testée :
    PDF -> MS1 (pipeline réel, in-process) -> payload -> MS2 (appel HTTP RÉEL)

Prérequis : MS2 doit tourner pendant les tests.
    MS2_URL (variable d'environnement) vaut par défaut :
    http://127.0.0.1:8000/api/v1/translate/structured

Si MS2 est injoignable, les tests sont SKIPPÉS (et non en échec), afin de ne
pas casser `uv run pytest` sur une machine où MS2 ne tourne pas.

Règles : aucune valeur médicale en dur dans les assertions. Les dosages sont
relevés dynamiquement par regex dans le texte envoyé à MS2.
"""

from __future__ import annotations

import io
import os
import re
from typing import Any, Iterator
from unittest.mock import patch

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.models.schemas import ContentItem, ExtractionResult
from main import app

MS2_URL = os.environ.get(
    "MS2_URL", "http://127.0.0.1:8000/api/v1/translate/structured"
)
MS2_TIMEOUT_S = float(os.environ.get("MS2_TIMEOUT", "60"))

# Un dosage = nombre + unité (ex. "<n> mg"). Détecté dynamiquement.
DOSAGE_RE = re.compile(r"\d+(?:[.,]\d+)?\s?(?:mg|g|ml|mcg|µg|ui|%)", re.IGNORECASE)

ms1_client = TestClient(app)


# ---------------------------------------------------------------------------
# Fixture : MS2 doit être joignable, sinon skip
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ms2() -> Iterator[httpx.Client]:
    base = MS2_URL.split("/api/")[0]
    route = "/api/" + MS2_URL.split("/api/", 1)[1]
    client = httpx.Client(timeout=MS2_TIMEOUT_S)
    try:
        spec = client.get(base + "/openapi.json", timeout=3)
    except httpx.TransportError:
        client.close()
        pytest.skip(f"MS2 injoignable sur {base} — lancez MS2 avant ce test")
    # /health existe aussi sur MS1 : on exige la route de traduction elle-même.
    if spec.status_code != 200 or route not in spec.json().get("paths", {}):
        client.close()
        pytest.skip(
            f"Le service sur {base} n'expose pas {route} — ce n'est pas MS2 "
            "(MS1 occupe-t-il le port 8000 ? lancez MS1 sur 8001 et MS2 sur 8000)"
        )
    yield client
    client.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _native_pdf(sections: list[tuple[str, str]]) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 50
    for label, value in sections:
        page.insert_text((50, y), f"{label} : {value}", fontsize=11)
        y += 30
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _blank_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(50, 50, 300, 200))
    shape.finish(color=(0.8, 0.8, 0.8), fill=(0.95, 0.95, 0.95))
    shape.commit()
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _run_ms1(
    pdf: bytes, filename: str, request_id: str, ocr_items: list[ContentItem] | None = None
) -> dict[str, Any]:
    """Appelle MS1 (pipeline réel). ocr_items => simule uniquement l'engine OCR."""
    files = {"file": (filename, pdf, "application/pdf")}
    data = {"request_id": request_id}
    if ocr_items is None:
        resp = ms1_client.post("/extract/document", files=files, data=data)
    else:
        fake = ExtractionResult(pages_count=1, extraction_method="ocr", content=ocr_items)
        with patch("app.parsing.orchestrator.extract_ocr", return_value=fake):
            resp = ms1_client.post("/extract/document", files=files, data=data)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _call_ms2(ms2: httpx.Client, payload: dict[str, Any]) -> dict[str, Any]:
    resp = ms2.post(MS2_URL, json=payload)
    assert resp.status_code == 200, f"MS2 a répondu {resp.status_code}: {resp.text}"
    return resp.json()


def _all_strings(node: Any) -> list[str]:
    """Collecte récursivement toutes les chaînes d'une réponse JSON."""
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [s for v in node.values() for s in _all_strings(v)]
    if isinstance(node, list):
        return [s for v in node for s in _all_strings(v)]
    return []


def _dosages(strings: list[str]) -> list[str]:
    return [m.group(0).replace(" ", "").lower() for s in strings for m in DOSAGE_RE.finditer(s)]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_native_certificate_ms1_to_ms2(ms2):
    """PDF natif -> MS1 -> MS2 : request_id identique et contenu traduit non vide."""
    request_id = "REQ-CHAIN-NAT-001"
    pdf = _native_pdf(
        [
            ("Diagnostic", "Hypertension arterielle"),
            ("Traitement", "Repos et surveillance"),
        ]
    )

    ms1_out = _run_ms1(pdf, "certificat.pdf", request_id)
    assert ms1_out["request_id"] == request_id
    assert ms1_out["content"], "MS1 doit produire du contenu traduisible"

    ms2_out = _call_ms2(ms2, ms1_out)

    assert ms2_out["request_id"] == request_id
    strings = _all_strings(ms2_out)
    assert any(s.strip() for s in strings)
    # Le texte traduit doit exister pour chaque clé envoyée par MS1.
    assert len(strings) >= len(ms1_out["content"])


def test_scanned_prescription_ms1_to_ms2(ms2):
    """PDF scanné (OCR simulé) -> MS1 -> MS2 : request_id identique de bout en bout."""
    request_id = "REQ-CHAIN-OCR-002"
    items = [
        ContentItem(type="label", text="Prescription :", page=0, confidence=0.9, source="ocr"),
        ContentItem(type="value", text="Repos strict", page=0, confidence=0.9, source="ocr"),
        ContentItem(type="label", text="Notes :", page=0, confidence=0.9, source="ocr"),
        ContentItem(type="value", text="Controle dans une semaine", page=0, confidence=0.9, source="ocr"),
    ]

    ms1_out = _run_ms1(_blank_pdf(), "ordonnance_scan.pdf", request_id, ocr_items=items)
    ms2_out = _call_ms2(ms2, ms1_out)

    assert ms2_out["request_id"] == request_id
    assert any(s.strip() for s in _all_strings(ms2_out))


def test_dosages_not_modified_by_ms2(ms2):
    """Les dosages envoyés à MS2 doivent se retrouver à l'identique dans la réponse."""
    request_id = "REQ-CHAIN-DOSE-003"
    pdf = _native_pdf(
        [
            ("Traitement", "Comprime 5 mg le matin et 500 mg le soir"),
            ("Notes", "Surveillance reguliere"),
        ]
    )

    ms1_out = _run_ms1(pdf, "dosages.pdf", request_id)
    sent = _dosages(_all_strings(ms1_out["content"]))
    assert sent, "Le document de test doit contenir au moins un dosage"

    ms2_out = _call_ms2(ms2, ms1_out)
    # On exclut _metadata (texte source) : on ne compare que la partie traduite.
    translated_only = {k: v for k, v in ms2_out.items() if k != "_metadata"}
    received = _dosages(_all_strings(translated_only))

    for dose in sent:
        assert dose in received, "Un dosage a été altéré ou supprimé par MS2"


def test_ocr_source_propagated_to_final_response(ms2):
    """source='ocr' dans _metadata de MS1 doit survivre jusqu'à la réponse de MS2."""
    request_id = "REQ-CHAIN-SRC-004"
    items = [
        ContentItem(type="label", text="Notes :", page=0, confidence=0.82, source="ocr"),
        ContentItem(type="value", text="Evolution favorable", page=0, confidence=0.82, source="ocr"),
    ]

    ms1_out = _run_ms1(_blank_pdf(), "scan.pdf", request_id, ocr_items=items)
    assert all(b["source"] == "ocr" for b in ms1_out["_metadata"]["blocks"])

    ms2_out = _call_ms2(ms2, ms1_out)

    assert "_metadata" in ms2_out, "MS2 doit propager _metadata vers MS3"
    blocks = ms2_out["_metadata"]["blocks"]
    assert blocks
    assert all(b["source"] == "ocr" for b in blocks)
    assert ms2_out["_metadata"]["extraction_method"] == "ocr"
