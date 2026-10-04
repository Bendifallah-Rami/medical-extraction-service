"""
Scénario B complet (Phase 3 — Dev A).
Fichier : tests/test_scenario_b.py

    Application -> MS1 -> données structurées -> MS2 -> données traduites
    -> mock MS3 -> "document traduit" -> Application

Ici, le test joue le rôle de l'Application. MS1 est le vrai pipeline
(in-process), MS2 est appelé en HTTP réel (skip si injoignable), MS3 est le
MOCK de tests/mock_ms3.py (ce n'est PAS un vrai MS3).

Les 3 premiers tests ne dépendent que du mock et tournent toujours.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from tests.mock_ms3 import app as ms3_app
from tests.test_ms1_ms2_integration import (  # noqa: F401  (fixture ms2 réutilisée)
    _call_ms2,
    _native_pdf,
    _run_ms1,
    ms2,
)

ms3_client = TestClient(ms3_app)


def _sample_translated_content() -> list[dict]:
    return [
        {"page": 0, "type": "label", "original": "orig-a", "translated": "tr-a"},
        {"page": 0, "type": "value", "original": "orig-b", "translated": "tr-b"},
        {"page": 1, "type": "value", "original": "orig-c", "translated": "tr-c"},
    ]


# ---------------------------------------------------------------------------
# Mock MS3 seul (toujours exécutés)
# ---------------------------------------------------------------------------


def test_mock_ms3_accepts_ms2_contract_and_flags_itself_as_mock():
    resp = ms3_client.post(
        "/reconstruct",
        json={"request_id": "REQ-B-001", "translated_content": _sample_translated_content()},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["request_id"] == "REQ-B-001"
    assert body["mock"] is True  # le mock se déclare comme tel
    assert body["document"]["pages_count"] == 2


def test_mock_ms3_preserves_original_document_order():
    items = _sample_translated_content()
    resp = ms3_client.post(
        "/reconstruct", json={"request_id": "REQ-B-002", "translated_content": items}
    )
    elements = resp.json()["document"]["elements"]

    assert [e["text"] for e in elements] == [i["translated"] for i in items]
    assert [e["index"] for e in elements] == list(range(len(items)))
    assert [e["page"] for e in elements] == [i["page"] for i in items]


def test_mock_ms3_logs_request_id_but_no_content(caplog):
    items = _sample_translated_content()
    with caplog.at_level(logging.INFO, logger="mock_ms3"):
        ms3_client.post(
            "/reconstruct", json={"request_id": "REQ-B-003", "translated_content": items}
        )

    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "REQ-B-003" in logged
    # Aucun texte du document ne doit fuiter dans les logs.
    for item in items:
        assert item["original"] not in logged
        assert item["translated"] not in logged


# ---------------------------------------------------------------------------
# Scénario B de bout en bout (nécessite MS2 réel)
# ---------------------------------------------------------------------------


def test_scenario_b_full_chain_ms1_ms2_mock_ms3(ms2, caplog):
    request_id = "REQ-B-FULL-004"
    pdf = _native_pdf(
        [
            ("Diagnostic", "Syndrome grippal"),
            ("Traitement", "Repos et hydratation"),
        ]
    )

    # 1. Application -> MS1
    ms1_out = _run_ms1(pdf, "dossier.pdf", request_id)
    assert ms1_out["request_id"] == request_id

    # 2. Application -> MS2
    ms2_out = _call_ms2(ms2, ms1_out)
    assert ms2_out["request_id"] == request_id
    translated = ms2_out.get("translated_content")
    assert isinstance(translated, list) and translated, (
        "MS2 doit renvoyer translated_content: [{page,type,original,translated}]"
    )

    # 3. Application -> mock MS3
    with caplog.at_level(logging.INFO, logger="mock_ms3"):
        ms3_resp = ms3_client.post(
            "/reconstruct",
            json={"request_id": ms2_out["request_id"], "translated_content": translated},
        )
    assert ms3_resp.status_code == 200
    ms3_out = ms3_resp.json()

    # 4. Traçabilité et ordre de bout en bout
    assert ms3_out["request_id"] == request_id
    assert request_id in " ".join(r.getMessage() for r in caplog.records)
    assert [e["text"] for e in ms3_out["document"]["elements"]] == [
        t["translated"] for t in translated
    ]
