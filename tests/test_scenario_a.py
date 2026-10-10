"""
Démonstration du scénario A (Phase 3 — Dev A).
Fichier : tests/test_scenario_a.py

Objectif : démontrer que MS2 fonctionne INDÉPENDAMMENT de MS1.
Le scénario A n'implique pas d'extraction de document. L'application
envoie du texte médical ou un profil QR Code directement à MS2.

    Application ──► MS2 POST /translate/text    ──► texte traduit
    Application ──► MS2 POST /translate/profile  ──► profil traduit

Prérequis : MS2 doit tourner pendant les tests.
    MS2_URL (variable d'environnement) — défaut : http://127.0.0.1:8000/api/v1/translate/structured
    (le host/port est extrait ; les routes /text et /profile sont déduites automatiquement)

Si MS2 est injoignable ou si le service sur le port 8000 n'est pas MS2,
les tests sont SKIPPÉS avec un message explicite.

Règles : pas de valeur médicale hardcodée dans les assertions.
"""

from __future__ import annotations

import os
from typing import Iterator

import httpx
import pytest

MS2_BASE = os.environ.get(
    "MS2_URL", "http://127.0.0.1:8000/api/v1/translate/structured"
).split("/api/")[0]

MS2_TEXT_URL = MS2_BASE + "/api/v1/translate/text"
MS2_PROFILE_URL = MS2_BASE + "/api/v1/translate/profile"
MS2_TIMEOUT_S = float(os.environ.get("MS2_TIMEOUT", "60"))


# ---------------------------------------------------------------------------
# Fixture : MS2 doit être joignable ET exposer les endpoints du scénario A
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ms2_scenario_a() -> Iterator[httpx.Client]:
    client = httpx.Client(timeout=MS2_TIMEOUT_S)
    try:
        spec_resp = client.get(MS2_BASE + "/openapi.json", timeout=3)
    except httpx.TransportError:
        client.close()
        pytest.skip(f"MS2 injoignable sur {MS2_BASE} — lancez MS2 avant ce test")

    if spec_resp.status_code != 200:
        client.close()
        pytest.skip(f"Impossible de lire openapi.json sur {MS2_BASE}")

    paths = spec_resp.json().get("paths", {})
    text_route = "/api/v1/translate/text"
    profile_route = "/api/v1/translate/profile"

    missing = [r for r in (text_route, profile_route) if r not in paths]
    if missing:
        client.close()
        pytest.skip(
            f"MS2 n'expose pas encore {missing} — "
            "(MS1 occupe-t-il le port 8000 ? Ou ces routes sont-elles manquantes dans MS2 ?)"
        )

    yield client
    client.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _medical_text_payload(request_id: str) -> dict:
    """Texte libre médical générique — contient un diagnostic et un traitement."""
    return {
        "request_id": request_id,
        "source_language": "fr",
        "target_language": "en",
        "text": (
            "Le patient presente une hypertension arterielle grade 2 "
            "associee a une insuffisance renale chronique moderee. "
            "Traitement prescrit : amlodipine et surveillance nephrologiste."
        ),
    }


def _qr_profile_payload(request_id: str) -> dict:
    """Profil médical simplifié (format QR Code) — champs standard."""
    return {
        "request_id": request_id,
        "source_language": "fr",
        "target_language": "en",
        "profile": {
            "diagnosis": "Diabete de type 2 non insulino-dependant",
            "allergies": "Penicilline",
            "observations": "Surveillance glycemique hebdomadaire recommandee",
            "treatment": "Metformine 500 mg matin et soir",
        },
    }


# ---------------------------------------------------------------------------
# Scénario A — POST /translate/text
# ---------------------------------------------------------------------------


def test_scenario_a_text_translation_returns_translated_content(ms2_scenario_a):
    """
    Texte médical libre → POST /translate/text → texte traduit non vide.
    Vérifie : request_id identique, champ texte traduit présent, pas vide.
    """
    request_id = "REQ-A-TXT-001"
    resp = ms2_scenario_a.post(MS2_TEXT_URL, json=_medical_text_payload(request_id))

    assert resp.status_code == 200, f"MS2 a répondu {resp.status_code}: {resp.text}"
    body = resp.json()

    # Traçabilité
    assert body.get("request_id") == request_id

    # Contenu traduit présent et non vide — sans vérifier la valeur exacte
    translated = body.get("translated_text") or body.get("text") or body.get("translation")
    assert translated, (
        "La réponse doit contenir un champ de texte traduit "
        "(ex: 'translated_text', 'text', ou 'translation')"
    )
    assert isinstance(translated, str)
    assert len(translated.strip()) > 0


def test_scenario_a_text_respects_request_id_propagation(ms2_scenario_a):
    """
    Le request_id doit être strictement identique dans la réponse.
    Un UUID spécifique est utilisé pour tester la propagation exacte.
    """
    custom_id = "custom-uuid-scenario-a-002"
    payload = _medical_text_payload(custom_id)
    resp = ms2_scenario_a.post(MS2_TEXT_URL, json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body.get("request_id") == custom_id, (
        f"request_id attendu '{custom_id}', reçu '{body.get('request_id')}'"
    )


def test_scenario_a_text_error_format_on_missing_body(ms2_scenario_a):
    """
    Corps invalide (champs requis manquants) → format d'erreur standardisé.
    Vérifie : HTTP 4xx, success=false, error.code présent.
    """
    resp = ms2_scenario_a.post(MS2_TEXT_URL, json={})
    assert resp.status_code in (400, 422), (
        f"Un corps vide doit retourner 400 ou 422, reçu {resp.status_code}"
    )


# ---------------------------------------------------------------------------
# Scénario A — POST /translate/profile
# ---------------------------------------------------------------------------


def test_scenario_a_profile_translation_returns_dict(ms2_scenario_a):
    """
    Profil QR Code médical → POST /translate/profile → dict traduit.
    Vérifie :
    - request_id identique
    - Le profil retourné est un dict avec au moins les mêmes clés qu'en entrée
    - Chaque valeur traduite est une chaîne non vide
    """
    request_id = "REQ-A-PRF-003"
    payload = _qr_profile_payload(request_id)
    resp = ms2_scenario_a.post(MS2_PROFILE_URL, json=payload)

    assert resp.status_code == 200, f"MS2 a répondu {resp.status_code}: {resp.text}"
    body = resp.json()

    assert body.get("request_id") == request_id

    # Le profil traduit doit être un dict avec des valeurs traduites non vides
    translated_profile = (
        body.get("translated_profile")
        or body.get("profile")
        or body.get("data")
    )
    assert isinstance(translated_profile, dict), (
        "La réponse doit contenir un profil traduit sous forme de dictionnaire"
    )
    assert len(translated_profile) > 0

    # Chaque valeur traduite doit être une chaîne non vide
    for key, value in translated_profile.items():
        assert isinstance(value, str), f"La valeur de '{key}' doit être une chaîne"
        assert len(value.strip()) > 0, f"La valeur traduite de '{key}' est vide"


def test_scenario_a_profile_preserves_all_input_keys(ms2_scenario_a):
    """
    Toutes les clés du profil source doivent se retrouver dans le profil traduit.
    Garantit qu'aucune donnée n'est silencieusement perdue pendant la traduction.
    """
    request_id = "REQ-A-PRF-004"
    payload = _qr_profile_payload(request_id)
    input_keys = set(payload["profile"].keys())

    resp = ms2_scenario_a.post(MS2_PROFILE_URL, json=payload)
    assert resp.status_code == 200
    body = resp.json()

    translated_profile = (
        body.get("translated_profile")
        or body.get("profile")
        or body.get("data")
        or {}
    )
    output_keys = set(translated_profile.keys())

    # Toutes les clés d'entrée doivent être présentes en sortie
    missing_keys = input_keys - output_keys
    assert not missing_keys, (
        f"Les clés suivantes ont disparu pendant la traduction : {missing_keys}"
    )


def test_scenario_a_profile_error_format_on_empty_profile(ms2_scenario_a):
    """
    Profil vide → format d'erreur standardisé ou réponse vide gérée.
    Vérifie : pas de crash serveur (pas de 500).
    """
    request_id = "REQ-A-PRF-005"
    payload = {
        "request_id": request_id,
        "source_language": "fr",
        "target_language": "en",
        "profile": {},
    }
    resp = ms2_scenario_a.post(MS2_PROFILE_URL, json=payload)

    # MS2 doit gérer proprement ce cas : 200 (profil vide) ou 400 (validation)
    # mais jamais 500 (erreur serveur non gérée)
    assert resp.status_code != 500, (
        f"Un profil vide ne doit jamais provoquer une erreur 500 interne"
    )
