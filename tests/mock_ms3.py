"""
MOCK MS3 — SIMULACRE POUR LA DÉMO, PAS UN VRAI MS3.
Fichier : tests/mock_ms3.py

Le vrai MS3 (reconstruction de document) n'existe pas dans ce dépôt. Ce mock
sert uniquement à démontrer le scénario B du cahier des charges :

    Application -> MS1 -> MS2 -> [mock MS3] -> Application

Il :
  - reçoit le format du contrat MS2 : translated_content: [{page, type, original, translated}]
  - retourne un document fictif simple, dans l'ordre du document original
  - logue le request_id reçu (jamais de contenu médical) pour prouver la
    traçabilité de bout en bout

Lancement manuel (démo Swagger) :
    uv run fastapi dev tests/mock_ms3.py --port 8002
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

logger = logging.getLogger("mock_ms3")

app = FastAPI(title="MOCK MS3 — démo uniquement (pas un vrai MS3)")


class TranslatedItem(BaseModel):
    page: int = Field(..., ge=0)
    type: str
    original: str
    translated: str


class ReconstructRequest(BaseModel):
    request_id: str
    translated_content: list[TranslatedItem]


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "mock-ms3"}


@app.post("/reconstruct")
async def reconstruct(body: ReconstructRequest) -> dict[str, Any]:
    # Jamais de contenu médical dans les logs : request_id et volumétrie seulement.
    logger.info(
        "mock MS3 received request_id=%s items=%d",
        body.request_id,
        len(body.translated_content),
    )

    # L'ordre d'entrée EST l'ordre du document original : on le conserve tel quel.
    elements = [
        {
            "index": i,
            "page": item.page,
            "type": item.type,
            "text": item.translated,
        }
        for i, item in enumerate(body.translated_content)
    ]
    pages = sorted({e["page"] for e in elements})

    return {
        "success": True,
        "request_id": body.request_id,
        "mock": True,
        "document": {
            "pages_count": len(pages),
            "elements": elements,
        },
    }
