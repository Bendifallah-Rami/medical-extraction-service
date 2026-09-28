"""
MS2 Format Mapper — app/parsing/ms2_mapper.py

Objectif (Dev B - Phase 2) :
Prendre la sortie structurée brute (ExtractionResult) générée par 
les extracteurs (Dev A) et la convertir au format exact attendu par 
l'API POST /translate/structured de MS2.
"""

import logging
from typing import Any

from app.models.schemas import ExtractionResult
from app.parsing.label_mapper import map_label

logger = logging.getLogger(__name__)


def map_to_ms2_format(
    extraction_result: ExtractionResult,
    request_id: str,
    source_language: str,
    target_language: str,
) -> dict[str, Any]:
    """
    Convertit le résultat de l'extraction vers l'enveloppe MS2.
    
    Paramètres
    ----------
    extraction_result : ExtractionResult
        Le résultat brut contenant la liste des blocs (label, value, table).
    request_id : str
        L'identifiant de la requête (doit être propagé tel quel).
    source_language : str
        La langue d'origine (ex: "fr").
    target_language : str
        La langue cible pour la traduction (ex: "en").
        
    Retourne
    --------
    dict[str, Any]
        Le dictionnaire plat, exactement comme attendu par MS2.
    """
    ms2_content: dict[str, str] = {}
    current_mapped_key: str | None = None
    
    # Parcours séquentiel des blocs
    for item in extraction_result.content:
        if item.type == "label":
            # On cherche si ce label correspond à une clé traduisible MS2
            current_mapped_key = map_label(item.text)
            
        elif item.type == "value":
            # Si on a une valeur et qu'on est sous l'égide d'un label valide (non None)
            if current_mapped_key:
                # Si la clé MS2 a déjà reçu du contenu, on concatène (ex: valeurs multi-lignes)
                if current_mapped_key in ms2_content:
                    ms2_content[current_mapped_key] += f"\n{item.text}"
                else:
                    ms2_content[current_mapped_key] = item.text
                    
        # Note: les blocs de type "table" seront traités dans l'étape 3 
        # (conservation des métadonnées) et ne vont pas dans "content".

    logger.info(
        "Mapped %d MS2 fields from %d extraction items",
        len(ms2_content),
        len(extraction_result.content),
        extra={"request_id": request_id}
    )

    # Construction des métadonnées pour la reconstruction MS3
    # On sérialise les ContentItems (objets Pydantic)
    metadata = {
        "pages_count": extraction_result.pages_count,
        "extraction_method": extraction_result.extraction_method,
        "blocks": [item.model_dump() for item in extraction_result.content]
    }

    # Construction du dictionnaire final
    return {
        "request_id": request_id,
        "data_type": "structured",
        "source_language": source_language,
        "target_language": target_language,
        "content": ms2_content,
        "_metadata": metadata,
    }
