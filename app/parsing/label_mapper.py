"""
Label Mapper — app/parsing/label_mapper.py

Objectif (Dev B - Phase 2) :
Construire la table de correspondance entre les labels bruts détectés
("Diagnostic :", "Traitement :", "Allergies :", etc.) et les clés MS2 
reconnues dans DEFAULT_TRANSLATABLE_KEYS (diagnosis, treatment, etc.).
"""

import logging
import unicodedata

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Contrat MS2
# ---------------------------------------------------------------------------

# Clés acceptées par MS2 pour la traduction (extrait de app/services/pipeline.py de MS2)
DEFAULT_TRANSLATABLE_KEYS = frozenset({
    "diagnosis", "treatment", "notes", "note",
    "condition", "conditions", "allergies", "allergy",
    "observations", "observation", "summary", "description",
    "symptom", "symptoms", "medication", "medications",
    "prescription", "findings", "finding", "reason",
    "comment", "comments", "complaint", "complaints",
    "history", "anamnesis",
})

# Labels dont la valeur est toujours non-traduisible
# map_label() retourne None pour ces labels afin qu'ils soient exclus de `content`
NON_TRANSLATABLE_LABELS = {
    # Noms propres
    "patient", "nom", "prenom", "medecin", "docteur", "physician", "name", "first name", "last name",
    # Dates
    "date de naissance", "date", "dob",
    # Identifiants
    "reference", "n° dossier", "numero", "n°",
    # Mesures et unités numériques (géré aussi par MS2 en filet de sécurité, mais on exclut dès MS1)
    "dosage", "posologie", "poids", "taille", "tension", "age", "sexe", "gender", 
    "telephone", "tel", "phone", "adresse", "address", "groupe sanguin", "blood pressure",
}

# ---------------------------------------------------------------------------
# Table de correspondance (Mapping)
# ---------------------------------------------------------------------------

# Mapping des labels normalisés (sans accent, minuscules) vers les clés MS2
LABEL_TO_MS2_KEY = {
    # --- Diagnostic / Condition ---
    "diagnostic": "diagnosis",
    "diagnostique": "diagnosis",
    "diagnosis": "diagnosis",
    "motif": "reason",
    "motif de consultation": "reason",
    
    # --- Traitement / Médication ---
    "traitement": "treatment",
    "treatment": "treatment",
    "ordonnance": "prescription",
    "prescription": "prescription",
    
    # --- Allergies ---
    "allergie": "allergies",
    "allergies": "allergies",
    "allergy": "allergies",
    
    # --- Antécédents ---
    "antecedents": "history",
    "history": "history",
    
    # --- Observations / Notes ---
    "observation": "observations",
    "observations": "observations",
    "note": "notes",
    "notes": "notes",
    
    # --- Examens / Résultats ---
    "resultat": "findings",
    "resultats": "findings",
    "result": "findings",
    "results": "findings",
    "examen": "findings",
    "examens": "findings",
    "analyse": "findings",
    "analyses": "findings",
    "biologie": "findings",
    "radiologie": "findings",
}

# ---------------------------------------------------------------------------
# API Publique
# ---------------------------------------------------------------------------

def _normalize_label(raw_label: str) -> str:
    """
    Normalise le label : minuscules, suppression des accents, 
    et nettoyage des caractères de ponctuation finaux.
    """
    # Nettoyage de base : espaces et ":" à la fin
    text = raw_label.strip().rstrip(":")
    # Minuscules
    text = text.lower()
    # Suppression des accents
    text = "".join(
        c for c in unicodedata.normalize("NFD", text) 
        if unicodedata.category(c) != "Mn"
    )
    return text.strip()


def map_label(raw_label: str) -> str | None:
    """
    Mappe un label extrait du document vers une clé standard MS2.
    
    Paramètres
    ----------
    raw_label : str
        Le label brut (ex: "Diagnostic :", "Antécédents")
        
    Retourne
    --------
    str | None
        La clé MS2 correspondante (ex: "diagnosis").
        Retourne None si le label est inconnu, ou s'il fait partie 
        des champs exclus (non-traduisibles).
    """
    if not raw_label:
        return None
        
    normalized = _normalize_label(raw_label)
    
    if not normalized:
        return None
        
    # Exclusion stricte des labels non-traduisibles
    if normalized in NON_TRANSLATABLE_LABELS:
        return None
        
    # Recherche dans la table de correspondance
    mapped_key = LABEL_TO_MS2_KEY.get(normalized)
    
    # Si la clé n'est pas trouvée, retourne None
    if not mapped_key:
        return None
        
    # Sécurité ultime : on s'assure que la clé mappée est bien acceptée par MS2
    if mapped_key in DEFAULT_TRANSLATABLE_KEYS:
        return mapped_key
        
    return None
