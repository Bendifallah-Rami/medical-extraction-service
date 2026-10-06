"""
Label Mapper - app/parsing/label_mapper.py

Objectif (Dev B - Phase 2) :
Construire la table de correspondance entre les labels bruts detectes
("Diagnostic :", "Traitement :", "Allergies :", etc.) et les cles MS2
reconnues dans DEFAULT_TRANSLATABLE_KEYS (diagnosis, treatment, etc.).
"""

import logging
import unicodedata

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Contrat MS2
# ---------------------------------------------------------------------------

DEFAULT_TRANSLATABLE_KEYS = frozenset({
    "diagnosis", "treatment", "notes", "note",
    "condition", "conditions", "allergies", "allergy",
    "observations", "observation", "summary", "description",
    "symptom", "symptoms", "medication", "medications",
    "prescription", "findings", "finding", "reason",
    "comment", "comments", "complaint", "complaints",
    "history", "anamnesis",
})

NON_TRANSLATABLE_LABELS = {
    # Noms propres
    "patient", "nom", "prenom", "medecin", "docteur", "physician", "name", "first name", "last name",
    # Dates
    "date de naissance", "date", "dob",
    # Identifiants
    "reference", "n° dossier", "numero", "n°",
    # Mesures et unites numeriques
    "dosage", "posologie", "poids", "taille", "tension", "age", "sexe", "gender",
    "telephone", "tel", "phone", "adresse", "address", "groupe sanguin", "blood pressure",
    # Arabic non-translatable
    "الاسم", "اللقب", "الاسم واللقب", "اسم المريض",
    "تاريخ الميلاد", "التاريخ", "تاريخ",
    "رقم الملف", "رقم الهاتف", "الهاتف", "العنوان",
    "العمر", "الجنس", "الوزن", "الطول", "الضغط", "فصيلة الدم",
    "الطبيب", "الدكتور",
}

LABEL_TO_MS2_KEY: dict[str, str] = {
    # French/English
    "diagnostic": "diagnosis", "diagnostique": "diagnosis", "diagnosis": "diagnosis",
    "motif": "reason", "motif de consultation": "reason",
    "traitement": "treatment", "treatment": "treatment",
    "ordonnance": "prescription", "prescription": "prescription",
    "medication": "medication", "medications": "medications",
    "medicament": "medication", "medicaments": "medications",
    "allergie": "allergies", "allergies": "allergies", "allergy": "allergies",
    "antecedents": "history", "history": "history", "anamnesis": "anamnesis",
    "observation": "observations", "observations": "observations",
    "note": "notes", "notes": "notes",
    "commentaire": "comments", "commentaires": "comments", "comment": "comments",
    "resultat": "findings", "resultats": "findings", "result": "findings", "results": "findings",
    "examen": "findings", "examens": "findings",
    "analyse": "findings", "analyses": "findings",
    "biologie": "findings", "radiologie": "findings",
    "finding": "finding", "findings": "findings",
    "symptome": "symptoms", "symptomes": "symptoms", "symptom": "symptoms", "symptoms": "symptoms",
    "plainte": "complaints", "plaintes": "complaints", "complaint": "complaints",
    "resume": "summary", "summary": "summary", "description": "description",
    # Arabic
    "التشخيص": "diagnosis",
    "التشخيص الطبي": "diagnosis",
    "الحالة": "condition",
    "الحالة المرضية": "condition",
    "سبب الزيارة": "reason",
    "سبب الاستشارة": "reason",
    "العلاج": "treatment",
    "العلاج الموصوف": "treatment",
    "الوصفة": "prescription",
    "الوصفة الطبية": "prescription",
    "الدواء": "medication",
    "الادوية": "medications",
    "الأدوية": "medications",
    "الدواء الموصوف": "medication",
    "حساسية": "allergies",
    "الحساسية": "allergies",
    "الحساسيات": "allergies",
    "السوابق": "history",
    "السوابق المرضية": "history",
    "التاريخ المرضي": "history",
    "الملاحظات": "observations",
    "ملاحظة": "observation",
    "ملاحظات": "observations",
    "تعليق": "comments",
    "تعليقات": "comments",
    "النتيجة": "findings",
    "النتائج": "findings",
    "الفحص": "findings",
    "الفحوصات": "findings",
    "التحليل": "findings",
    "التحاليل": "findings",
    "الأشعة": "findings",
    "نتائج التحاليل": "findings",
    "نتائج الفحوصات": "findings",
    "الأعراض": "symptoms",
    "عرض": "symptom",
    "الشكوى": "complaints",
    "الشكاوى": "complaints",
    "ملخص": "summary",
    "الملخص": "summary",
    "وصف": "description",
}


def _normalize_label(raw_label: str) -> str:
    """Normalise: lowercase, strip Latin accents, strip Arabic vowel harakat.

    Implementation notes
    --------------------
    NFD decomposes letters into base + combining marks (category Mn).

    For Latin text all Mn marks are accent diacritics (e.g. é -> e).
    For Arabic, NFD decomposes ئ (U+0626) into ي (U+064A) + Arabic Hamza
    Above (U+0654, category Mn).  Stripping ALL Mn, or stripping the full
    range U+064B-U+065F, destroys the hamza and corrupts النتائج → النتايج.

    Correct strategy
    ----------------
    1. Strip only Latin combining marks (U+0300–U+036F).
    2. Strip Arabic VOWEL harakat only: U+064B–U+0652
         U+064B ARABIC FATHATAN
         U+064C ARABIC DAMMATAN
         U+064D ARABIC KASRATAN
         U+064E ARABIC FATHA
         U+064F ARABIC DAMMA
         U+0650 ARABIC KASRA
         U+0651 ARABIC SHADDA
         U+0652 ARABIC SUKUN
       NOT U+0654 (ARABIC HAMZA ABOVE) or U+0655 (ARABIC HAMZA BELOW)
       which are structural components of letters like ئ, ؤ, أ, إ.
    3. Re-compose with NFC to restore any precomposed Arabic forms.
    """
    text = raw_label.strip().rstrip(":")
    text = text.lower()
    # Decompose to base + combining marks
    nfd = unicodedata.normalize("NFD", text)
    # Strip ONLY Latin combining marks (U+0300 – U+036F)
    text = "".join(
        c for c in nfd
        if not (unicodedata.category(c) == "Mn" and "\u0300" <= c <= "\u036f")
    )
    # Strip Arabic vowel harakat (U+064B – U+0652 only, NOT hamza U+0654/U+0655)
    text = "".join(c for c in text if not ("\u064b" <= c <= "\u0652"))
    # Re-compose so decomposed Arabic letters (e.g. ي + ◌ٔ) become ئ
    text = unicodedata.normalize("NFC", text)
    return text.strip()




def is_non_translatable_label(raw_label: str) -> bool:
    """Return True if raw_label matches an excluded non-translatable header (e.g. patient name, date)."""
    if not raw_label:
        return False
    normalized = _normalize_label(raw_label)
    return normalized in NON_TRANSLATABLE_LABELS


def map_label(raw_label: str) -> str | None:
    """Map an extracted label to an MS2 key, or None if not translatable."""
    if not raw_label:
        return None
    normalized = _normalize_label(raw_label)
    if not normalized:
        return None
    if normalized in NON_TRANSLATABLE_LABELS:
        return None
    mapped_key = LABEL_TO_MS2_KEY.get(normalized)
    if not mapped_key:
        return None
    if mapped_key in DEFAULT_TRANSLATABLE_KEYS:
        return mapped_key
    return None
