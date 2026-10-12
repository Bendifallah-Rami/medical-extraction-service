# 🏥 Microservice 1 (MS1) — Service d'Extraction Médicale & OCR

MS1 est le premier microservice de la chaîne de traitement de documents médicaux multilingues. Il est conçu avec **FastAPI**, **PyMuPDF**, **pdfplumber**, **Tesseract OCR**, et **Microsoft TrOCR** pour ingérer, valider, classifier et extraire les données textuelles et structurelles de documents médicaux (ordonnances, comptes-rendus, bilans d'analyses, formulaires) sous formats PDF ou images.

---

## 📑 Sommaire
- [1. Architecture & Rôle dans la Chaîne](#1-architecture--rôle-dans-la-chaîne)
- [2. Fonctionnalités Clés](#2-fonctionnalités-clés)
- [3. Sécurité & Confidentialité Médicale](#3-sécurité--confidentialité-médicale)
- [4. Prérequis Système & Installation](#4-prérequis-système--installation)
- [5. Démarrage du Service](#5-démarrage-du-service)
- [6. Référence des Endpoints & Spécifications](#6-référence-des-endpoints--spécifications)
  - [GET /health](#get-health)
  - [POST /extract/document](#post-extractdocument)
  - [POST /extract (Debug / Test)](#post-extract-debug--test)
- [7. Exemples de Payloads & Réponses](#7-exemples-de-payloads--réponses)
  - [Exemple 1 : Succès (Ordonnance avec prescription)](#exemple-1--succès-ordonnance-avec-prescription)
  - [Exemple 2 : Erreur Taille Dépassée (413 Payload Too Large)](#exemple-2--erreur-taille-dépassée-413-payload-too-large)
  - [Exemple 3 : Erreur Format Rejeté / Fichier Déguisé (400 Bad Request)](#exemple-3--erreur-format-rejeté--fichier-déguisé-400-bad-request)
- [8. Simulation de la Chaîne MS1 → MS2 → Mock MS3](#8-simulation-de-la-chaîne-ms1--ms2--mock-ms3)
- [9. Exécution des Tests](#9-exécution-des-tests)

---

## 1. Architecture & Rôle dans la Chaîne

Le traitement d'un document médical suit une chaîne de trois microservices :

```
[Utilisateur / Application]
          │
          │ 1. Upload Document (PDF / Image) + request_id
          ▼
┌──────────────────────────────────────────────────────────┐
│                   MS1 (Ce microservice)                  │
│  - Validation stricte des types & taille (max 10 Mo)     │
│  - Détection automatique (PDF natif vs Scanné vs Image)  │
│  - Extraction (Native / Tesseract OCR / TrOCR HTR)       │
│  - Détection de script & gestion bidirectionnelle Arabe  │
│  - Mapping MS2 (anonymisation PII) + Métadonnées MS3     │
└──────────────────────────────────────────────────────────┘
          │
          │ 2. Payload normalisé MS2 (content + _metadata)
          ▼
┌──────────────────────────────────────────────────────────┐
│                MS2 (Service de Traduction)               │
│  - Traduit les champs médicaux autorisés (content)       │
│  - Génère translated_content en conservant l'ordre       │
└──────────────────────────────────────────────────────────┘
          │
          │ 3. translated_content + request_id
          ▼
┌──────────────────────────────────────────────────────────┐
│               MS3 (Reconstruction de Document)           │
│  - Reconstruit la mise en page visuelle originale        │
│    (simulé localement via tests/mock_ms3.py)             │
└──────────────────────────────────────────────────────────┘
```

---

## 2. Fonctionnalités Clés

- **Extraction Native Vectorielle :** Utilise `PyMuPDF` et `pdfplumber` pour extraire instantanément le texte vectoriel, les polices et la structure tabulaire des PDF électroniques sans perte de résolution.
- **OCR Imprimé Multilingue :** Intègre Tesseract avec support multilingue (Français `fra`, Arabe `ara`, Anglais `eng`).
- **HTR Manuscrit Médical (Handwritten Text Recognition) :** Pipeline dédié aux ordonnances manuscrites basé sur des modèles Vision-Encoder-Decoder (`microsoft/trocr-small-printed`, `microsoft/trocr-base-handwritten`) et segmentation morphologique des lignes d'écriture.
- **Prise en Charge de l'Arabe Médical :**
  - Détection automatique du script arabe (`is_arabic_text`, ratio de caractères).
  - Normalisation et façonnage bidi (`arabic_reshaper`, `python-bidi`) pour restituer les termes médicaux dans le sens de lecture correct.
- **Détection Automatique du Type :** Analyse du flux binaire pour router intelligemment le document vers l'extracteur optimal.
- **Séparation Stricte MS2 / MS3 :**
  - `content` : Dictionnaire destiné à la traduction (MS2), expurgé des données identifiantes directes (PII : nom, date, médecin).
  - `_metadata.blocks` : Coordonnées spatiales (`bbox`), numéro de page et source pour la reconstruction graphique par MS3.

---

## 3. Sécurité & Confidentialité Médicale

Ce microservice applique des règles strictes de sécurité et de conformité RGPD / HIPAA :

1. **Limite de Taille de Fichier (10 Mo) :**
   - Tout fichier dépassant **10 485 760 octets** (10 Mo) est immédiatement rejeté avec le code HTTP **413** (`FILE_TOO_LARGE`).
2. **Validation Stricte des Formats & Signatures Magiques :**
   - Extensions acceptées : `.pdf`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.tif`, `.bmp`.
   - Inspection des signatures binaires : Les fichiers déguisés (scripts Bash `#!`, pages HTML `<!DOCTYPE`, exécutables Windows `MZ`, binaires Linux `\x7fELF`, archives Zip piégées) sont détectés et rejetés avec le code HTTP **400** (`UNSUPPORTED_FORMAT`).
3. **Zéro Contenu Médical dans les Logs :**
   - Aucun nom de patient, diagnostic, médicament ou texte extrait n'est consigné dans les logs applicatifs.
   - Les logs enregistrent exclusivement les métadonnées techniques indispensables à l'observabilité : `request_id`, nom de fichier, taille en octets, nombre de pages/blocs, durée d'exécution (`ms`) et codes d'erreur.
4. **Traçabilité de Bout en Bout (`request_id`) :**
   - Si fourni par l'appelant, le `request_id` est propagé à travers toute la chaîne de traitement (MS1 → MS2 → MS3).
   - S'il est omis, un UUID v4 unique est généré automatiquement dès la réception.

---

## 4. Prérequis Système & Installation

### Prérequis
- **Python 3.10+** (testé sur 3.12)
- **uv** (gestionnaire de packages Python haute performance recommandé) :
  ```bash
  # Windows (PowerShell)
  powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

  # Linux / macOS
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Tesseract OCR** avec les packs de langue Français, Arabe et Anglais :
  - *Ubuntu/Debian :* `sudo apt-get install tesseract-ocr tesseract-ocr-fra tesseract-ocr-ara tesseract-ocr-eng`
  - *Windows :* Télécharger l'installateur UB-Mannheim et installer les langues `fra` et `ara`.

### Installation du Projet

Clonez le dépôt et synchronisez l'environnement virtuel avec `uv` :

```bash
git clone https://github.com/Bendifallah-Rami/medical-extraction-service.git
cd medical-extraction-service

# Crée le venv et installe toutes les dépendances verrouillées
uv sync
```

---

## 5. Démarrage du Service

### Mode Développement (avec auto-reload)
```bash
uv run fastapi dev main.py --port 8000
```

### Mode Production (Uvicorn haute performance)
```bash
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

L'API est accessible sur `http://localhost:8000`.
- **Documentation Swagger interactive :** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Documentation ReDoc alternative :** [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 6. Référence des Endpoints & Spécifications

### GET `/health`
Vérification de l'état opérationnel du service.

- **Méthode :** `GET`
- **Réponse HTTP 200 :**
  ```json
  {
    "status": "ok"
  }
  ```

---

### POST `/extract/document`
Endpoint principal d'extraction de documents médicaux (multipart/form-data).

#### Paramètres de la requête :
| Paramètre | Type | Présence | Valeur par défaut | Description |
| :--- | :--- | :--- | :--- | :--- |
| `file` | Fichier binaire | **Obligatoire** | — | Document médical (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.bmp`). Max 10 Mo. |
| `request_id` | Chaîne (form) | Optionnel | UUID v4 auto-généré | Identifiant de corrélation et traçabilité inter-services. |
| `mode` | Chaîne (form) | Optionnel | `"auto"` | Mode d'extraction : `"auto"`, `"handwritten"` (force TrOCR HTR), `"printed"` (OCR/Natif). |
| `lang` | Chaîne (form) | Optionnel | `"auto"` | Indice linguistique : `"auto"`, `"fr"`, `"ar"`, `"en"`. |

#### Codes d'état HTTP :
- **`200 OK`** : Extraction réussie, payload conforme au contrat MS2 retourné.
- **`400 Bad Request`** : Format de fichier non supporté (`UNSUPPORTED_FORMAT`), fichier vide ou corrompu (`DOCUMENT_UNREADABLE`).
- **`413 Payload Too Large`** : Fichier excédant 10 Mo (`FILE_TOO_LARGE`).
- **`422 Unprocessable Entity`** : Qualité OCR insuffisante (`OCR_LOW_CONFIDENCE`).
- **`500 Internal Server Error`** : Erreur inattendue (`INTERNAL_ERROR`).

---

### POST `/extract` (Debug / Test)
Endpoint utilitaire pour valider l'extraction à partir d'une chaîne textuelle brute.

- **Méthode :** `POST`
- **Query Params / Body :** `text=...&request_id=...`

---

## 7. Exemples de Payloads & Réponses

### Exemple 1 : Succès (Ordonnance avec prescription)

#### Requête cURL :
```bash
curl -X POST "http://localhost:8000/extract/document" \
  -F "file=@ordonnance_patient.pdf;type=application/pdf" \
  -F "request_id=REQ-2026-MED-0042" \
  -F "mode=auto" \
  -F "lang=fr"
```

#### Requête Python (`httpx`) :
```python
import httpx

url = "http://localhost:8000/extract/document"
files = {"file": ("ordonnance.pdf", open("ordonnance.pdf", "rb"), "application/pdf")}
data = {
    "request_id": "REQ-2026-MED-0042",
    "mode": "auto",
    "lang": "fr"
}

response = httpx.post(url, files=files, data=data)
print(response.json())
```

#### Réponse HTTP 200 (Contrat MS2) :
```json
{
  "request_id": "REQ-2026-MED-0042",
  "data_type": "structured",
  "source_language": "fr",
  "target_language": "en",
  "content": {
    "diagnosis": "Rhinopharyngite aiguë et toux sèche",
    "prescription": "Paracétamol 1000 mg : 1 comprimé 3 fois par jour pendant 5 jours\nSirop antitussif : 1 cuillère à soupe matin et soir"
  },
  "_metadata": {
    "pages_count": 1,
    "extraction_method": "native_pdf",
    "blocks": [
      {
        "type": "label",
        "text": "Diagnostic :",
        "page": 0,
        "bbox": [72.0, 150.0, 140.0, 165.0],
        "confidence": 1.0,
        "source": "native"
      },
      {
        "type": "value",
        "text": "Rhinopharyngite aiguë et toux sèche",
        "page": 0,
        "bbox": [150.0, 150.0, 420.0, 165.0],
        "confidence": 1.0,
        "source": "native"
      },
      {
        "type": "value",
        "text": "Paracétamol 1000 mg : 1 comprimé 3 fois par jour pendant 5 jours",
        "page": 0,
        "bbox": [72.0, 180.0, 480.0, 195.0],
        "confidence": 1.0,
        "source": "native"
      }
    ]
  }
}
```

---

### Exemple 2 : Erreur Taille Dépassée (413 Payload Too Large)

#### Requête cURL avec un fichier de plus de 10 Mo :
```bash
curl -X POST "http://localhost:8000/extract/document" \
  -F "file=@scanner_volumineux.pdf" \
  -F "request_id=REQ-LARGE-FILE"
```

#### Réponse HTTP 413 :
```json
{
  "success": false,
  "request_id": "REQ-LARGE-FILE",
  "error": {
    "code": "FILE_TOO_LARGE",
    "message": "File size exceeds maximum allowed limit of 10 MB (15728640 bytes > 10485760 bytes)."
  }
}
```

---

### Exemple 3 : Erreur Format Rejeté / Fichier Déguisé (400 Bad Request)

#### Requête cURL avec un script Bash déguisé en `.pdf` :
```bash
curl -X POST "http://localhost:8000/extract/document" \
  -F "file=@script_malveillant.pdf" \
  -F "request_id=REQ-SECURITY-ALERT"
```

#### Réponse HTTP 400 :
```json
{
  "success": false,
  "request_id": "REQ-SECURITY-ALERT",
  "error": {
    "code": "UNSUPPORTED_FORMAT",
    "message": "File signature matches forbidden executable or script format."
  }
}
```

---

## 8. Simulation de la Chaîne MS1 → MS2 → Mock MS3

Un serveur simulé de reconstruction **Mock MS3** est inclus dans `tests/mock_ms3.py` pour valider l'intégrité de la chaîne complète et la persistance du `request_id`.

### 1. Démarrer MS1 (Port 8000)
```bash
uv run fastapi dev main.py --port 8000
```

### 2. Démarrer le Mock MS3 (Port 8002)
```bash
uv run fastapi dev tests/mock_ms3.py --port 8002
```

### 3. Exécuter un test de flux de bout en bout
```python
import httpx

# 1. Extraction MS1
ms1_res = httpx.post(
    "http://localhost:8000/extract/document",
    files={"file": open("tests/fixtures/sample.pdf", "rb")},
    data={"request_id": "TRACE-DEMO-001"}
).json()

req_id = ms1_res["request_id"]
blocks = ms1_res["_metadata"]["blocks"]

# 2. Simulation de la traduction MS2
translated_content = [
    {
        "page": b["page"],
        "type": b["type"],
        "original": b["text"],
        "translated": f"[EN] {b['text']}",
    }
    for b in blocks
]

# 3. Appel de reconstruction Mock MS3
ms3_res = httpx.post(
    "http://localhost:8002/reconstruct",
    json={
        "request_id": req_id,
        "translated_content": translated_content,
    }
).json()

print("Status Mock MS3 :", ms3_res["status"])
print("Request ID Tracé :", ms3_res["request_id"])
print("Éléments reconstruits :", len(ms3_res["elements"]))
```

---

## 9. Exécution des Tests

Le projet intègre une suite de tests unitaires et d'intégration complète (260 tests automatisés) :

```bash
# Exécuter l'ensemble de la suite de tests
uv run pytest

# Exécuter spécifiquement les tests de sécurité et de traçabilité
uv run pytest tests/test_security_and_traceability.py -v

# Exécuter les tests du moteur manuscrit TrOCR
uv run pytest tests/test_trocr_extractor.py -v

# Exécuter les tests d'intégration du mapping MS2
uv run pytest tests/test_ms2_arabic_pipeline.py -v
```

---

## 👥 Auteur & Licence
- **Équipe :** Projet Microservices Médicaux — MS1 Extraction
- **Licence :** Propriétaire / Médical confidentiel.