# Detailed Guide to Document Extraction in MS1 (`medical-extraction-service`)

This document provides a comprehensive technical breakdown of how extraction works inside the **Medical Extraction Service (MS1)**. It details every stage of the pipeline: file ingestion, content-based document classification, native PDF parsing, OCR image preprocessing, dual-engine OCR fallback, bidirectional (Bidi) Arabic text reconstruction, label/value/table classification, and downstream payload mapping for MS2 (Translation) and MS3 (Reconstruction).

---

## Table of Contents

1. [High-Level Architecture](#1-high-level-architecture)
2. [Document Ingestion & Validation](#2-document-ingestion--validation)
3. [Content-Based Document Classification](#3-content-based-document-classification)
4. [Route A: Native PDF Extraction](#4-route-a-native-pdf-extraction)
   - [PyMuPDF Structural Extraction](#pymupdf-structural-extraction)
   - [Native Table Extraction & Boundary Masking](#native-table-extraction--boundary-masking)
   - [Block Text Assembly](#block-text-assembly)
5. [Route B & C: OCR Extraction Pipeline](#5-route-b--c-ocr-extraction-pipeline)
   - [Scanned PDF Page Rendering](#scanned-pdf-page-rendering)
   - [6-Step Image Preprocessing Pipeline](#6-step-image-preprocessing-pipeline)
   - [Dual-Engine OCR: Tesseract with EasyOCR Fallback](#dual-engine-ocr-tesseract-with-easyocr-fallback)
   - [Heuristic Table Reconstruction for OCR](#heuristic-table-reconstruction-for-ocr)
   - [Handwritten Text Recognition (HTR) with TrOCR](#handwritten-text-recognition-htr-with-trocr)
6. [Arabic & Multilingual Bi-directional (Bidi) Text Correction](#6-arabic--multilingual-bi-directional-bidi-text-correction)
   - [The PDF Character Storage Problem](#the-pdf-character-storage-problem)
   - [Why Standard Bidi Tools Fail Here](#why-standard-bidi-tools-fail-here)
   - [The Run-Reversal Algorithm](#the-run-reversal-algorithm)
7. [Semantic Entity Classification (Label, Value, Table)](#7-semantic-entity-classification-label-value-table)
   - [Separator Splitting](#separator-splitting)
   - [Multilingual Medical Keywords & Header Detection](#multilingual-medical-keywords--header-detection)
8. [Downstream Mapping for MS2 Translation & MS3 Layout](#8-downstream-mapping-for-ms2-translation--ms3-layout)
   - [Label Normalization & Mapping](#label-normalization--mapping)
   - [Translatable Keys vs. Non-Translatable Exclusions](#translatable-keys-vs-non-translatable-exclusions)
   - [Metadata Preservation for MS3](#metadata-preservation-for-ms3)
9. [Schemas, Data Contracts & Error Propagation](#9-schemas-data-contracts--error-propagation)

---

## 1. High-Level Architecture

The primary entry point of the pipeline is `extract_document()` in [`app/parsing/orchestrator.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/orchestrator.py). When a document is uploaded via the FastAPI endpoint `POST /extract/document`, the orchestrator validates the file, classifies the internal content structure, routes execution to either native extraction or an OCR pipeline, normalizes text representations, categorizes text blocks, and outputs an [`ExtractionResult`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/models/schemas.py#L53-L68).

```mermaid
flowchart TD
    A[Client Upload: POST /extract/document] --> B[API Layer: app/api/routes.py]
    B --> C{Non-empty & Supported Extension?}
    C -- No --> ERR1[Raise ExtractionError 400: UNSUPPORTED_FORMAT / DOCUMENT_UNREADABLE]
    C -- Yes --> D[Orchestrator: extract_document]
    
    D --> E[Detector: detect_document_type]
    E -->|Extension is image| F[DocumentType.IMAGE]
    E -->|PDF with >=50 chars p0 OR avg >=20 chars| G[DocumentType.NATIVE_PDF]
    E -->|PDF below text thresholds| H[DocumentType.SCANNED_PDF]

    %% Native Path
    G --> I[Native Extractor: extract_native]
    I --> I1[pdfplumber: extract_tables_native]
    I1 --> I2[PyMuPDF: get_text 'dict' - filter overlapping table bboxes]
    I2 --> I3[bidi_utils: reconstruct_line_text for Arabic runs]
    I3 --> I4[label_value_extractor: classify_block]

    %% Image Path
    F --> J[Pillow load & convert to OpenCV BGR]
    J --> K[Preprocessor: preprocess]
    
    %% Scanned PDF Path
    H --> L[PyMuPDF: Render pages to 150 DPI Pixmap]
    L --> M[Convert RGB -> BGR]
    M --> K
    
    %% OCR Pipeline
    K --> N[6-Step OpenCV Filter Chain\nResize -> Gray -> Deskew -> Denoise -> CLAHE -> Otsu]
    N --> O[OCR Extractor: extract_ocr]
    O --> P{Try Tesseract PSM 6 ara+fra+eng}
    P -- Success & Mean Conf >= 0.5 --> Q[Tesseract Blocks]
    P -- Fails or Conf < 0.5 --> R[EasyOCR Fallback ar+fr+en]
    R -- Success --> S[EasyOCR Blocks]
    R -- Fails --> ERR2[RuntimeError: OCR_EXTRACTION_FAILED]
    
    Q --> T[Table Extractor: merge_tabular_blocks]
    S --> T
    T --> U[label_value_extractor: classify_block]

    %% Convergence
    I4 --> V[ExtractionResult: list of ContentItems]
    U --> V
    
    V --> W[ms2_mapper: map_to_ms2_format]
    W --> X[Final JSON Response: Translatable content + _metadata for MS3]
```

---

## 2. Document Ingestion & Validation

Every incoming request begins at [`app/api/routes.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/api/routes.py):

1. **Upload Handling**: The `POST /extract/document` route receives a multipart file stream (`UploadFile`) and an optional `request_id` (defaulting to a new UUIDv4).
2. **Empty File Guard**: If `len(file_bytes) == 0`, an [`ExtractionError`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/api/errors.py) with code `DOCUMENT_UNREADABLE` (HTTP 400) is immediately raised.
3. **Format Pre-flight**: [`is_supported_format(filename)`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/detector.py#L85-L107) checks whether the file extension belongs to supported sets:
   - **PDF**: `.pdf`
   - **Images**: `.jpg`, `.jpeg`, `.png`, `.tiff`, `.tif`, `.bmp`, `.webp`
   If unsupported, a `ValueError` with `[UNSUPPORTED_FORMAT]` is raised and mapped to HTTP 400.
4. **Privacy Guarantee**: Patient medical text is never logged. Only `request_id`, document format, page counts, detected block counts, and execution timings are sent to the structured logger.

---

## 3. Content-Based Document Classification

File extensions cannot be trusted to determine whether a PDF contains digital text or scanned photographs. The module [`app/parsing/detector.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/detector.py) performs content inspection using PyMuPDF (`pymupdf.open(stream=io.BytesIO(file_bytes))`):

```python
FIRST_PAGE_MIN_CHARS: int = 50
AVG_CHARS_PER_PAGE_MIN: int = 20
```

### Decision Rules:
1. **Direct Image Files**: If the file extension matches `.jpg`, `.png`, `.tiff`, etc., it is immediately tagged as `DocumentType.IMAGE`.
2. **Rule 1 (First-Page Threshold)**: PyMuPDF extracts text from page index 0 using `page.get_text("text")`. All whitespace characters are stripped. If the non-blank character count $\ge 50$, the document is classified as `DocumentType.NATIVE_PDF`.
3. **Rule 2 (Average-Page Threshold)**: If page 0 falls below 50 characters (e.g., medical cover page with a large hospital logo or title), the detector iterates through all pages and computes the average non-blank character count:
   $$\text{Average} = \frac{\sum_{i=0}^{N-1} \text{chars}(page_i)}{N}$$
   If $\text{Average} \ge 20$, the document is classified as `DocumentType.NATIVE_PDF`.
4. **Scanned PDF Fallback**: If both rules fail, the document is classified as `DocumentType.SCANNED_PDF`, meaning it consists primarily of raster images and must be routed through the OCR engine.

---

## 4. Route A: Native PDF Extraction

When a document is classified as `DocumentType.NATIVE_PDF`, [`app/parsing/native_extractor.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/native_extractor.py) extracts digital text without running OCR. This delivers near-instant execution and 100% character accuracy.

### PyMuPDF Structural Extraction
PyMuPDF inspects each page via `page.get_text("dict")`, returning a hierarchical layout:
```text
Page
└── Block (type 0 = Text, type 1 = Image)
    ├── bbox: (x0, y0, x1, y1)
    └── Line
        └── Span (font, size, color, text)
```
- Non-text blocks (`block["type"] != 0`, such as embedded photos/icons) are discarded.
- Bounding boxes are tracked in PDF points ($1/72$ inch).

### Native Table Extraction & Boundary Masking
Medical records frequently organize lab test results (e.g., blood tests, urinalysis) into tabular matrices. Extracting tables purely as raw blocks would jumble column headers with row values.
1. **pdfplumber Detection**: Concurrently, `pdfplumber.open()` parses the page and invokes `plumb_page.find_tables()`.
2. **Border Filtering**: Tables covering $> 80\%$ of the entire page area are rejected to prevent decorative page borders or watermarks from engulfing headers and footers.
3. **Table Item Creation**: For each genuine table, cells are extracted row by row, joined with tabs (`\t`) and newlines (`\n`), and stored as a [`ContentItem`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/models/schemas.py#L32-L47) with `type="table"`.
4. **Spatial Masking (`bbox_overlaps_any`)**: Before PyMuPDF text blocks are processed, their bounding boxes are compared against all detected table bounding boxes:
   ```python
   def bbox_overlaps_any(bbox, table_bboxes):
       for t in table_bboxes:
           if bbox[0] < t[2] and bbox[2] > t[0] and bbox[1] < t[3] and bbox[3] > t[1]:
               return True
       return False
   ```
   Any PyMuPDF text block overlapping a table is **skipped**, eliminating duplicate extractions.

### Block Text Assembly
For all surviving text blocks:
1. `_join_block_text()` iterates through lines and spans.
2. Contiguous spans within a line are concatenated.
3. Each line is passed through `reconstruct_line_text()` to fix Arabic RTL character reversal.
4. Corrected lines are joined with `\n` to preserve paragraph layout.
5. The block is passed to `classify_block()` to be split into labels and values.
6. Every native item is stamped with `confidence=1.0` and `source="native"`.

---

## 5. Route B & C: OCR Extraction Pipeline

When an uploaded document is a standalone `IMAGE` or a `SCANNED_PDF`, extraction is routed to [`app/ocr/preprocessor.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/ocr/preprocessor.py) and [`app/ocr/extractor.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/ocr/extractor.py).

### Scanned PDF Page Rendering
For `SCANNED_PDF`, each page is converted to an uncompressed raster image using PyMuPDF:
- **Render Resolution**: 150 DPI (`PDF_RENDER_DPI`).
- **Zoom Factor**: $\text{Zoom} = 150 / 72 \approx 2.0833$.
- **Color Conversion**: PyMuPDF outputs RGB samples; OpenCV expects BGR. Channels are converted using `cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)`.
- **Page Loop**: Each page is individually preprocessed and OCR'd. Extracted items are stamped with their 0-based page index. Empty or unreadable pages are skipped; if all pages yield zero text, `[TEXT_NOT_FOUND]` is raised.

### 6-Step Image Preprocessing Pipeline
Raw scans and mobile camera photos of prescriptions suffer from uneven lighting, low resolution, skewed baselines, and scanner artifacts. A 6-step OpenCV pipeline standardizes the image:

```mermaid
flowchart LR
    A[Raw BGR Image] -->|1. INTER_CUBIC| B[Upscale >=300 DPI]
    B -->|2. COLOR_BGR2GRAY| C[Grayscale]
    C -->|3. minAreaRect| D[Deskew Rotation]
    D -->|4. medianBlur k=3| E[Denoise]
    E -->|5. CLAHE 8x8| F[Contrast Enhance]
    F -->|6. Otsu Auto| G[Binarize Black/White]
```

1. **DPI Upscaling (`resize_to_min_dpi`)**: Tesseract requires characters to be sufficiently tall in pixel height. If the image DPI $< 300$, it is upscaled using bicubic interpolation (`cv2.INTER_CUBIC`).
2. **Grayscale Conversion (`to_grayscale`)**: Color channels are merged to single-channel intensity (`cv2.COLOR_BGR2GRAY`), discarding ink and paper tint variations.
3. **Deskewing (`deskew`)**:
   - Computes an inverted Otsu threshold to isolate text pixels.
   - Finds the coordinates of all foreground pixels and fits a minimum-area bounding box using `cv2.minAreaRect()`.
   - If the detected skew angle is $\le 10^\circ$, it builds an affine rotation matrix around the image center and rotates the image using `cv2.warpAffine` with `cv2.BORDER_REPLICATE` (filling new margins with white). Angles $> 10^\circ$ are ignored to prevent misorienting landscape or 90-degree rotated documents.
4. **Denoising (`denoise`)**: Applies a $3 \times 3$ median filter (`cv2.medianBlur(image, 3)`). Median filtering eliminates isolated salt-and-pepper noise and scanner speckles without blurring thin stroke accents or diacritics.
5. **Contrast Enhancement (`enhance_contrast_clahe`)**: Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) with a `clip_limit=2.0` across an $8 \times 8$ grid. This normalizes shadowed or unevenly lit corners common in phone captures without over-amplifying background grain.
6. **Binarization (`binarize_otsu`)**: Otsu's thresholding automatically computes the bimodal intensity cutoff, converting pixels strictly into 0 (black ink) or 255 (white background).

### Dual-Engine OCR: Tesseract with EasyOCR Fallback
OCR execution follows a multi-tier fallback strategy:

```mermaid
stateDiagram-v2
    [*] --> Tesseract
    Tesseract --> CheckQuality: Output Data Dict
    CheckQuality --> SuccessTesseract: Mean Confidence >= 0.5
    CheckQuality --> EasyOCR: Exception OR Mean Confidence < 0.5
    Tesseract --> EasyOCR: Binary Not Found / Error
    EasyOCR --> SuccessEasyOCR: EasyOCR Detections
    EasyOCR --> Failure: Both Engines Failed (OCR_EXTRACTION_FAILED)
    SuccessTesseract --> [*]
    SuccessEasyOCR --> [*]
    Failure --> [*]
```

#### Primary Engine: Tesseract
- **Languages**: `ara+fra+eng` (simultaneous Arabic, French, and English dictionary models).
- **Segmentation**: Page Segmentation Mode `PSM 6` ("Assume a single uniform block of text").
- **Word Grouping**: `pytesseract.image_to_data(..., output_type=Output.DICT)` extracts every detected token with its `conf`, `left`, `top`, `width`, `height`, and `block_num`.
- Tokens with `conf <= 0` are discarded as layout noise.
- Words are grouped by `block_num` to reassemble complete paragraph regions. Their bounding box is computed as the union of constituent word rectangles.
- The block confidence is the arithmetic mean of its words' confidences.
- Individual blocks with `confidence < 0.3` (`BLOCK_MIN_CONFIDENCE`) are filtered out.
- If Tesseract throws an exception or the overall document mean confidence is $< 0.5$, execution drops back to EasyOCR.

#### Fallback Engine: EasyOCR
- Cached module-level reader instance: `easyocr.Reader(['ar', 'fr', 'en'], gpu=False)`.
- Directly analyzes the numpy image, returning polygon coordinates `(bbox, text, confidence)`.
- 4-point bounding polygons are converted into axis-aligned bounding rectangles `(min_x, min_y, max_x, max_y)`.
- Output items receive `source="ocr_easyocr"`.

### Heuristic Table Reconstruction for OCR
Because OCR does not have vector PDF line information, tables appear as unstructured lines of text. [`app/parsing/table_extractor.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/table_extractor.py) provides post-OCR tabular reconstruction:
1. `merge_tabular_blocks()` scans consecutive `type="value"` items.
2. If 3 or more consecutive value blocks occur, `try_reconstruct_table()` parses each line by splitting on 2 or more spaces (`\s{2,}`) or tabs (`\t+`).
3. If more than half the lines share a consistent column count ($\ge 2$), wrapped lines are folded into the preceding row.
4. The blocks are merged into a single `ContentItem` with `type="table"`, text formatted as TSV, and average confidence score.

### Handwritten Text Recognition (HTR) with TrOCR

Standard OCR engines (Tesseract / EasyOCR) fail on doctor handwriting, prescriptions (*ordonnances*), and cursive annotations. To overcome this limitation, the service includes a dedicated HTR engine based on **Microsoft TrOCR** ([`app/ocr/trocr_extractor.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/ocr/trocr_extractor.py)).

#### Architecture & Pipeline
1. **HTR Preprocessing** ([`preprocess_htr`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/ocr/preprocessor.py)):
   - Resizes low-DPI scans to 300 DPI.
   - Applies safe deskewing and CLAHE contrast enhancement for faint pencil/pen ink.
   - **Bypasses global Otsu binarization**: Vision Transformers expect continuous grayscale or RGB gradients. 1-bit binary thresholding destroys delicate cursive ligatures and ink pressure variations.
2. **Advanced Line Segmentation**:
   - **Vertical Line Subtraction (`_remove_vertical_lines`)**: Morphologically extracts and removes vertical table borders, column separators, and stamp margins so they do not connect horizontal text rows into giant boxes.
   - **Rule Suppression (`_remove_horizontal_rules`)**: Suppresses printed horizontal lines (e.g. ruled prescription pads or notebook paper).
   - **Horizontal Dilation**: Groups characters into clean single-line ribbons without crossing rows.
   - **Projection-Profile Tall Box Splitting (`_split_tall_box`)**: For touching handwriting rows (ascenders/descenders), computes row-wise pixel density profiles to detect valleys and split merged lines at the natural baseline cut-point.
   - **Natural Reading Order Sorting**: Clusters boxes into horizontal line bands, sorting left-to-right for Latin or right-to-left for Arabic (`_sort_reading_order`).
3. **Vision Transformer Recognition & Script Routing**:
   - **Latin Checkpoint**: Default [`microsoft/trocr-base-handwritten`](https://huggingface.co/microsoft/trocr-base-handwritten) for French and English doctor handwriting.
   - **Arabic Checkpoint**: Configurable via `TROCR_ARABIC_MODEL_NAME` (default [`RayR1/trocr-base-arabic-handwritten`](https://huggingface.co/RayR1/trocr-base-arabic-handwritten)).
   - **Automatic Language Routing**: `resolve_trocr_model(lang)` dynamically activates the Arabic Vision Transformer when `lang="ar"` or Arabic script is detected.
   - **Arabic Bidi Normalization**: Automatically runs `reconstruct_line_text()` on generated Arabic text to ensure standard logical Unicode order.
   - **Graceful Degradation**: If TrOCR model loading fails (e.g., offline server without pre-cached weights), the pipeline gracefully falls back to EasyOCR in HTR mode rather than crashing.
4. **Downstream MS2 Translation Mapping for Prescriptions**:
   - In unlabelled handwritten prescriptions (without formal printed headers), medications and dosages (e.g. `500mg`, `1 cp x 2/j`, `1 sachet matin et soir`) are automatically categorized under `"prescription"` in `content`.
   - Handwritten doctor clinical notes and observations are categorized under `"notes"` in `content`.
   - Complete visual bounding box geometry is preserved in `_metadata.blocks` for MS3 layout reconstruction.

#### Invocation Examples
Clients can explicitly request handwriting recognition and specify script via form parameters:

**1. French Handwritten Prescription:**
```bash
curl -X POST "http://localhost:8000/extract/document" \
  -F "file=@ordonnance_manuscrite.png" \
  -F "mode=handwritten" \
  -F "lang=fr"
```

**2. Arabic Handwritten Prescription:**
```bash
curl -X POST "http://localhost:8000/extract/document" \
  -F "file=@ordonnance_arabe.jpg" \
  -F "mode=handwritten" \
  -F "lang=ar"
```

**3. Automatic Mode:**
```bash
curl -X POST "http://localhost:8000/extract/document" \
  -F "file=@document.pdf" \
  -F "mode=auto"
```

---

## 6. Arabic & Multilingual Bi-directional (Bidi) Text Correction

Prescriptions and medical reports in North Africa and the Middle East often mix French, English, and Arabic. Handling Arabic requires addressing a fundamental PDF layout issue implemented in [`app/parsing/bidi_utils.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/bidi_utils.py).

### The PDF Character Storage Problem
In standard PDF content streams, text is placed on canvas coordinates. For right-to-left (RTL) scripts like Arabic, authors write letters in logical reading order, but glyphs are positioned at **decreasing** horizontal positions ($x_0$). 

When a typical PDF extractor sorts extracted characters by physical ascending $x$ coordinates (left $\to$ right), the Arabic line is **mirrored**:
$$\text{"ةيبعشلا ةيطارقميدلا ةيرئازجلا ةيروهمجلا"} \implies \text{Mirrored!}$$
Expected reading order:
$$\text{"الجمهورية الجزائرية الديمقراطية الشعبية"}$$

### Why Standard Bidi Tools Fail Here
- `python-bidi`'s `get_display()` is designed to take *correct logical Unicode* and convert it into *visual order* for display on rendering surfaces that lack RTL support. Applying `get_display()` to text that is **already inverted by PDF extraction** produces gibberish.
- `arabic_reshaper` is a font-rendering utility (converting isolated glyphs into initial/medial/final ligatures). Extraction services must store clean, logical Unicode codepoints for translation engines and search indexes, not shaped presentation forms.

### The Run-Reversal Algorithm
`bidi_utils.py` solves this problem at both the string level (`reconstruct_line_text`) and character level (`extract_lines_bidi_aware`):

```mermaid
flowchart TD
    A[Raw Line Text / Glyphs] --> B[Classify Chars by Unicode Bidirectional Category]
    B --> C{Char Category}
    C -->|AL or AN| D[Strong Arabic RTL]
    C -->|L, EN, etc.| E[Strong Latin/Digit LTR]
    C -->|WS, ON, B, S, BN| F[Neutral Space/Punctuation]
    
    D --> G[Accumulate Arabic Run\nAbsorb Pending Neutrals]
    E --> H[Accumulate LTR Run\nAbsorb Pending Neutrals]
    F --> I[Buffer Pending Neutral]
    
    G --> J[End of String / Run Switch]
    H --> J
    J --> K{Is Arabic Run?}
    K -- Yes --> L[Reverse Run: segment::-1]
    K -- No --> M[Preserve LTR Order]
    L --> N[Reassemble Line]
    M --> N
```

1. **Unicode Categorization**:
   - Strong Arabic: categories `AL` (Arabic Letter) and `AN` (Arabic Number).
   - Neutrals: `WS` (whitespace), `ON` (other neutral), `BN` (boundary neutral), `B` (paragraph separator), `S` (segment separator).
   - Strong LTR: Latin characters, digits, ASCII punctuation.
2. **Neutral Absorption**: Spaces between Arabic words are absorbed into the Arabic run. This guarantees that when the run is inverted, **both the letters within words and the words within the phrase** are restored to natural reading order.
3. **Punctuation Isolation**: Colons (`:`) or dashes separating labels from values act as non-Arabic boundaries, preventing the label from swapping positions with the value.
4. **Selective Inversion**:
   $$\text{run}_{\text{arabic}} = \text{segment}[::-1]$$
   $$\text{run}_{\text{latin}} = \text{segment}$$
   Latin words, numerals, doses (e.g. `500 mg`), and dates remain untouched.

---

## 7. Semantic Entity Classification (Label, Value, Table)

Once text is extracted and corrected, [`app/parsing/label_value_extractor.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/label_value_extractor.py) converts raw blocks into semantic `ContentItem` instances:

### Separator Splitting
The function `_find_split(text)` searches for field delineators:
1. **Unconditional Separators**: Colons (`:`) and equals signs (` = `).
   - `"Diagnostic : Diabète de type 2"` $\implies$
     - Label item: `"Diagnostic :"`
     - Value item: `"Diabète de type 2"`
2. **Conditional Separators**: Hyphens (` - `, ` – `) and arrows (` -> `, ` → `, ` > `).
   - These are split **only** if the substring before the separator matches a known medical keyword (preventing false splits on hyphenated medical words like *gastro-entérite*).

### Multilingual Medical Keywords & Header Detection
If no separator exists in the block, `is_label_candidate(text)` evaluates the text:
1. **Dictionary Match**: Compares normalized text against `MEDICAL_LABEL_KEYWORDS` (covering French, English, and Arabic):
   - *French*: `nom`, `prénom`, `diagnostic`, `traitement`, `posologie`, `ordonnance`, `médecin`, `résultat`, `antécédents`, `allergies`, `poids`, `tension`, `analyse`, etc.
   - *English*: `name`, `dob`, `gender`, `diagnosis`, `treatment`, `dosage`, `doctor`, `findings`, `history`, `allergy`, etc.
   - *Arabic*: `الاسم`, `اللقب`, `تاريخ الميلاد`, `التشخيص`, `العلاج`, `الوصفة`, `الطبيب`, `النتائج`, `السوابق`, `حساسية`, etc.
   If matched $\implies$ emitted as `type="label"`.
2. **ALL-CAPS Header Heuristic**: Short text blocks ($< 40$ characters) written in all capital letters (e.g., `"OBSERVATIONS MEDICALES"`) are classified as section headers $\implies$ `type="label"`.
3. **Default Fallback**: Blocks that do not match the above rules are classified as `type="value"`.

---

## 8. Downstream Mapping for MS2 Translation & MS3 Layout

The extraction pipeline output serves two microservices:
- **MS2 (Translation Microservice)**: Translates clinical medical terms (diagnoses, treatments, allergies, doctor notes).
- **MS3 (Reconstruction Microservice)**: Re-generates the translated PDF, preserving original fonts, tables, and bounding box positions.

The modules [`app/parsing/label_mapper.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/label_mapper.py) and [`app/parsing/ms2_mapper.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/ms2_mapper.py) bridge this gap:

### Label Normalization & Mapping
1. `_normalize_label()` strips trailing colons/spaces, lowercases text, and removes Unicode accents using NFD decomposition (`unicodedata.normalize("NFD", text)`).
2. `LABEL_TO_MS2_KEY` maps clinical headers to standardized MS2 translatable keys:
   - `"diagnostic"`, `"diagnostique"` $\implies$ `"diagnosis"`
   - `"traitement"`, `"ordonnance"` $\implies$ `"treatment"`, `"prescription"`
   - `"allergies"`, `"allergie"` $\implies$ `"allergies"`
   - `"antecedents"`, `"history"` $\implies$ `"history"`
   - `"resultats"`, `"examen"`, `"analyse"` $\implies$ `"findings"`
   - `"observation"`, `"notes"` $\implies$ `"observations"`, `"notes"`

### Translatable Keys vs. Non-Translatable Exclusions
Medical ethics and privacy require that patient names, identification numbers, addresses, phone numbers, and raw numeric measurements are **not** sent to machine translation engines:
- `NON_TRANSLATABLE_LABELS` explicitly filters out:
  - Patient names (`patient`, `nom`, `prenom`, `medecin`, `docteur`)
  - Identifiers (`n° dossier`, `numero`, `reference`)
  - Numeric vitals & units (`dosage`, `posologie`, `poids`, `taille`, `tension`, `groupe sanguin`, `age`)
  - Dates (`date de naissance`, `date`, `dob`)
  - Contact info (`telephone`, `adresse`)
- When `map_label()` returns `None`, the field is omitted from MS2's `content` dictionary.
- If multiple value blocks correspond to the same translatable key (e.g., multi-line clinical history), they are concatenated with newlines:
  ```python
  ms2_content[current_mapped_key] += f"\n{item.text}"
  ```

### Metadata Preservation for MS3
While non-translatable fields and tables are excluded from MS2 translation, MS3 must reconstruct the exact original visual layout. The mapper embeds the complete unadulterated extraction under the `_metadata` key:
```json
{
  "request_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
  "data_type": "structured",
  "source_language": "fr",
  "target_language": "en",
  "content": {
    "diagnosis": "Diabète de type 2 équilibré",
    "treatment": "Metformine 1000mg matin et soir",
    "allergies": "Pénicilline"
  },
  "_metadata": {
    "pages_count": 1,
    "extraction_method": "native",
    "blocks": [
      {
        "type": "label",
        "text": "Nom :",
        "page": 0,
        "bbox": [50.0, 100.0, 90.0, 115.0],
        "confidence": 1.0,
        "source": "native"
      },
      {
        "type": "value",
        "text": "Benali Mohamed",
        "page": 0,
        "bbox": [95.0, 100.0, 220.0, 115.0],
        "confidence": 1.0,
        "source": "native"
      },
      {
        "type": "table",
        "text": "Paramètre\tValeur\tNorme\nGlycémie\t1.10 g/L\t0.70-1.10",
        "page": 0,
        "bbox": [50.0, 200.0, 500.0, 280.0],
        "confidence": 1.0,
        "source": "native"
      }
    ]
  }
}
```

---

## 9. Schemas, Data Contracts & Error Propagation

The data contracts are defined in [`app/models/schemas.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/models/schemas.py) and [`app/api/errors.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/api/errors.py).

### Core Models

#### `ContentItem`
| Field | Type | Description |
| :--- | :--- | :--- |
| `type` | `str` | Item classification: `"label"`, `"value"`, or `"table"` |
| `text` | `str` | Normalized text (Unicode logical order) |
| `page` | `int` | Zero-based page index |
| `bbox` | `tuple[float, float, float, float] \| None` | Bounding box coordinates `(x0, y0, x1, y1)` |
| `confidence` | `float` | Score $0.0 \dots 1.0$ (always `1.0` for native) |
| `source` | `str` | `"native"`, `"ocr"` (Tesseract), or `"ocr_easyocr"` |

#### `ExtractionResult`
| Field | Type | Description |
| :--- | :--- | :--- |
| `pages_count` | `int` | Number of processed pages |
| `extraction_method` | `str` | `"native"` or `"ocr"` |
| `content` | `list[ContentItem]` | Ordered list of extracted items |

### Standardized Error Codes & HTTP Mapping

Any failure in the pipeline raises an exception tagged with an `ErrorCode`. The route catches the exception, parses the bracketed tag `[ERROR_CODE]`, and wraps it into a standard error response:

```json
{
  "success": false,
  "request_id": "uuid-string",
  "error": {
    "code": "UNSUPPORTED_FORMAT",
    "message": "File format not supported: 'notes.docx'. Accepted formats: PDF, JPEG, PNG, TIFF, BMP, WEBP."
  }
}
```

| Error Code | HTTP Status | Trigger Condition |
| :--- | :--- | :--- |
| `UNSUPPORTED_FORMAT` | **400 Bad Request** | Uploaded file extension not in supported PDF/image list |
| `DOCUMENT_UNREADABLE` | **400 Bad Request** | Zero-byte uploaded file or corrupt file header |
| `TEXT_NOT_FOUND` | **400 Bad Request** | Document processed successfully, but zero text blocks found |
| `OCR_LOW_CONFIDENCE` | **422 Unprocessable** | Overall mean OCR confidence score is below threshold ($< 0.3$) |
| `OCR_EXTRACTION_FAILED`| **500 Internal Error** | Both Tesseract and EasyOCR engines crashed or failed |
| `INTERNAL_ERROR` | **500 Internal Error** | Unhandled server exceptions |

---

## Summary of Key Source Files

- [`app/parsing/orchestrator.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/orchestrator.py): Master coordinator, format checking, document routing.
- [`app/parsing/detector.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/detector.py): Content-based threshold inspection (native vs scanned vs image).
- [`app/parsing/native_extractor.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/native_extractor.py): Fast PyMuPDF vector text extraction and layout parsing.
- [`app/parsing/table_extractor.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/table_extractor.py): Table detection (pdfplumber) and OCR tabular pattern reconstruction.
- [`app/parsing/bidi_utils.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/bidi_utils.py): Arabic RTL run splitting and logical reading order restoration.
- [`app/parsing/label_value_extractor.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/label_value_extractor.py): Separator splitting and multilingual medical keyword classification.
- [`app/ocr/preprocessor.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/ocr/preprocessor.py): 6-stage image enhancement filter chain (OpenCV).
- [`app/ocr/extractor.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/ocr/extractor.py): Tesseract + EasyOCR fallback engine.
- [`app/parsing/label_mapper.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/label_mapper.py): Mapping extracted labels to MS2 keys and excluding private/numeric data.
- [`app/parsing/ms2_mapper.py`](file:///c:/Users/HP/Desktop/projects/medical-extraction-service/app/parsing/ms2_mapper.py): Formatting structured output for MS2 translation and MS3 reconstruction metadata.
