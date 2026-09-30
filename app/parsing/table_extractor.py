"""
Table extraction — app/parsing/table_extractor.py

Single source of truth for table detection and extraction.  Used by
both the native PDF extractor (pdfplumber path) and the OCR extractor
(best-effort reconstruction path).

Two strategies
--------------
1. **Native (pdfplumber)** — ``extract_tables_native()``
   Uses pdfplumber's ``find_tables()`` on a page object.  Returns the
   extracted table ContentItems *and* the bounding boxes of the tables
   so the caller can skip overlapping text blocks.

2. **OCR best-effort** — ``try_reconstruct_table()`` + ``merge_tabular_blocks()``
   Scans raw OCR text lines for tabular patterns (consistent column
   counts separated by 2+ whitespace characters).  If found, merges
   consecutive value blocks into a single ``type="table"`` item.
"""

from __future__ import annotations

import re
from typing import Any

from app.models.schemas import ContentItem
from app.parsing.bidi_utils import reconstruct_line_text


# Type alias for bounding boxes: (x0, y0, x1, y1)
BBox = tuple[float, float, float, float]


# ---------------------------------------------------------------------------
# Native PDF tables (pdfplumber)
# ---------------------------------------------------------------------------


def extract_tables_native(
    plumb_page: Any,
    *,
    page_index: int,
    confidence: float,
    source: str,
) -> tuple[list[ContentItem], list[BBox]]:
    """
    Extract tables from a pdfplumber page object.

    Parameters
    ----------
    plumb_page : pdfplumber.Page
        An open pdfplumber page.
    page_index : int
        0-indexed page number.
    confidence : float
        Confidence score to assign (1.0 for native PDFs).
    source : str
        Extraction method identifier ("native").

    Returns
    -------
    tuple[list[ContentItem], list[BBox]]
        - A list of ContentItems with ``type="table"`` (one per table found).
        - A list of bounding boxes for the detected tables, so the caller
          can exclude text blocks that overlap with table regions.
    """
    tables = plumb_page.find_tables()
    items: list[ContentItem] = []
    table_bboxes: list[BBox] = []

    page_area = plumb_page.width * plumb_page.height

    for table in tables:
        bbox: BBox = table.bbox  # (x0, y0, x1, y1)
        
        # Filter out tables that cover almost the entire page (likely page borders).
        # This prevents headers/footers from being swallowed into a giant messy table.
        table_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        if table_area > 0.8 * page_area:
            continue

        table_bboxes.append(bbox)

        data = table.extract()
        if not data:
            continue

        text = "\n".join(
            "\t".join(reconstruct_line_text(str(cell)) if cell else "" for cell in row)
            for row in data
        )

        items.append(ContentItem(
            type="table",
            text=text.strip(),
            page=page_index,
            bbox=bbox,
            confidence=confidence,
            source=source,
        ))

    return items, table_bboxes


def bbox_overlaps_any(
    bbox: tuple[float, ...],
    table_bboxes: list[BBox],
) -> bool:
    """
    Check whether a bounding box overlaps with any table bounding box.

    Parameters
    ----------
    bbox : tuple
        (x0, y0, x1, y1) of the candidate block.
    table_bboxes : list[BBox]
        List of table bounding boxes to check against.

    Returns
    -------
    bool
        True if the block overlaps with at least one table region.
    """
    for t_bbox in table_bboxes:
        if (bbox[0] < t_bbox[2] and bbox[2] > t_bbox[0] and
                bbox[1] < t_bbox[3] and bbox[3] > t_bbox[1]):
            return True
    return False


# ---------------------------------------------------------------------------
# OCR best-effort table reconstruction
# ---------------------------------------------------------------------------


def try_reconstruct_table(lines: list[str]) -> str | None:
    """
    Best-effort table reconstruction from OCR text lines.

    Detects tabular patterns (multiple whitespace-separated columns on
    consecutive lines with similar column counts) and reconstructs them
    as tab-separated values.

    Parameters
    ----------
    lines : list[str]
        Raw text lines from OCR output.

    Returns
    -------
    str or None
        Reconstructed table text (TSV) if tabular, or None if not.
    """
    if len(lines) < 2:
        return None

    parsed = [re.split(r"\t+|\s{2,}", line.strip()) for line in lines if line.strip()]
    if len(parsed) < 2:
        return None

    # Check if most lines have a consistent column count (>= 2 cols)
    col_counts = [len(row) for row in parsed]
    most_common_count = max(set(col_counts), key=col_counts.count)

    if most_common_count < 2:
        return None

    # Reconstruct rows by folding multi-line (wrapped) cells
    merged_rows = []
    valid_row_count = 0

    for row in parsed:
        if len(row) == most_common_count:
            merged_rows.append(row)
            valid_row_count += 1
        elif len(row) < most_common_count and merged_rows:
            # Assume it's a wrapped line from the previous row.
            # Append it to the last column of the previous row.
            merged_rows[-1][-1] += " " + " ".join(row)
        else:
            merged_rows.append(row)

    # At least half the original lines must match the dominant column count
    if valid_row_count < len(parsed) / 2:
        return None

    # Reconstruct as TSV
    return "\n".join("\t".join(row) for row in merged_rows)


def merge_tabular_blocks(items: list[ContentItem]) -> list[ContentItem]:
    """
    Best-effort table reconstruction for OCR text.

    Scans consecutive "value"-typed blocks. If 3+ consecutive value blocks
    look tabular (detected by :func:`try_reconstruct_table`), they are merged
    into a single "table"-typed ContentItem.

    Non-tabular blocks and label/table blocks pass through unchanged.

    Parameters
    ----------
    items : list[ContentItem]
        Original OCR-extracted items.

    Returns
    -------
    list[ContentItem]
        Items with tabular runs merged into table blocks.
    """
    if len(items) < 3:
        return items

    result: list[ContentItem] = []
    run: list[ContentItem] = []  # consecutive "value" blocks

    def _flush_run() -> None:
        """Flush accumulated value-block run, merging if tabular."""
        if len(run) >= 3:
            lines = [item.text for item in run]
            table_text = try_reconstruct_table(lines)
            if table_text is not None:
                # Merge into a single table block
                avg_conf = sum(it.confidence for it in run) / len(run)
                result.append(ContentItem(
                    type="table",
                    text=table_text,
                    page=run[0].page,
                    bbox=run[0].bbox,
                    confidence=round(avg_conf, 4),
                    source=run[0].source,
                ))
                run.clear()
                return
        # Not tabular → emit individually
        result.extend(run)
        run.clear()

    for item in items:
        if item.type == "value":
            run.append(item)
        else:
            _flush_run()
            result.append(item)

    _flush_run()
    return result
