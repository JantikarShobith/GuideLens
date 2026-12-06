"""Step 6: Color-Coded PDF Highlighter using PyMuPDF (fitz).

Locates verified evidence quotes on their target PDF pages and draws
color-coded highlight annotations matching the GuideLens standard:
- Green  (#28a745): Reported
- Yellow (#ffc107): Partly Reported
- Blue   (#007bff): Check Manually
(Not Reported and Not Applicable items have no PDF highlight.)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF

from backend.models import ItemAuditResult


# RGB tuples scaled 0..1 for PyMuPDF annotations
VERDICT_HIGHLIGHT_COLORS: Dict[str, Tuple[float, float, float]] = {
    "Reported": (0x28 / 255.0, 0xA7 / 255.0, 0x45 / 255.0),         # #28a745 Green
    "Partly Reported": (0xFF / 255.0, 0xC1 / 255.0, 0x07 / 255.0),  # #ffc107 Yellow
    "Check Manually": (0x00 / 255.0, 0x7B / 255.0, 0xFF / 255.0),   # #007bff Blue
}


def _normalize_search_text(text: str) -> str:
    """Normalize curly quotes/dashes and whitespace before PDF text search."""
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _find_quote_quads(page: fitz.Page, quote: str) -> List:
    """Find PyMuPDF highlight quads for `quote` on `page`, using chunked fallback."""
    cleaned = _normalize_search_text(quote)
    if not cleaned:
        return []

    # 1. Exact phrase search
    quads = page.search_for(cleaned, quads=True)
    if quads:
        return quads

    # 2. Try raw quote if quotes/dashes in PDF are typographic
    if quote.strip() != cleaned:
        quads = page.search_for(quote.strip(), quads=True)
        if quads:
            return quads

    # 3. Split by sentences, then sliding 6-word windows for multi-line / hyphenated quotes
    collected_quads: List = []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) >= 12]
    for sent in sentences:
        sent_quads = page.search_for(sent, quads=True)
        if sent_quads:
            collected_quads.extend(sent_quads)
            continue

        words = sent.split()
        if len(words) <= 6:
            continue
        step = 4
        window = 6
        for idx in range(0, len(words), step):
            chunk = " ".join(words[idx : idx + window])
            if len(chunk) < 12:
                continue
            chunk_quads = page.search_for(chunk, quads=True)
            if chunk_quads:
                collected_quads.extend(chunk_quads)
            if idx + window >= len(words):
                break

    if collected_quads:
        return collected_quads

    # 4. Short single-sentence quote without sentence punctuation (e.g., title)
    words = cleaned.split()
    if len(words) >= 4:
        for idx in range(0, len(words), 3):
            chunk = " ".join(words[idx : idx + 5])
            if len(chunk) >= 10:
                collected_quads.extend(page.search_for(chunk, quads=True))
            if idx + 5 >= len(words):
                break

    return collected_quads


def highlight_pdf(
    input_pdf_path: str | Path,
    results: List[ItemAuditResult],
    output_pdf_path: str | Path,
) -> Tuple[Path, int]:
    """Annotate a PDF with color-coded highlights for audited PRISMA items.

    Args:
        input_pdf_path: Path to the original PDF file.
        results: List of verified ItemAuditResult objects from Step 5.
        output_pdf_path: Destination path for the annotated PDF.

    Returns:
        (output_path, highlighted_items_count)
    """
    in_path = Path(input_pdf_path)
    out_path = Path(output_pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(in_path))
    highlighted_items = 0

    try:
        num_pages = len(doc)
        for item in results:
            color = VERDICT_HIGHLIGHT_COLORS.get(item.final_verdict)
            if color is None:
                continue

            quote = (item.evidence_quote or "").strip()
            if not quote or len(quote) < 6:
                continue

            # Build candidate 0-based page indices: claimed page first, then neighbors
            candidate_pages: List[int] = []
            if item.page_number is not None and 1 <= item.page_number <= num_pages:
                p0 = item.page_number - 1
                candidate_pages.append(p0)
                if p0 + 1 < num_pages:
                    candidate_pages.append(p0 + 1)
                if p0 - 1 >= 0:
                    candidate_pages.append(p0 - 1)
            else:
                candidate_pages = list(range(num_pages))

            matched_page: Optional[fitz.Page] = None
            matched_quads: List = []
            for p_idx in candidate_pages:
                page = doc[p_idx]
                quads = _find_quote_quads(page, quote)
                if quads:
                    matched_page = page
                    matched_quads = quads
                    break

            if matched_page is not None and matched_quads:
                annot = matched_page.add_highlight_annot(matched_quads)
                annot.set_colors(stroke=color)
                annot.set_opacity(0.35)
                annot.set_info(
                    title=f"PRISMA {item.item_id} — {item.final_verdict}",
                    content=(
                        f"{item.topic}\n"
                        f"Verdict: {item.final_verdict} (Judge: {item.judge_verdict})\n"
                        f"Verifier: {item.verifier_reason}"
                    ),
                )
                annot.update()
                highlighted_items += 1

        doc.save(str(out_path), garbage=4, deflate=True)
    finally:
        doc.close()

    return out_path, highlighted_items
