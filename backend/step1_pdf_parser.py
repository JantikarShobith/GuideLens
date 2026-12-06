"""Step 1: PDF Text & Section Parser using PyMuPDF (fitz).

Extracts page-indexed text, inferred document title, section headings,
canonical section mappings, and block-coherent paragraph chunks from
text-selectable academic PDFs.
"""

from __future__ import annotations

import collections
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple

import fitz  # PyMuPDF


# Mapping from lowercase heading keywords to canonical PRISMA section names.
CANONICAL_SECTION_PATTERNS: List[Tuple[str, str]] = [
    (r"\babstract\b|\bsummary\b|\bindex\s+terms\b|\bkeywords\b", "Abstract"),
    (r"\b(introduction|background|rationale|objectives?|aims?)\b", "Introduction"),
    (
        r"\b(materials?\s+and\s+methods?|methodology|review\s+methodology|methods?|"
        r"search\s+strateg|information\s+sources?|data\s+sources?|eligibility|"
        r"inclusion|exclusion|study\s+selection|screening|data\s+(extraction|collection|items?|synthesis)|"
        r"risk\s+of\s+bias|quality\s+assessment|statistical\s+analysis|meta-?analysis|"
        r"protocol|registration)\b",
        "Methods",
    ),
    (
        r"\b(results?|findings?|study\s+characteristics|synthesis\s+of\s+results|"
        r"publication\s+bias|certainty\s+of\s+evidence|sensitivity\s+analysis|"
        r"subgroup\s+analysis|description\s+of\s+selected|classification\s+of\s+selected)\b",
        "Results",
    ),
    (
        r"\b(discussion|limitations?|implications?|general\s+interpretation)\b",
        "Discussion",
    ),
    (r"\b(conclusions?|concluding\s+remarks|future\s+work)\b", "Conclusion"),
    (
        r"\b(funding|support|acknowledg(e)?ments?|competing\s+interests?|"
        r"conflicts?\s+of\s+interest|declarations?|data\s+availability|"
        r"author\s+contributions?|ethics|supplementary|appendix)\b",
        "Other Information",
    ),
    (r"^(?:\d+(?:\.\d+)*\.?\s+|[IVXLCDM]+\.\s+)?(?:references|bibliography|works\s+cited)$", "References"),
]

# Known academic section keywords (after optional numbering prefix).
KNOWN_HEADING_KEYWORDS = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+|[IVXLCDM]+\.\s+|[A-Z]\.\s+|[a-z]:\s+)?"
    r"(abstract|index\s+terms|keywords|introduction|background|related\s+work|"
    r"literature\s+review|materials?\s+and\s+methods?|review\s+methodology|"
    r"methodology|methods?|experimental|search\s+strateg(?:y|ies)|"
    r"information\s+sources?|data\s+sources?|eligibility\s+criteria|"
    r"inclusion(?:\s+and\s+exclusion)?(?:\s+criteria)?|exclusion(?:\s+criteria)?|"
    r"study\s+selection|screening|data\s+(?:extraction|collection|items?)|"
    r"risk\s+of\s+bias(?:\s+assessment)?|quality\s+assessment|"
    r"effect\s+measures?|data\s+synthesis|synthesis\s+methods?|"
    r"statistical\s+analysis|meta-?analysis|heterogeneity|sensitivity\s+analysis|"
    r"reporting\s+bias(?:es)?|publication\s+bias|certainty\s+(?:assessment|of\s+evidence)|"
    r"results?(?:\s+and\s+discussion)?|findings?|study\s+characteristics|"
    r"results?\s+of\s+(?:individual\s+studies|syntheses)|"
    r"general\s+discussion|discussion|limitations?|implications?|"
    r"conclusions?|future\s+(?:work|research)|"
    r"registration(?:\s+and\s+protocol)?|funding|support|acknowledg(?:e)?ments?|"
    r"competing\s+interests?|conflicts?\s+of\s+interest|declarations?|"
    r"author\s+contributions?|availability\s+of\s+data(?:\s+and\s+materials?)?|"
    r"data\s+availability(?:\s+statement)?|references|bibliography|appendix)\b",
    re.IGNORECASE,
)

# Noise patterns that should never be treated as section headings.
NOISE_LINE_PATTERN = re.compile(
    r"^(?:fig(?:ure)?\.?\s*\d+|table\s*\d+|algorithm\s*\d+|"
    r"https?://|doi:|digital\s+object\s+identifier|arxiv:|©|copyright|"
    r"received\s+\d+|accepted\s+\d+|published\s+\d+|volume\s+\d+|"
    r"page\s+\d+|\[\d+\]|corresponding\s+author|"
    r"\d+\s*$|[\W_]+$)",
    re.IGNORECASE,
)

# Numbered/lettered heading prefixes:
#   "1. Intro", "2.1 Search", "II. REVIEW METHODOLOGY", "A. DATA SOURCES", "a: SCREENING"
NUMBERED_PREFIX_PATTERN = re.compile(
    r"^(?:(\d+(?:\.\d+){0,3})\.?|([IVXLCDM]+)\.|([A-Z])\.|([a-z]):)\s+([A-Za-z].+)$"
)

EXACT_REFERENCES_PATTERN = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+|[IVXLCDM]+\.\s+)?(?:references|bibliography|works\s+cited)$",
    re.IGNORECASE,
)

FRONT_MATTER_END_PATTERN = re.compile(
    r"^(?:abstract|summary|1\.?\s+introduction|i\.\s+introduction|introduction)\b",
    re.IGNORECASE,
)


@dataclass
class PageText:
    """Extracted text for a single PDF page (1-based page numbering)."""

    page_number: int
    text: str


@dataclass
class SectionHeading:
    """Detected section heading with page location and canonical bucket."""

    heading: str
    canonical_section: str
    page_number: int
    level: int = 1


@dataclass
class SectionBlock:
    """Contiguous section content spanning one or more pages."""

    name: str
    canonical_section: str
    start_page: int
    end_page: int
    text: str


@dataclass
class ParagraphBlock:
    """Paragraph chunk tagged with page number and section metadata."""

    paragraph_id: int
    text: str
    page_number: int
    section: str
    canonical_section: str


@dataclass
class ParsedDocument:
    """Complete structured output produced by Step 1."""

    filename: str
    title: str
    num_pages: int
    full_text: str
    pages: List[PageText] = field(default_factory=list)
    headings: List[SectionHeading] = field(default_factory=list)
    sections: List[SectionBlock] = field(default_factory=list)
    paragraphs: List[ParagraphBlock] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert parsed document to a JSON-serializable dictionary."""
        return asdict(self)


def clean_text(text: str) -> str:
    """Normalize whitespace and de-hyphenate end-of-line word splits."""
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _join_block_lines(lines: List[str]) -> str:
    """Join lines belonging to the same paragraph/block while de-hyphenating wraps."""
    if not lines:
        return ""
    joined = lines[0]
    for nxt in lines[1:]:
        if joined.endswith("-") and nxt and nxt[0].islower():
            joined = joined[:-1] + nxt
        else:
            joined = f"{joined} {nxt}"
    return re.sub(r"\s+", " ", joined).strip()


def map_canonical_section(heading_text: str) -> str:
    """Map a raw section heading to a canonical PRISMA section bucket."""
    cleaned = heading_text.strip()
    if EXACT_REFERENCES_PATTERN.match(cleaned):
        return "References"
    lowered = cleaned.lower()
    for pattern, canonical in CANONICAL_SECTION_PATTERNS[:-1]:
        if re.search(pattern, lowered):
            return canonical
    return "Other"


def _infer_heading_level(heading_text: str) -> int:
    """Estimate heading depth (1 = top-level, 2 = subsection, 3 = sub-subsection)."""
    txt = heading_text.strip()
    m_num = re.match(r"^(\d+(?:\.\d+)*)\b", txt)
    if m_num:
        return min(len(m_num.group(1).split(".")), 3)
    if re.match(r"^[IVXLCDM]+\.\s+", txt):
        return 1
    if re.match(r"^[A-Z]\.\s+", txt):
        return 2
    if re.match(r"^[a-z]:\s+", txt):
        return 3
    return 1


def _font_family(font_name: str) -> str:
    """Extract base font family name (ignoring Bold/Italic/Regular suffixes)."""
    return re.split(r"[-,]", font_name, maxsplit=1)[0].lower()


def _extract_lines_with_style(page: fitz.Page) -> List[Dict]:
    """Extract lines from a PyMuPDF page with style and block-boundary metadata."""
    page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    extracted_lines: List[Dict] = []
    block_counter = 0

    for block in page_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        block_lines = block.get("lines", [])
        if not block_lines:
            continue
        block_counter += 1

        parsed_in_block: List[Dict] = []
        for line in block_lines:
            spans = line.get("spans", [])
            if not spans:
                continue

            raw_text = "".join(span.get("text", "") for span in spans)
            line_text = re.sub(r"\s+", " ", raw_text).strip()
            if not line_text:
                continue

            size_weights: collections.Counter = collections.Counter()
            font_weights: collections.Counter = collections.Counter()
            bold_chars = 0
            italic_chars = 0
            total_chars = 0

            for span in spans:
                stext = span.get("text", "").strip()
                if not stext:
                    continue
                n = len(stext)
                total_chars += n
                size_weights[round(float(span.get("size", 10.0)), 1)] += n
                fname = span.get("font", "")
                font_weights[fname] += n
                fl = fname.lower()
                flags = int(span.get("flags", 0))
                if (flags & 16) or any(k in fl for k in ("bold", "heavy", "black", "md", "demi")):
                    bold_chars += n
                if (flags & 2) or any(k in fl for k in ("italic", "oblique", "it")):
                    italic_chars += n

            dominant_size = size_weights.most_common(1)[0][0] if size_weights else 10.0
            dominant_font = font_weights.most_common(1)[0][0] if font_weights else ""
            is_bold = (bold_chars / max(total_chars, 1)) >= 0.6
            is_italic = (italic_chars / max(total_chars, 1)) >= 0.6

            parsed_in_block.append(
                {
                    "text": line_text,
                    "font_size": dominant_size,
                    "font_name": dominant_font,
                    "font_family": _font_family(dominant_font),
                    "is_bold": is_bold,
                    "is_italic": is_italic,
                    "block_id": block_counter,
                    "is_block_start": False,
                    "is_block_end": False,
                    "bbox": line.get("bbox", (0, 0, 0, 0)),
                }
            )

        if parsed_in_block:
            parsed_in_block[0]["is_block_start"] = True
            parsed_in_block[-1]["is_block_end"] = True
            extracted_lines.extend(parsed_in_block)

    return extracted_lines


def _estimate_body_style(all_page_lines: List[List[Dict]]) -> Tuple[float, str]:
    """Estimate dominant body font size and family by character-weighted mode."""
    style_counts: collections.Counter = collections.Counter()
    for lines in all_page_lines:
        for line in lines:
            txt = line["text"]
            # Focus on regular prose lines (skip reference entries starting with [12])
            if len(txt) >= 35 and not txt.startswith("["):
                style_counts[(line["font_size"], line["font_family"])] += len(txt)

    if not style_counts:
        return 10.0, ""
    (body_size, body_family), _ = style_counts.most_common(1)[0]
    return float(body_size), str(body_family)


def _infer_title(first_page_lines: List[Dict], body_size: float) -> Tuple[str, Set[str]]:
    """Infer paper title from the largest prominent text lines near the top of page 1."""
    if not first_page_lines:
        return "Untitled Document", set()

    top_lines: List[Dict] = []
    for line in first_page_lines[:25]:
        txt = line["text"]
        if FRONT_MATTER_END_PATTERN.match(txt):
            break
        top_lines.append(line)

    if not top_lines:
        first_txt = first_page_lines[0]["text"]
        return first_txt, {first_txt}

    candidate_lines = [
        ln
        for ln in top_lines
        if ln["font_size"] >= body_size + 0.5
        and not NOISE_LINE_PATTERN.match(ln["text"])
        and "@" not in ln["text"]
    ]
    if not candidate_lines:
        first_txt = first_page_lines[0]["text"]
        return first_txt, {first_txt}

    max_size = max(ln["font_size"] for ln in candidate_lines)
    title_parts = [
        ln["text"] for ln in candidate_lines if abs(ln["font_size"] - max_size) <= 1.0
    ]
    title = " ".join(title_parts).strip()
    if title:
        return title, set(title_parts)
    first_txt = first_page_lines[0]["text"]
    return first_txt, {first_txt}


def _is_heading_line(
    line: Dict,
    body_size: float,
    body_family: str,
    seen_references: bool,
    past_front_matter: bool,
) -> bool:
    """Determine whether a styled line represents a section or subsection heading."""
    text = line["text"].strip()
    if not text or len(text) > 110 or len(text) < 3:
        return False

    words = text.split()
    if len(words) > 12:
        return False

    if NOISE_LINE_PATTERN.match(text):
        return False

    if "@" in text or text.startswith("(") or text.startswith("["):
        return False

    # Do not treat front-matter author names/affiliations on page 1 as section headings
    if not past_front_matter and not FRONT_MATTER_END_PATTERN.match(text):
        return False

    # Reject normal prose sentences ending in punctuation unless it's a known keyword
    if text.endswith((".", ",", ";", ":", "?")) and not KNOWN_HEADING_KEYWORDS.match(
        text.rstrip(".:")
    ):
        return False

    # Once inside References, only detect post-reference sections
    if seen_references:
        return bool(
            re.match(
                r"^(?:appendix|supplementary|declarations?|funding|competing\s+interests?|"
                r"data\s+availability|acknowledg(?:e)?ments?)\b",
                text,
                re.IGNORECASE,
            )
        )

    is_larger = line["font_size"] >= body_size + 0.8
    is_bold = line["is_bold"] and line["font_size"] >= body_size - 1.5
    distinct_font = bool(
        body_family
        and line["font_family"]
        and line["font_family"] != body_family
        and line["font_size"] >= body_size - 1.5
    )
    is_all_caps = text.isupper() and any(c.isalpha() for c in text) and len(words) <= 8
    matches_known = bool(KNOWN_HEADING_KEYWORDS.match(text))
    matches_numbered = bool(NUMBERED_PREFIX_PATTERN.match(text))

    # Avoid matching running page headers/footers like "VOLUME 12, 2024" or author names
    if line["font_size"] <= body_size - 2.0 and not matches_known:
        return False

    if matches_known and (is_bold or is_larger or distinct_font or is_all_caps):
        return True

    if matches_numbered and (is_bold or is_larger or distinct_font or is_all_caps):
        # For letter-colon subheadings like "a: SCREENING", require mostly uppercase or distinct font
        if re.match(r"^[a-z]:\s+", text):
            after_prefix = text.split(":", 1)[1].strip()
            return after_prefix.isupper() or distinct_font or is_bold
        return True

    if (is_larger or (is_bold and len(words) <= 8)) and not re.search(
        r"\b(university|department|institute|college|hospital|email|correspondence)\b",
        text,
        re.IGNORECASE,
    ):
        if any(w[0].isupper() for w in words if w and w[0].isalpha()):
            return True

    return False


def parse_pdf(pdf_path: str | Path) -> ParsedDocument:
    """Parse a PDF file into pages, detected sections, and paragraph blocks.

    Args:
        pdf_path: Path to the input PDF file.

    Returns:
        ParsedDocument containing extracted text, headings, sections, and paragraphs.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    doc = fitz.open(str(path))
    try:
        all_page_lines: List[List[Dict]] = []
        pages: List[PageText] = []

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1
            raw_page_text = clean_text(page.get_text("text"))
            pages.append(PageText(page_number=page_num, text=raw_page_text))
            all_page_lines.append(_extract_lines_with_style(page))

        body_size, body_family = _estimate_body_style(all_page_lines)
        if all_page_lines:
            title, title_lines = _infer_title(all_page_lines[0], body_size)
        else:
            title, title_lines = path.stem, set()

        headings: List[SectionHeading] = []
        sections: List[SectionBlock] = []
        paragraphs: List[ParagraphBlock] = []

        current_section_name = "Header / Front Matter"
        current_canonical = "Title"
        top_level_canonical = "Title"
        current_start_page = 1
        current_section_blocks: List[str] = []
        seen_references = False
        past_front_matter = False
        paragraph_counter = 1

        def flush_section(end_page: int) -> None:
            section_text = clean_text("\n\n".join(current_section_blocks))
            current_section_blocks.clear()
            if not section_text:
                return
            sections.append(
                SectionBlock(
                    name=current_section_name,
                    canonical_section=current_canonical,
                    start_page=current_start_page,
                    end_page=end_page,
                    text=section_text,
                )
            )

        for page_idx, lines in enumerate(all_page_lines):
            page_num = page_idx + 1
            if page_num > 1:
                past_front_matter = True

            current_block_lines: List[str] = []

            def flush_paragraph_block(sec_name: str, canon_sec: str) -> None:
                nonlocal paragraph_counter
                para_text = _join_block_lines(current_block_lines)
                current_block_lines.clear()
                if not para_text or len(para_text) < 25:
                    return
                current_section_blocks.append(para_text)
                paragraphs.append(
                    ParagraphBlock(
                        paragraph_id=paragraph_counter,
                        text=para_text,
                        page_number=page_num,
                        section=sec_name,
                        canonical_section=canon_sec,
                    )
                )
                paragraph_counter += 1

            for line in lines:
                line_text = line["text"]

                if page_num == 1 and line_text in title_lines:
                    current_block_lines.append(line_text)
                    if line["is_block_end"]:
                        flush_paragraph_block(current_section_name, current_canonical)
                    continue

                if FRONT_MATTER_END_PATTERN.match(line_text):
                    past_front_matter = True

                inline_abstract = re.match(
                    r"^(abstract)\s*[:.—–-]\s*(.+)$", line_text, re.IGNORECASE
                )
                if inline_abstract:
                    past_front_matter = True
                    flush_paragraph_block(current_section_name, current_canonical)
                    flush_section(end_page=page_num)
                    headings.append(
                        SectionHeading(
                            heading="Abstract",
                            canonical_section="Abstract",
                            page_number=page_num,
                            level=1,
                        )
                    )
                    current_section_name = "Abstract"
                    current_canonical = "Abstract"
                    current_start_page = page_num
                    body_remainder = inline_abstract.group(2).strip()
                    if body_remainder:
                        current_block_lines.append(body_remainder)
                        if line["is_block_end"]:
                            flush_paragraph_block(current_section_name, current_canonical)
                    continue

                if _is_heading_line(
                    line,
                    body_size=body_size,
                    body_family=body_family,
                    seen_references=seen_references,
                    past_front_matter=past_front_matter,
                ):
                    past_front_matter = True
                    flush_paragraph_block(current_section_name, current_canonical)
                    flush_section(end_page=page_num)

                    canonical = map_canonical_section(line_text)
                    level = _infer_heading_level(line_text)
                    if level == 1:
                        top_level_canonical = canonical
                    elif canonical == "Other" and top_level_canonical not in ("Title", "Other"):
                        canonical = top_level_canonical

                    if EXACT_REFERENCES_PATTERN.match(line_text):
                        seen_references = True

                    headings.append(
                        SectionHeading(
                            heading=line_text,
                            canonical_section=canonical,
                            page_number=page_num,
                            level=level,
                        )
                    )
                    current_section_name = line_text
                    current_canonical = canonical
                    current_start_page = page_num
                else:
                    current_block_lines.append(line_text)
                    if line["is_block_end"]:
                        flush_paragraph_block(current_section_name, current_canonical)

            flush_paragraph_block(current_section_name, current_canonical)

        flush_section(end_page=len(doc))

        full_text = "\n\n".join(
            f"[Page {p.page_number}]\n{p.text}" for p in pages if p.text
        )

        return ParsedDocument(
            filename=path.name,
            title=title,
            num_pages=len(doc),
            full_text=full_text,
            pages=pages,
            headings=headings,
            sections=sections,
            paragraphs=paragraphs,
        )
    finally:
        doc.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python backend/step1_pdf_parser.py <path_to_pdf> [--json]")
        sys.exit(1)

    target_pdf = Path(sys.argv[1])
    parsed = parse_pdf(target_pdf)

    if "--json" in sys.argv:
        print(json.dumps(parsed.to_dict(), indent=2))
    else:
        print(f"File       : {parsed.filename}")
        print(f"Title      : {parsed.title}")
        print(f"Pages      : {parsed.num_pages}")
        print(f"Paragraphs : {len(parsed.paragraphs)}")
        print(f"\nExtracted Section Headings ({len(parsed.headings)}):")
        print("-" * 72)
        for idx, h in enumerate(parsed.headings, start=1):
            indent = "  " * (h.level - 1)
            print(
                f"{idx:2d}. [p.{h.page_number:2d}] [{h.canonical_section:<17}] "
                f"{indent}{h.heading}"
            )
