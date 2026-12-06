"""Step 2: Deterministic Rule-Based Checker.

Performs fast, zero-LLM regex and heuristic checks for deterministic PRISMA 2020
items (e.g., Item 1 Title, Item 16a Study Selection flow/counts, Item 24a Registration),
and detects whether the paper performs a quantitative meta-analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from backend.step1_pdf_parser import ParagraphBlock, ParsedDocument


@dataclass
class RuleCheckResult:
    """Output produced by Step 2 for a rule-checked PRISMA item."""

    item_id: str
    handled: bool
    judge_verdict: str = "Not Reported"
    evidence_quote: str = ""
    page_number: Optional[int] = None
    missing_details: List[str] = field(default_factory=list)
    reason: str = ""


def detect_meta_analysis(parsed_doc: ParsedDocument) -> bool:
    """Detect whether the paper reports a quantitative meta-analysis.

    Checks for explicit statistical pooling signals (e.g., forest plots, pooled
    effect estimates, heterogeneity I-squared, RevMan/metafor) rather than relying
    solely on the title.
    """
    signal_patterns = [
        r"\bforest\s+plot\b",
        r"\bfunnel\s+plot\b",
        r"\bpooled\s+(?:effect|estimate|odds\s+ratio|risk\s+ratio|mean\s+difference|prevalence)\b",
        r"\b(?:random|fixed)-?effects?\s+model\b",
        r"\bi(?:\^2|2|-squared)\s*[=<>]\s*\d+",
        r"\b(?:revman|review\s+manager|metafor|comprehensive\s+meta-?analysis)\b",
    ]
    body_text = "\n".join(
        p.text for p in parsed_doc.paragraphs if p.canonical_section != "References"
    )
    hits = sum(1 for pat in signal_patterns if re.search(pat, body_text, re.IGNORECASE))
    return hits >= 2


def _split_sentences(text: str) -> List[str]:
    """Split a paragraph into approximate sentences for concise verbatim quoting."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _find_matching_sentence(
    paragraphs: List[ParagraphBlock],
    patterns: List[str],
    preferred_sections: Optional[List[str]] = None,
) -> Tuple[Optional[str], Optional[int]]:
    """Find the best verbatim sentence and page matching all or any pattern."""
    ordered = list(paragraphs)
    if preferred_sections:
        pref_set = {s.lower() for s in preferred_sections}
        ordered.sort(
            key=lambda p: (
                0 if p.canonical_section.lower() in pref_set else 1,
                p.page_number,
            )
        )

    for para in ordered:
        if para.canonical_section == "References":
            continue
        for sent in _split_sentences(para.text):
            if all(re.search(pat, sent, re.IGNORECASE) for pat in patterns):
                return sent, para.page_number

    for para in ordered:
        if para.canonical_section == "References":
            continue
        if all(re.search(pat, para.text, re.IGNORECASE) for pat in patterns):
            return para.text, para.page_number

    return None, None


def _check_title(item: Dict, parsed_doc: ParsedDocument) -> RuleCheckResult:
    """Item 1: Check whether the paper title identifies it as a systematic review."""
    title = parsed_doc.title.strip()
    patterns = item["required_elements"][0]["patterns"]
    vague_phrases = item.get("vague_phrases", [])

    matched = any(re.search(pat, title, re.IGNORECASE) for pat in patterns)
    if matched:
        return RuleCheckResult(
            item_id=item["id"],
            handled=True,
            judge_verdict="Reported",
            evidence_quote=title,
            page_number=1,
            missing_details=[],
            reason="Title explicitly identifies the report as a systematic review / meta-analysis.",
        )

    matched_vague = [vp for vp in vague_phrases if vp.lower() in title.lower()]
    if matched_vague:
        return RuleCheckResult(
            item_id=item["id"],
            handled=True,
            judge_verdict="Partly Reported",
            evidence_quote=title,
            page_number=1,
            missing_details=["systematic_review_identifier"],
            reason=f"Title uses generic review wording ({matched_vague[0]}) without 'systematic review'.",
        )

    return RuleCheckResult(
        item_id=item["id"],
        handled=True,
        judge_verdict="Not Reported",
        evidence_quote="",
        page_number=1,
        missing_details=["systematic_review_identifier"],
        reason="Title does not identify the report as a systematic review.",
    )


def _check_study_selection_flow(item: Dict, parsed_doc: ParsedDocument) -> RuleCheckResult:
    """Item 16a: Check study selection counts and PRISMA flow diagram mention."""
    count_patterns = [
        r"\b\d[\d,]*\s+(?:records?|articles?|studies|papers|publications)\b",
        r"\b(?:identified|retrieved|screened|included|met\s+the\s+inclusion)\b",
    ]
    flow_patterns = [
        r"\b(?:prisma\s+flow|flow\s*(?:diagram|chart))\b",
    ]

    non_ref_paras = [
        p for p in parsed_doc.paragraphs if p.canonical_section != "References"
    ]

    count_quote, count_page = _find_matching_sentence(
        non_ref_paras,
        count_patterns,
        preferred_sections=["Results", "Methods", "Abstract"],
    )
    flow_quote, flow_page = _find_matching_sentence(
        non_ref_paras,
        flow_patterns,
        preferred_sections=["Results", "Methods"],
    )

    # Check if a single paragraph contains both selection counts and flow diagram reference
    for para in non_ref_paras:
        has_counts = all(re.search(p, para.text, re.IGNORECASE) for p in count_patterns)
        has_flow = any(re.search(p, para.text, re.IGNORECASE) for p in flow_patterns)
        if has_counts and has_flow:
            return RuleCheckResult(
                item_id=item["id"],
                handled=True,
                judge_verdict="Reported",
                evidence_quote=para.text,
                page_number=para.page_number,
                missing_details=[],
                reason="Found selection counts and PRISMA flow diagram reference in the same paragraph.",
            )

    if count_quote and flow_quote:
        # Combine only if same paragraph wasn't found; pick the richer count quote or flow quote
        # Keep verbatim single quote from PDF text so Step 5 substring verification succeeds cleanly.
        best_quote = flow_quote if count_page == flow_page else count_quote
        best_page = flow_page if count_page == flow_page else count_page
        return RuleCheckResult(
            item_id=item["id"],
            handled=True,
            judge_verdict="Reported",
            evidence_quote=best_quote,
            page_number=best_page,
            missing_details=[],
            reason=f"Selection counts found (p.{count_page}) and PRISMA flow diagram mentioned (p.{flow_page}).",
        )

    if count_quote or flow_quote:
        missing = ["flow_diagram_reference"] if not flow_quote else ["selection_counts"]
        quote = count_quote or flow_quote or ""
        page = count_page or flow_page
        return RuleCheckResult(
            item_id=item["id"],
            handled=True,
            judge_verdict="Partly Reported",
            evidence_quote=quote,
            page_number=page,
            missing_details=missing,
            reason="Only partial study selection flow details found.",
        )

    return RuleCheckResult(
        item_id=item["id"],
        handled=True,
        judge_verdict="Not Reported",
        evidence_quote="",
        page_number=None,
        missing_details=["selection_counts", "flow_diagram_reference"],
        reason="No selection record counts or PRISMA flow diagram mention detected.",
    )


def _check_registration(item: Dict, parsed_doc: ParsedDocument) -> RuleCheckResult:
    """Item 24a: Check for PROSPERO/OSF/INPLASY registration ID or explicit non-registration."""
    strict_patterns = [
        r"\bPROSPERO\b.*?\bCRD\d{6,}\b",
        r"\bCRD\d{8,}\b",
        r"\bosf\.io/[A-Za-z0-9]+\b",
        r"\bINPLASY\d+\b",
        r"\bresearchregistry\d+\b",
        r"\b(?:was|is)\s+not\s+registered\b",
        r"\bno\s+(?:protocol\s+)?registration\b",
    ]
    partial_patterns = [
        r"\bPROSPERO\b",
        r"\bregistered\s+(?:in|on|with|at)\b",
        r"\bregistration\s+(?:number|id)\b",
    ]

    non_ref_paras = [
        p for p in parsed_doc.paragraphs if p.canonical_section != "References"
    ]

    for pat in strict_patterns:
        quote, page = _find_matching_sentence(
            non_ref_paras,
            [pat],
            preferred_sections=["Methods", "Other Information", "Abstract"],
        )
        if quote:
            return RuleCheckResult(
                item_id=item["id"],
                handled=True,
                judge_verdict="Reported",
                evidence_quote=quote,
                page_number=page,
                missing_details=[],
                reason="Explicit review registration identifier or non-registration statement found.",
            )

    for pat in partial_patterns:
        quote, page = _find_matching_sentence(
            non_ref_paras,
            [pat],
            preferred_sections=["Methods", "Other Information", "Abstract"],
        )
        if quote:
            return RuleCheckResult(
                item_id=item["id"],
                handled=True,
                judge_verdict="Partly Reported",
                evidence_quote=quote,
                page_number=page,
                missing_details=["registry_name_and_id_or_nonregistration"],
                reason="Mentions registration/registry without a complete registration number.",
            )

    return RuleCheckResult(
        item_id=item["id"],
        handled=True,
        judge_verdict="Not Reported",
        evidence_quote="",
        page_number=None,
        missing_details=["registry_name_and_id_or_nonregistration"],
        reason="No review registration information (PROSPERO/OSF/INPLASY or non-registration statement) found.",
    )


def run_rule_check(item: Dict, parsed_doc: ParsedDocument) -> RuleCheckResult:
    """Run deterministic rule-based evaluation for supported PRISMA items.

    Args:
        item: PRISMA item dictionary loaded from config/prisma_2020.json.
        parsed_doc: ParsedDocument produced by Step 1.

    Returns:
        RuleCheckResult with `handled=True` if checked deterministically, or
        `handled=False` if the item should proceed to Steps 3 & 4 (RAG + LLM Judge).
    """
    item_id = str(item.get("id", ""))
    if item.get("check_type") != "rule_based":
        return RuleCheckResult(item_id=item_id, handled=False)

    if item_id == "1":
        return _check_title(item, parsed_doc)
    if item_id == "16a":
        return _check_study_selection_flow(item, parsed_doc)
    if item_id == "24a":
        return _check_registration(item, parsed_doc)

    return RuleCheckResult(item_id=item_id, handled=False)
