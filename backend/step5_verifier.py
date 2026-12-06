"""Step 5: Deterministic Python Code Verifier (Zero LLM Calls).

Verifies LLM Judge / Rule Checker outputs deterministically by checking:
1. Quote existence in the parsed PDF text using normalized fuzzy substring matching.
2. Presence of every mandatory PRISMA sub-requirement in the verified quote
   plus its immediate surrounding sentence.
3. Detection of vague/generic wording that lacks concrete evidence.
4. Abstention ('Check Manually') whenever the Judge claims 'Reported' but the
   quote is hallucinated or fails all mandatory sub-requirements.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from backend.models import ItemAuditResult, LLMJudgeOutput, RetrievedChunk, VerdictType
from backend.step1_pdf_parser import ParsedDocument


FUZZY_QUOTE_THRESHOLD = 85.0


def _normalize_for_match(text: str) -> str:
    """Normalize punctuation, quotes, dashes, and whitespace for fuzzy matching."""
    text = text.lower()
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def verify_quote_in_pdf(
    quote: str,
    parsed_doc: ParsedDocument,
    claimed_page: Optional[int] = None,
) -> Tuple[bool, Optional[int], str]:
    """Verify whether `quote` exists in the parsed PDF text.

    Returns:
        (verified, matched_page_number, surrounding_context)
    """
    norm_quote = _normalize_for_match(quote)
    if not norm_quote or len(norm_quote) < 6:
        return False, claimed_page, ""

    # 1. Search paragraphs first so we can capture surrounding sentences cleanly
    ordered_paras = list(parsed_doc.paragraphs)
    if claimed_page is not None:
        ordered_paras.sort(key=lambda p: (0 if p.page_number == claimed_page else 1, p.page_number))

    best_score = 0.0
    best_para = None
    for para in ordered_paras:
        norm_para = _normalize_for_match(para.text)
        if norm_quote in norm_para:
            return True, para.page_number, para.text
        if len(norm_quote) >= 12:
            score = fuzz.partial_ratio(norm_quote, norm_para)
            if score > best_score:
                best_score = score
                best_para = para

    if best_para is not None and best_score >= FUZZY_QUOTE_THRESHOLD:
        return True, best_para.page_number, best_para.text

    # 2. Fallback to raw page text (handles titles/headers/captions outside long paragraphs)
    ordered_pages = list(parsed_doc.pages)
    if claimed_page is not None:
        ordered_pages.sort(key=lambda p: (0 if p.page_number == claimed_page else 1, p.page_number))

    for page in ordered_pages:
        norm_page = _normalize_for_match(page.text)
        if norm_quote in norm_page:
            return True, page.page_number, _extract_local_window(page.text, quote)
        if len(norm_quote) >= 12 and fuzz.partial_ratio(norm_quote, norm_page) >= FUZZY_QUOTE_THRESHOLD:
            return True, page.page_number, _extract_local_window(page.text, quote)

    return False, claimed_page, ""


def _extract_local_window(page_text: str, quote: str, padding_chars: int = 250) -> str:
    """Extract the quote plus surrounding sentences from a page text fallback."""
    norm_page = _normalize_for_match(page_text)
    norm_quote = _normalize_for_match(quote)
    idx = norm_page.find(norm_quote[:40])
    if idx == -1:
        return quote
    start = max(0, idx - padding_chars)
    end = min(len(page_text), idx + len(quote) + padding_chars)
    return page_text[start:end]


def _extract_quote_with_surrounding_sentence(
    evidence_quote: str,
    context_block: str,
) -> str:
    """Return the evidence quote plus its immediate surrounding sentence if available."""
    if not context_block:
        return evidence_quote

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", context_block.strip())
    if len(sentences) <= 1:
        return context_block

    norm_quote = _normalize_for_match(evidence_quote)
    for idx, sent in enumerate(sentences):
        norm_sent = _normalize_for_match(sent)
        if norm_quote in norm_sent or norm_sent in norm_quote or (
            len(norm_quote) >= 12 and fuzz.partial_ratio(norm_quote, norm_sent) >= 85
        ):
            start = max(0, idx - 1)
            end = min(len(sentences), idx + 2)
            return " ".join(sentences[start:end])

    return context_block


def _check_required_elements(item: Dict, text_to_check: str) -> List[str]:
    """Return names of mandatory PRISMA sub-requirements NOT matched in `text_to_check`."""
    missing: List[str] = []
    for element in item.get("required_elements", []):
        patterns = element.get("patterns", [])
        if not patterns:
            continue
        matched = any(
            re.search(pat, text_to_check, re.IGNORECASE) for pat in patterns
        )
        if not matched:
            missing.append(element["name"])
    return missing


def _find_vague_phrases(item: Dict, evidence_quote: str) -> List[str]:
    """Detect any configured vague phrases inside the cited evidence quote."""
    lowered_quote = _normalize_for_match(evidence_quote)
    found: List[str] = []
    for phrase in item.get("vague_phrases", []):
        if _normalize_for_match(phrase) in lowered_quote:
            found.append(phrase)
    return found


def verify_item(
    item: Dict,
    judge_output: LLMJudgeOutput,
    parsed_doc: ParsedDocument,
    check_method: str = "llm_plus_verifier",
    retrieved_chunks: Optional[List[RetrievedChunk]] = None,
) -> ItemAuditResult:
    """Deterministically verify an item verdict and quote against the PDF text.

    Args:
        item: PRISMA item dictionary from config/prisma_2020.json.
        judge_output: Structured output from Step 4 (or adapted from Step 2).
        parsed_doc: ParsedDocument produced by Step 1.
        check_method: 'rule_based' or 'llm_plus_verifier'.
        retrieved_chunks: Optional retrieved chunks for audit traceability.

    Returns:
        Final verified ItemAuditResult.
    """
    judge_verdict = judge_output.verdict
    evidence_quote = judge_output.evidence_quote.strip()
    page_number = judge_output.page_number
    chunks = retrieved_chunks or []

    # 1. Keep Not Reported / Not Applicable verdicts as-is
    if judge_verdict in ("Not Reported", "Not Applicable"):
        return ItemAuditResult(
            item_id=item["id"],
            item_number=item["item_number"],
            section=item["section"],
            topic=item["topic"],
            requirement=item["requirement"],
            check_method=check_method,  # type: ignore[arg-type]
            judge_verdict=judge_verdict,
            final_verdict=judge_verdict,  # type: ignore[arg-type]
            evidence_quote="",
            page_number=None,
            quote_verified_in_pdf=False,
            missing_details=list(judge_output.missing_details),
            vague_phrases_found=[],
            verifier_reason=(
                "Kept as Not Applicable (non-meta-analysis)."
                if judge_verdict == "Not Applicable"
                else "Judge/rule reported item as Not Reported; no quote to verify."
            ),
            retrieved_chunks=chunks,
        )

    # 2. Verify that the evidence quote actually exists in the parsed PDF text
    quote_verified, verified_page, context_block = verify_quote_in_pdf(
        evidence_quote,
        parsed_doc,
        claimed_page=page_number,
    )
    resolved_page = verified_page if verified_page is not None else page_number

    if not quote_verified:
        return ItemAuditResult(
            item_id=item["id"],
            item_number=item["item_number"],
            section=item["section"],
            topic=item["topic"],
            requirement=item["requirement"],
            check_method=check_method,  # type: ignore[arg-type]
            judge_verdict=judge_verdict,
            final_verdict="Check Manually",
            evidence_quote=evidence_quote,
            page_number=resolved_page,
            quote_verified_in_pdf=False,
            missing_details=list(judge_output.missing_details),
            vague_phrases_found=[],
            verifier_reason=(
                "Hallucinated or unverified quote: cited evidence_quote could not be "
                "verified in the parsed PDF text. Flagged for Check Manually."
            ),
            retrieved_chunks=chunks,
        )

    # 3. Check mandatory sub-requirements and vague phrasing in quote + surrounding sentence
    verification_window = _extract_quote_with_surrounding_sentence(
        evidence_quote, context_block
    )
    missing_elements = _check_required_elements(item, verification_window)
    vague_found = _find_vague_phrases(item, evidence_quote)

    total_required = len(item.get("required_elements", []))
    matched_count = total_required - len(missing_elements)

    final_verdict: VerdictType = judge_verdict  # type: ignore[assignment]
    reasons: List[str] = []

    if judge_verdict == "Reported":
        if total_required > 0 and matched_count == 0:
            # Strong disagreement: Judge said Reported, deterministic verifier matched 0 elements
            final_verdict = "Check Manually"
            reasons.append(
                f"Judge/Verifier disagreement: Judge returned 'Reported', but 0/{total_required} "
                f"mandatory elements ({', '.join(missing_elements)}) matched in the verified context. "
                "Flagged for Check Manually."
            )
        elif missing_elements or vague_found:
            final_verdict = "Partly Reported"
            if missing_elements:
                reasons.append(
                    f"Missing mandatory element(s): {', '.join(missing_elements)}."
                )
            if vague_found:
                reasons.append(
                    f"Vague wording detected ({', '.join(vague_found)})."
                )
            reasons.append("Downgraded from Reported to Partly Reported.")
        else:
            reasons.append(
                f"Verified verbatim quote on p.{resolved_page} and all {total_required} "
                "mandatory element(s) satisfied."
            )
    else:
        # Judge already returned Partly Reported
        if missing_elements:
            reasons.append(
                f"Confirmed Partly Reported; missing element(s): {', '.join(missing_elements)}."
            )
        elif vague_found:
            reasons.append(
                f"Confirmed Partly Reported; vague wording detected ({', '.join(vague_found)})."
            )
        else:
            reasons.append(
                f"Quote verified on p.{resolved_page}; kept Judge's Partly Reported verdict."
            )

    combined_missing = list(
        dict.fromkeys(list(judge_output.missing_details) + missing_elements)
    )

    return ItemAuditResult(
        item_id=item["id"],
        item_number=item["item_number"],
        section=item["section"],
        topic=item["topic"],
        requirement=item["requirement"],
        check_method=check_method,  # type: ignore[arg-type]
        judge_verdict=judge_verdict,
        final_verdict=final_verdict,
        evidence_quote=evidence_quote,
        page_number=resolved_page,
        quote_verified_in_pdf=True,
        missing_details=combined_missing,
        vague_phrases_found=vague_found,
        verifier_reason=" ".join(reasons),
        retrieved_chunks=chunks,
    )
