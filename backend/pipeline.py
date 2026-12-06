"""GuideLens Master Pipeline Orchestrator (Steps 1 -> 6) & V1 Plain LLM Baseline.

Coordinates:
- Step 1: PDF text & section parsing (PyMuPDF)
- Step 2: Deterministic rule-based checks
- Step 3: Local vector embeddings & section-aware retrieval (all-MiniLM-L6-v2)
- Step 4: LLM Judge (Google Gemini API primary, Groq fallback)
- Step 5: Deterministic Python Verifier (quote + sub-elements + Check Manually)
- Step 6: Color-coded PDF highlighting (PyMuPDF)
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq
from pydantic import BaseModel

from backend.models import (
    AuditReport,
    AuditSummary,
    CompareItemResult,
    CompareReport,
    ItemAuditResult,
    LLMJudgeOutput,
    PlainLLMItemResult,
)
from backend.step1_pdf_parser import ParsedDocument, parse_pdf
from backend.step2_rule_checker import detect_meta_analysis, run_rule_check
from backend.step3_retriever import ParagraphRetriever
from backend.step4_llm_judge import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    FALLBACK_GEMINI_MODELS,
    judge_item,
)
from backend.step5_verifier import verify_item
from backend.step6_pdf_highlighter import highlight_pdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "prisma_2020.json"


class _PlainLLMBatchResponse(BaseModel):
    items: List[PlainLLMItemResult]


@lru_cache(maxsize=2)
def load_prisma_checklist(config_path: str | Path = DEFAULT_CONFIG_PATH) -> List[Dict]:
    """Load the PRISMA 2020 checklist items from JSON."""
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return list(data.get("items", []))


def compute_summary(verdicts: Iterable[str]) -> AuditSummary:
    """Compute aggregate PRISMA verdict counts and compliance percentage."""
    counts = {
        "Reported": 0,
        "Partly Reported": 0,
        "Not Reported": 0,
        "Check Manually": 0,
        "Not Applicable": 0,
    }
    total = 0
    for v in verdicts:
        total += 1
        if v in counts:
            counts[v] += 1

    applicable = total - counts["Not Applicable"]
    # Credit 1.0 for Reported, 0.5 for Partly Reported
    weighted = counts["Reported"] + 0.5 * counts["Partly Reported"]
    compliance = round((weighted / applicable) * 100.0, 1) if applicable > 0 else 0.0

    return AuditSummary(
        total_items=total,
        reported=counts["Reported"],
        partly_reported=counts["Partly Reported"],
        not_reported=counts["Not Reported"],
        check_manually=counts["Check Manually"],
        not_applicable=counts["Not Applicable"],
        compliance_percentage=compliance,
    )


def _evaluate_single_item(
    item: Dict,
    parsed_doc: ParsedDocument,
    retriever: Optional[ParagraphRetriever],
    is_meta_analysis: bool,
    top_k: int = 5,
) -> ItemAuditResult:
    """Evaluate one PRISMA checklist item through Steps 2 -> 3 -> 4 -> 5."""
    rule_res = run_rule_check(item, parsed_doc)
    if rule_res.handled:
        judge_out = LLMJudgeOutput(
            verdict=rule_res.judge_verdict,  # type: ignore[arg-type]
            evidence_quote=rule_res.evidence_quote,
            page_number=rule_res.page_number,
            missing_details=rule_res.missing_details,
            reasoning=rule_res.reason,
        )
        return verify_item(
            item,
            judge_out,
            parsed_doc,
            check_method="rule_based",
        )

    assert retriever is not None
    chunks = retriever.retrieve(item, top_k=top_k)

    try:
        judge_out = judge_item(item, chunks, is_meta_analysis=is_meta_analysis)
        return verify_item(
            item,
            judge_out,
            parsed_doc,
            check_method="llm_plus_verifier",
            retrieved_chunks=chunks,
        )
    except Exception as exc:  # noqa: BLE001
        return ItemAuditResult(
            item_id=item["id"],
            item_number=item["item_number"],
            section=item["section"],
            topic=item["topic"],
            requirement=item["requirement"],
            check_method="llm_plus_verifier",
            judge_verdict="Not Reported",
            final_verdict="Check Manually",
            evidence_quote="",
            page_number=chunks[0].page_number if chunks else None,
            quote_verified_in_pdf=False,
            missing_details=[],
            vague_phrases_found=[],
            verifier_reason=f"LLM Judge error; flagged for manual check ({exc}).",
            retrieved_chunks=chunks,
        )


def _run_v4_on_parsed(
    parsed_doc: ParsedDocument,
    items: List[Dict],
    max_workers: int = 4,
    top_k: int = 5,
) -> tuple[bool, List[ItemAuditResult]]:
    """Run Steps 2-5 across all selected PRISMA items on an already-parsed document."""
    is_ma = detect_meta_analysis(parsed_doc)
    needs_rag = any(it.get("check_type") != "rule_based" for it in items)
    retriever = ParagraphRetriever(parsed_doc) if needs_rag else None

    if max_workers <= 1 or len(items) <= 2:
        results = [
            _evaluate_single_item(it, parsed_doc, retriever, is_ma, top_k=top_k)
            for it in items
        ]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(
                pool.map(
                    lambda it: _evaluate_single_item(
                        it, parsed_doc, retriever, is_ma, top_k=top_k
                    ),
                    items,
                )
            )

    return is_ma, results


def run_guidelens_pipeline(
    pdf_path: str | Path,
    highlighted_pdf_path: Optional[str | Path] = None,
    pdf_id: Optional[str] = None,
    item_ids: Optional[List[str]] = None,
    max_workers: int = 4,
    top_k: int = 5,
) -> AuditReport:
    """Run the full 6-step GuideLens PRISMA 2020 pipeline on a PDF file."""
    all_items = load_prisma_checklist()
    if item_ids:
        target_set = set(item_ids)
        items = [it for it in all_items if it["id"] in target_set]
    else:
        items = all_items

    # Step 1: Parse PDF
    parsed_doc = parse_pdf(pdf_path)

    # Steps 2-5
    is_ma, results = _run_v4_on_parsed(
        parsed_doc,
        items,
        max_workers=max_workers,
        top_k=top_k,
    )

    # Step 6: Color-coded PDF highlighting
    highlighted_count = 0
    highlighted_url = None
    if highlighted_pdf_path is not None:
        _, highlighted_count = highlight_pdf(pdf_path, results, highlighted_pdf_path)
        if pdf_id:
            highlighted_url = f"/pdf/{pdf_id}"

    summary = compute_summary(r.final_verdict for r in results)

    return AuditReport(
        pdf_id=pdf_id,
        filename=parsed_doc.filename,
        title=parsed_doc.title,
        num_pages=parsed_doc.num_pages,
        is_meta_analysis=is_ma,
        highlighted_pdf_url=highlighted_url,
        highlighted_items_count=highlighted_count,
        summary=summary,
        items=results,
    )


def run_v1_plain_llm(
    parsed_doc: ParsedDocument,
    items: List[Dict],
) -> Dict[str, PlainLLMItemResult]:
    """Run V1 (Plain LLM) baseline without RAG, required_elements, or Step 5 Verifier.

    Sends the document text with a simple PRISMA 2020 check prompt to demonstrate
    how a standard LLM evaluates items compared to full GuideLens (V4).
    """
    load_dotenv()

    # Use non-reference text when available to stay focused within free-tier token limits
    body_pages = []
    for p in parsed_doc.pages:
        body_pages.append(f"[Page {p.page_number}]\n{p.text}")
    doc_text = "\n\n".join(body_pages)
    if len(doc_text) > 140_000:
        doc_text = doc_text[:140_000] + "\n...[truncated]..."

    item_lines = "\n".join(
        f"- {it['id']} ({it['topic']}): {it['requirement']}" for it in items
    )

    prompt = (
        "Check this systematic review paper against PRISMA 2020. "
        "For each item ID below, decide whether it is 'Reported', 'Partly Reported', "
        "'Not Reported', or 'Not Applicable', and provide an evidence_quote, page_number, "
        "and brief reasoning.\n\n"
        f"PRISMA 2020 Items:\n{item_lines}\n\n"
        f"Paper Text:\n{doc_text}"
    )

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    parsed_items: List[PlainLLMItemResult] = []

    if gemini_key and gemini_key != "your_gemini_api_key_here":
        primary_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        models_to_try = [primary_model] + [
            m for m in FALLBACK_GEMINI_MODELS if m != primary_model
        ]
        client = genai.Client(
            api_key=gemini_key,
            http_options=types.HttpOptions(timeout=60000),
        )
        for mdl in models_to_try:
            try:
                resp = client.models.generate_content(
                    model=mdl,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=_PlainLLMBatchResponse,
                    ),
                )
                if getattr(resp, "parsed", None) is not None:
                    batch = _PlainLLMBatchResponse.model_validate(resp.parsed)
                else:
                    batch = _PlainLLMBatchResponse.model_validate_json(resp.text or "{}")
                parsed_items = batch.items
                break
            except Exception:  # noqa: BLE001
                continue

    if not parsed_items and groq_key and groq_key != "your_groq_api_key_here":
        try:
            g_client = Groq(api_key=groq_key)
            completion = g_client.chat.completions.create(
                model=DEFAULT_GROQ_MODEL,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Return JSON with key 'items': list of objects with keys "
                            "item_id, verdict ('Reported'|'Partly Reported'|'Not Reported'|'Not Applicable'), "
                            "evidence_quote, page_number, reasoning."
                        ),
                    },
                    {"role": "user", "content": prompt[:60_000]},
                ],
            )
            data = json.loads(completion.choices[0].message.content or "{}")
            batch = _PlainLLMBatchResponse.model_validate(data)
            parsed_items = batch.items
        except Exception:  # noqa: BLE001
            parsed_items = []

    by_id = {res.item_id: res for res in parsed_items}
    for it in items:
        if it["id"] not in by_id:
            by_id[it["id"]] = PlainLLMItemResult(
                item_id=it["id"],
                verdict="Not Reported",
                evidence_quote="",
                page_number=None,
                reasoning="V1 Plain LLM did not return an assessment for this item.",
            )
    return by_id


def run_compare_pipeline(
    pdf_path: str | Path,
    highlighted_pdf_path: Optional[str | Path] = None,
    pdf_id: Optional[str] = None,
    item_ids: Optional[List[str]] = None,
    max_workers: int = 4,
) -> CompareReport:
    """Run V1 (Plain LLM) and V4 (Full GuideLens) side-by-side on the same PDF."""
    all_items = load_prisma_checklist()
    if item_ids:
        target_set = set(item_ids)
        items = [it for it in all_items if it["id"] in target_set]
    else:
        items = all_items

    parsed_doc = parse_pdf(pdf_path)

    # Run V4 Full GuideLens and V1 Plain LLM
    is_ma, v4_results = _run_v4_on_parsed(parsed_doc, items, max_workers=max_workers)
    v1_map = run_v1_plain_llm(parsed_doc, items)

    highlighted_url = None
    if highlighted_pdf_path is not None:
        highlight_pdf(pdf_path, v4_results, highlighted_pdf_path)
        if pdf_id:
            highlighted_url = f"/pdf/{pdf_id}"

    compare_items: List[CompareItemResult] = []
    over_generous = 0
    v1_verdicts: List[str] = []

    for v4 in v4_results:
        v1 = v1_map[v4.item_id]
        v1_verdicts.append(v1.verdict)
        is_over = v1.verdict == "Reported" and v4.final_verdict in (
            "Partly Reported",
            "Not Reported",
            "Check Manually",
        )
        if is_over:
            over_generous += 1

        compare_items.append(
            CompareItemResult(
                item_id=v4.item_id,
                item_number=v4.item_number,
                section=v4.section,
                topic=v4.topic,
                requirement=v4.requirement,
                v1_verdict=v1.verdict,
                v1_evidence_quote=v1.evidence_quote,
                v1_page_number=v1.page_number,
                v1_reasoning=v1.reasoning,
                v4_verdict=v4.final_verdict,
                v4_evidence_quote=v4.evidence_quote,
                v4_page_number=v4.page_number,
                v4_quote_verified=v4.quote_verified_in_pdf,
                v4_missing_details=v4.missing_details,
                v4_verifier_reason=v4.verifier_reason,
                is_over_generous_in_v1=is_over,
            )
        )

    return CompareReport(
        pdf_id=pdf_id,
        filename=parsed_doc.filename,
        title=parsed_doc.title,
        num_pages=parsed_doc.num_pages,
        is_meta_analysis=is_ma,
        highlighted_pdf_url=highlighted_url,
        v1_summary=compute_summary(v1_verdicts),
        v4_summary=compute_summary(r.final_verdict for r in v4_results),
        over_generosity_count=over_generous,
        items=compare_items,
    )
