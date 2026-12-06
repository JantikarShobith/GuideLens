"""4-Version Ablation Evaluation Runner (V1 -> V4).

Runs up to 4 progressive PRISMA 2020 evaluation modes on a folder of PDFs:
- V1: Plain LLM prompt (full paper text, item IDs/topics only; no checklist rules, no RAG, no verifier)
- V2: Checklist Prompt (full paper text + full PRISMA 2020 requirements; no RAG, no verifier)
- V3: Checklist + RAG + Quotes (Steps 1, 3, 4; no Step 2 rules and no Step 5 Verifier)
- V4: Full GuideLens (Steps 1-5: Rules + RAG + LLM Judge + Deterministic Verifier + Check Manually)

Saves per-item predictions to CSV and JSON with built-in Gemini free-tier rate-limit handling.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, TypeVar

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.models import LLMJudgeOutput, PlainLLMItemResult  # noqa: E402
from backend.pipeline import load_prisma_checklist  # noqa: E402
from backend.step1_pdf_parser import ParsedDocument, parse_pdf  # noqa: E402
from backend.step2_rule_checker import detect_meta_analysis, run_rule_check  # noqa: E402
from backend.step3_retriever import ParagraphRetriever  # noqa: E402
from backend.step4_llm_judge import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    FALLBACK_GEMINI_MODELS,
    judge_item,
)
from backend.step5_verifier import verify_item  # noqa: E402


T = TypeVar("T")


class _BatchLLMOutput(BaseModel):
    items: List[PlainLLMItemResult]


def _with_rate_limit_retry(
    fn: Callable[[], T],
    sleep_seconds: float = 1.5,
    max_retries: int = 4,
) -> T:
    """Execute an API call with exponential backoff on rate limits / transient errors."""
    delay = max(sleep_seconds, 1.0)
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            result = fn()
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
            return result
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            msg = str(exc)
            is_retryable = any(
                tok in msg for tok in ("429", "RESOURCE_EXHAUSTED", "503", "timeout", "RateLimit")
            )
            if attempt < max_retries - 1 and is_retryable:
                wait_time = delay * (2**attempt)
                print(f"    [Rate limit / transient error] Sleeping {wait_time:.1f}s before retry...")
                time.sleep(wait_time)
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _call_batch_llm(prompt: str) -> List[PlainLLMItemResult]:
    """Call Gemini (primary) or Groq (fallback) for V1/V2 full-document batch evaluation."""
    load_dotenv()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    errors: List[str] = []

    if gemini_key and gemini_key != "your_gemini_api_key_here":
        primary = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        models = [primary] + [m for m in FALLBACK_GEMINI_MODELS if m != primary]
        client = genai.Client(
            api_key=gemini_key,
            http_options=types.HttpOptions(timeout=60000),
        )
        for mdl in models:
            try:
                resp = client.models.generate_content(
                    model=mdl,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=_BatchLLMOutput,
                    ),
                )
                if getattr(resp, "parsed", None) is not None:
                    return _BatchLLMOutput.model_validate(resp.parsed).items
                return _BatchLLMOutput.model_validate_json(resp.text or "{}").items
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Gemini ({mdl}): {exc}")

    if groq_key and groq_key != "your_groq_api_key_here":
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
            return _BatchLLMOutput.model_validate(data).items
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Groq: {exc}")

    raise RuntimeError("Batch LLM call failed: " + " | ".join(errors))


def _format_doc_text(parsed_doc: ParsedDocument, max_chars: int = 140_000) -> str:
    """Format page-tagged full document text for V1/V2 prompts."""
    text = "\n\n".join(f"[Page {p.page_number}]\n{p.text}" for p in parsed_doc.pages)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n...[truncated]..."
    return text


def run_v1_or_v2(
    parsed_doc: ParsedDocument,
    items: List[Dict],
    version: str,
    sleep_seconds: float,
    max_retries: int,
) -> List[Dict]:
    """Run V1 (Plain LLM) or V2 (Checklist Prompt) on a parsed PDF."""
    doc_text = _format_doc_text(parsed_doc)
    if version == "V1":
        item_block = "\n".join(f"- {it['id']}: {it['topic']}" for it in items)
        instruction = (
            "Check this paper against PRISMA 2020. For each item ID below, assign "
            "'Reported', 'Partly Reported', 'Not Reported', or 'Not Applicable', and "
            "provide an evidence_quote, page_number, and brief reasoning."
        )
    else:
        lines = []
        for it in items:
            req_elems = ", ".join(el["name"] for el in it.get("required_elements", []))
            lines.append(
                f"- {it['id']} ({it['section']} — {it['topic']}): {it['requirement']} "
                f"[Mandatory elements: {req_elems}]"
            )
        item_block = "\n".join(lines)
        instruction = (
            "You are auditing a systematic review against the official PRISMA 2020 checklist. "
            "Be strict: assign 'Reported' ONLY if ALL mandatory elements are explicitly present; "
            "assign 'Partly Reported' if incomplete or vague; 'Not Reported' if absent; "
            "'Not Applicable' only if meta-analysis-only and the paper has no statistical pooling. "
            "Copy evidence_quote verbatim."
        )

    prompt = f"{instruction}\n\nPRISMA 2020 Items:\n{item_block}\n\nPaper Text:\n{doc_text}"
    batch_results = _with_rate_limit_retry(
        lambda: _call_batch_llm(prompt),
        sleep_seconds=sleep_seconds,
        max_retries=max_retries,
    )
    by_id = {r.item_id: r for r in batch_results}

    rows: List[Dict] = []
    for it in items:
        res = by_id.get(
            it["id"],
            PlainLLMItemResult(
                item_id=it["id"],
                verdict="Not Reported",
                evidence_quote="",
                page_number=None,
                reasoning=f"{version} omitted item in response.",
            ),
        )
        rows.append(
            {
                "paper_id": parsed_doc.filename,
                "version": version,
                "item_id": it["id"],
                "predicted_verdict": res.verdict,
                "judge_verdict": res.verdict,
                "evidence_quote": res.evidence_quote,
                "page_number": res.page_number,
                "quote_verified_in_pdf": False,
                "missing_details": "",
                "verifier_reason": f"{version} (no deterministic verifier)",
            }
        )
    return rows


def run_v3(
    parsed_doc: ParsedDocument,
    retriever: ParagraphRetriever,
    is_meta_analysis: bool,
    items: List[Dict],
    sleep_seconds: float,
    max_retries: int,
) -> List[Dict]:
    """Run V3 (Checklist + RAG + Quotes, without Step 2 rules or Step 5 Verifier)."""
    rows: List[Dict] = []
    for it in items:
        chunks = retriever.retrieve(it, top_k=5)
        judge_out = _with_rate_limit_retry(
            lambda item=it, ch=chunks: judge_item(
                item, ch, is_meta_analysis=is_meta_analysis
            ),
            sleep_seconds=sleep_seconds,
            max_retries=max_retries,
        )
        rows.append(
            {
                "paper_id": parsed_doc.filename,
                "version": "V3",
                "item_id": it["id"],
                "predicted_verdict": judge_out.verdict,
                "judge_verdict": judge_out.verdict,
                "evidence_quote": judge_out.evidence_quote,
                "page_number": judge_out.page_number,
                "quote_verified_in_pdf": False,
                "missing_details": "; ".join(judge_out.missing_details),
                "verifier_reason": "V3 (RAG + LLM Judge only; no verifier)",
            }
        )
    return rows


def run_v4(
    parsed_doc: ParsedDocument,
    retriever: ParagraphRetriever,
    is_meta_analysis: bool,
    items: List[Dict],
    sleep_seconds: float,
    max_retries: int,
    v3_cache: Optional[Dict[str, LLMJudgeOutput]] = None,
) -> List[Dict]:
    """Run V4 (Full GuideLens: Rules + RAG + LLM Judge + Deterministic Verifier)."""
    rows: List[Dict] = []
    for it in items:
        rule_res = run_rule_check(it, parsed_doc)
        if rule_res.handled:
            judge_out = LLMJudgeOutput(
                verdict=rule_res.judge_verdict,  # type: ignore[arg-type]
                evidence_quote=rule_res.evidence_quote,
                page_number=rule_res.page_number,
                missing_details=rule_res.missing_details,
                reasoning=rule_res.reason,
            )
            verified = verify_item(
                it, judge_out, parsed_doc, check_method="rule_based"
            )
        else:
            chunks = retriever.retrieve(it, top_k=5)
            if v3_cache and it["id"] in v3_cache:
                judge_out = v3_cache[it["id"]]
            else:
                judge_out = _with_rate_limit_retry(
                    lambda item=it, ch=chunks: judge_item(
                        item, ch, is_meta_analysis=is_meta_analysis
                    ),
                    sleep_seconds=sleep_seconds,
                    max_retries=max_retries,
                )
            verified = verify_item(
                it,
                judge_out,
                parsed_doc,
                check_method="llm_plus_verifier",
                retrieved_chunks=chunks,
            )

        rows.append(
            {
                "paper_id": parsed_doc.filename,
                "version": "V4",
                "item_id": it["id"],
                "predicted_verdict": verified.final_verdict,
                "judge_verdict": verified.judge_verdict,
                "evidence_quote": verified.evidence_quote,
                "page_number": verified.page_number,
                "quote_verified_in_pdf": verified.quote_verified_in_pdf,
                "missing_details": "; ".join(verified.missing_details),
                "verifier_reason": verified.verifier_reason,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run V1-V4 PRISMA 2020 ablation experiments on a folder of PDFs."
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=PROJECT_ROOT,
        help="Directory containing systematic review PDFs (default: project root).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "outputs",
        help="Directory to write ablation_predictions.csv and .json.",
    )
    parser.add_argument(
        "--versions",
        nargs="+",
        default=["V1", "V2", "V3", "V4"],
        choices=["V1", "V2", "V3", "V4"],
        help="Versions to execute.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of PDFs to process (e.g., 20 or 108).",
    )
    parser.add_argument(
        "--items",
        nargs="+",
        default=None,
        help="Optional subset of PRISMA item IDs (e.g., --items 1 6 24a).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=1.5,
        help="Delay in seconds between LLM API calls (rate-limit protection).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Max retries on 429 / transient API errors.",
    )
    args = parser.parse_args()

    all_items = load_prisma_checklist()
    if args.items:
        target_set = set(args.items)
        items = [it for it in all_items if it["id"] in target_set]
    else:
        items = all_items

    pdf_files = sorted(args.pdf_dir.glob("*.pdf"))[: args.limit]
    if not pdf_files:
        raise FileNotFoundError(f"No .pdf files found in {args.pdf_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: List[Dict] = []

    for pdf_idx, pdf_path in enumerate(pdf_files, start=1):
        print(f"\n[{pdf_idx}/{len(pdf_files)}] Parsing {pdf_path.name}...")
        parsed_doc = parse_pdf(pdf_path)
        is_ma = detect_meta_analysis(parsed_doc)
        needs_rag = any(v in args.versions for v in ("V3", "V4"))
        retriever = ParagraphRetriever(parsed_doc) if needs_rag else None

        v3_cache: Dict[str, LLMJudgeOutput] = {}

        if "V1" in args.versions:
            print("  Running V1 (Plain LLM)...")
            all_rows.extend(
                run_v1_or_v2(parsed_doc, items, "V1", args.sleep, args.max_retries)
            )

        if "V2" in args.versions:
            print("  Running V2 (Checklist Prompt)...")
            all_rows.extend(
                run_v1_or_v2(parsed_doc, items, "V2", args.sleep, args.max_retries)
            )

        if "V3" in args.versions:
            assert retriever is not None
            print("  Running V3 (Checklist + RAG + Quotes)...")
            v3_rows = run_v3(
                parsed_doc, retriever, is_ma, items, args.sleep, args.max_retries
            )
            all_rows.extend(v3_rows)
            for row in v3_rows:
                v3_cache[row["item_id"]] = LLMJudgeOutput(
                    verdict=row["judge_verdict"],
                    evidence_quote=row["evidence_quote"],
                    page_number=row["page_number"],
                    missing_details=[
                        m.strip() for m in row["missing_details"].split(";") if m.strip()
                    ],
                )

        if "V4" in args.versions:
            assert retriever is not None
            print("  Running V4 (Full GuideLens)...")
            all_rows.extend(
                run_v4(
                    parsed_doc,
                    retriever,
                    is_ma,
                    items,
                    args.sleep,
                    args.max_retries,
                    v3_cache=v3_cache if v3_cache else None,
                )
            )

    csv_path = args.output_dir / "ablation_predictions.csv"
    json_path = args.output_dir / "ablation_predictions.json"

    df = pd.DataFrame(all_rows)
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    print(f"\nSaved {len(all_rows)} predictions to:")
    print(f"  CSV : {csv_path}")
    print(f"  JSON: {json_path}")


if __name__ == "__main__":
    main()
