"""Step 4: LLM Judge using Official Google GenAI SDK (with Groq Fallback).

Evaluates retrieved PDF excerpts against a single PRISMA 2020 item and returns
a strict structured JSON verdict (`Reported`, `Partly Reported`, `Not Reported`,
or `Not Applicable`) along with an exact verbatim quote and page number.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq

from backend.models import LLMJudgeOutput, RetrievedChunk


load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
FALLBACK_GEMINI_MODELS = ("gemini-3.1-flash-lite-preview", "gemini-flash-latest")
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

SYSTEM_INSTRUCTION = (
    "You are an expert PRISMA 2020 systematic review methodology auditor. "
    "Evaluate whether the provided paper excerpts satisfy the given PRISMA 2020 item. "
    "Be strict and omission-focused: assign 'Reported' ONLY if every mandatory detail "
    "in the requirement is explicitly stated in the excerpts. Assign 'Partly Reported' "
    "if some details are present but key sub-requirements are vague or missing. Assign "
    "'Not Reported' if the excerpts do not report the required information. Assign "
    "'Not Applicable' only for meta-analysis-only statistical items when the paper "
    "clearly performs no quantitative meta-analysis. "
    "CRITICAL RULE: If you assign 'Reported' or 'Partly Reported', copy `evidence_quote` "
    "STRICLY VERBATIM as an exact contiguous substring from the provided excerpts "
    "(no paraphrasing, no ellipses '...'). If 'Not Reported' or 'Not Applicable', set "
    "`evidence_quote` to an empty string."
)


def _format_excerpts(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved paragraph chunks with explicit page and section markers."""
    if not chunks:
        return "(No relevant excerpts found in document.)"
    formatted = []
    for i, ch in enumerate(chunks, start=1):
        formatted.append(
            f"[Excerpt {i} | Page {ch.page_number} | Section: {ch.section}]\n{ch.text}"
        )
    return "\n\n".join(formatted)


def _build_judge_prompt(
    item: Dict,
    chunks: List[RetrievedChunk],
    is_meta_analysis: bool = True,
) -> str:
    """Build the evaluation prompt for a single PRISMA 2020 item."""
    required_lines = "\n".join(
        f"- {el['name']}: {el.get('description', '')}"
        for el in item.get("required_elements", [])
    )
    excerpts_text = _format_excerpts(chunks)

    return (
        f"PRISMA 2020 Item {item['id']} — {item['topic']} (Section: {item['section']})\n"
        f"Requirement: {item['requirement']}\n"
        f"Is Meta-Analysis Only Item: {item.get('is_meta_analysis_only', False)}\n"
        f"Paper Performs Quantitative Meta-Analysis: {is_meta_analysis}\n\n"
        f"Mandatory Sub-Requirements:\n{required_lines}\n\n"
        f"Retrieved Paper Excerpts:\n{excerpts_text}\n\n"
        "Return strict JSON matching the schema with keys: "
        "verdict, evidence_quote, page_number, missing_details, reasoning."
    )


def _call_gemini(prompt: str, api_key: str, model_name: str) -> LLMJudgeOutput:
    """Call Google Gemini API via the official google-genai SDK with structured output."""
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=30000),
    )
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=LLMJudgeOutput,
        ),
    )

    if getattr(response, "parsed", None) is not None:
        if isinstance(response.parsed, LLMJudgeOutput):
            return response.parsed
        return LLMJudgeOutput.model_validate(response.parsed)

    raw_text = (response.text or "").strip()
    return LLMJudgeOutput.model_validate_json(raw_text)


def _call_groq(prompt: str, api_key: str, model_name: str) -> LLMJudgeOutput:
    """Fallback call to Groq API with JSON mode."""
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt},
        ],
    )
    content = completion.choices[0].message.content or "{}"
    data = json.loads(content)
    return LLMJudgeOutput.model_validate(data)


def judge_item(
    item: Dict,
    chunks: List[RetrievedChunk],
    is_meta_analysis: bool = True,
    gemini_model: Optional[str] = None,
) -> LLMJudgeOutput:
    """Evaluate a PRISMA 2020 item using Gemini (primary) or Groq (fallback).

    Args:
        item: PRISMA item dictionary from config/prisma_2020.json.
        chunks: Top-k RetrievedChunk objects from Step 3.
        is_meta_analysis: Whether the paper performs statistical pooling.
        gemini_model: Optional override for the Gemini model name.

    Returns:
        Validated LLMJudgeOutput instance.

    Raises:
        RuntimeError: If neither GEMINI_API_KEY nor GROQ_API_KEY succeeds.
    """
    load_dotenv()

    # Fast deterministic short-circuit if item is meta-analysis-only and paper has none
    if item.get("is_meta_analysis_only", False) and not is_meta_analysis:
        return LLMJudgeOutput(
            verdict="Not Applicable",
            evidence_quote="",
            page_number=None,
            missing_details=[],
            reasoning="Item applies only to quantitative meta-analyses; no statistical pooling detected.",
        )

    prompt = _build_judge_prompt(item, chunks, is_meta_analysis=is_meta_analysis)
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    errors: List[str] = []

    if gemini_key and gemini_key != "your_gemini_api_key_here":
        primary_model = gemini_model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        models_to_try = [primary_model]
        for fb in FALLBACK_GEMINI_MODELS:
            if fb not in models_to_try:
                models_to_try.append(fb)

        for mdl in models_to_try:
            for attempt in range(2):
                try:
                    return _call_gemini(prompt, api_key=gemini_key, model_name=mdl)
                except Exception as exc:  # noqa: BLE001
                    msg = str(exc)
                    if attempt == 0 and any(tok in msg for tok in ("429", "RESOURCE_EXHAUSTED", "503")):
                        time.sleep(2.0)
                        continue
                    errors.append(f"Gemini ({mdl}): {exc}")
                    break

    if groq_key and groq_key != "your_groq_api_key_here":
        try:
            return _call_groq(prompt, api_key=groq_key, model_name=DEFAULT_GROQ_MODEL)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Groq ({DEFAULT_GROQ_MODEL}): {exc}")

    if not errors:
        raise RuntimeError(
            "No valid API key found. Set GEMINI_API_KEY (or GROQ_API_KEY) in .env."
        )
    raise RuntimeError("All LLM Judge providers failed: " + " | ".join(errors))
