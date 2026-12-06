"""Pydantic data schemas for GuideLens PRISMA 2020 audit reports and pipeline steps."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


VerdictType = Literal[
    "Reported",
    "Partly Reported",
    "Not Reported",
    "Check Manually",
    "Not Applicable",
]


class RetrievedChunk(BaseModel):
    """A paragraph chunk retrieved by Step 3 for a PRISMA checklist item."""

    paragraph_id: int
    text: str
    page_number: int
    section: str
    canonical_section: str
    score: float = 0.0


class LLMJudgeOutput(BaseModel):
    """Strict structured JSON schema returned by Step 4 (LLM Judge)."""

    verdict: Literal["Reported", "Partly Reported", "Not Reported", "Not Applicable"]
    evidence_quote: str = Field(
        default="",
        description="Exact verbatim quote copied from the retrieved PDF excerpts, or empty string if Not Reported.",
    )
    page_number: Optional[int] = Field(
        default=None,
        description="1-based page number where the evidence_quote appears.",
    )
    missing_details: List[str] = Field(
        default_factory=list,
        description="List of specific PRISMA sub-requirements that are missing or unclear.",
    )
    reasoning: str = Field(
        default="",
        description="Brief justification grounded strictly in the provided excerpts.",
    )


class ItemAuditResult(BaseModel):
    """Final per-item audit output after Step 5 verification."""

    item_id: str
    item_number: int
    section: str
    topic: str
    requirement: str
    check_method: Literal["rule_based", "llm_plus_verifier"]
    judge_verdict: str
    final_verdict: VerdictType
    evidence_quote: str = ""
    page_number: Optional[int] = None
    quote_verified_in_pdf: bool = False
    missing_details: List[str] = Field(default_factory=list)
    vague_phrases_found: List[str] = Field(default_factory=list)
    verifier_reason: str = ""
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)


class AuditSummary(BaseModel):
    """Aggregate verdict counts for a full PRISMA 2020 paper audit."""

    total_items: int
    reported: int = 0
    partly_reported: int = 0
    not_reported: int = 0
    check_manually: int = 0
    not_applicable: int = 0
    compliance_percentage: float = 0.0


class AuditReport(BaseModel):
    """Complete PRISMA 2020 audit report returned by the FastAPI backend."""

    pdf_id: Optional[str] = None
    filename: str
    title: str
    num_pages: int
    is_meta_analysis: bool
    highlighted_pdf_url: Optional[str] = None
    highlighted_items_count: int = 0
    summary: AuditSummary
    items: List[ItemAuditResult]


class PlainLLMItemResult(BaseModel):
    """Single item evaluation returned by V1 (Plain LLM without RAG or Verifier)."""

    item_id: str
    verdict: Literal["Reported", "Partly Reported", "Not Reported", "Not Applicable"]
    evidence_quote: str = ""
    page_number: Optional[int] = None
    reasoning: str = ""


class CompareItemResult(BaseModel):
    """Side-by-side V1 (Plain LLM) vs V4 (Full GuideLens) comparison for one item."""

    item_id: str
    item_number: int
    section: str
    topic: str
    requirement: str
    v1_verdict: str
    v1_evidence_quote: str = ""
    v1_page_number: Optional[int] = None
    v1_reasoning: str = ""
    v4_verdict: VerdictType
    v4_evidence_quote: str = ""
    v4_page_number: Optional[int] = None
    v4_quote_verified: bool = False
    v4_missing_details: List[str] = Field(default_factory=list)
    v4_verifier_reason: str = ""
    is_over_generous_in_v1: bool = False


class CompareReport(BaseModel):
    """Complete V1 vs V4 comparison report returned by POST /compare."""

    pdf_id: Optional[str] = None
    filename: str
    title: str
    num_pages: int
    is_meta_analysis: bool
    highlighted_pdf_url: Optional[str] = None
    v1_summary: AuditSummary
    v4_summary: AuditSummary
    over_generosity_count: int = 0
    items: List[CompareItemResult]
