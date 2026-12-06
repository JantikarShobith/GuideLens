"""Step 3: Local Vector Embeddings & Section-Aware Paragraph Retriever.

Uses Sentence-Transformers (`all-MiniLM-L6-v2`) locally to embed parsed PDF
paragraphs once per document and retrieve the top-k most relevant paragraphs
for each PRISMA 2020 checklist item while preserving exact page numbers.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from typing import Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.models import RetrievedChunk
from backend.step1_pdf_parser import ParagraphBlock, ParsedDocument


DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CAPTION_ONLY_PATTERN = re.compile(r"^(?:fig(?:ure)?\.?|table)\s*\d+\s*[.:]", re.IGNORECASE)


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model locally."""
    return SentenceTransformer(model_name)


def build_item_query(item: Dict) -> str:
    """Construct a rich semantic search query from a PRISMA checklist item."""
    topic = item.get("topic", "")
    requirement = item.get("requirement", "")
    element_descs = [
        el.get("description", el.get("name", ""))
        for el in item.get("required_elements", [])
    ]
    parts = [topic, requirement] + [d for d in element_descs if d]
    return " ".join(parts).strip()


class ParagraphRetriever:
    """Indexes a ParsedDocument's paragraphs and retrieves top-k chunks per item."""

    def __init__(
        self,
        parsed_doc: ParsedDocument,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        include_references: bool = False,
    ) -> None:
        self.model = get_embedding_model(model_name)
        self.paragraphs: List[ParagraphBlock] = [
            p
            for p in parsed_doc.paragraphs
            if (include_references or p.canonical_section != "References")
            and not (len(p.text) < 120 and CAPTION_ONLY_PATTERN.match(p.text))
        ]

        if self.paragraphs:
            texts = [
                f"[{p.canonical_section} | {p.section}] {p.text}"
                for p in self.paragraphs
            ]
            embeddings = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self.embeddings = np.asarray(embeddings, dtype=np.float32)
        else:
            self.embeddings = np.zeros((0, 384), dtype=np.float32)

    def retrieve(
        self,
        item: Dict,
        top_k: int = 5,
        section_boost: float = 0.08,
    ) -> List[RetrievedChunk]:
        """Retrieve the top-k most relevant paragraphs for a PRISMA item.

        Args:
            item: PRISMA item dictionary from config/prisma_2020.json.
            top_k: Maximum number of paragraphs to return.
            section_boost: Similarity bonus when a paragraph's section matches
                the item's `target_sections`.

        Returns:
            List of RetrievedChunk objects ordered by descending relevance score.
        """
        if not self.paragraphs or self.embeddings.shape[0] == 0:
            return []

        query = build_item_query(item)
        query_vec = self.model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vec = np.asarray(query_vec[0], dtype=np.float32)

        # Cosine similarity because embeddings are L2-normalized
        scores = self.embeddings @ query_vec

        target_sections = [s.lower() for s in item.get("target_sections", [])]
        required_elements = item.get("required_elements", [])

        boosted_scores = scores.copy()
        for idx, para in enumerate(self.paragraphs):
            if target_sections and section_boost > 0:
                canon = para.canonical_section.lower()
                raw_sec = para.section.lower()
                if any(ts in canon or ts in raw_sec for ts in target_sections):
                    boosted_scores[idx] += section_boost

            # Hybrid lexical boost when paragraph matches item's required-element signals
            if required_elements:
                hits = sum(
                    1
                    for el in required_elements
                    if any(re.search(pat, para.text, re.IGNORECASE) for pat in el.get("patterns", []))
                )
                if hits > 0:
                    boosted_scores[idx] += min(0.06 * hits, 0.15)

        k = min(top_k, len(self.paragraphs))
        top_indices = np.argsort(boosted_scores)[::-1][:k]

        results: List[RetrievedChunk] = []
        for idx in top_indices:
            para = self.paragraphs[int(idx)]
            results.append(
                RetrievedChunk(
                    paragraph_id=para.paragraph_id,
                    text=para.text,
                    page_number=para.page_number,
                    section=para.section,
                    canonical_section=para.canonical_section,
                    score=round(float(boosted_scores[int(idx)]), 4),
                )
            )
        return results


def retrieve_for_item(
    parsed_doc: ParsedDocument,
    item: Dict,
    top_k: int = 5,
    retriever: Optional[ParagraphRetriever] = None,
) -> List[RetrievedChunk]:
    """Convenience function to retrieve top-k paragraphs for a single PRISMA item."""
    active_retriever = retriever or ParagraphRetriever(parsed_doc)
    return active_retriever.retrieve(item, top_k=top_k)
