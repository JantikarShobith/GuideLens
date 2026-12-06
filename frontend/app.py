"""GuideLens Streamlit Entry Point."""

from __future__ import annotations

import os

import requests
import streamlit as st


API_URL = os.getenv("GUIDELENS_API_URL", "http://127.0.0.1:8000")
LOCAL_PROXIES = (
    {"http": None, "https": None}
    if ("127.0.0.1" in API_URL or "localhost" in API_URL)
    else None
)

st.set_page_config(
    page_title="GuideLens — PRISMA 2020 Audit",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🔎 GuideLens: Automated PRISMA 2020 Reporting Checker")
st.caption(
    "Evidence-verified PRISMA 2020 auditing with local RAG retrieval, Gemini LLM Judge, "
    "deterministic Python code verification, and color-coded PDF highlights."
)

with st.sidebar:
    st.subheader("Backend Connection")
    st.code(API_URL, language=None)
    try:
        resp = requests.get(f"{API_URL}/health", timeout=3, proxies=LOCAL_PROXIES)
        if resp.ok:
            data = resp.json()
            st.success(
                f"API Online ({data.get('checklist_sub_items', 42)} sub-items loaded)"
            )
        else:
            st.error(f"API returned HTTP {resp.status_code}")
    except requests.RequestException:
        st.warning(
            "FastAPI server not reachable. Start it with:\n"
            "`uvicorn backend.api:app --reload --port 8000`"
        )

    st.markdown("---")
    st.markdown(
        "**Highlight Legend**\n"
        "- 🟢 **Green**: Reported\n"
        "- 🟡 **Yellow**: Partly Reported\n"
        "- 🔴 **Red**: Not Reported (left panel)\n"
        "- 🔵 **Blue**: Check Manually\n"
        "- ⚪ **Gray**: Not Applicable"
    )

col1, col2 = st.columns(2)
with col1:
    st.subheader("1. PRISMA 2020 Audit (Split-Screen)")
    st.write(
        "Upload a systematic review PDF to run all 6 GuideLens steps, inspect all 27 "
        "expandable PRISMA items on the left, and view color-coded highlights on the right."
    )
    st.page_link("pages/1_PRISMA_Audit.py", label="Open PRISMA 2020 Audit", icon="📋")

with col2:
    st.subheader("2. Plain LLM vs. GuideLens Compare Mode")
    st.write(
        "Run V1 (Plain LLM) side-by-side against V4 (Full GuideLens) on the same PDF "
        "to inspect over-generosity gaps caught by the deterministic Python Verifier."
    )
    st.page_link("pages/2_Compare_Mode.py", label="Open Compare Mode", icon="⚖️")

st.markdown("---")
st.markdown(
    "### 6-Step Modular Pipeline\n"
    "1. **PDF Parser (`step1_pdf_parser.py`)** — PyMuPDF page & section extraction.\n"
    "2. **Rule Checker (`step2_rule_checker.py`)** — Fast regex checks for Title, Flow, and Registration.\n"
    "3. **Local Retriever (`step3_retriever.py`)** — `all-MiniLM-L6-v2` section-aware top-k retrieval.\n"
    "4. **LLM Judge (`step4_llm_judge.py`)** — Gemini structured JSON verdict + verbatim quote.\n"
    "5. **Deterministic Verifier (`step5_verifier.py`)** — Pure Python quote & sub-requirement verification + `Check Manually` abstention.\n"
    "6. **PDF Highlighter (`step6_pdf_highlighter.py`)** — PyMuPDF Green/Yellow/Blue PDF annotation."
)
