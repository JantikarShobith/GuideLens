"""GuideLens Streamlit Entry Point."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import requests
import streamlit as st


FRONTEND_DIR = Path(__file__).resolve().parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from components.item_card import inject_styles, render_metric_card  # noqa: E402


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
    initial_sidebar_state="collapsed",
)
inject_styles()

# Top SaaS Header Bar
api_online = False
sub_item_count = 42
try:
    resp = requests.get(f"{API_URL}/health", timeout=2, proxies=LOCAL_PROXIES)
    if resp.ok:
        api_online = True
        sub_item_count = resp.json().get("checklist_sub_items", 42)
except requests.RequestException:
    api_online = False

status_badge = (
    f'<span class="gl-status-dot gl-status-online">● API Connected · {sub_item_count} sub-items</span>'
    if api_online
    else '<span class="gl-status-dot gl-status-offline">● API Offline (start uvicorn on :8000)</span>'
)

st.markdown(
    f"""
    <div class="gl-header">
        <div>
            <h1 class="gl-title">🔎 GuideLens · PRISMA 2020 Compliance Suite</h1>
            <p class="gl-subtitle">
                Evidence-verified systematic review auditing with local RAG, Gemini LLM Judge, and deterministic Python verification.
            </p>
        </div>
        <div>{status_badge}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Quick Workspace KPI Strip
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_metric_card("PRISMA Checklist", "27 Items", accent="#2563eb", subtext="42 granular sub-items")
with k2:
    render_metric_card("Local Retrieval", "MiniLM-L6-v2", accent="#0d9488", subtext="Section-aware top-k RAG")
with k3:
    render_metric_card("Verification Layer", "Pure Python", accent="#16a34a", subtext="Quote + element + abstention")
with k4:
    render_metric_card("Highlight Colors", "3 States", accent="#d97706", subtext="Green · Yellow · Blue")

st.markdown("")

col1, col2 = st.columns(2, gap="medium")
with col1:
    st.markdown(
        """
        <div class="gl-feature-card">
            <h3>📋 PRISMA 2020 Split-Screen Audit</h3>
            <p>
                Upload a systematic review PDF, inspect all 27 collapsible PRISMA items on the left
                with status filter pills, and read the color-annotated PDF side-by-side on the right.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_PRISMA_Audit.py", label="Open PRISMA 2020 Audit →", use_container_width=True)

with col2:
    st.markdown(
        """
        <div class="gl-feature-card">
            <h3>⚖️ Plain LLM (V1) vs. GuideLens (V4) Compare</h3>
            <p>
                Benchmark a plain LLM prompt against full GuideLens on the same PDF to surface
                over-generous "Reported" claims caught by deterministic verification.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_Compare_Mode.py", label="Open Compare Mode →", use_container_width=True)
