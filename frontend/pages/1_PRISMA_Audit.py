"""Page 1: PRISMA 2020 Split-Screen Audit."""

from __future__ import annotations

import collections
import io
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests
import streamlit as st
from streamlit_pdf_viewer import pdf_viewer


# Ensure frontend root is importable regardless of working directory
FRONTEND_DIR = Path(__file__).resolve().parent.parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from components.item_card import (  # noqa: E402
    render_check_manually_alert,
    render_prisma_item_group,
)


API_URL = os.getenv("GUIDELENS_API_URL", "http://127.0.0.1:8000")
LOCAL_PROXIES = (
    {"http": None, "https": None}
    if ("127.0.0.1" in API_URL or "localhost" in API_URL)
    else None
)

st.set_page_config(
    page_title="PRISMA 2020 Audit | GuideLens",
    page_icon="📋",
    layout="wide",
)

st.title("📋 PRISMA 2020 Audit (Split-Screen)")
st.caption(
    "Upload a systematic review or meta-analysis PDF to generate an evidence-verified "
    "27-item (42 sub-item) PRISMA 2020 audit with color-coded PDF highlights."
)

uploaded_file = st.file_uploader(
    "Upload Systematic Review / Meta-Analysis PDF",
    type=["pdf"],
    key="audit_pdf_uploader",
)

col_btn, col_opt = st.columns([1.2, 2.8])
with col_btn:
    run_clicked = st.button(
        "Run PRISMA 2020 Check",
        type="primary",
        disabled=uploaded_file is None,
        use_container_width=True,
    )
with col_opt:
    st.caption(
        "Runs Steps 1–6 via FastAPI (`POST /analyze`). Highlight colors: "
        "🟢 Green = Reported, 🟡 Yellow = Partly Reported, 🔵 Blue = Check Manually."
    )

if run_clicked and uploaded_file is not None:
    with st.spinner("Running GuideLens 6-step pipeline (parsing, RAG, Gemini Judge, Verifier, PDF highlighting)..."):
        try:
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/pdf",
                )
            }
            resp = requests.post(
                f"{API_URL}/analyze", files=files, timeout=300, proxies=LOCAL_PROXIES
            )
            resp.raise_for_status()
            report = resp.json()

            pdf_bytes = b""
            if report.get("highlighted_pdf_url"):
                pdf_resp = requests.get(
                    f"{API_URL}{report['highlighted_pdf_url']}",
                    timeout=60,
                    proxies=LOCAL_PROXIES,
                )
                if pdf_resp.ok:
                    pdf_bytes = pdf_resp.content

            st.session_state["audit_report"] = report
            st.session_state["audit_pdf_bytes"] = pdf_bytes
        except requests.RequestException as exc:
            st.error(f"Backend API request failed: {exc}")

report = st.session_state.get("audit_report")
pdf_bytes = st.session_state.get("audit_pdf_bytes", b"")

if report:
    summary = report["summary"]
    items: List[Dict] = report["items"]

    st.markdown(f"**Document:** {report['title']} ({report['num_pages']} pages)")
    if not report.get("is_meta_analysis", True):
        st.caption(
            "Detected as systematic review without quantitative meta-analysis pooling "
            "(meta-analysis-only items marked `Not Applicable` where appropriate)."
        )

    # Top Summary Metric Cards
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Compliance", f"{summary['compliance_percentage']}%")
    m2.metric("🟢 Reported", summary["reported"])
    m3.metric("🟡 Partly Reported", summary["partly_reported"])
    m4.metric("🔴 Not Reported", summary["not_reported"])
    m5.metric("🔵 Check Manually", summary["check_manually"])
    m6.metric("⚪ Not Applicable", summary["not_applicable"])

    # Dedicated Check Manually Alert Box
    render_check_manually_alert(items)

    # Export Controls (CSV & JSON & Highlighted PDF)
    exp_col1, exp_col2, exp_col3 = st.columns(3)
    with exp_col1:
        st.download_button(
            label="Download JSON Report",
            data=json.dumps(report, indent=2),
            file_name=f"guidelens_audit_{Path(report['filename']).stem}.json",
            mime="application/json",
            use_container_width=True,
        )
    with exp_col2:
        df_export = pd.DataFrame(
            [
                {
                    "item_id": it["item_id"],
                    "item_number": it["item_number"],
                    "section": it["section"],
                    "topic": it["topic"],
                    "check_method": it["check_method"],
                    "judge_verdict": it["judge_verdict"],
                    "final_verdict": it["final_verdict"],
                    "page_number": it["page_number"],
                    "quote_verified_in_pdf": it["quote_verified_in_pdf"],
                    "evidence_quote": it["evidence_quote"],
                    "missing_details": "; ".join(it.get("missing_details") or []),
                    "vague_phrases_found": "; ".join(it.get("vague_phrases_found") or []),
                    "verifier_reason": it["verifier_reason"],
                }
                for it in items
            ]
        )
        csv_buf = io.StringIO()
        df_export.to_csv(csv_buf, index=False)
        st.download_button(
            label="Download CSV Checklist",
            data=csv_buf.getvalue(),
            file_name=f"guidelens_audit_{Path(report['filename']).stem}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_col3:
        if pdf_bytes:
            st.download_button(
                label="Download Highlighted PDF",
                data=pdf_bytes,
                file_name=f"guidelens_highlighted_{report['filename']}",
                mime="application/pdf",
                use_container_width=True,
            )

    st.markdown("---")

    # Split-Screen View: Left = 27 PRISMA items, Right = Highlighted PDF
    left_col, right_col = st.columns([1.05, 1.0], gap="large")

    with left_col:
        st.subheader("PRISMA 2020 Checklist (27 Items)")
        verdict_filter = st.multiselect(
            "Filter by Final Verdict",
            options=[
                "Reported",
                "Partly Reported",
                "Not Reported",
                "Check Manually",
                "Not Applicable",
            ],
            default=[
                "Reported",
                "Partly Reported",
                "Not Reported",
                "Check Manually",
                "Not Applicable",
            ],
        )

        grouped: Dict[int, List[Dict]] = collections.defaultdict(list)
        for it in items:
            if it["final_verdict"] in verdict_filter:
                grouped[int(it["item_number"])].append(it)

        if not grouped:
            st.info("No PRISMA items match the selected verdict filter.")
        else:
            for item_num in sorted(grouped.keys()):
                render_prisma_item_group(item_num, grouped[item_num])

    with right_col:
        st.subheader(
            f"Highlighted PDF ({report.get('highlighted_items_count', 0)} items annotated)"
        )
        if pdf_bytes:
            pdf_viewer(
                input=pdf_bytes,
                width="100%",
                height=850,
                key=f"pdf_viewer_{report.get('pdf_id', 'latest')}",
            )
        else:
            st.warning("Highlighted PDF preview is not available.")
else:
    st.info("Upload a PDF above and click **Run PRISMA 2020 Check** to start.")
