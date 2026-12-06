"""Page 1: PRISMA 2020 Split-Screen Audit."""

from __future__ import annotations

import collections
import html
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


FRONTEND_DIR = Path(__file__).resolve().parent.parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from components.item_card import (  # noqa: E402
    inject_styles,
    render_check_manually_banner,
    render_metric_card,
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
    initial_sidebar_state="collapsed",
)
inject_styles()

st.markdown(
    """
    <div class="gl-header">
        <div>
            <h1 class="gl-title">📋 PRISMA 2020 Compliance Audit</h1>
            <p class="gl-subtitle">
                Upload a systematic review PDF, run deterministic evidence verification, and inspect quotes side-by-side.
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

report = st.session_state.get("audit_report")
pdf_bytes = st.session_state.get("audit_pdf_bytes", b"")

# Prepare export payloads ahead of toolbar rendering
csv_data = ""
json_data = ""
file_stem = "report"
if report:
    file_stem = Path(report["filename"]).stem
    json_data = json.dumps(report, indent=2)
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
            for it in report["items"]
        ]
    )
    csv_buf = io.StringIO()
    df_export.to_csv(csv_buf, index=False)
    csv_data = csv_buf.getvalue()

# Compact Single-Row Top Toolbar
with st.container(border=True):
    tb_up, tb_run, tb_csv, tb_json, tb_pdf = st.columns(
        [2.3, 1.15, 0.55, 0.55, 0.9],
        vertical_alignment="center",
    )
    with tb_up:
        uploaded_file = st.file_uploader(
            "Upload Systematic Review PDF",
            type=["pdf"],
            key="audit_pdf_uploader",
            label_visibility="collapsed",
        )
    with tb_run:
        run_clicked = st.button(
            "Run PRISMA 2020 Check",
            type="primary",
            disabled=uploaded_file is None,
            use_container_width=True,
        )
    with tb_csv:
        st.download_button(
            label="CSV",
            data=csv_data,
            file_name=f"guidelens_{file_stem}.csv",
            mime="text/csv",
            disabled=not bool(csv_data),
            use_container_width=True,
        )
    with tb_json:
        st.download_button(
            label="JSON",
            data=json_data,
            file_name=f"guidelens_{file_stem}.json",
            mime="application/json",
            disabled=not bool(json_data),
            use_container_width=True,
        )
    with tb_pdf:
        st.download_button(
            label="Annotated PDF",
            data=pdf_bytes,
            file_name=f"guidelens_highlighted_{file_stem}.pdf",
            mime="application/pdf",
            disabled=not bool(pdf_bytes),
            use_container_width=True,
        )

if run_clicked and uploaded_file is not None:
    with st.spinner("Running GuideLens 6-step pipeline..."):
        try:
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/pdf",
                )
            }
            resp = requests.post(
                f"{API_URL}/analyze",
                files=files,
                timeout=300,
                proxies=LOCAL_PROXIES,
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
            st.rerun()
        except requests.RequestException as exc:
            st.error(f"Backend API request failed: {exc}")

if report:
    summary = report["summary"]
    items: List[Dict] = report["items"]

    # Document Title Strip
    st.markdown(
        f'<div style="font-size:0.86rem;color:#334155;margin:0.1rem 0 0.45rem 0;">'
        f"<strong>Document:</strong> {html.escape(report['title'])} · "
        f"{report['num_pages']} pages · "
        f"{'Meta-Analysis' if report.get('is_meta_analysis') else 'Systematic Review (No Pooling)'}"
        f" · {summary['not_applicable']} N/A item(s)</div>",
        unsafe_allow_html=True,
    )

    # Top Summary Metric Cards
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_metric_card(
            "Compliance",
            f"{summary['compliance_percentage']}%",
            accent="#2563eb",
            subtext=f"{summary['total_items']} sub-items audited",
        )
    with k2:
        render_metric_card("Reported", summary["reported"], accent="#16a34a")
    with k3:
        render_metric_card("Partly Reported", summary["partly_reported"], accent="#d97706")
    with k4:
        render_metric_card("Not Reported", summary["not_reported"], accent="#dc2626")
    with k5:
        render_metric_card("Check Manually", summary["check_manually"], accent="#2563eb")

    # Compact Collapsible Check Manually Banner
    render_check_manually_banner(items)

    # True Independent Split-Screen Columns
    left_col, right_col = st.columns([1.05, 1.15], gap="medium")

    with left_col:
        st.markdown("**PRISMA 2020 Checklist (27 Items)**")
        selected_status = st.pills(
            "Filter by status",
            options=[
                "All",
                "Not Reported",
                "Partly Reported",
                "Check Manually",
                "Reported",
            ],
            default="All",
            label_visibility="collapsed",
            key="audit_status_pills",
        )
        active_filter = selected_status or "All"

        grouped: Dict[int, List[Dict]] = collections.defaultdict(list)
        for it in items:
            if active_filter == "All" or it["final_verdict"] == active_filter:
                grouped[int(it["item_number"])].append(it)

        with st.container(height=740, border=True):
            if not grouped:
                st.info(f"No PRISMA items with status `{active_filter}`.")
            else:
                for item_num in sorted(grouped.keys()):
                    render_prisma_item_group(item_num, grouped[item_num])

    with right_col:
        hl_count = report.get("highlighted_items_count", 0)
        st.markdown(
            f"**Annotated PDF Viewer** · "
            f'<span class="gl-pill gl-pill-reported">🟢 Reported</span> '
            f'<span class="gl-pill gl-pill-partly">🟡 Partly</span> '
            f'<span class="gl-pill gl-pill-manual">🔵 Check Manually</span> '
            f'<span style="color:#64748b;font-size:0.8rem;">({hl_count} highlighted)</span>',
            unsafe_allow_html=True,
        )
        with st.container(height=740, border=True):
            if pdf_bytes:
                pdf_viewer(
                    input=pdf_bytes,
                    width="100%",
                    render_text=True,
                    show_page_separator=True,
                    zoom_level="auto",
                    key=f"pdf_viewer_{report.get('pdf_id', 'latest')}",
                )
            else:
                st.warning("Annotated PDF preview is not available.")
else:
    st.info(
        "Upload a systematic review PDF in the toolbar above and click **Run PRISMA 2020 Check**."
    )
