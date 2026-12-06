"""Page 2: Side-by-Side Plain LLM (V1) vs. GuideLens (V4) Compare Mode."""

from __future__ import annotations

import html
import io
import os
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests
import streamlit as st


FRONTEND_DIR = Path(__file__).resolve().parent.parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from components.item_card import (  # noqa: E402
    badge_html,
    inject_styles,
    render_metric_card,
)


API_URL = os.getenv("GUIDELENS_API_URL", "http://127.0.0.1:8000")
LOCAL_PROXIES = (
    {"http": None, "https": None}
    if ("127.0.0.1" in API_URL or "localhost" in API_URL)
    else None
)

VERDICT_CELL_STYLES: Dict[str, str] = {
    "Reported": "background-color: #dcfce7; color: #15803d; font-weight: 600;",
    "Partly Reported": "background-color: #fef3c7; color: #b45309; font-weight: 600;",
    "Not Reported": "background-color: #fee2e2; color: #b91c1c; font-weight: 600;",
    "Check Manually": "background-color: #dbeafe; color: #1d4ed8; font-weight: 600;",
    "Not Applicable": "background-color: #f1f5f9; color: #475569; font-weight: 500;",
}


def _style_verdict_cell(val: str) -> str:
    return VERDICT_CELL_STYLES.get(str(val), "")


st.set_page_config(
    page_title="Compare Mode | GuideLens",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_styles()

st.markdown(
    """
    <div class="gl-header">
        <div>
            <h1 class="gl-title">⚖️ Plain LLM (V1) vs. GuideLens (V4) Compare</h1>
            <p class="gl-subtitle">
                Benchmark a plain LLM prompt against GuideLens's RAG + deterministic Python Verifier on the same PDF.
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

cmp_report = st.session_state.get("compare_report")

csv_data = ""
file_stem = "comparison"
if cmp_report:
    file_stem = Path(cmp_report["filename"]).stem
    df_all = pd.DataFrame(
        [
            {
                "Item": it["item_id"],
                "Section": it["section"],
                "Topic": it["topic"],
                "V1 (Plain LLM)": it["v1_verdict"],
                "V4 (GuideLens)": it["v4_verdict"],
                "Over-Generous": "Yes" if it["is_over_generous_in_v1"] else "No",
                "Page": it.get("v4_page_number") or "—",
                "Missing Details": ", ".join(it.get("v4_missing_details") or []),
            }
            for it in cmp_report["items"]
        ]
    )
    buf = io.StringIO()
    df_all.to_csv(buf, index=False)
    csv_data = buf.getvalue()

# Compact Top Toolbar
with st.container(border=True):
    c_up, c_run, c_csv = st.columns([2.6, 1.2, 0.7], vertical_alignment="center")
    with c_up:
        uploaded_file = st.file_uploader(
            "Upload Systematic Review PDF",
            type=["pdf"],
            key="compare_pdf_uploader",
            label_visibility="collapsed",
        )
    with c_run:
        run_compare = st.button(
            "Run V1 vs. V4 Comparison",
            type="primary",
            disabled=uploaded_file is None,
            use_container_width=True,
        )
    with c_csv:
        st.download_button(
            label="CSV",
            data=csv_data,
            file_name=f"guidelens_compare_{file_stem}.csv",
            mime="text/csv",
            disabled=not bool(csv_data),
            use_container_width=True,
        )

if run_compare and uploaded_file is not None:
    with st.spinner("Running V1 Plain LLM and V4 Full GuideLens side-by-side..."):
        try:
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/pdf",
                )
            }
            resp = requests.post(
                f"{API_URL}/compare",
                files=files,
                timeout=360,
                proxies=LOCAL_PROXIES,
            )
            resp.raise_for_status()
            st.session_state["compare_report"] = resp.json()
            st.rerun()
        except requests.RequestException as exc:
            st.error(f"Comparison request failed: {exc}")

cmp_report = st.session_state.get("compare_report")

if cmp_report:
    v1_sum = cmp_report["v1_summary"]
    v4_sum = cmp_report["v4_summary"]
    items: List[Dict] = cmp_report["items"]
    over_count = cmp_report.get("over_generosity_count", 0)

    st.markdown(
        f'<div style="font-size:0.86rem;color:#334155;margin:0.1rem 0 0.5rem 0;">'
        f"<strong>Document:</strong> {html.escape(cmp_report['title'])} · "
        f"{cmp_report['num_pages']} pages</div>",
        unsafe_allow_html=True,
    )

    # Clean 3-Card Summary at the Top
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        render_metric_card(
            "V1 Reported Count",
            v1_sum["reported"],
            accent="#64748b",
            subtext=f"Plain LLM Compliance: {v1_sum['compliance_percentage']}%",
        )
    with c2:
        render_metric_card(
            "V4 Reported Count",
            v4_sum["reported"],
            accent="#16a34a",
            subtext=f"GuideLens Compliance: {v4_sum['compliance_percentage']}%",
        )
    with c3:
        render_metric_card(
            "Over-Generous Verdicts Caught",
            over_count,
            accent="#dc2626" if over_count > 0 else "#16a34a",
            subtext="V1 said Reported → V4 downgraded/flagged",
        )

    # Filter Row with Disagreements Only Toggle
    f_col1, f_col2 = st.columns([1.2, 3.0], vertical_alignment="center")
    with f_col1:
        disagreements_only = st.toggle("Disagreements Only", value=True)
    with f_col2:
        filtered_items = [
            it
            for it in items
            if not disagreements_only or it["v1_verdict"] != it["v4_verdict"]
        ]
        st.caption(f"Showing {len(filtered_items)} of {len(items)} PRISMA sub-items.")

    if filtered_items:
        table_df = pd.DataFrame(
            [
                {
                    "Item": it["item_id"],
                    "Section": it["section"],
                    "Topic": it["topic"],
                    "V1 (Plain LLM)": it["v1_verdict"],
                    "V4 (GuideLens)": it["v4_verdict"],
                    "Over-Generous?": "Yes" if it["is_over_generous_in_v1"] else "No",
                    "Page": str(it["v4_page_number"]) if it.get("v4_page_number") else "—",
                    "Missing Details": ", ".join(it.get("v4_missing_details") or []) or "—",
                }
                for it in filtered_items
            ]
        )

        styled_df = table_df.style.map(
            _style_verdict_cell,
            subset=["V1 (Plain LLM)", "V4 (GuideLens)"],
        ).map(
            lambda v: "color: #b91c1c; font-weight: 700;" if v == "Yes" else "color: #64748b;",
            subset=["Over-Generous?"],
        )

        st.dataframe(
            styled_df,
            width="stretch",
            hide_index=True,
            height=430,
        )

        st.markdown("**Inspect Verdict Evidence**")
        for it in filtered_items:
            tag = " · ⚠️ Over-Generous in V1" if it["is_over_generous_in_v1"] else ""
            pg = f"p.{it['v4_page_number']}" if it.get("v4_page_number") else "—"
            with st.expander(
                f"Item {it['item_id']} · {it['topic']} · V1: {it['v1_verdict']} → V4: {it['v4_verdict']} · {pg}{tag}",
                expanded=False,
            ):
                col_v1, col_v4 = st.columns(2, gap="medium")
                with col_v1:
                    st.markdown(f"**V1 (Plain LLM):** {badge_html(it['v1_verdict'])}", unsafe_allow_html=True)
                    q1 = (it.get("v1_evidence_quote") or "").strip()
                    if q1:
                        st.markdown(f'<div class="gl-quote-box">{html.escape(q1)}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="gl-quote-empty">No quote provided by V1.</div>', unsafe_allow_html=True)
                with col_v4:
                    st.markdown(f"**V4 (GuideLens):** {badge_html(it['v4_verdict'])}", unsafe_allow_html=True)
                    q4 = (it.get("v4_evidence_quote") or "").strip()
                    if q4:
                        st.markdown(f'<div class="gl-quote-box">{html.escape(q4)}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="gl-quote-empty">No verified quote found.</div>', unsafe_allow_html=True)
                    missing = it.get("v4_missing_details") or []
                    if missing:
                        tags_html = "".join(f'<span class="gl-tag">{html.escape(m)}</span>' for m in missing)
                        st.markdown(f'<div class="gl-tag-wrap">{tags_html}</div>', unsafe_allow_html=True)
    else:
        st.success("All items match between V1 and V4 when filtering disagreements.")
else:
    st.info(
        "Upload a systematic review PDF above and click **Run V1 vs. V4 Comparison**."
    )
