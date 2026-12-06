"""Page 2: Side-by-Side Plain LLM (V1) vs. GuideLens (V4) Compare Mode."""

from __future__ import annotations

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

from components.item_card import badge_html  # noqa: E402


API_URL = os.getenv("GUIDELENS_API_URL", "http://127.0.0.1:8000")
LOCAL_PROXIES = (
    {"http": None, "https": None}
    if ("127.0.0.1" in API_URL or "localhost" in API_URL)
    else None
)

st.set_page_config(
    page_title="Compare Mode (V1 vs V4) | GuideLens",
    page_icon="⚖️",
    layout="wide",
)

st.title("⚖️ Plain LLM (V1) vs. GuideLens (V4) Compare Mode")
st.caption(
    "Runs V1 (Plain LLM with full text & simple prompt) side-by-side against V4 "
    "(Full GuideLens with RAG, checklist rules, and deterministic Python Verifier) "
    "to expose LLM over-generosity."
)

uploaded_file = st.file_uploader(
    "Upload Systematic Review / Meta-Analysis PDF",
    type=["pdf"],
    key="compare_pdf_uploader",
)

run_compare = st.button(
    "Run V1 vs. V4 Comparison",
    type="primary",
    disabled=uploaded_file is None,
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
                f"{API_URL}/compare", files=files, timeout=360, proxies=LOCAL_PROXIES
            )
            resp.raise_for_status()
            st.session_state["compare_report"] = resp.json()
        except requests.RequestException as exc:
            st.error(f"Comparison request failed: {exc}")

cmp_report = st.session_state.get("compare_report")

if cmp_report:
    v1_sum = cmp_report["v1_summary"]
    v4_sum = cmp_report["v4_summary"]
    items: List[Dict] = cmp_report["items"]
    over_count = cmp_report.get("over_generosity_count", 0)

    st.markdown(f"**Document:** {cmp_report['title']} ({cmp_report['num_pages']} pages)")

    if over_count > 0:
        st.warning(
            f"**Over-Generosity Caught:** Plain LLM (V1) marked **{over_count}** item(s) as "
            "`Reported`, whereas Full GuideLens (V4) downgraded them to `Partly Reported`, "
            "caught them as `Not Reported`, or flagged `Check Manually`."
        )
    else:
        st.success("No over-generous `Reported` claims differed between V1 and V4 on this PDF.")

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.subheader("V1 — Plain LLM Baseline")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Compliance", f"{v1_sum['compliance_percentage']}%")
        a2.metric("🟢 Reported", v1_sum["reported"])
        a3.metric("🟡 Partly", v1_sum["partly_reported"])
        a4.metric("🔴 Not Reported", v1_sum["not_reported"])

    with c_right:
        st.subheader("V4 — Full GuideLens")
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Compliance", f"{v4_sum['compliance_percentage']}%")
        b2.metric("🟢 Reported", v4_sum["reported"])
        b3.metric("🟡 Partly", v4_sum["partly_reported"])
        b4.metric("🔴 Not Reported", v4_sum["not_reported"])
        b5.metric("🔵 Manual", v4_sum["check_manually"])

    st.markdown("---")
    only_disagreements = st.checkbox(
        "Show only items where V1 and V4 disagree (or V1 was over-generous)",
        value=True,
    )

    filtered_items = [
        it
        for it in items
        if not only_disagreements or it["v1_verdict"] != it["v4_verdict"]
    ]

    # Summary Table + CSV Download
    df = pd.DataFrame(
        [
            {
                "Item": it["item_id"],
                "Section": it["section"],
                "Topic": it["topic"],
                "V1 (Plain LLM)": it["v1_verdict"],
                "V4 (GuideLens)": it["v4_verdict"],
                "V1 Over-Generous?": "Yes" if it["is_over_generous_in_v1"] else "No",
                "V4 Quote Verified": it["v4_quote_verified"],
                "V4 Missing Details": "; ".join(it.get("v4_missing_details") or []),
            }
            for it in filtered_items
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    st.download_button(
        label="Download Comparison CSV",
        data=csv_buf.getvalue(),
        file_name=f"guidelens_compare_{Path(cmp_report['filename']).stem}.csv",
        mime="text/csv",
    )

    st.subheader(f"Detailed Item-by-Item Diff ({len(filtered_items)} items)")
    for it in filtered_items:
        tag = " ⚠️ V1 Over-Generous" if it["is_over_generous_in_v1"] else ""
        header = (
            f"Item {it['item_id']}: {it['topic']} | "
            f"V1: {it['v1_verdict']}  →  V4: {it['v4_verdict']}{tag}"
        )
        with st.expander(header, expanded=it["is_over_generous_in_v1"]):
            st.caption(f"**Requirement:** {it['requirement']}")
            col_v1, col_v4 = st.columns(2, gap="medium")
            with col_v1:
                st.markdown(
                    f"**V1 (Plain LLM):** {badge_html(it['v1_verdict'])}",
                    unsafe_allow_html=True,
                )
                if it.get("v1_evidence_quote"):
                    st.code(it["v1_evidence_quote"], language=None)
                if it.get("v1_reasoning"):
                    st.caption(it["v1_reasoning"])
            with col_v4:
                st.markdown(
                    f"**V4 (GuideLens):** {badge_html(it['v4_verdict'])}",
                    unsafe_allow_html=True,
                )
                if it.get("v4_evidence_quote"):
                    verified_txt = (
                        f"Verified p.{it['v4_page_number']}"
                        if it.get("v4_quote_verified")
                        else "Unverified"
                    )
                    st.markdown(f"_Quote ({verified_txt}):_")
                    st.code(it["v4_evidence_quote"], language=None)
                if it.get("v4_missing_details"):
                    st.warning(
                        f"Missing: {', '.join(it['v4_missing_details'])}"
                    )
                if it.get("v4_verifier_reason"):
                    st.caption(f"**Verifier:** {it['v4_verifier_reason']}")
else:
    st.info("Upload a PDF above and click **Run V1 vs. V4 Comparison** to start.")
