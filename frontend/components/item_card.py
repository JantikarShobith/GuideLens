"""Reusable UI components for displaying PRISMA 2020 items and alerts."""

from __future__ import annotations

import html
from typing import Dict, List

import streamlit as st


VERDICT_STYLES: Dict[str, Dict[str, str]] = {
    "Reported": {"color": "#28a745", "bg": "#eaf7ee", "icon": "🟢"},
    "Partly Reported": {"color": "#b58900", "bg": "#fff8e1", "icon": "🟡"},
    "Not Reported": {"color": "#dc3545", "bg": "#fdecea", "icon": "🔴"},
    "Check Manually": {"color": "#007bff", "bg": "#e8f2ff", "icon": "🔵"},
    "Not Applicable": {"color": "#6c757d", "bg": "#f1f3f5", "icon": "⚪"},
}


def badge_html(verdict: str) -> str:
    """Return an inline HTML pill badge styled with the GuideLens color standard."""
    style = VERDICT_STYLES.get(verdict, VERDICT_STYLES["Not Applicable"])
    safe_verdict = html.escape(verdict)
    return (
        f'<span style="background-color:{style["bg"]}; color:{style["color"]}; '
        f'border:1px solid {style["color"]}; padding:2px 8px; border-radius:12px; '
        f'font-size:0.82rem; font-weight:600;">{style["icon"]} {safe_verdict}</span>'
    )


def aggregate_group_verdict(sub_items: List[Dict]) -> str:
    """Compute a summary verdict label for a multi-sub-item PRISMA item."""
    verdicts = [it["final_verdict"] for it in sub_items]
    if "Check Manually" in verdicts:
        return "Check Manually"
    if all(v == "Not Applicable" for v in verdicts):
        return "Not Applicable"
    applicable = [v for v in verdicts if v != "Not Applicable"]
    if applicable and all(v == "Reported" for v in applicable):
        return "Reported"
    if applicable and all(v == "Not Reported" for v in applicable):
        return "Not Reported"
    return "Partly Reported"


def render_check_manually_alert(items: List[Dict]) -> None:
    """Render a prominent alert box listing items flagged for manual verification."""
    flagged = [it for it in items if it.get("final_verdict") == "Check Manually"]
    if not flagged:
        st.success(
            "No items triggered `Check Manually` — every verified quote and deterministic check aligned."
        )
        return

    lines = [
        f"**{len(flagged)} item(s) require human review (`Check Manually`)** "
        "because the LLM Judge and deterministic Python Verifier disagreed or a quote could not be verified:"
    ]
    for it in flagged:
        pg = f"p.{it['page_number']}" if it.get("page_number") else "page unknown"
        lines.append(
            f"- **Item {it['item_id']} ({it['topic']})** [{pg}]: {it.get('verifier_reason', '')}"
        )
    st.info("\n".join(lines), icon="🔵")


def _render_single_subitem(item: Dict, show_sub_header: bool) -> None:
    """Render the audit details for one PRISMA item or sub-item."""
    verdict = item["final_verdict"]
    judge_verdict = item.get("judge_verdict", verdict)

    if show_sub_header:
        st.markdown(
            f"**Sub-item {item['item_id']} — {item['topic']}** &nbsp; {badge_html(verdict)}",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(badge_html(verdict), unsafe_allow_html=True)

    st.caption(f"**PRISMA 2020 Requirement:** {item['requirement']}")

    col_meta1, col_meta2, col_meta3 = st.columns(3)
    col_meta1.markdown(f"**Method:** `{item.get('check_method', 'llm_plus_verifier')}`")
    col_meta2.markdown(f"**Judge Verdict:** `{judge_verdict}`")
    page_label = f"Page {item['page_number']}" if item.get("page_number") else "N/A"
    col_meta3.markdown(f"**Location:** `{page_label}`")

    quote = (item.get("evidence_quote") or "").strip()
    if quote:
        verified_tag = "Verified in PDF" if item.get("quote_verified_in_pdf") else "Unverified Quote"
        st.markdown(f"**Evidence Quote ({verified_tag}):**")
        st.code(quote, language=None)
    else:
        st.markdown("**Evidence Quote:** _None extracted_")

    missing = item.get("missing_details") or []
    if missing:
        st.warning(f"**Missing / Incomplete Details:** {', '.join(missing)}")

    vague = item.get("vague_phrases_found") or []
    if vague:
        st.warning(f"**Vague Wording Detected:** {', '.join(vague)}")

    if item.get("verifier_reason"):
        st.markdown(f"**Verifier Notes:** {item['verifier_reason']}")


def render_prisma_item_group(item_number: int, sub_items: List[Dict]) -> None:
    """Render one expandable PRISMA item (1..27), nesting sub-items when present."""
    group_verdict = (
        sub_items[0]["final_verdict"]
        if len(sub_items) == 1
        else aggregate_group_verdict(sub_items)
    )
    icon = VERDICT_STYLES.get(group_verdict, VERDICT_STYLES["Not Applicable"])["icon"]
    base_topic = sub_items[0]["topic"].split(" (")[0]
    section = sub_items[0]["section"]
    sub_count_label = f" ({len(sub_items)} sub-items)" if len(sub_items) > 1 else ""

    header = (
        f"{icon} Item {item_number}: {base_topic}{sub_count_label} "
        f"— [{section}] — {group_verdict}"
    )
    expanded_default = group_verdict in ("Check Manually", "Partly Reported")

    with st.expander(header, expanded=expanded_default):
        for idx, sub in enumerate(sub_items):
            if idx > 0:
                st.divider()
            _render_single_subitem(sub, show_sub_header=len(sub_items) > 1)
