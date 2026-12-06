"""Reusable SaaS UI components for GuideLens PRISMA 2020 dashboards."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st


STYLES_PATH = Path(__file__).resolve().parent.parent / "styles.css"

VERDICT_META: Dict[str, Dict[str, str]] = {
    "Reported": {
        "css": "gl-pill-reported",
        "accent": "#16a34a",
        "icon": "🟢",
        "label": "Reported",
    },
    "Partly Reported": {
        "css": "gl-pill-partly",
        "accent": "#d97706",
        "icon": "🟡",
        "label": "Partly Reported",
    },
    "Not Reported": {
        "css": "gl-pill-not",
        "accent": "#dc2626",
        "icon": "🔴",
        "label": "Not Reported",
    },
    "Check Manually": {
        "css": "gl-pill-manual",
        "accent": "#2563eb",
        "icon": "🔵",
        "label": "Check Manually",
    },
    "Not Applicable": {
        "css": "gl-pill-na",
        "accent": "#64748b",
        "icon": "⚪",
        "label": "Not Applicable",
    },
}


def inject_styles() -> None:
    """Inject the shared GuideLens stylesheet once per page render."""
    if STYLES_PATH.exists():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_metric_card(
    label: str,
    value: str | int,
    accent: str = "#2563eb",
    subtext: Optional[str] = None,
) -> None:
    """Render a clean bordered SaaS KPI card with a subtle drop shadow."""
    sub_html = f'<div class="gl-kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="gl-kpi-card" style="--accent: {accent};">
            <div class="gl-kpi-label">{html.escape(label)}</div>
            <div class="gl-kpi-value">{html.escape(str(value))}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge_html(verdict: str) -> str:
    """Return a crisp color-coded pill badge HTML span."""
    meta = VERDICT_META.get(verdict, VERDICT_META["Not Applicable"])
    safe_label = html.escape(verdict)
    return f'<span class="gl-pill {meta["css"]}">{meta["icon"]} {safe_label}</span>'


def aggregate_group_verdict(sub_items: List[Dict]) -> str:
    """Compute an overall status verdict for a multi-sub-item PRISMA item."""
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


def render_check_manually_banner(items: List[Dict]) -> None:
    """Render a compact collapsible Check Manually banner showing count + item IDs."""
    flagged = [it for it in items if it.get("final_verdict") == "Check Manually"]
    if not flagged:
        st.markdown(
            '<div style="margin:0.25rem 0 0.65rem 0;">'
            '<span class="gl-pill gl-pill-reported">🟢 0 items flagged for Check Manually</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        return

    ids_preview = ", ".join(it["item_id"] for it in flagged[:10])
    if len(flagged) > 10:
        ids_preview += f" (+{len(flagged) - 10} more)"

    with st.expander(
        f"🔵 {len(flagged)} item(s) flagged for Check Manually · Items: {ids_preview}",
        expanded=False,
    ):
        for it in flagged:
            pg = f"p.{it['page_number']}" if it.get("page_number") else "page n/a"
            reason = it.get("verifier_reason") or "Requires manual verification."
            st.markdown(
                f"- **Item {it['item_id']} ({it['topic']})** · `{pg}` — {reason}"
            )


def _render_subitem_body(item: Dict, show_sub_header: bool) -> None:
    """Render clean, decluttered details: Quote callout, Missing tags, Requirement."""
    verdict = item["final_verdict"]
    page_num = item.get("page_number")
    page_txt = f"Page {page_num}" if page_num else "Page N/A"

    if show_sub_header:
        st.markdown(
            f"**{item['item_id']} · {html.escape(item['topic'])}** &nbsp; "
            f"{badge_html(verdict)} &nbsp; "
            f'<span style="color:#64748b;font-size:0.8rem;">{page_txt}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"{badge_html(verdict)} &nbsp; "
            f'<span style="color:#64748b;font-size:0.8rem;">{page_txt}</span>',
            unsafe_allow_html=True,
        )

    # (a) Evidence Quote in a styled callout box
    quote = (item.get("evidence_quote") or "").strip()
    st.markdown('<div class="gl-section-kicker">Evidence Quote</div>', unsafe_allow_html=True)
    if quote:
        st.markdown(
            f'<div class="gl-quote-box">{html.escape(quote)}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="gl-quote-empty">No verbatim evidence quote found in document.</div>',
            unsafe_allow_html=True,
        )

    # (b) Missing Details as compact tags
    missing = list(item.get("missing_details") or [])
    vague = list(item.get("vague_phrases_found") or [])
    tags = missing + [f"vague: {v}" for v in vague]
    if tags:
        st.markdown('<div class="gl-section-kicker">Missing Details</div>', unsafe_allow_html=True)
        tags_html = "".join(f'<span class="gl-tag">{html.escape(str(t))}</span>' for t in tags)
        st.markdown(f'<div class="gl-tag-wrap">{tags_html}</div>', unsafe_allow_html=True)

    # (c) PRISMA Requirement summary
    st.markdown('<div class="gl-section-kicker">PRISMA Requirement</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="gl-req-box">{html.escape(item["requirement"])}</div>',
        unsafe_allow_html=True,
    )


def render_prisma_item_group(item_number: int, sub_items: List[Dict]) -> None:
    """Render one PRISMA item (1..27) collapsed by default with a 1-line summary label."""
    group_verdict = (
        sub_items[0]["final_verdict"]
        if len(sub_items) == 1
        else aggregate_group_verdict(sub_items)
    )
    meta = VERDICT_META.get(group_verdict, VERDICT_META["Not Applicable"])
    base_topic = sub_items[0]["topic"].split(" (")[0]

    pages = sorted({int(it["page_number"]) for it in sub_items if it.get("page_number")})
    if not pages:
        page_label = "—"
    elif len(pages) == 1:
        page_label = f"p.{pages[0]}"
    else:
        page_label = f"pp.{pages[0]}–{pages[-1]}"

    id_label = sub_items[0]["item_id"] if len(sub_items) == 1 else f"Item {item_number}"
    if len(sub_items) == 1:
        label = f"Item {id_label} · {base_topic} · {meta['icon']} {group_verdict} · {page_label}"
    else:
        label = (
            f"{id_label} ({len(sub_items)} sub-items) · {base_topic} · "
            f"{meta['icon']} {group_verdict} · {page_label}"
        )

    with st.expander(label, expanded=False):
        for idx, sub in enumerate(sub_items):
            if idx > 0:
                st.markdown(
                    '<hr style="margin:0.75rem 0;border:none;border-top:1px solid #e2e8f0;">',
                    unsafe_allow_html=True,
                )
            _render_subitem_body(sub, show_sub_header=len(sub_items) > 1)
