"""Small static-HTML UI helpers with strict escaping and single-site CSS injection."""

import html
from pathlib import Path

import streamlit as st

_STYLE_PATH = Path(__file__).resolve().parent / "style.css"

_DOT_CLASS_BY_KEY = {
    "DMART": "dm-dot-dmart",
    "NYKAA": "dm-dot-nykaa",
    "TRENT": "dm-dot-trent",
}

_STATE_META = {
    "ok": ("dm-pill-ok", "&#10003;", "Answered with sources"),
    "refused": ("dm-pill-refused", "&#9432;", "No answer found in the passages I retrieved"),
    "uncited": ("dm-pill-uncited", "&#9888;", "No citation: check this answer"),
    "error": ("dm-pill-error", "&#10005;", "Error"),
}


def inject_css() -> None:
    """Inject static app/style.css into the Streamlit page once per render."""
    css = _STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_ui_card(
    kind: str,
    *,
    title: str = "",
    body: str = "",
    state: str = "ok",
    badges: list[tuple[str, str]] | None = None,
    cite_num: int | None = None,
    company_key: str = "",
) -> None:
    """Render safe UI chrome cards/pills, escaping every dynamic value with html.escape."""
    safe_title = html.escape(title)
    safe_body = html.escape(body)

    if kind == "hero":
        chips_html = ""
        for dot_key, label in badges or []:
            dot_cls = _DOT_CLASS_BY_KEY.get(dot_key, "")
            dot_span = f'<span class="dm-dot {dot_cls}" aria-hidden="true"></span>' if dot_cls else ""
            chips_html += f'<span class="dm-chip">{dot_span}{html.escape(label)}</span>'
        markup = (
            '<div class="dm-hero dm-card">'
            f'<h1 class="dm-hero-title"><span class="dm-wordmark">{safe_title}</span></h1>'
            f'<p class="dm-hero-tagline">{safe_body}</p>'
            f'<div class="dm-badge-row">{chips_html}</div>'
            "</div>"
        )
    elif kind == "pill":
        cls, symbol, default_label = _STATE_META.get(state, _STATE_META["ok"])
        label = safe_title or default_label
        markup = (
            f'<div class="dm-pill {cls}" role="status">'
            f'<span aria-hidden="true">{symbol}</span>'
            f"<span>{label}</span>"
            "</div>"
        )
    elif kind == "citation_badge":
        dot_cls = _DOT_CLASS_BY_KEY.get(company_key, "dm-dot-default")
        num_text = html.escape(f"[{cite_num}]" if cite_num is not None else "[?]")
        markup = (
            '<span class="dm-cite-badge">'
            f'<span class="dm-dot {dot_cls}" aria-hidden="true"></span>'
            f"<span>{num_text}</span>"
            f"<span>{safe_title}</span>"
            "</span>"
        )
    elif kind == "info_card":
        markup = (
            '<div class="dm-info-card dm-card">'
            f'<div class="dm-info-card-title">{safe_title}</div>'
            f'<p class="dm-info-card-muted">{safe_body}</p>'
            "</div>"
        )
    elif kind == "dashed_card":
        markup = f'<div class="dm-dashed-card dm-card">{safe_title}</div>'
    else:
        markup = f'<div class="dm-info-card dm-card">{safe_title}</div>'

    st.markdown(markup, unsafe_allow_html=True)
