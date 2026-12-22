"""Small static-HTML UI helpers with strict escaping, theme CSS vars, and skeleton loader."""

import html
from pathlib import Path

import streamlit as st

from docmind import ui_helpers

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


def _theme_vars_block(theme: str) -> str:
    """Build the :root CSS variables block from ui_helpers.PALETTES[theme] only."""
    mode = theme.lower() if theme.lower() in ui_helpers.PALETTES else "dark"
    p = ui_helpers.PALETTES[mode]
    is_light = mode == "light"
    return (
        ":root {\n"
        f"  --bg: {p['background']};\n"
        f"  --surface: {p['surface']};\n"
        f"  --surface-2: {p['surface_2']};\n"
        f"  --border: {p['border']};\n"
        f"  --border-strong: {p.get('border_strong', p['border'])};\n"
        f"  --text: {p['text']};\n"
        f"  --muted: {p['muted']};\n"
        f"  --accent-start: {p['accent_start']};\n"
        f"  --accent-end: {p['accent_end']};\n"
        f"  --success: {p['success']};\n"
        f"  --info: {p['info']};\n"
        f"  --warning: {p['warning']};\n"
        f"  --error: {p['error']};\n"
        f"  --dot-dmart: {p['dmart']};\n"
        f"  --dot-nykaa: {p['nykaa']};\n"
        f"  --dot-trent: {p['trent']};\n"
        f"  --avatar-bg: {'#E5E9F2' if is_light else '#1E293B'};\n"
        f"  --avatar-fg: {'#141A2E' if is_light else '#FFFFFF'};\n"
        f"  --expander-bg: {'#f1f5f9' if is_light else p['surface_2']};\n"
        f"  --expander-hover-bg: {'#e2e8f0' if is_light else p['surface']};\n"
        f"  --expander-border: {'#cbd5e1' if is_light else p.get('border_strong', p['border'])};\n"
        f"  --expander-text: {'#0f172a' if is_light else p['text']};\n"
        f"  --sample-card-bg: {'#ffffff' if is_light else p['surface']};\n"
        f"  --sample-card-border: {'#e2e8f0' if is_light else p.get('border_strong', p['border'])};\n"
        f"  --sample-label-text: {'#475569' if is_light else p['muted']};\n"
        f"  --sample-question-text: {'#1e293b' if is_light else p['text']};\n"
        f"  --chip-border: {'#cbd5e1' if is_light else p['border']};\n"
        f"  --chip-text: {'#1e293b' if is_light else p['text']};\n"
        f"  --input-border: {'#cbd5e1' if is_light else p.get('border_strong', p['border'])};\n"
        f"  --input-text: {'#1e293b' if is_light else p['text']};\n"
        f"  --grid-line: {'rgba(20, 26, 46, 0.045)' if is_light else 'rgba(232, 236, 246, 0.035)'};\n"
        f"  --glow-indigo: {'rgba(79, 70, 229, 0.08)' if is_light else 'rgba(99, 102, 241, 0.14)'};\n"
        f"  --glow-cyan: {'rgba(14, 116, 144, 0.06)' if is_light else 'rgba(34, 211, 238, 0.10)'};\n"
        f"  --hero-start: {'rgba(79, 70, 229, 0.08)' if is_light else 'rgba(99, 102, 241, 0.14)'};\n"
        f"  --hero-end: {'rgba(14, 116, 144, 0.05)' if is_light else 'rgba(34, 211, 238, 0.08)'};\n"
        f"  --card-shadow: {'rgba(20, 26, 46, 0.08)' if is_light else 'rgba(0, 0, 0, 0.28)'};\n"
        f"  --card-shadow-css: {'0 1px 2px rgba(20, 26, 46, 0.08)' if is_light else '0 6px 20px rgba(0, 0, 0, 0.28)'};\n"
        f"  --tint-accent: {'rgba(79, 70, 229, 0.12)' if is_light else 'rgba(99, 102, 241, 0.16)'};\n"
        f"  --tint-success: {'rgba(4, 120, 87, 0.12)' if is_light else 'rgba(52, 211, 153, 0.12)'};\n"
        f"  --tint-info: {'rgba(29, 78, 216, 0.12)' if is_light else 'rgba(96, 165, 250, 0.12)'};\n"
        f"  --tint-warning: {'rgba(146, 64, 14, 0.12)' if is_light else 'rgba(251, 191, 36, 0.12)'};\n"
        f"  --tint-error: {'rgba(185, 28, 28, 0.12)' if is_light else 'rgba(248, 113, 113, 0.12)'};\n"
        "}"
    )


def inject_css(theme: str = "dark") -> None:
    """Inject static app/style.css with theme CSS variables once per render."""
    template = _STYLE_PATH.read_text(encoding="utf-8")
    css = template.replace("/*THEME_VARS*/", _theme_vars_block(theme), 1)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_loading_skeleton() -> None:
    """Render a static CSS-animated loading skeleton placeholder (no user text)."""
    st.markdown(
        '<div class="dm-skeleton-card" aria-hidden="true">'
        '<div class="dm-skeleton-bar short"></div>'
        '<div class="dm-skeleton-bar medium"></div>'
        '<div class="dm-skeleton-bar long"></div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_ui_card(
    kind: str,
    *,
    title: str = "",
    body: str = "",
    state: str = "ok",
    badges: list[tuple[str, str]] | None = None,
    steps: list[str] | None = None,
    cite_num: int | None = None,
    company_key: str = "",
    share_pct: int = 0,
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
        num_span = (
            f"<span>{html.escape(f'[{cite_num}]')}</span>"
            if cite_num is not None
            else ""
        )
        markup = (
            '<span class="dm-cite-badge">'
            f'<span class="dm-dot {dot_cls}" aria-hidden="true"></span>'
            f"{num_span}"
            f"<span>{safe_title}</span>"
            "</span>"
        )
    elif kind == "process_strip":
        parts: list[str] = []
        for idx, step in enumerate(steps or []):
            if idx > 0:
                parts.append('<span class="dm-process-arrow" aria-hidden="true">&rarr;</span>')
            parts.append(f'<span class="dm-process-step">{html.escape(step)}</span>')
        markup = f'<div class="dm-process-strip">{"".join(parts)}</div>'
    elif kind == "share_bar":
        dot_cls = _DOT_CLASS_BY_KEY.get(company_key, "dm-dot-default")
        clamped = max(0, min(100, int(share_pct)))
        width_str = html.escape(f"{clamped}%")
        markup = (
            '<div class="dm-share-track">'
            f'<div class="dm-share-fill {dot_cls}" style="width: {width_str};"></div>'
            "</div>"
        )
    elif kind == "library_row":
        dot_cls = _DOT_CLASS_BY_KEY.get(company_key, "dm-dot-default")
        clamped = max(0, min(100, int(share_pct)))
        width_str = html.escape(f"{clamped}%")
        markup = (
            '<div class="dm-lib-row dm-card">'
            '<div class="dm-lib-head">'
            f'<span class="dm-dot {dot_cls}" aria-hidden="true"></span>'
            f'<span class="dm-lib-name">{safe_title}</span>'
            "</div>"
            f'<div class="dm-lib-meta">{safe_body}</div>'
            '<div class="dm-share-track">'
            f'<div class="dm-share-fill {dot_cls}" style="width: {width_str};"></div>'
            "</div>"
            "</div>"
        )
    elif kind == "status_chips":
        chips_html = "".join(
            f'<span class="dm-chip">{html.escape(label)}</span>'
            for _, label in badges or []
        )
        markup = f'<div class="dm-badge-row">{chips_html}</div>'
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
