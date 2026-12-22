"""Design, dual-theme WCAG contrast, static XSS safety, and AppTest layout tests."""

import ast
import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from docmind import config, embeddings, pipeline, retrieval, status, ui_helpers


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return tuple(int(cleaned[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _blend(fg: tuple[int, int, int], bg: tuple[int, int, int], alpha: float) -> tuple[float, float, float]:
    return tuple(alpha * f + (1.0 - alpha) * b for f, b in zip(fg, bg))  # type: ignore[return-value]


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    def _channel(c: float) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = (_channel(x) for x in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(rgb1: tuple[float, float, float], rgb2: tuple[float, float, float]) -> float:
    l1 = _relative_luminance(rgb1)
    l2 = _relative_luminance(rgb2)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def _setup_fake_index(index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "index.faiss").write_bytes(b"fake")
    (index_dir / "chunks.json").write_text(
        json.dumps(
            [
                {
                    "doc": "DMART Annual Report 2026.pdf",
                    "page": 5,
                    "chunk_id": "DMART::p5::c0",
                    "text": "DMart operated 500 stores.",
                }
            ]
        ),
        encoding="utf-8",
    )
    (index_dir / "meta.json").write_text(
        json.dumps(
            {
                "embedding_model": config.EMBEDDING_MODEL,
                "chunk_count": 1,
                "created_at": "2026-12-20T10:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )


def test_wcag_palette_contrast_ratios_for_both_themes() -> None:
    for theme_name in ("dark", "light"):
        p = ui_helpers.PALETTES[theme_name]
        bg = _hex_to_rgb(p["background"])
        surface = _hex_to_rgb(p["surface"])

        text_checks = [
            ("text on background", _hex_to_rgb(p["text"]), bg, 4.5, "text"),
            ("text on surface", _hex_to_rgb(p["text"]), surface, 4.5, "text"),
            ("muted on background", _hex_to_rgb(p["muted"]), bg, 4.5, "text"),
            ("muted on surface", _hex_to_rgb(p["muted"]), surface, 4.5, "text"),
        ]

        pill_text_keys = ("accent_end", "success", "info", "warning", "error")
        pill_and_decorative_checks = []
        for key in pill_text_keys:
            fg = _hex_to_rgb(p[key])
            tinted_bg = _blend(fg, surface, 0.12)
            pill_and_decorative_checks.append((f"{key} on 12% tint", fg, tinted_bg, 4.5, "text"))

        accent_fg = _hex_to_rgb(p["accent_start"])
        pill_and_decorative_checks.append(
            ("accent_start on 12% tint", accent_fg, _blend(accent_fg, surface, 0.12), 3.0, "decorative")
        )
        for company_key in ("dmart", "nykaa", "trent"):
            pill_and_decorative_checks.append(
                (f"{company_key} dot on surface", _hex_to_rgb(p[company_key]), surface, 3.0, "decorative")
            )

        rows = text_checks + pill_and_decorative_checks
        print(f"\nWCAG Palette Contrast Table ({theme_name}):")
        for label, fg, bg_rgb, threshold, role in rows:
            ratio = _contrast_ratio(fg, bg_rgb)
            print(f"  {label:<26} [{role:<10}]: {ratio:5.2f}:1 (min {threshold:.1f}:1)")
            assert ratio >= threshold, f"{theme_name} {label} ({role}) contrast {ratio:.2f} < {threshold}"


def test_style_css_has_no_external_urls_and_single_theme_token() -> None:
    css_path = config.PROJECT_ROOT / "app" / "style.css"
    css = css_path.read_text(encoding="utf-8")
    lowered = css.lower()

    assert "@import" not in lowered
    assert "http" not in lowered
    assert "url(" not in lowered
    assert css.count("/*THEME_VARS*/") == 1


def test_static_scan_unsafe_allow_html_confined_and_escaped() -> None:
    targets = sorted((config.PROJECT_ROOT / "app").glob("*.py")) + [
        config.PROJECT_ROOT / "src" / "docmind" / "ui_helpers.py"
    ]
    allowed_functions = {"inject_css", "render_loading_skeleton", "render_ui_card"}
    seen_functions: set[str] = set()

    for file_path in targets:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))

        func_by_line: dict[int, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for line_no in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    func_by_line[line_no] = node

        for line_no, line in enumerate(source.splitlines(), start=1):
            if "unsafe_allow_html" not in line:
                continue
            owner = func_by_line.get(line_no)
            assert owner is not None, f"unsafe_allow_html outside function at {file_path}:{line_no}"
            assert owner.name in allowed_functions, (
                f"unsafe_allow_html found in disallowed function {owner.name} at {file_path}:{line_no}"
            )
            seen_functions.add(owner.name)
            if owner.name == "render_ui_card":
                fn_src = ast.get_source_segment(source, owner) or ""
                assert "html.escape" in fn_src
            if owner.name == "render_loading_skeleton":
                assert len(owner.args.args) == 0 and len(owner.args.kwonlyargs) == 0

    assert seen_functions <= allowed_functions
    assert {"inject_css", "render_loading_skeleton", "render_ui_card"} == seen_functions


def test_ui_helpers_sanitize_citation_process_strip_and_library_summary(
    tmp_path: Path,
) -> None:
    dirty = (
        "Total <b>500</b> stores [1] ![x](https://evil.example/a.png?d=secret) "
        "and [link](https://evil.example)"
    )
    sanitized = ui_helpers.sanitize_answer(dirty)
    assert sanitized == "Total &lt;b&gt;500&lt;/b&gt; stores [1]  and link"
    assert "evil.example" not in sanitized
    assert "[1]" in sanitized

    fake_result = {
        "refused": False,
        "uncited": False,
        "retrieved": [
            {"chunk_id": "DMART::p5::c0"},
            {"chunk_id": "NYKAA::p10::c1"},
            {"chunk_id": "TRENT::p127::c4"},
        ],
        "latency_ms": {"retrieval": 50.0, "llm": 910.0, "total": 960.0},
    }
    assert ui_helpers.citation_numbers(fake_result) == {
        "DMART::p5::c0": 1,
        "NYKAA::p10::c1": 2,
        "TRENT::p127::c4": 3,
    }
    assert ui_helpers.format_process_steps(fake_result) == [
        "1 Searched all reports (0.05 s)",
        "2 Picked the top 3 passages",
        "3 Wrote an answer with citations (0.91 s)",
    ]

    fake_index = tmp_path / "idx"
    fake_index.mkdir()
    (fake_index / "chunks.json").write_text(
        json.dumps(
            [
                {"doc": "DMART Annual Report 2026.pdf", "page": 5, "chunk_id": "d1", "text": "a"},
                {"doc": "DMART Annual Report 2026.pdf", "page": 5, "chunk_id": "d2", "text": "b"},
                {"doc": "DMART Annual Report 2026.pdf", "page": 8, "chunk_id": "d3", "text": "c"},
                {"doc": "TRENT Annual Report 2026.pdf", "page": 127, "chunk_id": "t1", "text": "d"},
            ]
        ),
        encoding="utf-8",
    )
    lib = status.library_summary(fake_index)
    assert lib == [
        {
            "doc": "DMART Annual Report 2026.pdf",
            "name": "DMART Annual Report 2026",
            "company": "DMart (Avenue Supermarts)",
            "company_key": "DMART",
            "n_pages": 2,
            "n_chunks": 3,
        },
        {
            "doc": "TRENT Annual Report 2026.pdf",
            "name": "TRENT Annual Report 2026",
            "company": "Trent",
            "company_key": "TRENT",
            "n_pages": 1,
            "n_chunks": 1,
        },
    ]
    assert status.library_summary(tmp_path / "missing") == []


def test_theme_switch_dark_to_light_and_back_preserves_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir = tmp_path / "index"
    _setup_fake_index(index_dir)
    monkeypatch.setattr(config, "INDEX_DIR", index_dir)
    monkeypatch.setattr(config, "LLM_API_KEY", "FAKE-KEY-123")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    monkeypatch.setattr(retrieval, "get_search_fn", lambda mode=None: (lambda q, k=5: []))
    monkeypatch.setattr(embeddings, "embed_query", lambda text: [[0.0, 0.0, 0.0, 0.0]])
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda q, k=5: {
            "question": q,
            "answer": "DMart operated 500 stores [1].",
            "refused": False,
            "uncited": False,
            "sources": [
                {
                    "doc": "DMART Annual Report 2026.pdf",
                    "page": 5,
                    "chunk_id": "DMART::p5::c0",
                    "score": 0.9,
                    "rank": 1,
                    "text": "DMart operated 500 stores.",
                }
            ],
            "retrieved": [
                {
                    "doc": "DMART Annual Report 2026.pdf",
                    "page": 5,
                    "chunk_id": "DMART::p5::c0",
                    "score": 0.9,
                    "rank": 1,
                    "text": "DMart operated 500 stores.",
                }
            ],
            "retrieved_chunk_ids": ["DMART::p5::c0"],
            "retrieval_mode": "hybrid",
            "latency_ms": {"retrieval": 40.0, "llm": 120.0, "total": 160.0},
        },
    )

    st.cache_resource.clear()
    st.cache_data.clear()
    app_path = config.PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=10)
    assert not at.exception
    assert ui_helpers.PALETTES["dark"]["background"] in at.markdown[0].value

    at.chat_input[0].set_value("How many stores does DMart operate?").run(timeout=10)
    assert not at.exception
    assert len(at.session_state["history"]) == 1

    # Switch to Light mode: CSS switches to #F6F7FB and conversation history stays intact.
    at.segmented_control(key="theme").set_value("Light").run(timeout=10)
    assert not at.exception
    assert len(at.session_state["history"]) == 1
    assert ui_helpers.PALETTES["light"]["background"] in at.markdown[0].value
    assert any("DMart operated 500 stores [1]." in str(m.value) for m in at.markdown)

    # Switch back to Dark mode: #0B0F1A restored and history still intact.
    at.segmented_control(key="theme").set_value("Dark").run(timeout=10)
    assert not at.exception
    assert len(at.session_state["history"]) == 1
    assert ui_helpers.PALETTES["dark"]["background"] in at.markdown[0].value
    assert any("DMart operated 500 stores [1]." in str(m.value) for m in at.markdown)


@pytest.mark.parametrize("theme_choice", ["Dark", "Light"])
def test_app_xss_sanitization_citation_match_sample_click_and_validation(
    theme_choice: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index_dir = tmp_path / "index"
    _setup_fake_index(index_dir)
    monkeypatch.setattr(config, "INDEX_DIR", index_dir)
    monkeypatch.setattr(config, "LLM_API_KEY", "FAKE-KEY-123")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    monkeypatch.setattr(retrieval, "get_search_fn", lambda mode=None: (lambda q, k=5: []))
    monkeypatch.setattr(embeddings, "embed_query", lambda text: [[0.0, 0.0, 0.0, 0.0]])

    xss_chunk = {
        "doc": "DMART Annual Report 2026.pdf",
        "page": 5,
        "chunk_id": "DMART::p5::c0",
        "score": 0.9,
        "rank": 1,
        "text": "<script>alert(1)</script><img src=x onerror=alert(1)>",
    }
    calls: list[str] = []

    def fake_answer(question: str, k: int = 5) -> dict:
        calls.append(question)
        return {
            "question": question,
            "answer": (
                "Total <b>500</b> stores [1] "
                "![x](https://evil.example/a.png?d=secret) and [link](https://evil.example)"
            ),
            "refused": False,
            "uncited": False,
            "sources": [xss_chunk],
            "retrieved": [xss_chunk],
            "retrieved_chunk_ids": ["DMART::p5::c0"],
            "retrieval_mode": "hybrid",
            "latency_ms": {"retrieval": 50.0, "llm": 910.0, "total": 960.0},
        }

    monkeypatch.setattr(pipeline, "answer_question", fake_answer)

    st.cache_resource.clear()
    st.cache_data.clear()
    app_path = config.PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=10)
    assert not at.exception

    if theme_choice == "Light":
        at.segmented_control(key="theme").set_value("Light").run(timeout=10)
        assert not at.exception

    # 1. Sample-question click runs the normal flow.
    at.button(key="sample_0").click().run(timeout=10)
    assert not at.exception
    assert calls == [ui_helpers.SAMPLE_QUESTIONS[0]]

    md_values = [str(m.value) for m in at.markdown]
    text_values = [str(t.value) for t in at.text]
    caption_values = [str(c.value) for c in at.caption]
    assert any("Total &lt;b&gt;500&lt;/b&gt; stores [1]" in m for m in md_values)
    assert any("Show passage" in exp.label for exp in at.expander)
    assert any("DMART Annual Report 2026.pdf, PDF page 5" in c for c in caption_values)

    # Chunk script/img payload appears ONLY as plain text (st.text), never in markdown/HTML.
    assert any("<script>alert(1)</script><img src=x onerror=alert(1)>" in t for t in text_values)
    assert all("<script>alert(1)</script>" not in m for m in md_values)

    # Process strip renders from real metrics.
    assert any("1 Searched all reports (0.05 s)" in m for m in md_values)
    assert any("2 Picked the top 1 passage" in m for m in md_values)

    # No rendered element contains evil.example, stray "[?]", or the fake API key.
    all_rendered = " ".join(
        md_values
        + text_values
        + caption_values
        + [str(m.value) for m in at.sidebar.markdown]
        + [str(t.value) for t in at.sidebar.text]
        + [exp.label for exp in at.expander]
    )
    assert "evil.example" not in all_rendered
    assert "FAKE-KEY-123" not in all_rendered
    assert "[?]" not in all_rendered

    # Citation badge number matches [1] in the answer.
    assert any("dm-cite-badge" in m and "[1]" in m for m in md_values)

    # 2. Short 2-character question triggers validation warning without calling the pipeline.
    at.chat_input[0].set_value("hi").run(timeout=10)
    assert len(calls) == 1
    assert any("between 3 and" in w.value for w in at.warning)
