"""Design, WCAG contrast, static XSS safety, and AppTest interaction tests."""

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


def test_wcag_palette_contrast_ratios() -> None:
    p = ui_helpers.PALETTE
    bg = _hex_to_rgb(p["background"])
    surface = _hex_to_rgb(p["surface"])

    text_checks = [
        ("text on background", _hex_to_rgb(p["text"]), bg, 4.5),
        ("text on surface", _hex_to_rgb(p["text"]), surface, 4.5),
        ("muted on background", _hex_to_rgb(p["muted"]), bg, 4.5),
        ("muted on surface", _hex_to_rgb(p["muted"]), surface, 4.5),
    ]

    accent_and_state_checks = []
    for key in ("accent_start", "accent_end", "success", "info", "warning", "error"):
        fg = _hex_to_rgb(p[key])
        tinted_bg = _blend(fg, surface, 0.12)
        accent_and_state_checks.append((f"{key} on 12% tint", fg, tinted_bg, 3.0))

    rows = text_checks + accent_and_state_checks
    print("\nWCAG Palette Contrast Table:")
    for label, fg, bg_rgb, threshold in rows:
        ratio = _contrast_ratio(fg, bg_rgb)
        print(f"  {label:<24}: {ratio:5.2f}:1 (min {threshold:.1f}:1)")
        assert ratio >= threshold, f"{label} contrast {ratio:.2f} < {threshold}"


def test_style_css_has_no_external_urls_or_imports() -> None:
    css_path = config.PROJECT_ROOT / "app" / "style.css"
    css = css_path.read_text(encoding="utf-8")
    lowered = css.lower()

    assert "@import" not in lowered
    assert "http" not in lowered
    assert "url(" not in lowered


def test_static_scan_unsafe_allow_html_confined_and_escaped() -> None:
    targets = sorted((config.PROJECT_ROOT / "app").glob("*.py")) + [
        config.PROJECT_ROOT / "src" / "docmind" / "ui_helpers.py"
    ]
    allowed_functions = {"inject_css", "render_ui_card"}
    seen_functions: set[str] = set()

    for file_path in targets:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))

        # Check every occurrence inside AST function nodes, and reject module-level occurrences.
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

    assert seen_functions <= allowed_functions
    assert "render_ui_card" in seen_functions


def test_ui_helpers_sanitize_answer_citation_numbers_and_library_summary(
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
        "retrieved": [
            {"chunk_id": "DMART::p5::c0"},
            {"chunk_id": "NYKAA::p10::c1"},
            {"chunk_id": "TRENT::p127::c4"},
        ]
    }
    assert ui_helpers.citation_numbers(fake_result) == {
        "DMART::p5::c0": 1,
        "NYKAA::p10::c1": 2,
        "TRENT::p127::c4": 3,
    }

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


def test_app_xss_sanitization_citation_match_sample_click_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
            "latency_ms": {"retrieval": 10.0, "llm": 100.0, "total": 110.0},
        }

    monkeypatch.setattr(pipeline, "answer_question", fake_answer)

    st.cache_resource.clear()
    st.cache_data.clear()
    app_path = config.PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=10)
    assert not at.exception

    # 1. Sample-question click runs the normal flow.
    at.button(key="sample_0").click().run(timeout=10)
    assert not at.exception
    assert calls == [ui_helpers.SAMPLE_QUESTIONS[0]]

    # Answer rendered with escaped HTML, intact [1], and stripped evil.example links/images.
    md_values = [str(m.value) for m in at.markdown]
    text_values = [str(t.value) for t in at.text]
    assert any("Total &lt;b&gt;500&lt;/b&gt; stores [1]" in m for m in md_values)
    assert any("DMART Annual Report 2026.pdf, PDF page 5" in exp.label for exp in at.expander)

    # Chunk script/img payload appears ONLY as plain text (st.text), never in markdown/HTML.
    assert any("<script>alert(1)</script><img src=x onerror=alert(1)>" in t for t in text_values)
    assert all("<script>alert(1)</script>" not in m for m in md_values)

    # No rendered element contains evil.example or the fake API key.
    all_rendered = " ".join(
        md_values
        + text_values
        + [str(c.value) for c in at.caption]
        + [str(m.value) for m in at.sidebar.markdown]
        + [str(t.value) for t in at.sidebar.text]
        + [exp.label for exp in at.expander]
    )
    assert "evil.example" not in all_rendered
    assert "FAKE-KEY-123" not in all_rendered

    # Citation badge number matches [1] in the answer.
    assert any("dm-cite-badge" in m and "[1]" in m for m in md_values)

    # 2. Short 2-character question triggers validation warning without calling the pipeline.
    at.chat_input[0].set_value("hi").run(timeout=10)
    assert len(calls) == 1
    assert any("between 3 and" in w.value for w in at.warning)
