"""Multi-turn AppTest regression tests reproducing Streamlit rerun crashes."""

import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from docmind import config, embeddings, generate, pipeline, retrieval, ui_helpers


def _setup_fake_app_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index_dir = tmp_path / "index"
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
    monkeypatch.setattr(config, "INDEX_DIR", index_dir)
    monkeypatch.setattr(config, "LLM_API_KEY", "FAKE-KEY-123")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    monkeypatch.setattr(retrieval, "get_search_fn", lambda mode=None: (lambda q, k=5: []))
    monkeypatch.setattr(embeddings, "embed_query", lambda text: [[0.0, 0.0, 0.0, 0.0]])


def _make_chunks(count: int, prefix: str = "DMART") -> list[dict]:
    return [
        {
            "doc": f"{prefix} Annual Report 2026.pdf",
            "page": i + 1,
            "chunk_id": f"{prefix}::p{i + 1}::c0",
            "score": 0.9 - i * 0.05,
            "rank": i + 1,
            "text": f"Passage {i + 1} from {prefix}.",
        }
        for i in range(count)
    ]


def _make_result(
    question: str,
    answer: str,
    *,
    refused: bool = False,
    uncited: bool = False,
    n_sources: int = 1,
    n_retrieved: int = 2,
    prefix: str = "DMART",
) -> dict:
    retrieved = _make_chunks(max(n_sources, n_retrieved), prefix=prefix)
    sources = [] if (refused or uncited) else retrieved[:n_sources]
    return {
        "question": question,
        "answer": answer,
        "refused": refused,
        "uncited": uncited,
        "sources": sources,
        "retrieved": retrieved,
        "retrieved_chunk_ids": [c["chunk_id"] for c in retrieved],
        "retrieval_mode": "hybrid",
        "latency_ms": {"retrieval": 10.0, "llm": 50.0, "total": 60.0},
    }


def _new_app() -> AppTest:
    st.cache_resource.clear()
    st.cache_data.clear()
    app_path = config.PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=10)
    assert not at.exception
    return at


def _rendered_all(at: AppTest) -> str:
    return " ".join(
        [str(e.value) for e in at.markdown]
        + [str(e.value) for e in at.info]
        + [str(e.value) for e in at.warning]
        + [str(e.value) for e in at.error]
        + [str(e.value) for e in at.text]
    )


def test_a_two_answered_questions_in_a_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda q, k=5: _make_result(q, f"Answer for: {q} [1].", n_sources=1),
    )
    at = _new_app()

    at.chat_input[0].set_value("First DMart question?").run(timeout=10)
    assert not at.exception
    assert "Answer for: First DMart question? [1]." in _rendered_all(at)

    at.chat_input[0].set_value("Second Trent question?").run(timeout=10)
    assert not at.exception, f"Page exception on 2nd question: {at.exception}"
    assert "Answer for: Second Trent question? [1]." in _rendered_all(at)


def test_b_sample_click_then_typed_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda q, k=5: _make_result(q, f"Reply to: {q} [1].", n_sources=1),
    )
    at = _new_app()

    at.button(key="sample_0").click().run(timeout=10)
    assert not at.exception
    assert "Reply to: How many stores does DMart operate? [1]." in _rendered_all(at)

    at.chat_input[0].set_value("Follow-up typed question?").run(timeout=10)
    assert not at.exception, f"Page exception after sample click: {at.exception}"
    assert "Reply to: Follow-up typed question? [1]." in _rendered_all(at)


def test_c_answered_then_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)

    def fake_pipeline(q: str, k: int = 5) -> dict:
        if "colour" in q:
            return _make_result(q, generate.REFUSAL_TEXT, refused=True, n_sources=0, n_retrieved=2)
        return _make_result(q, "DMart runs 500 stores [1].", n_sources=1)

    monkeypatch.setattr(pipeline, "answer_question", fake_pipeline)
    at = _new_app()

    at.chat_input[0].set_value("How many stores does DMart operate?").run(timeout=10)
    assert not at.exception
    assert "DMart runs 500 stores [1]." in _rendered_all(at)

    at.chat_input[0].set_value("What is the CEO's favourite colour?").run(timeout=10)
    assert not at.exception, f"Page exception on refused follow-up: {at.exception}"
    assert "No answer found in the passages I retrieved" in _rendered_all(at)


def test_d_refused_then_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)

    def fake_pipeline(q: str, k: int = 5) -> dict:
        if "colour" in q:
            return _make_result(q, generate.REFUSAL_TEXT, refused=True, n_sources=0, n_retrieved=2)
        return _make_result(q, "Trent income was 20,075.87 crore [1].", n_sources=1, prefix="TRENT")

    monkeypatch.setattr(pipeline, "answer_question", fake_pipeline)
    at = _new_app()

    at.chat_input[0].set_value("What is the CEO's favourite colour?").run(timeout=10)
    assert not at.exception
    assert "No answer found in the passages I retrieved" in _rendered_all(at)

    at.chat_input[0].set_value("What was Trent income?").run(timeout=10)
    assert not at.exception, f"Page exception after refused question: {at.exception}"
    assert "Trent income was 20,075.87 crore [1]." in _rendered_all(at)


def test_e_varying_source_counts_1_then_3_then_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    counts = iter([1, 3, 5])

    def fake_pipeline(q: str, k: int = 5) -> dict:
        n = next(counts)
        return _make_result(q, f"Cited {n} sources [1].", n_sources=n, n_retrieved=5)

    monkeypatch.setattr(pipeline, "answer_question", fake_pipeline)
    at = _new_app()

    for idx, expected in enumerate(["Cited 1 sources [1].", "Cited 3 sources [1].", "Cited 5 sources [1]."]):
        at.chat_input[0].set_value(f"Question number {idx}?").run(timeout=10)
        assert not at.exception, f"Page exception on source count step {idx}: {at.exception}"
        assert expected in _rendered_all(at)


def test_f_uncited_then_normal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)

    def fake_pipeline(q: str, k: int = 5) -> dict:
        if "first" in q.lower():
            return _make_result(q, "Uncited rough guess.", uncited=True, n_sources=0, n_retrieved=2)
        return _make_result(q, "Normal cited reply [1].", n_sources=1)

    monkeypatch.setattr(pipeline, "answer_question", fake_pipeline)
    at = _new_app()

    at.chat_input[0].set_value("First uncited question?").run(timeout=10)
    assert not at.exception
    assert "Uncited rough guess." in _rendered_all(at)

    at.chat_input[0].set_value("Second normal question?").run(timeout=10)
    assert not at.exception, f"Page exception after uncited answer: {at.exception}"
    assert "Normal cited reply [1]." in _rendered_all(at)


def test_g_quota_error_then_normal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)

    def fake_pipeline(q: str, k: int = 5) -> dict:
        if "quota" in q:
            raise generate.QuotaExceededError("Daily limit exceeded", retry_delay_seconds=60.0, is_daily=True)
        return _make_result(q, "Recovered normal answer [1].", n_sources=1)

    monkeypatch.setattr(pipeline, "answer_question", fake_pipeline)
    at = _new_app()

    at.chat_input[0].set_value("Trigger quota error please?").run(timeout=10)
    assert not at.exception
    assert "quota" in _rendered_all(at).lower()

    at.chat_input[0].set_value("Normal question after error?").run(timeout=10)
    assert not at.exception, f"Page exception after QuotaExceededError: {at.exception}"
    assert "Recovered normal answer [1]." in _rendered_all(at)


def test_h_twelve_questions_in_a_row_history_capped_at_ten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda q, k=5: _make_result(q, f"Ans::{q} [1].", n_sources=1),
    )
    at = _new_app()

    for i in range(1, 13):
        at.chat_input[0].set_value(f"Question {i} about DMart?").run(timeout=10)
        assert not at.exception, f"Page exception on question {i}: {at.exception}"
        assert f"Ans::Question {i} about DMart? [1]." in _rendered_all(at)

    assert len(at.session_state["history"]) == 10
    assert at.session_state["query_count"] == 12


def test_no_stray_question_bracket_in_rendered_markdown_or_html(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda q, k=5: _make_result(q, f"Ans::{q} [1].", n_sources=1),
    )
    at = _new_app()

    # Check initial page (header chips and sidebar report cards) has no "[?]".
    initial_markup = " ".join(
        [str(e.value) for e in at.markdown]
        + [str(e.value) for e in at.sidebar.markdown]
    )
    assert "[?]" not in initial_markup

    # Check after an answered turn as well.
    at.chat_input[0].set_value("How many stores does DMart operate?").run(timeout=10)
    assert not at.exception
    post_markup = " ".join(
        [str(e.value) for e in at.markdown]
        + [str(e.value) for e in at.sidebar.markdown]
    )
    assert "[?]" not in post_markup


def test_clear_conversation_preserves_theme_and_session_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda q, k=5: _make_result(q, f"Ans::{q} [1].", n_sources=1),
    )
    at = _new_app()

    at.segmented_control(key="theme").set_value("Light").run(timeout=10)
    at.chat_input[0].set_value("First DMart question?").run(timeout=10)
    assert len(at.session_state["history"]) == 1
    assert at.session_state["query_count"] == 1

    at.button(key="clear_conversation").click().run(timeout=10)
    assert not at.exception
    assert len(at.session_state["history"]) == 0
    assert at.session_state["query_count"] == 1
    assert at.segmented_control(key="theme").value == "Light"
    # Empty state returns after clearing conversation.
    assert at.button(key="sample_0") is not None


def test_chronological_order_no_duplication_and_independent_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    seen_calls: list[str] = []

    def fake_pipeline(q: str, k: int = 5) -> dict:
        seen_calls.append(q)
        return _make_result(q, f"Reply::{q} [1].", n_sources=1)

    monkeypatch.setattr(pipeline, "answer_question", fake_pipeline)
    at = _new_app()

    # Submit 3 independent questions in sequence without clearing history.
    for q in ("First question?", "Second question?", "Third question?"):
        at.chat_input[0].set_value(q).run(timeout=10)
        assert not at.exception

    assert seen_calls == ["First question?", "Second question?", "Third question?"]
    assert at.session_state["is_processing"] is False
    # All 6 sample cards move into the collapsed expander plus the sidebar Clear button.
    assert len(at.button) == 7
    try_exp = next(e for e in at.expander if e.label == "Try another question")
    assert try_exp.proto.expanded is False
    assert len(try_exp.button) == 6
    for idx in range(6):
        assert at.button(key=f"sample_{idx}") is not None

    # 3 turns = 6 chat messages in strict chronological order (user, assistant, ...).
    assert len(at.chat_message) == 6
    user_texts = [str(at.chat_message[i].text[0].value) for i in (0, 2, 4)]
    assert user_texts == ["First question?", "Second question?", "Third question?"]

    assistant_mds = [
        " ".join(str(m.value) for m in at.chat_message[i].markdown)
        for i in (1, 3, 5)
    ]
    assert "Reply::First question? [1]." in assistant_mds[0]
    assert "Reply::Second question? [1]." in assistant_mds[1]
    assert "Reply::Third question? [1]." in assistant_mds[2]


def test_in_flight_guard_disables_chat_input_and_blocks_duplicate_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    calls: list[str] = []
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda q, k=5: calls.append(q) or _make_result(q, "Ok [1]."),
    )
    at = _new_app()
    at.session_state["is_processing"] = True
    at.run(timeout=10)

    assert at.chat_input[0].disabled is True
    assert at.button(key="sample_0").disabled is True
    assert calls == []


def test_retrieval_scores_shown_only_when_provided_by_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)

    def fake_pipeline(q: str, k: int = 5) -> dict:
        res = _make_result(q, "Answer [1].", n_sources=1, n_retrieved=2)
        if "no-score" in q:
            for c in res["retrieved"]:
                c.pop("score", None)
        else:
            res["retrieved"][0]["score"] = 0.842
        return res

    monkeypatch.setattr(pipeline, "answer_question", fake_pipeline)
    at = _new_app()

    at.chat_input[0].set_value("With score question?").run(timeout=10)
    assert any("score 0.842" in str(c.value) for c in at.caption)

    at.chat_input[0].set_value("With no-score question?").run(timeout=10)
    latest_assistant_captions = " ".join(str(c.value) for c in at.chat_message[-1].caption)
    assert "score " not in latest_assistant_captions


def test_example_questions_remain_visible_and_clickable_across_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    seen_calls: list[str] = []

    def fake_pipeline(q: str, k: int = 5) -> dict:
        seen_calls.append(q)
        if "colour" in q.lower():
            return _make_result(q, generate.REFUSAL_TEXT, refused=True, n_sources=0)
        return _make_result(q, f"Grounded::{q} [1].", n_sources=1)

    monkeypatch.setattr(pipeline, "answer_question", fake_pipeline)
    at = _new_app()

    # Turn 1: typed question; Turn 2: refused question.
    at.chat_input[0].set_value("What is DMart revenue?").run(timeout=10)
    assert not at.exception
    at.chat_input[0].set_value("What is the CEO's favourite colour?").run(timeout=10)
    assert not at.exception

    # All 3 category headings and all 6 sample buttons live inside the collapsed expander after replies.
    try_exp = next(e for e in at.expander if e.label == "Try another question")
    assert try_exp.proto.expanded is False
    exp_markdown = " ".join(str(m.value) for m in try_exp.markdown)
    for group in ui_helpers.SAMPLE_GROUPS:
        assert group in exp_markdown
    for idx in range(6):
        assert at.button(key=f"sample_{idx}") is not None

    # Turn 3: clicking a persistent example card runs it independently without clearing history.
    sample_question = ui_helpers.SAMPLE_QUESTIONS_META[0]["question"]
    at.button(key="sample_0").click().run(timeout=10)
    assert not at.exception
    assert seen_calls == [
        "What is DMart revenue?",
        "What is the CEO's favourite colour?",
        sample_question,
    ]
    assert len(at.chat_message) == 6
    assert str(at.chat_message[0].text[0].value) == "What is DMart revenue?"
    assert str(at.chat_message[4].text[0].value) == sample_question
    assert f"Grounded::{sample_question} [1]." in " ".join(
        str(m.value) for m in at.chat_message[5].markdown
    )


def test_step15g_multi_turn_earlier_questions_expander_and_newest_at_bottom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)

    def fake_pipeline(q: str, k: int = 5) -> dict:
        if "quota" in q.lower():
            raise generate.QuotaExceededError("429 RESOURCE_EXHAUSTED", retry_delay_seconds=30, is_daily=False)
        if "colour" in q.lower():
            return _make_result(q, generate.REFUSAL_TEXT, refused=True, n_sources=0)
        return _make_result(q, f"Reply::{q} [1].", n_sources=1)

    monkeypatch.setattr(pipeline, "answer_question", fake_pipeline)
    at = _new_app()

    # Initial load: no Earlier questions expander yet.
    assert not any(e.label.startswith("Earlier questions") for e in at.expander)

    # Turn 1: demo click -> rendered directly (still no Earlier questions expander).
    at.button(key="sample_0").click().run(timeout=10)
    assert not at.exception
    assert not any(e.label.startswith("Earlier questions") for e in at.expander)
    assert len(at.chat_message) == 2

    # Turns 2..5: earlier turns move into collapsed "Earlier questions (N)" and newest sits below.
    turns = [
        ("Second consecutive question?", lambda: at.chat_input[0].set_value("Second consecutive question?").run(timeout=10)),
        ("What is the CEO's favourite colour?", lambda: at.button(key="sample_4").click().run(timeout=10)),
        ("Trigger quota error?", lambda: at.chat_input[0].set_value("Trigger quota error?").run(timeout=10)),
        ("Fifth consecutive question?", lambda: at.chat_input[0].set_value("Fifth consecutive question?").run(timeout=10)),
    ]
    for expected_earlier_count, (q_text, run_action) in enumerate(turns, start=1):
        run_action()
        assert not at.exception
        earlier_exp = next(e for e in at.expander if e.label == f"Earlier questions ({expected_earlier_count})")
        assert earlier_exp.proto.expanded is False
        assert len(earlier_exp.chat_message) == expected_earlier_count * 2
        assert len(at.chat_message) == (expected_earlier_count + 1) * 2
        assert str(at.chat_message[-2].text[0].value) == q_text

    # Non-turn rerun (theme switch) keeps the newest turn at the bottom and 4 earlier collapsed.
    at.segmented_control(key="theme").set_value("Light").run(timeout=10)
    assert not at.exception
    earlier_exp = next(e for e in at.expander if e.label == "Earlier questions (4)")
    assert earlier_exp.proto.expanded is False
    assert str(at.chat_message[-2].text[0].value) == "Fifth consecutive question?"
    assert "Reply::Fifth consecutive question? [1]." in " ".join(
        str(m.value) for m in at.chat_message[-1].markdown
    )

    # Turning through 12 questions respects the 10-turn cap: 9 earlier collapsed + 1 newest below.
    for i in range(6, 13):
        at.chat_input[0].set_value(f"Question {i}?").run(timeout=10)
        assert not at.exception
    capped_exp = next(e for e in at.expander if e.label == "Earlier questions (9)")
    assert capped_exp.proto.expanded is False
    assert len(capped_exp.chat_message) == 18
    assert len(at.chat_message) == 20
    assert str(at.chat_message[-2].text[0].value) == "Question 12?"


def test_step15d_ui_polish_empty_state_expander_library_and_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir = tmp_path / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "index.faiss").write_bytes(b"fake")
    chunks = [
        {
            "doc": "DMART Annual Report 2026.pdf",
            "page": (i % 272) + 1,
            "chunk_id": f"DMART::p{(i % 272) + 1}::c{i}",
            "text": "DMart report text.",
        }
        for i in range(1985)
    ]
    (index_dir / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    (index_dir / "meta.json").write_text(
        json.dumps(
            {
                "embedding_model": config.EMBEDDING_MODEL,
                "chunk_count": 1985,
                "created_at": "2026-12-20T10:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "INDEX_DIR", index_dir)
    monkeypatch.setattr(config, "LLM_API_KEY", "FAKE-KEY-123")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    monkeypatch.setattr(retrieval, "get_search_fn", lambda mode=None: (lambda q, k=5: []))
    monkeypatch.setattr(embeddings, "embed_query", lambda text: [[0.0, 0.0, 0.0, 0.0]])
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda q, k=5: _make_result(q, f"Ans::{q} [1].", n_sources=1),
    )

    at = _new_app()

    # Empty state: balanced 2 samples per column (6 total) and NO collapsed expander yet.
    assert not any(e.label == "Try another question" for e in at.expander)
    group_counts = {g: 0 for g in ui_helpers.SAMPLE_GROUPS}
    for item in ui_helpers.SAMPLE_QUESTIONS_META:
        group_counts[item["group"]] += 1
    assert group_counts == {"Numbers": 2, "Names and dates": 2, "Not in the reports": 2}
    labels_rendered = [b.label for b in at.button]
    assert "When is DMart's 26th Annual General Meeting scheduled?" in labels_rendered
    assert "What was Flipkart's GMV in FY2026?" in labels_rendered
    assert ui_helpers.format_report_name("DMART Annual Report 2026.pdf") == "DMart Annual Report 2026"

    # Sidebar: friendly company name (no "DMART "), thousands separators, reliability & privacy visible.
    sidebar_all = " ".join(
        [str(m.value) for m in at.sidebar.markdown]
        + [str(t.value) for t in at.sidebar.text]
        + [str(c.value) for c in at.sidebar.caption]
    )
    assert "DMart Annual Report 2026" in sidebar_all
    assert "DMART " not in sidebar_all
    assert "272 pages | 1,985 chunks" in sidebar_all
    assert "1,985 chunks" in sidebar_all
    assert "How reliable is this?" in sidebar_all
    assert "Questions and retrieved passages are sent to Google's Gemini API." in sidebar_all

    # Turn 1: open sample grid disappears from top and is replaced by collapsed "Try another question" expander.
    at.chat_input[0].set_value("First question?").run(timeout=10)
    assert not at.exception
    try_exp = next(e for e in at.expander if e.label == "Try another question")
    assert try_exp.proto.expanded is False
    assert "When is DMart's 26th Annual General Meeting scheduled?" in [b.label for b in try_exp.button]
    assert "What was Flipkart's GMV in FY2026?" in [b.label for b in try_exp.button]

    # Turn 2: clicking one of the newly added sample cards inside the expander works as a second turn.
    at.button(key="sample_5").click().run(timeout=10)
    assert not at.exception
    assert len(at.chat_message) == 4
    assert "What was Flipkart's GMV in FY2026?" in str(at.chat_message[2].text[0].value)


def test_step15e_light_mode_borders_shadows_avatars_and_bottom_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda q, k=5: _make_result(q, f"Ans::{q} [1].", n_sources=1),
    )
    assert ui_helpers.PALETTES["light"]["border"] == "#B8C1D9"
    assert ui_helpers.PALETTES["light"]["border_strong"] == "#9AA5C4"

    at = _new_app()
    at.segmented_control(key="theme").set_value("Light").run(timeout=10)
    assert not at.exception

    injected_css = str(at.markdown[0].value)
    assert "--border: #B8C1D9;" in injected_css
    assert "--border-strong: #9AA5C4;" in injected_css
    assert "0 1px 2px rgba(20, 26, 46, 0.08)" in injected_css
    assert "--avatar-bg: #E5E9F2;" in injected_css
    assert "--avatar-fg: #141A2E;" in injected_css
    assert "--expander-bg: #f1f5f9;" in injected_css
    assert "--expander-border: #cbd5e1;" in injected_css
    assert "--expander-text: #0f172a;" in injected_css
    assert "--sample-card-bg: #ffffff;" in injected_css
    assert "--sample-card-border: #e2e8f0;" in injected_css
    assert "--sample-label-text: #475569;" in injected_css
    assert "--sample-question-text: #1e293b;" in injected_css
    assert "--chip-border: #cbd5e1;" in injected_css
    assert "--chip-text: #1e293b;" in injected_css
    assert "--input-border: #cbd5e1;" in injected_css
    assert "--input-text: #1e293b;" in injected_css
    assert '[data-testid="stBottom"]' in injected_css
    assert '[data-testid="stBottomBlockContainer"]' in injected_css
    assert '[data-testid="stChatMessageAvatarCustom"]' in injected_css
    assert '[data-testid="stExpander"] summary' in injected_css
    assert "padding-bottom: 120px !important;" in injected_css

    # Switching back to Dark mode restores Dark palette CSS variables cleanly.
    at.segmented_control(key="theme").set_value("Dark").run(timeout=10)
    assert not at.exception
    dark_css = str(at.markdown[0].value)
    assert "--bg: #0B0F1A;" in dark_css
    assert "--expander-bg: #182036;" in dark_css
    assert "--expander-text: #E8ECF6;" in dark_css
    assert "--avatar-bg: #1E293B;" in dark_css
    assert "--avatar-fg: #FFFFFF;" in dark_css


def test_step15e_main_safety_net_logs_and_hides_secrets_in_apptest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    monkeypatch.delenv("DOCMIND_DEBUG", raising=False)
    monkeypatch.setattr(
        ui_helpers,
        "format_report_name",
        lambda doc: (_ for _ in ()).throw(RuntimeError("secret /Users/x/path FAKE-KEY-123")),
    )

    with caplog.at_level("ERROR"):
        at = _new_app()

    assert not at.exception
    errors = [str(e.value) for e in at.error] + [str(e.value) for e in at.sidebar.error]
    assert errors == ["Something went wrong. Reload the page."]
    rendered = _rendered_all(at)
    assert "secret" not in rendered
    assert "/Users/x/path" not in rendered
    assert "FAKE-KEY-123" not in rendered
    assert "RuntimeError" not in rendered
    assert "Traceback" not in rendered
    assert "Unhandled error in DocMind Streamlit app" in caplog.text
    assert "secret /Users/x/path FAKE-KEY-123" in caplog.text


def test_step15e_main_safety_net_reraises_when_docmind_debug_is_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    import sys

    _setup_fake_app_env(tmp_path, monkeypatch)
    monkeypatch.setenv("DOCMIND_DEBUG", "1")
    monkeypatch.setattr(
        ui_helpers,
        "format_report_name",
        lambda doc: (_ for _ in ()).throw(RuntimeError("secret /Users/x/path FAKE-KEY-123")),
    )

    st.cache_resource.clear()
    st.cache_data.clear()
    app_path = config.PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=10)
    assert len(at.exception) >= 1
    assert at.error == []
    assert at.sidebar.error == []

    # Also verify directly that main() re-raises the original RuntimeError when DOCMIND_DEBUG=1.
    app_dir = str(config.PROJECT_ROOT / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    streamlit_app = importlib.import_module("streamlit_app")
    monkeypatch.setattr(
        streamlit_app,
        "_run_app",
        lambda: (_ for _ in ()).throw(RuntimeError("secret /Users/x/path FAKE-KEY-123")),
    )
    with pytest.raises(RuntimeError, match="secret /Users/x/path FAKE-KEY-123"):
        streamlit_app.main()


def test_step15e_main_safety_net_passes_through_control_flow_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    import sys
    from streamlit.runtime.scriptrunner_utils.exceptions import (
        RerunData,
        RerunException,
        StopException,
    )

    _setup_fake_app_env(tmp_path, monkeypatch)
    monkeypatch.delenv("DOCMIND_DEBUG", raising=False)

    # st.stop() inside AppTest must stop script execution cleanly without showing generic error.
    monkeypatch.setattr(
        ui_helpers,
        "format_report_name",
        lambda doc: st.stop(),
    )
    at = _new_app()
    assert not at.exception
    assert at.error == []
    assert at.sidebar.error == []

    # Direct verification that RerunException and StopException propagate from main() unmodified.
    app_dir = str(config.PROJECT_ROOT / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    streamlit_app = importlib.import_module("streamlit_app")

    monkeypatch.setattr(
        streamlit_app,
        "_run_app",
        lambda: (_ for _ in ()).throw(RerunException(RerunData())),
    )
    with pytest.raises(RerunException):
        streamlit_app.main()

    monkeypatch.setattr(
        streamlit_app,
        "_run_app",
        lambda: (_ for _ in ()).throw(StopException()),
    )
    with pytest.raises(StopException):
        streamlit_app.main()


def test_step15g_no_javascript_or_html_iframes_in_app() -> None:
    import importlib
    import sys

    app_dir = config.PROJECT_ROOT / "app"
    targets = [p for p in sorted(app_dir.rglob("*")) if p.is_file() and "__pycache__" not in p.parts] + [
        config.PROJECT_ROOT / "src" / "docmind" / "ui_helpers.py"
    ]
    forbidden = (
        "<script",
        "components.html",
        "st_components.html",
        "st.html",
        "st.iframe",
        "scrollIntoView",
        "scrollTo",
        "streamlit.components.v1",
    )

    for file_path in targets:
        text = file_path.read_text(encoding="utf-8")
        lowered = text.lower()
        for token in forbidden:
            assert token.lower() not in lowered, f"Forbidden JS/iframe token {token!r} in {file_path}"

    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    components_mod = importlib.import_module("components")
    assert not hasattr(components_mod, "scroll_to_latest_answer")
    assert not hasattr(components_mod, "_AUTO_SCROLL_HTML")


def test_step15f_source_cards_timings_avatars_and_mobile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_fake_app_env(tmp_path, monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda q, k=5: _make_result(q, "DMart operates 500 stores [1].", n_sources=1),
    )

    at = _new_app()
    at.chat_input[0].set_value("How many stores?").run(timeout=10)
    assert not at.exception

    # Friendly report name on source card; timings appear once in process strip, not as "Timing: ...".
    all_captions = [str(c.value) for c in at.caption] + [str(c.value) for c in at.chat_message[-1].caption]
    assert "DMart Annual Report 2026" in all_captions
    assert not any(c.startswith("Timing:") for c in all_captions)
    assistant_md = " ".join(str(m.value) for m in at.chat_message[-1].markdown)
    assert "1 Searched all reports" in assistant_md

    # Avatars and mobile left-alignment selectors exist cleanly in CSS.
    css = str(at.markdown[0].value)
    assert '[data-testid="stChatMessageAvatarCustom"]' in css
    assert '[data-testid="stIconMaterial"]' in css
    assert "@media (max-width: 640px)" in css
    mobile_section = css.split("@media (max-width: 640px)", 1)[1]
    assert '[class*="st-key-sample_card_"]' in mobile_section
    assert "text-align: left !important;" in mobile_section
