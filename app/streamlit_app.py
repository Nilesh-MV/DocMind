"""Streamlit UI calling the DocMind RAG pipeline directly in-process."""

import logging
import os
from pathlib import Path
import sys

import streamlit as st
from streamlit.runtime.scriptrunner_utils.exceptions import (
    RerunException,
    ScriptControlException,
    StopException,
)

logger = logging.getLogger(__name__)

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import components
from docmind import config, embeddings, pipeline, retrieval, status, ui_helpers

st.set_page_config(page_title="DocMind", layout="wide")


@st.cache_resource
def _warm_search():
    """Load search backend and run one dummy query embedding so the first query is fast."""
    try:
        search_fn = retrieval.get_search_fn(config.RETRIEVAL_MODE)
        embeddings.embed_query("warmup")
        return search_fn
    except (FileNotFoundError, ValueError):
        return None


@st.cache_data
def _get_library_summary(index_dir_str: str) -> list[dict]:
    """Cached per-report metadata summary read strictly from chunks.json."""
    return status.library_summary(index_dir_str)


def _queue_sample_question(sample_text: str) -> None:
    """Queue a sample question before widgets render so empty state clears cleanly."""
    if not st.session_state.get("is_processing", False):
        st.session_state["pending_question"] = sample_text


def _render_header(library: list[dict], theme: str) -> None:
    """Render the compact DocMind hero header using real data badges."""
    badges: list[tuple[str, str]] = []
    for item in library:
        key = item.get("company_key", "")
        short_name, _ = ui_helpers.company_dot_info(item["doc"], theme=theme)
        badges.append((key, f"{short_name} · {item['n_pages']} pages"))
    badges.append(("", f"{config.RETRIEVAL_MODE} search"))
    badges.append(("", "cited answers"))

    components.render_ui_card(
        "hero",
        title="DocMind",
        body=(
            "Ask questions about DMart, Nykaa and Trent annual reports. "
            "Every answer shows the page it came from."
        ),
        badges=badges,
    )


def _render_sidebar(library: list[dict], theme: str) -> None:
    """Render document library cards, reliability, status, caveats, and clear action."""
    index_ready, n_chunks, built_at = status.index_status()
    key_ok, llm_model = status.llm_status()
    total_chunks = sum(item["n_chunks"] for item in library)

    with st.sidebar:
        st.header("Library & status")

        if library:
            for item in library:
                share_pct = round(100 * item["n_chunks"] / total_chunks) if total_chunks > 0 else 0
                components.render_ui_card(
                    "library_row",
                    title=ui_helpers.format_report_name(item["doc"]),
                    body=f"{item['n_pages']:,} pages | {item['n_chunks']:,} chunks",
                    company_key=item.get("company_key", ""),
                    share_pct=share_pct,
                )
        else:
            st.caption("No indexed reports found yet.")

        components.render_ui_card(
            "info_card",
            title="How reliable is this?",
            body=str(ui_helpers.EVAL_SUMMARY["text"]),
        )

        status_badges: list[tuple[str, str]] = [
            (
                "",
                f"Index: {n_chunks:,} chunks"
                if index_ready and n_chunks is not None
                else ("Index: ready" if index_ready else "Index: not ready"),
            ),
            ("", f"Search: {config.RETRIEVAL_MODE}"),
            ("", f"Model: {llm_model or 'Not configured'}"),
            ("", f"Key: {'yes' if key_ok else 'no'}"),
        ]
        if index_ready and built_at:
            status_badges.append(("", f"Built: {built_at[:10]}"))

        with st.container(border=True):
            components.render_ui_card("status_chips", badges=status_badges)
            st.caption(
                "Answers can be wrong, especially numbers in tables. Always open the cited "
                "PDF page. Page numbers are PDF page numbers, not the numbers printed on the page."
            )

        st.caption(
            "Questions and retrieved passages are sent to Google's Gemini API. "
            "This page does not save them."
        )

        if st.button("Clear conversation", key="clear_conversation", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()

        components.render_ui_card(
            "dashed_card",
            title="Add your own PDFs: coming soon",
        )


def _render_example_questions(disabled: bool = False) -> None:
    """Render the balanced 3-column x 2-row sample question grid with single-border cards."""
    with st.container():
        cols = st.columns(len(ui_helpers.SAMPLE_GROUPS))
        grouped = {
            group: [item for item in ui_helpers.SAMPLE_QUESTIONS_META if item["group"] == group]
            for group in ui_helpers.SAMPLE_GROUPS
        }
        sample_idx = 0
        for col, group_name in zip(cols, ui_helpers.SAMPLE_GROUPS):
            with col:
                st.markdown(f"###### {group_name}")
                for item in grouped[group_name]:
                    with st.container(key=f"sample_card_{sample_idx}"):
                        st.caption(item["label"])
                        st.button(
                            item["question"],
                            key=f"sample_{sample_idx}",
                            on_click=_queue_sample_question,
                            args=(item["question"],),
                            disabled=disabled,
                            use_container_width=True,
                        )
                    sample_idx += 1
        st.caption("Each question is answered on its own; follow-up questions are not remembered.")


def _render_assistant_turn(turn: dict, theme: str) -> None:
    """Render one assistant chat card for either a pipeline result or a safe error."""
    if "error" in turn:
        title, message, retry_s = turn["error"]
        components.render_ui_card("pill", state="error", title=title)
        detail = message
        if retry_s is not None:
            detail += f" Try again in about {retry_s} seconds."
        st.error(detail)
        return

    result = turn["result"]
    state = ui_helpers.answer_state(result)
    components.render_ui_card("pill", state=state)

    if state == "refused":
        st.info(ui_helpers.REFUSED_BODY)
    else:
        safe_answer = ui_helpers.sanitize_answer(result["answer"])
        st.markdown(safe_answer)
        if state == "uncited":
            st.warning("This answer has no citation. Treat it with caution.")

    turn_id = turn.get("id", "0")
    sources = result.get("sources") or []
    cite_map = ui_helpers.citation_numbers(result)
    if sources:
        st.markdown("###### Verify in the report")
        cols = st.columns(min(len(sources), 2))
        for idx, src in enumerate(sources):
            short_name, _ = ui_helpers.company_dot_info(src["doc"], theme=theme)
            company_key = src.get("doc", "").split()[0].upper() if src.get("doc") else ""
            cite_num = cite_map.get(src.get("chunk_id"))
            with cols[idx % len(cols)]:
                with st.container(border=True):
                    components.render_ui_card(
                        "citation_badge",
                        title=f"{short_name} · PDF page {src['page']}",
                        cite_num=cite_num,
                        company_key=company_key,
                    )
                    st.caption(ui_helpers.format_report_name(src["doc"]))
                    with st.expander("Show passage", key=f"src_{turn_id}_{idx}"):
                        st.text(src["text"])

    components.render_ui_card(
        "process_strip",
        steps=ui_helpers.format_process_steps(result),
    )

    retrieved = result.get("retrieved") or []
    if retrieved:
        cited_ids = {s.get("chunk_id") for s in sources if s.get("chunk_id")}
        with st.expander("What the AI saw", key=f"saw_{turn_id}"):
            for idx, chunk in enumerate(retrieved, start=1):
                rank = chunk.get("rank", idx)
                cid = chunk.get("chunk_id")
                tag = f" [Cited {cite_map[cid]}]" if cid in cited_ids and cid in cite_map else ""
                score = chunk.get("score")
                score_part = f" · score {float(score):.3f}" if score is not None else ""
                st.caption(f"Rank {rank}{tag}{score_part} — {ui_helpers.format_source_label(chunk)}")
                st.text(chunk["text"])


def _render_turn(turn: dict, active_theme: str) -> None:
    """Render one completed user+assistant turn pair."""
    with st.chat_message("user", avatar=":material/person:"):
        st.text(turn["question"])
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        _render_assistant_turn(turn, active_theme)


def _validate_incoming_question(raw_question: str | None) -> tuple[str | None, str | None]:
    """Return (cleaned_question, warning_message) without mutating history on invalid input."""
    if raw_question is None:
        return None, None
    cleaned = raw_question.strip()
    if len(cleaned) < 3 or len(cleaned) > config.MAX_QUESTION_CHARS:
        return (
            None,
            f"Please enter a question between 3 and {config.MAX_QUESTION_CHARS} characters.",
        )
    if ui_helpers.session_limit_reached(st.session_state["query_count"]):
        return (
            None,
            "Session limit of 20 questions reached. Reload the page to start a new session.",
        )
    return cleaned, None


def _process_and_render_new_turn(cleaned: str, active_theme: str) -> None:
    """Execute one independent query at the bottom and render its card."""
    turn_id = st.session_state["turn_seq"]
    st.session_state["turn_seq"] = turn_id + 1
    st.session_state["is_processing"] = True

    with st.chat_message("user", avatar=":material/person:"):
        st.text(cleaned)

    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        loading_slot = st.empty()
        try:
            with loading_slot.container():
                components.render_loading_skeleton()
            with st.spinner("Searching the three reports and writing an answer..."):
                result = pipeline.answer_question(cleaned, k=config.TOP_K)
            st.session_state["query_count"] += 1
            turn = {"id": turn_id, "question": cleaned, "result": result}
            st.session_state["history"] = (st.session_state["history"] + [turn])[-10:]
        except Exception as exc:
            err_tuple = ui_helpers.friendly_error(exc)
            turn = {"id": turn_id, "question": cleaned, "error": err_tuple}
            st.session_state["history"] = (st.session_state["history"] + [turn])[-10:]
        finally:
            st.session_state["is_processing"] = False

        loading_slot.empty()
        with loading_slot.container():
            _render_assistant_turn(turn, active_theme)


def _run_app() -> None:
    """Render the sidebar, hero header, sample selector, and chat flow."""
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("query_count", 0)
    st.session_state.setdefault("turn_seq", 0)
    st.session_state.setdefault("is_processing", False)

    with st.sidebar:
        selected_theme = st.segmented_control(
            "Theme",
            ["Dark", "Light"],
            default="Dark",
            key="theme",
        )
    active_theme = (selected_theme or "Dark").lower()
    components.inject_css(active_theme)

    library = _get_library_summary(str(config.INDEX_DIR))
    _render_sidebar(library, active_theme)
    _warm_search()
    _render_header(library, active_theme)

    pending_question = st.session_state.pop("pending_question", None)
    is_busy = bool(st.session_state["is_processing"])

    chat_prompt = st.chat_input(
        "Ask about DMart, Nykaa or Trent...",
        max_chars=config.MAX_QUESTION_CHARS,
        disabled=is_busy,
    )
    incoming_question = None if is_busy else (pending_question or chat_prompt)
    valid_question, validation_warning = _validate_incoming_question(incoming_question)

    history = st.session_state["history"][-10:]

    # Show the open sample grid only before the first question; afterwards collapse it.
    if not history and valid_question is None:
        _render_example_questions(disabled=is_busy)
    else:
        with st.expander("Try another question", expanded=False):
            _render_example_questions(disabled=is_busy)

    conversation_area = st.container()
    with conversation_area:
        if validation_warning is not None:
            st.warning(validation_warning)

        if valid_question is not None:
            earlier = history[-9:]
            if earlier:
                with st.expander(f"Earlier questions ({len(earlier)})", expanded=False):
                    for turn in earlier:
                        _render_turn(turn, active_theme)
            _process_and_render_new_turn(valid_question, active_theme)
        elif history:
            earlier = history[:-1]
            if earlier:
                with st.expander(f"Earlier questions ({len(earlier)})", expanded=False):
                    for turn in earlier:
                        _render_turn(turn, active_theme)
            _render_turn(history[-1], active_theme)

    st.caption("Tip: name the company for the best results.")


def main() -> None:
    """Run the Streamlit UI inside an error boundary unless DOCMIND_DEBUG=1."""
    try:
        _run_app()
    except (ScriptControlException, RerunException, StopException):
        raise
    except Exception:
        logger.exception("Unhandled error in DocMind Streamlit app")
        if os.environ.get("DOCMIND_DEBUG") == "1":
            raise
        st.error("Something went wrong. Reload the page.")


if __name__ == "__main__":
    main()
