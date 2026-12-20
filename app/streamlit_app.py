"""Streamlit UI calling the DocMind RAG pipeline directly in-process."""

from pathlib import Path
import sys

import streamlit as st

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


def _render_header(library: list[dict]) -> None:
    """Render the DocMind hero header using real data badges from library_summary and config."""
    badges: list[tuple[str, str]] = []
    seen_companies: set[str] = set()
    for item in library:
        key = item.get("company_key", "")
        short_name, _ = ui_helpers.company_dot_info(item["doc"])
        if key not in seen_companies:
            seen_companies.add(key)
            badges.append((key, short_name))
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


def _render_sidebar(library: list[dict]) -> None:
    """Render Library & status cards, reliability summary, caveats, and clear action."""
    index_ready, n_chunks, built_at = status.index_status()
    key_ok, llm_model = status.llm_status()

    with st.sidebar:
        st.header("Library & status")

        if library:
            for item in library:
                short_name, _ = ui_helpers.company_dot_info(item["doc"])
                with st.container(border=True):
                    components.render_ui_card(
                        "citation_badge",
                        title=short_name,
                        company_key=item.get("company_key", ""),
                        cite_num=None,
                    )
                    st.text(item["name"])
                    st.caption(f"{item['n_pages']} pages | {item['n_chunks']} chunks")
        else:
            st.caption("No indexed reports found yet.")

        components.render_ui_card(
            "info_card",
            title="How reliable is this?",
            body=str(ui_helpers.EVAL_SUMMARY["text"]),
        )

        with st.container(border=True):
            st.caption(f"Index ready: {'Yes' if index_ready else 'No'}" + (f" ({n_chunks} chunks)" if index_ready else ""))
            if index_ready and built_at:
                st.caption(f"Built at: {built_at}")
            st.caption(f"Retrieval mode: {config.RETRIEVAL_MODE}")
            st.caption(f"LLM model: {llm_model or 'Not configured'}")
            st.caption(f"API key: configured -> {'yes' if key_ok else 'no'}")

        st.info(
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


def _render_assistant_turn(turn: dict) -> None:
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

    sources = result.get("sources") or []
    cite_map = ui_helpers.citation_numbers(result)
    if sources:
        st.subheader("Sources")
        cols = st.columns(min(len(sources), 2))
        for idx, src in enumerate(sources):
            short_name, _ = ui_helpers.company_dot_info(src["doc"])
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
                    with st.expander(ui_helpers.format_source_label(src)):
                        st.text(src["text"])

    retrieved = result.get("retrieved") or []
    if retrieved:
        cited_ids = {s.get("chunk_id") for s in sources if s.get("chunk_id")}
        with st.expander("What the AI saw"):
            for idx, chunk in enumerate(retrieved, start=1):
                rank = chunk.get("rank", idx)
                cid = chunk.get("chunk_id")
                tag = f" [Cited {cite_map[cid]}]" if cid in cited_ids and cid in cite_map else ""
                st.caption(f"Rank {rank}{tag} — {ui_helpers.format_source_label(chunk)}")
                st.text(chunk["text"])

    lat = result["latency_ms"]
    st.caption(
        f"Timing: search {lat['retrieval'] / 1000:.2f}s | "
        f"AI {lat['llm'] / 1000:.2f}s | "
        f"total {lat['total'] / 1000:.2f}s"
    )


def _submit_question(raw_question: str) -> None:
    """Validate, enforce session cap, call pipeline safely, and append to session history."""
    cleaned = raw_question.strip()
    if len(cleaned) < 3 or len(cleaned) > config.MAX_QUESTION_CHARS:
        st.warning(
            f"Please enter a question between 3 and {config.MAX_QUESTION_CHARS} characters."
        )
        return

    if ui_helpers.session_limit_reached(st.session_state["query_count"]):
        st.warning("Session limit of 20 questions reached. Reload the page to start a new session.")
        return

    try:
        with st.spinner("Searching the three reports and writing an answer..."):
            result = pipeline.answer_question(cleaned, k=config.TOP_K)
        st.session_state["query_count"] += 1
        st.session_state["history"] = (
            st.session_state["history"] + [{"question": cleaned, "result": result}]
        )[-10:]
    except Exception as exc:
        err_tuple = ui_helpers.friendly_error(exc)
        st.session_state["history"] = (
            st.session_state["history"] + [{"question": cleaned, "error": err_tuple}]
        )[-10:]


def main() -> None:
    components.inject_css()

    st.session_state.setdefault("history", [])
    st.session_state.setdefault("query_count", 0)

    library = _get_library_summary(str(config.INDEX_DIR))
    _render_sidebar(library)
    _warm_search()
    _render_header(library)

    clicked_sample: str | None = None
    if not st.session_state["history"]:
        st.subheader("Try a sample question")
        cols = st.columns(2)
        for idx, item in enumerate(ui_helpers.SAMPLE_QUESTIONS_META):
            with cols[idx % 2]:
                with st.container(border=True):
                    st.caption(item["label"])
                    if st.button(
                        item["question"],
                        key=f"sample_{idx}",
                        use_container_width=True,
                    ):
                        clicked_sample = item["question"]

    st.caption(
        "Tip: name the company. Each question is answered on its own; "
        "follow-up questions are not remembered."
    )
    chat_prompt = st.chat_input(
        "Ask about DMart, Nykaa or Trent...",
        max_chars=config.MAX_QUESTION_CHARS,
    )

    submitted = clicked_sample or chat_prompt
    if submitted is not None:
        _submit_question(submitted)

    for turn in st.session_state["history"][-10:]:
        with st.chat_message("user"):
            st.text(turn["question"])
        with st.chat_message("assistant"):
            _render_assistant_turn(turn)


if __name__ == "__main__":
    main()
