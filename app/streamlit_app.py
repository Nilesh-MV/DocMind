"""Streamlit UI calling the DocMind RAG pipeline directly in-process."""

import streamlit as st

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


def _fill_sample_question(sample_text: str) -> None:
    st.session_state["question_input"] = sample_text


def _render_sidebar() -> None:
    index_ready, n_chunks, built_at = status.index_status()
    key_ok, llm_model = status.llm_status()

    with st.sidebar:
        st.header("System Status")
        if index_ready:
            st.success(f"Index ready ({n_chunks} chunks)")
            st.caption(f"Built at: {built_at}")
        else:
            st.error("Index not ready. Run `python -m docmind.store` first.")

        st.write(f"**Retrieval mode:** `{config.RETRIEVAL_MODE}`")
        st.write(f"**LLM model:** `{llm_model or 'Not configured'}`")
        st.write(f"**API key:** {'Configured' if key_ok else 'Missing'}")
        st.divider()
        st.info(
            "Answers can be wrong, especially numbers in tables. Always open the cited "
            "PDF page. Page numbers are PDF page numbers, not the numbers printed on the page."
        )


def _render_result(result: dict) -> None:
    state = ui_helpers.answer_state(result)
    if state == "ok":
        st.success(result["answer"])
    elif state == "refused":
        st.info(ui_helpers.format_refused_notice())
    else:
        st.warning("This answer has no citation. Treat it with caution.")
        st.write(result["answer"])

    st.subheader("Sources")
    sources = result.get("sources") or []
    if not sources:
        st.caption("No cited sources.")
    for src in sources:
        with st.expander(ui_helpers.format_source_label(src)):
            st.write(src["text"])

    st.subheader("What the AI saw")
    retrieved = result.get("retrieved") or []
    for idx, chunk in enumerate(retrieved, start=1):
        rank = chunk.get("rank", idx)
        with st.expander(f"Rank {rank} — {ui_helpers.format_source_label(chunk)}"):
            st.write(chunk["text"])

    lat = result["latency_ms"]
    st.caption(
        f"Timing: search {lat['retrieval'] / 1000:.2f}s | "
        f"AI {lat['llm'] / 1000:.2f}s | "
        f"total {lat['total'] / 1000:.2f}s"
    )


def main() -> None:
    st.title("DocMind")
    st.write(
        "Answers questions about three FY2025-26 annual reports (DMart, Nykaa, Trent) "
        "and shows the page each answer came from."
    )

    _render_sidebar()
    _warm_search()

    st.session_state.setdefault("question_input", "")
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("query_count", 0)

    st.caption("Try a sample question:")
    cols = st.columns(len(ui_helpers.SAMPLE_QUESTIONS))
    for col, sample in zip(cols, ui_helpers.SAMPLE_QUESTIONS):
        with col:
            st.button(
                sample,
                key=f"sample_{sample}",
                on_click=_fill_sample_question,
                args=(sample,),
                use_container_width=True,
            )

    with st.form("query_form"):
        question = st.text_input(
            "Ask a question",
            key="question_input",
            placeholder="e.g. How many stores does DMart operate?",
        )
        st.caption("Tip: name the company for the best results.")
        submitted = st.form_submit_button("Ask")

    if submitted:
        cleaned = question.strip()
        if len(cleaned) < 3 or len(cleaned) > config.MAX_QUESTION_CHARS:
            st.warning(
                f"Please enter a question between 3 and {config.MAX_QUESTION_CHARS} characters."
            )
        elif ui_helpers.session_limit_reached(st.session_state["query_count"]):
            st.warning("Session limit of 20 questions reached. Reload the page to start a new session.")
        else:
            try:
                with st.spinner("Searching reports and drafting answer..."):
                    result = pipeline.answer_question(cleaned, k=config.TOP_K)
                st.session_state["query_count"] += 1
                # Keep only the last 5 QA pairs in browser memory; never write to disk.
                st.session_state["history"] = (
                    st.session_state["history"] + [{"question": cleaned, "result": result}]
                )[-5:]
            except Exception as exc:
                title, message, retry_s = ui_helpers.friendly_error(exc)
                detail = f"{title}: {message}"
                if retry_s is not None:
                    detail += f" Try again in about {retry_s} seconds."
                if title in ("AI quota exceeded", "Request timed out"):
                    st.warning(detail)
                else:
                    st.error(detail)

    history = st.session_state["history"]
    if history:
        latest = history[-1]
        _render_result(latest["result"])

        if len(history) > 1:
            st.subheader("Recent questions (this session)")
            for item in reversed(history[:-1]):
                with st.expander(item["question"]):
                    st.write(item["result"]["answer"])


if __name__ == "__main__":
    main()
