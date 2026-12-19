"""End-to-end RAG query pipeline combining FAISS retrieval and grounded generation."""

import re
import time
from typing import Callable

from docmind import config, generate
from docmind.retrieval import get_search_fn

_CITATION_GROUP_RE = re.compile(r"\[([\d,\s]+)\]")


def _extract_cited_sources(answer: str, retrieved: list[dict]) -> list[dict]:
    """Return unique valid retrieved chunks cited as [n] in the answer, in order."""
    sources: list[dict] = []
    seen_indices: set[int] = set()

    for group in _CITATION_GROUP_RE.findall(answer):
        for raw_num in group.split(","):
            raw_num = raw_num.strip()
            if not raw_num.isdigit():
                continue
            num = int(raw_num)
            # Ignore out-of-range citations (e.g. [9] when only 5 chunks were retrieved).
            if num < 1 or num > len(retrieved) or num in seen_indices:
                continue
            seen_indices.add(num)
            chunk = retrieved[num - 1]
            sources.append(
                {
                    "doc": chunk["doc"],
                    "page": chunk["page"],
                    "chunk_id": chunk["chunk_id"],
                    "score": chunk["score"],
                    "text": chunk["text"],
                }
            )

    return sources


def answer_question(
    question: str,
    k: int = config.TOP_K,
    search_fn: Callable[..., list[dict]] | None = None,
    llm_fn: Callable[[str], str] = generate.call_llm,
    retrieval_mode: str | None = None,
) -> dict:
    """Retrieve top-k chunks, generate a grounded answer, and verify citations."""
    active_mode = config.validate_retrieval_mode(
        retrieval_mode if retrieval_mode is not None else config.RETRIEVAL_MODE
    )
    active_search = search_fn if search_fn is not None else get_search_fn(active_mode)

    t_total_start = time.perf_counter()

    t_ret_start = time.perf_counter()
    retrieved = active_search(question, k=k)
    retrieval_ms = (time.perf_counter() - t_ret_start) * 1000

    prompt = generate.build_prompt(question, retrieved)

    t_llm_start = time.perf_counter()
    answer = llm_fn(prompt).strip()
    llm_ms = (time.perf_counter() - t_llm_start) * 1000

    refused = answer.startswith(generate.REFUSAL_TEXT)
    sources = [] if refused else _extract_cited_sources(answer, retrieved)
    # Flag answers that make claims without citing any valid context block.
    uncited = (not refused) and (len(sources) == 0)
    retrieved_chunk_ids = [chunk.get("chunk_id", "") for chunk in retrieved]

    total_ms = (time.perf_counter() - t_total_start) * 1000

    return {
        "question": question,
        "answer": answer,
        "refused": refused,
        "sources": sources,
        "retrieved": retrieved,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "retrieval_mode": active_mode,
        "uncited": uncited,
        "latency_ms": {
            "retrieval": round(retrieval_ms, 2),
            "llm": round(llm_ms, 2),
            "total": round(total_ms, 2),
        },
    }


if __name__ == "__main__":
    try:
        config.require_api_key()
        config.require_llm_model()
    except RuntimeError as exc:
        print(exc)
        raise SystemExit(0)

    questions = [
        "What was Trent's total income in FY26?",
        "How many stores does DMart operate?",
        "What was Nykaa's GMV in FY2026?",
        "What committees does the board of directors have?",
        "What is the CEO's favourite colour?",
    ]

    for question in questions:
        result = answer_question(question)
        print("=" * 80)
        print(f"Question: {result['question']}")
        print(f"Answer: {result['answer']}")
        print(f"Refused: {result['refused']} | Uncited: {result['uncited']}")
        print("Cited sources:")
        if not result["sources"]:
            print("  (none)")
        for src in result["sources"]:
            print(f"  - {src['doc']} (p.{src['page']}) | score={src['score']:.4f}")
        lat = result["latency_ms"]
        print(
            f"Latency (ms): retrieval={lat['retrieval']:.1f}, "
            f"llm={lat['llm']:.1f}, total={lat['total']:.1f}"
        )
