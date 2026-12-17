"""FAISS IndexFlatIP vector store persistence and similarity search."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Callable

# Prevent macOS OpenMP abort/segfault when both torch and faiss-cpu bundle libomp.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss
import numpy as np

faiss.omp_set_num_threads(1)

from docmind import config
from docmind.chunking import chunk_pages
from docmind.embeddings import embed_query, embed_texts, embedding_text, load_model
from docmind.ingest import clean_pages, load_all_pdfs


def build_index(
    chunks: list[dict],
    use_prefix: bool | None = None,
) -> faiss.IndexFlatIP:
    """Embed chunks and build an exact inner-product FAISS index."""
    if not chunks:
        raise ValueError("Cannot build a FAISS index from an empty chunk list.")

    texts = [embedding_text(chunk, use_prefix=use_prefix) for chunk in chunks]
    vectors = embed_texts(texts)

    # IndexFlatIP gives exact cosine similarity when vectors are L2-normalized,
    # which is fast enough for ~7,000 chunks without approximation trade-offs.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def _resolve_index_dir(index_dir: str | Path | None) -> Path:
    return Path(index_dir) if index_dir is not None else config.INDEX_DIR


def save_index(
    index: faiss.Index,
    chunks: list[dict],
    index_dir: str | Path | None = None,
) -> Path:
    """Persist index.faiss, chunks.json, and meta.json into index_dir."""
    target_dir = _resolve_index_dir(index_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(target_dir / "index.faiss"))

    # Keep chunks in the exact row order of the FAISS index so integer IDs map 1:1.
    (target_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    meta = {
        "embedding_model": config.EMBEDDING_MODEL,
        "use_company_prefix": config.USE_COMPANY_PREFIX,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "chunk_count": len(chunks),
        "embedding_dim": index.d,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (target_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target_dir


def load_index(
    index_dir: str | Path | None = None,
) -> tuple[faiss.Index, list[dict], dict]:
    """Load index.faiss, chunks.json, and meta.json after verifying consistency."""
    target_dir = _resolve_index_dir(index_dir)
    index_path = target_dir / "index.faiss"
    chunks_path = target_dir / "chunks.json"
    meta_path = target_dir / "meta.json"

    missing = [p.name for p in (index_path, chunks_path, meta_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing index file(s) in {target_dir}: {', '.join(missing)}"
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    # Mixing embeddings from two different models produces meaningless scores.
    if meta.get("embedding_model") != config.EMBEDDING_MODEL:
        raise ValueError(
            f"Embedding model mismatch: index uses {meta.get('embedding_model')!r}, "
            f"but config.EMBEDDING_MODEL is {config.EMBEDDING_MODEL!r}."
        )

    index = faiss.read_index(str(index_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))

    # Guard against out-of-sync files where row IDs would point to wrong citations.
    if len(chunks) != index.ntotal:
        raise ValueError(
            f"Index/chunk count mismatch: chunks.json has {len(chunks)} entries, "
            f"but index.faiss has {index.ntotal} vectors."
        )

    return index, chunks, meta


def search_in_memory(
    index: faiss.Index,
    chunks: list[dict],
    query: str,
    k: int = config.TOP_K,
    embed_fn: Callable[[str], np.ndarray] = embed_query,
) -> list[dict]:
    """Search an in-memory FAISS index without reading or writing any files."""
    if k <= 0 or index.ntotal == 0:
        return []

    query_vec = np.asarray(embed_fn(query), dtype=np.float32)
    scores, indices = index.search(query_vec, k)

    results: list[dict] = []
    for idx, score in zip(indices[0], scores[0]):
        # FAISS pads unused slots with -1 when fewer than k vectors exist.
        if idx == -1:
            continue
        chunk = chunks[int(idx)]
        results.append(
            {
                "doc": chunk["doc"],
                "page": chunk["page"],
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "score": float(score),
                "rank": len(results) + 1,
            }
        )

    return results


def search(
    query: str,
    k: int = config.TOP_K,
    index_dir: str | Path | None = None,
    embed_fn: Callable[[str], np.ndarray] = embed_query,
) -> list[dict]:
    """Return the top-k matching chunks with similarity scores and 1-based ranks."""
    if k <= 0:
        return []

    index, chunks, _ = load_index(index_dir)
    return search_in_memory(index, chunks, query, k=k, embed_fn=embed_fn)


if __name__ == "__main__":
    raw_pages = load_all_pdfs()
    cleaned_pages = clean_pages(raw_pages)
    chunks = chunk_pages(cleaned_pages)

    # Warm up the model once so embed_seconds measures embedding + indexing time cleanly.
    model = load_model()
    t0 = time.perf_counter()
    index = build_index(chunks)
    embed_seconds = time.perf_counter() - t0

    save_index(index, chunks)

    # Inspect how many chunks exceed the model's token limit (truncated during encoding).
    max_seq_len = model.max_seq_length
    texts_for_model = [embedding_text(c) for c in chunks]
    token_ids = model.tokenizer(
        texts_for_model,
        truncation=False,
        add_special_tokens=True,
    )["input_ids"]
    token_lengths = [len(ids) for ids in token_ids]
    over_limit = [
        (length, chunk["chunk_id"])
        for length, chunk in zip(token_lengths, chunks)
        if length > max_seq_len
    ]
    over_limit.sort(reverse=True)

    print("=" * 80)
    print("INDEX BUILD SUMMARY")
    print("=" * 80)
    print(f"Chunks indexed: {len(chunks)}")
    print(f"Embedding dimension: {index.d}")
    print(f"Time to embed & index: {embed_seconds:.2f}s")
    print(f"Model max_seq_length: {max_seq_len} tokens")
    print(f"Chunks exceeding max_seq_length: {len(over_limit)}")
    if over_limit:
        print("Top 3 longest token counts:")
        for rank, (tok_len, chunk_id) in enumerate(over_limit[:3], start=1):
            print(f"  {rank}. {tok_len} tokens ({chunk_id})")

    queries = [
        "What was Trent's total income in FY26?",
        "How many stores does DMart operate?",
        "What was Nykaa's GMV in FY2026?",
        "What committees does the board of directors have?",
        "What is the CEO's favourite colour?",
    ]

    print("\n" + "=" * 80)
    print("SAMPLE RETRIEVAL QUERIES (TOP 3)")
    print("=" * 80)
    for query in queries:
        print(f"\nQuery: {query}")
        print("-" * 80)
        for hit in search(query, k=3):
            snippet = hit["text"][:200].replace("\n", " ")
            print(
                f"  #{hit['rank']} | score={hit['score']:.4f} | "
                f"{hit['doc']} (p.{hit['page']}) | {snippet}"
            )
