"""BM25 keyword retrieval and Reciprocal Rank Fusion (RRF) hybrid search."""

from collections import defaultdict
import re
from typing import Callable

from docmind import config, embeddings, store  # store sets OpenMP thread limits before faiss
import faiss
import numpy as np
from rank_bm25 import BM25Okapi

# Fixed stopword set so BM25 focuses on content terms rather than question glue words.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "of", "is", "are", "was", "were",
        "what", "which", "who", "how", "many", "much", "does", "did", "do",
        "for", "in", "on", "at", "to", "and", "or", "by", "with",
        "its", "it", "has", "have", "had", "be", "been", "as", "from", "that", "this",
    }
)

# Keep formatted numbers ("20,075.87") and alphanumeric codes ("fy26") as single tokens.
_TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?|[a-z0-9]+")

# Fixed hybrid search parameters (chosen in advance, not tuned on eval results).
_CANDIDATE_DEPTH = 50
_RRF_K_CONST = 60


def tokenize(text: str) -> list[str]:
    """Lowercase, keep numbers/codes intact, drop stopwords, and strip simple plurals."""
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        # Strip one trailing "s" from longer alphabetic tokens as a minimal stemmer.
        if len(tok) > 3 and tok.endswith("s") and not any(ch.isdigit() for ch in tok):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


def build_bm25(chunks: list[dict], use_prefix: bool = True) -> BM25Okapi:
    """Build an in-memory BM25Okapi index over tokenized chunk text (with company label)."""
    if not chunks:
        raise ValueError("Cannot build a BM25 index from an empty chunk list.")
    corpus = [tokenize(embeddings.embedding_text(c, use_prefix=use_prefix)) for c in chunks]
    return BM25Okapi(corpus)


def bm25_search_in_memory(
    bm25: BM25Okapi,
    chunks: list[dict],
    query: str,
    k: int = config.TOP_K,
) -> list[dict]:
    """Return top-k non-zero BM25 matches in the standard store result format."""
    if k <= 0 or not chunks:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)
    # Sort descending by BM25 score and keep only positive matches.
    ranked_indices = sorted(
        (idx for idx, s in enumerate(scores) if float(s) > 0.0),
        key=lambda idx: float(scores[idx]),
        reverse=True,
    )[:k]

    results: list[dict] = []
    for idx in ranked_indices:
        chunk = chunks[idx]
        results.append(
            {
                "doc": chunk["doc"],
                "page": chunk["page"],
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "score": float(scores[idx]),
                "rank": len(results) + 1,
            }
        )
    return results


def rrf_fuse(
    rank_lists: list[list[str]],
    k_const: int = _RRF_K_CONST,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """Fuse ranked chunk_id lists via Reciprocal Rank Fusion, returning (chunk_id, score)."""
    if top_n <= 0:
        return []

    fused_scores: dict[str, float] = defaultdict(float)
    best_ranks: dict[str, int] = {}

    for rank_list in rank_lists:
        for rank, chunk_id in enumerate(rank_list, start=1):
            fused_scores[chunk_id] += 1.0 / (k_const + rank)
            if chunk_id not in best_ranks or rank < best_ranks[chunk_id]:
                best_ranks[chunk_id] = rank

    # Break exact RRF score ties by better individual rank, then deterministically by chunk_id.
    ordered_ids = sorted(
        fused_scores,
        key=lambda cid: (-fused_scores[cid], best_ranks[cid], cid),
    )[:top_n]
    return [(cid, fused_scores[cid]) for cid in ordered_ids]


def hybrid_search_in_memory(
    index: faiss.Index,
    chunks: list[dict],
    bm25: BM25Okapi,
    query: str,
    k: int = config.TOP_K,
    embed_fn: Callable[[str], np.ndarray] | None = None,
) -> list[dict]:
    """Fuse top-50 dense and top-50 BM25 candidates via RRF and return the top-k chunks."""
    if k <= 0 or not chunks:
        return []

    active_embed_fn = embed_fn if embed_fn is not None else embeddings.embed_query
    dense_hits = store.search_in_memory(
        index, chunks, query, k=_CANDIDATE_DEPTH, embed_fn=active_embed_fn
    )
    bm25_hits = bm25_search_in_memory(bm25, chunks, query, k=_CANDIDATE_DEPTH)

    fused = rrf_fuse(
        [
            [hit["chunk_id"] for hit in dense_hits],
            [hit["chunk_id"] for hit in bm25_hits],
        ],
        k_const=_RRF_K_CONST,
        top_n=k,
    )

    chunk_by_id = {c["chunk_id"]: c for c in chunks}
    dense_scores = {hit["chunk_id"]: hit["score"] for hit in dense_hits}
    bm25_scores = {hit["chunk_id"]: hit["score"] for hit in bm25_hits}

    results: list[dict] = []
    for rank, (cid, fused_score) in enumerate(fused, start=1):
        chunk = chunk_by_id[cid]
        results.append(
            {
                "doc": chunk["doc"],
                "page": chunk["page"],
                "chunk_id": cid,
                "text": chunk["text"],
                "score": float(fused_score),
                "dense_score": dense_scores.get(cid),
                "bm25_score": bm25_scores.get(cid),
                "rank": rank,
            }
        )
    return results


# Cache (index, chunks, bm25) keyed by index dir, embedding model, and loader/builder
# callables so production runs load/build once while isolated test fakes stay clean.
_HYBRID_CACHE: dict[tuple, tuple[faiss.Index, list[dict], BM25Okapi]] = {}


def _get_hybrid_state() -> tuple[faiss.Index, list[dict], BM25Okapi]:
    """Load saved index/chunks once and build BM25 using meta.json's use_company_prefix."""
    cache_key = (
        str(config.INDEX_DIR),
        config.EMBEDDING_MODEL,
        store.load_index,
        build_bm25,
    )
    if cache_key not in _HYBRID_CACHE:
        index, chunks, meta = store.load_index()
        use_prefix = bool(meta.get("use_company_prefix", True))
        bm25 = build_bm25(chunks, use_prefix=use_prefix)
        _HYBRID_CACHE[cache_key] = (index, chunks, bm25)
    return _HYBRID_CACHE[cache_key]


def get_search_fn(mode: str | None = None) -> Callable[..., list[dict]]:
    """Return store.search for 'dense', or a cached RRF hybrid search closure for 'hybrid'."""
    resolved_mode = config.validate_retrieval_mode(
        mode if mode is not None else config.RETRIEVAL_MODE
    )
    if resolved_mode == "dense":
        return store.search

    index, chunks, bm25 = _get_hybrid_state()

    def _hybrid_search(query: str, k: int = config.TOP_K) -> list[dict]:
        return hybrid_search_in_memory(index, chunks, bm25, query, k=k)

    return _hybrid_search
