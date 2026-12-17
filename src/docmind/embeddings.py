"""Sentence-transformer embedding helpers with L2 normalization."""

import numpy as np
from sentence_transformers import SentenceTransformer

from docmind import config

# Cache the loaded model in-process so repeated calls do not reload weights from disk.
_model: SentenceTransformer | None = None
_loaded_model_name: str | None = None


def load_model() -> SentenceTransformer:
    """Load config.EMBEDDING_MODEL once and reuse the cached instance."""
    global _model, _loaded_model_name
    if _model is None or _loaded_model_name != config.EMBEDDING_MODEL:
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
        _loaded_model_name = config.EMBEDDING_MODEL
    return _model


def embedding_text(chunk: dict, use_prefix: bool | None = None) -> str:
    """Build the string to embed without mutating the chunk's stored text."""
    # None defers to config so experiments can override prefixing without mutating config.
    should_prefix = config.USE_COMPANY_PREFIX if use_prefix is None else use_prefix
    if should_prefix:
        label = config.company_label(chunk["doc"])
        return f"Company: {label}\n{chunk['text']}"
    return chunk["text"]


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts into a float32 L2-normalized array so dot product equals cosine."""
    model = load_model()
    if not texts:
        dim = model.get_sentence_embedding_dimension()
        return np.empty((0, dim), dtype=np.float32)

    vectors = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    # FAISS expects contiguous float32 arrays.
    return np.asarray(vectors, dtype=np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string into a normalized float32 array of shape (1, dim)."""
    model = load_model()
    vector = model.encode(
        [query],
        batch_size=1,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.asarray(vector, dtype=np.float32)
