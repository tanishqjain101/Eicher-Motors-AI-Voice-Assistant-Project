"""Local FAISS retrieval helpers for Eicher manual RAG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"
INDEX_PATH = VECTOR_STORE_DIR / "manuals.faiss"
METADATA_PATH = VECTOR_STORE_DIR / "metadata.json"
CONFIG_PATH = VECTOR_STORE_DIR / "config.json"
DEFAULT_EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

_model: Any | None = None
_index: Any | None = None
_metadata: list[dict[str, Any]] | None = None


def is_rag_ready() -> bool:
    """Return whether a local FAISS index and metadata file exist."""
    return INDEX_PATH.exists() and METADATA_PATH.exists()


def _embedding_model_name() -> str:
    if not CONFIG_PATH.exists():
        return DEFAULT_EMBEDDING_MODEL_NAME

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return config.get("embedding_model", DEFAULT_EMBEDDING_MODEL_NAME)


def _load_model() -> Any:
    global _model

    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(_embedding_model_name())

    return _model


def _load_index() -> Any:
    global _index

    if _index is None:
        if not INDEX_PATH.exists():
            raise FileNotFoundError(f"FAISS index not found: {INDEX_PATH}")
        import faiss

        _index = faiss.read_index(str(INDEX_PATH))

    return _index


def _load_metadata() -> list[dict[str, Any]]:
    global _metadata

    if _metadata is None:
        if not METADATA_PATH.exists():
            raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")
        _metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    return _metadata


def retrieve_sources(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Retrieve relevant manual chunks for a query."""
    if not is_rag_ready():
        return []

    model = _load_model()
    index = _load_index()
    metadata = _load_metadata()
    import numpy as np

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_embedding = np.asarray(query_embedding, dtype="float32")

    scores, indices = index.search(query_embedding, top_k)
    results = []

    for score, metadata_index in zip(scores[0], indices[0]):
        if metadata_index < 0 or metadata_index >= len(metadata):
            continue

        item = dict(metadata[metadata_index])
        item["score"] = float(score)
        results.append(item)

    return results
