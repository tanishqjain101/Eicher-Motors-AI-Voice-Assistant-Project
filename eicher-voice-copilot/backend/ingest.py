"""Manual ingestion for the local Eicher RAG store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANUALS_DIR = PROJECT_ROOT / "data" / "manuals"
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"
INDEX_PATH = VECTOR_STORE_DIR / "manuals.faiss"
METADATA_PATH = VECTOR_STORE_DIR / "metadata.json"
CONFIG_PATH = VECTOR_STORE_DIR / "config.json"

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
CHUNK_WORDS = 650
CHUNK_OVERLAP_WORDS = 80


def _read_txt(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [{"text": text, "page_number": None}]


def _read_pdf(path: Path) -> list[dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []

    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({"text": text, "page_number": page_index})

    return pages


def _chunk_text(text: str, chunk_words: int = CHUNK_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = max(end - CHUNK_OVERLAP_WORDS, start + 1)

    return chunks


def _load_documents() -> tuple[list[str], list[dict[str, Any]], int]:
    texts: list[str] = []
    metadata: list[dict[str, Any]] = []
    files_processed = 0

    MANUALS_DIR.mkdir(parents=True, exist_ok=True)

    manual_files = sorted(
        path
        for path in MANUALS_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".txt", ".pdf"}
    )

    for manual_path in manual_files:
        pages = (
            _read_pdf(manual_path)
            if manual_path.suffix.lower() == ".pdf"
            else _read_txt(manual_path)
        )
        file_had_text = False

        for page in pages:
            chunks = _chunk_text(page["text"])
            for chunk_index, chunk in enumerate(chunks):
                file_had_text = True
                texts.append(chunk)
                metadata.append(
                    {
                        "filename": manual_path.name,
                        "page_number": page["page_number"],
                        "chunk_index": chunk_index,
                        "text": chunk,
                    }
                )

        if file_had_text:
            files_processed += 1

    return texts, metadata, files_processed


def _embed_texts(texts: list[str]):
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=8,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype="float32")


def ingest_manuals() -> dict[str, Any]:
    """Read manuals, create embeddings, and save a FAISS vector store."""
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

    texts, metadata, files_processed = _load_documents()
    chunks_created = len(texts)

    if chunks_created == 0:
        METADATA_PATH.write_text("[]\n", encoding="utf-8")
        CONFIG_PATH.write_text(
            json.dumps(
                {
                    "embedding_model": EMBEDDING_MODEL_NAME,
                    "chunk_words": CHUNK_WORDS,
                    "chunk_overlap_words": CHUNK_OVERLAP_WORDS,
                    "index_file": INDEX_PATH.name,
                    "metadata_file": METADATA_PATH.name,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return {
            "files_processed": files_processed,
            "chunks_created": chunks_created,
            "vector_store_path": str(VECTOR_STORE_DIR),
        }

    embeddings = _embed_texts(texts)
    import faiss

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    CONFIG_PATH.write_text(
        json.dumps(
            {
                "embedding_model": EMBEDDING_MODEL_NAME,
                "chunk_words": CHUNK_WORDS,
                "chunk_overlap_words": CHUNK_OVERLAP_WORDS,
                "index_file": INDEX_PATH.name,
                "metadata_file": METADATA_PATH.name,
                "embedding_dimension": int(embeddings.shape[1]),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "files_processed": files_processed,
        "chunks_created": chunks_created,
        "vector_store_path": str(VECTOR_STORE_DIR),
    }


if __name__ == "__main__":
    print(json.dumps(ingest_manuals(), indent=2))
