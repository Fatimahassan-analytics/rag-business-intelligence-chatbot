"""RAG Business Intelligence Chatbot.

NumPy vector storage and cosine similarity retrieval.
Document embeddings are saved locally in NPZ format.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np

from data import (
    PROJECT_ROOT,
    VECTOR_STORE_DIR,
    DEFAULT_TOP_K,
    ensure_dirs,
    get_pdf_files,
    extract_text_from_pdf,
    chunk_text,
    embed_texts,
    embed_query,
)

COLLECTION_NAME = "rag_corpus"


class SimpleVectorStore:
    """Store document chunks, sources and embeddings."""

    def __init__(self, persist_path: Path | None = None):
        self.persist_path = persist_path or (
            VECTOR_STORE_DIR / "simple_store.npz"
        )
        self.chunks: list[str] = []
        self.sources: list[str] = []
        self.embeddings: np.ndarray | None = None

    def add(
        self,
        chunks: list[str],
        sources: list[str],
        embeddings: np.ndarray
    ) -> None:

        if self.embeddings is None:
            self.embeddings = embeddings
            self.chunks = list(chunks)
            self.sources = list(sources)
        else:
            self.chunks.extend(chunks)
            self.sources.extend(sources)
            self.embeddings = np.vstack(
                [self.embeddings, embeddings]
            )

    def query(
        self,
        query_vec: np.ndarray,
        top_k: int = DEFAULT_TOP_K
    ) -> list[tuple[str, str, float]]:

        if self.embeddings is None or not self.chunks:
            return []

        if top_k <= 0:
            return []

        # Calculate cosine similarity
        norms = (
            np.linalg.norm(self.embeddings, axis=1)
            * np.linalg.norm(query_vec)
        )

        similarities = (
            self.embeddings @ query_vec
        ) / np.clip(norms, 1e-9, None)

        # Rank the most relevant document chunks
        top_indices = np.argsort(
            -similarities
        )[:top_k]

        return [
            (
                self.chunks[i],
                self.sources[i],
                float(similarities[i])
            )
            for i in top_indices
        ]

    def save(self) -> None:

        self.persist_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if self.embeddings is None:
            return

        np.savez(
            self.persist_path.with_suffix(".npz"),
            chunks=np.asarray(self.chunks, dtype=str),
            sources=np.asarray(self.sources, dtype=str),
            embeddings=self.embeddings,
        )

    def load(self) -> bool:

        npz_path = self.persist_path.with_suffix(".npz")

        if not npz_path.exists():
            return False

        try:
            with np.load(
                npz_path,
                allow_pickle=False
            ) as data:

                self.chunks = list(data["chunks"])
                self.sources = list(data["sources"])
                self.embeddings = data["embeddings"]

            return True

        except (ValueError, KeyError, OSError):
            return False

    def __len__(self):
        return len(self.chunks)


def build_or_load_store(
    force_rebuild: bool = False
) -> SimpleVectorStore:

    """Build or load the local NumPy vector store."""

    ensure_dirs()
    store = SimpleVectorStore()

    if not force_rebuild and store.load():
        print(f"Loaded {len(store)} document chunks")
        return store

    documents = get_pdf_files()

    if not documents:
        from data import seed_default_pdfs

        seed_default_pdfs()
        documents = get_pdf_files()

    all_chunks: list[str] = []
    all_sources: list[str] = []

    for document in documents:

        text = extract_text_from_pdf(document)
        chunks = chunk_text(text)

        all_chunks.extend(chunks)
        all_sources.extend(
            [document.name] * len(chunks)
        )

        print(f"{document.name}: {len(chunks)} chunks")

    if not all_chunks:
        print("No document content available")
        return store

    embeddings = embed_texts(all_chunks)

    store.add(
        all_chunks,
        all_sources,
        embeddings
    )

    store.save()

    print(f"Stored {len(store)} document chunks")

    return store


def retrieve(
    query: str,
    store: SimpleVectorStore,
    top_k: int = DEFAULT_TOP_K
) -> list[dict]:

    """Retrieve relevant document excerpts and scores."""

    query_vector = embed_query(query)
    results = store.query(query_vector, top_k=top_k)

    return [
        {
            "chunk": chunk,
            "source": source,
            "score": score
        }
        for chunk, source, score in results
    ]

