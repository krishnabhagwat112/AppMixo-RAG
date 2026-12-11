from chromadb.config import Settings
import logging
from functools import lru_cache

import chromadb

from app.config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)

from app.schemas import Chunk, Document
from app.embeddings import embed_documents, embed_query
from app.chunker import chunk_document


logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_collection():
    """Initialize and validate the ChromaDB collection."""

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH),
        settings=Settings(
            anonymized_telemetry=False
        ),
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": EMBEDDING_MODEL,
        },
    )

    metadata = collection.metadata or {}
    stored_model = metadata.get("embedding_model")

    if stored_model != EMBEDDING_MODEL:
        raise RuntimeError(
            f"Embedding model mismatch. "
            f"Stored: {stored_model!r}, "
            f"Expected: {EMBEDDING_MODEL!r}. "
            f"Collection: {COLLECTION_NAME!r}"
        )

    return collection

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": EMBEDDING_MODEL,
        },
        embedding_function=None,
    )

    if collection.metadata.get("embedding_model") != EMBEDDING_MODEL:
        raise RuntimeError(
            "Embedding model changed. Rebuild the index."
        )

    return collection


def index_document(document: Document) -> int:
    """Index a document and replace its outdated chunks."""

    collection = get_collection()

    chunks = chunk_document(document)

    if not chunks:
        return 0

    existing = collection.get(
        where={"url": document.url},
        include=["metadatas"],
    )

    existing_ids = set(existing["ids"])
    new_ids = {chunk.id for chunk in chunks}

    existing_metadata = existing.get("metadatas") or []

    unchanged = (
        existing_ids == new_ids
        and bool(existing_metadata)
        and all(
            item["content_hash"] == document.content_hash
            for item in existing_metadata
        )
    )

    if unchanged:
        logger.info("Unchanged document skipped: %s", document.url)
        return 0

    texts = [
        f"{chunk.title}\n{chunk.heading}\n{chunk.text}"
        for chunk in chunks
    ]

    embeddings = embed_documents(texts)

    collection.upsert(
        ids=[chunk.id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "url": chunk.url,
                "title": chunk.title,
                "heading": chunk.heading,
                "anchor": chunk.anchor,
                "content_hash": chunk.content_hash,
            }
            for chunk in chunks
        ],
    )

    stale_ids = existing_ids - new_ids

    if stale_ids:
        collection.delete(ids=list(stale_ids))

    logger.info(
        "Indexed %d chunks | Removed %d stale chunks | %s",
        len(chunks),
        len(stale_ids),
        document.url,
    )

    return len(chunks)


def semantic_search(question: str, top_k: int = 5) -> list[dict]:
    """Retrieve semantically relevant chunks."""

    collection = get_collection()

    count = collection.count()

    if count == 0:
        return []

    results = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )

    return [
        {
            "id": chunk_id,
            "text": text,
            "metadata": metadata,
            "distance": distance,
        }
        for chunk_id, text, metadata, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]


def get_all_chunks() -> list[dict]:
    """Return indexed chunks for keyword retrieval."""

    collection = get_collection()

    results = collection.get(
        include=["documents", "metadatas"]
    )

    return [
        {
            "id": chunk_id,
            "text": text,
            "metadata": metadata,
        }
        for chunk_id, text, metadata in zip(
            results["ids"],
            results["documents"],
            results["metadatas"],
        )
    ]