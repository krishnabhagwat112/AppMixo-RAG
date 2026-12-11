
import re
from collections import defaultdict

from rank_bm25 import BM25Okapi

from app.config import TOP_K, RETRIEVAL_K
from app.vector_store import (
    semantic_search,
    get_all_chunks,
)


RRF_CONSTANT = 60


def tokenize(text: str) -> list[str]:
    """Tokenize text for keyword retrieval."""

    return re.findall(
        r"[a-zA-Z0-9_]+",
        text.lower(),
    )


def keyword_search(
    query: str,
    top_k: int = RETRIEVAL_K,
) -> list[dict]:
    """Retrieve relevant chunks using BM25."""

    chunks = get_all_chunks()

    if not chunks:
        return []

    corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(corpus)

    scores = bm25.get_scores(tokenize(query))

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )

    results = []

    for index in ranked_indices[:top_k]:

        if scores[index] <= 0:
            continue

        chunk = dict(chunks[index])
        chunk["bm25_score"] = float(scores[index])

        results.append(chunk)

    return results


def hybrid_search(
    query: str,
    top_k: int = TOP_K,
) -> list[dict]:
    """
    Combine semantic and keyword retrieval using
    Reciprocal Rank Fusion (RRF).
    """

    if not query.strip():
        return []

    semantic_results = semantic_search(
        query,
        top_k=RETRIEVAL_K,
    )

    keyword_results = keyword_search(
        query,
        top_k=RETRIEVAL_K,
    )

    scores = defaultdict(float)
    chunk_lookup = {}

    for results in (semantic_results, keyword_results):

        for rank, chunk in enumerate(results, start=1):

            chunk_id = chunk["id"]

            scores[chunk_id] += (
                1.0 / (RRF_CONSTANT + rank)
            )

            if chunk_id not in chunk_lookup:
                chunk_lookup[chunk_id] = dict(chunk)
            else:
                chunk_lookup[chunk_id].update(chunk)

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True,
    )

    final_results = []

    for chunk_id in ranked_ids[:top_k]:

        chunk = chunk_lookup[chunk_id]
        chunk["rrf_score"] = scores[chunk_id]

        final_results.append(chunk)

    return final_results
