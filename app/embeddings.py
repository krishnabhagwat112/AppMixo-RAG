
import logging
import time
import re
from functools import lru_cache

from google import genai
from google.genai import types, errors

from app.config import GEMINI_API_KEY, EMBEDDING_MODEL


logger = logging.getLogger(__name__)

EMBEDDING_DIMENSIONS = 768
REQUEST_DELAY = 0.8
MAX_RETRIES = 5


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    """Initialize the Gemini API client."""

    if not GEMINI_API_KEY:
        raise ValueError("Gemini API key is missing.")

    return genai.Client(api_key=GEMINI_API_KEY)


def _embed(text: str) -> list[float]:
    """Generate embeddings with rate-limit handling."""

    client = get_client()

    for attempt in range(MAX_RETRIES + 1):

        try:
            time.sleep(REQUEST_DELAY)

            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=text,
                config=types.EmbedContentConfig(
                    output_dimensionality=EMBEDDING_DIMENSIONS,
                ),
            )

            if not response.embeddings:
                raise RuntimeError("No embedding returned.")

            vector = list(
                response.embeddings[0].values or []
            )

            if len(vector) != EMBEDDING_DIMENSIONS:
                raise RuntimeError(
                    f"Unexpected embedding dimension: {len(vector)}"
                )

            return vector

        except errors.ClientError as exc:

            if exc.code != 429:
                raise

            if attempt == MAX_RETRIES:
                raise

            match = re.search(
                r"retry in\s+([\d.]+)s",
                str(exc),
                re.IGNORECASE,
            )

            wait_time = (
                float(match.group(1)) + 2
                if match
                else 60
            )

            logger.warning(
                "Rate limit reached. Retrying in %.1f seconds. "
                "Attempt %d/%d",
                wait_time,
                attempt + 1,
                MAX_RETRIES,
            )

            time.sleep(wait_time)

    raise RuntimeError("Embedding retry limit exceeded.")


def embed_documents(
    texts: list[str],
) -> list[list[float]]:
    """Generate embeddings for documentation chunks."""

    embeddings = []

    for index, text in enumerate(texts, start=1):

        vector = _embed(
            f"title: none | text: {text}"
        )

        embeddings.append(vector)

        logger.info(
            "Generated embeddings: %d/%d",
            index,
            len(texts),
        )

    return embeddings


def embed_query(question: str) -> list[float]:
    """Generate a retrieval query embedding."""

    return _embed(
        f"task: question answering | query: {question}"
    )
