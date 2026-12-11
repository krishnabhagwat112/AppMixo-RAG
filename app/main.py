
import logging
import re

from fastapi import FastAPI, HTTPException

from app.config import TOP_K
from app.schemas import QuestionRequest, AnswerResponse
from app.vector_store import get_collection
from app.retriever import hybrid_search
from app.generator import generate_answer


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


app = FastAPI(
    title="Kubernetes Documentation RAG API",
    description=(
        "Documentation-grounded question answering "
        "using Kubernetes v1.33 documentation."
    ),
    version="1.0.0",
)


def is_greeting(question: str) -> bool:
    """Identify standalone conversational greetings."""

    normalized = re.sub(
        r"[^\w\s]",
        "",
        question.lower(),
    )

    normalized = " ".join(normalized.split())

    greetings = {
        "hi",
        "hii",
        "hiii",
        "hey",
        "hello",
        "helloo",
        "hello there",
        "hi there",
        "hey there",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you",
        "how are you doing",
    }

    return normalized in greetings


@app.get("/")
def root():
    """Return basic API information."""

    return {
        "service": "Kubernetes Documentation RAG API",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health")
def health():
    """Check vector database availability."""

    try:

        collection = get_collection()
        chunk_count = collection.count()

        return {
            "status": (
                "healthy" if chunk_count > 0 else "empty"
            ),
            "indexed_chunks": chunk_count,
        }

    except Exception:

        logger.exception("Vector database health check failed.")

        raise HTTPException(
            status_code=503,
            detail="Vector database is unavailable.",
        )


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    """Answer questions using retrieved documentation."""

    question = request.question.strip()

    # Handle standalone greetings without retrieval
    # or external LLM requests.

    if is_greeting(question):

        return AnswerResponse(
            answer=(
                "Hello! I am your Kubernetes documentation "
                "assistant. You can ask me questions about "
                "Pods, Deployments, Services, ConfigMaps, "
                "Secrets and Kubernetes health probes."
            ),
            refused=False,
            sources=[],
        )

    # Retrieve relevant documentation.

    try:

        chunks = hybrid_search(
            question,
            top_k=TOP_K,
        )

    except Exception:

        logger.exception("Documentation retrieval failed.")

        raise HTTPException(
            status_code=503,
            detail=(
                "Documentation retrieval is temporarily "
                "unavailable. Please try again."
            ),
        )

    # Generate a grounded answer with validated citations.

    try:

        return generate_answer(
            question=question,
            chunks=chunks,
        )

    except Exception:

        logger.exception("Answer generation failed.")

        raise HTTPException(
            status_code=502,
            detail=(
                "Answer generation is temporarily "
                "unavailable. Please try again."
            ),
        )
