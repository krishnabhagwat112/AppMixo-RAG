import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env", encoding="utf-8-sig")

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

URLS_FILE = DATA_DIR / "urls.txt"
QUESTIONS_FILE = DATA_DIR / "questions.json"

# Gemini configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")

# Embedding configuration
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "gemini-embedding-001"
)

# ChromaDB configuration
CHROMA_PATH = BASE_DIR / os.getenv(
    "CHROMA_PATH", "data/chroma_db"
)

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME", "appmixo_docs"
)

# Chunking configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# Retrieval configuration
TOP_K = int(os.getenv("TOP_K", "5"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "20"))

# Scraping configuration
USER_AGENT = "AppMixoDocsRAG/1.0"
REQUEST_DELAY = float(os.getenv("REQUEST_DELAY", "2"))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "30"))

# API configuration
API_URL = os.getenv(
    "API_URL", "http://127.0.0.1:8000"
)


def initialize_directories() -> None:
    """Create required application directories."""

    for directory in (
        DATA_DIR,
        RAW_DIR,
        PROCESSED_DIR,
        CHROMA_PATH,
    ):
        directory.mkdir(parents=True, exist_ok=True)