import hashlib
import logging

from app.config import (
    PROCESSED_DIR,
    URLS_FILE,
    initialize_directories,
)
from app.schemas import Document
from app.scraper import load_urls
from app.vector_store import index_document, get_collection


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def main():

    initialize_directories()

    urls = load_urls(URLS_FILE)

    total_indexed = 0
    processed = 0

    for url in urls:

        filename = hashlib.sha256(
            url.encode("utf-8")
        ).hexdigest()

        path = PROCESSED_DIR / f"{filename}.json"

        if not path.exists():
            continue

        document = Document.model_validate_json(
            path.read_text(encoding="utf-8")
        )

        total_indexed += index_document(document)
        processed += 1

    if processed == 0:
        raise RuntimeError(
            "No processed documents found. Run ingest.py first."
        )

    logger.info("----- Indexing Summary -----")
    logger.info("Documents processed: %d", processed)
    logger.info("Chunks indexed: %d", total_indexed)
    logger.info(
        "Total stored chunks: %d",
        get_collection().count(),
    )


if __name__ == "__main__":
    main()