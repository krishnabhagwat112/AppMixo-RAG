import argparse
import hashlib
import logging

from app.config import (
    URLS_FILE,
    PROCESSED_DIR,
    initialize_directories,
)

from app.scraper import (
    DocumentationScraper,
    load_urls,
)

from app.parser import parse_document


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def main():

    parser = argparse.ArgumentParser(
        description="Documentation ingestion pipeline"
    )

    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Refetch cached documentation pages",
    )

    args = parser.parse_args()

    initialize_directories()

    urls = load_urls(URLS_FILE)

    if not urls:
        logger.error("No valid URLs found in urls.txt")
        raise SystemExit(1)

    successful = 0
    failed = 0

    with DocumentationScraper() as scraper:

        for url in urls:

            html = scraper.fetch(
                url,
                refresh=args.refresh,
            )

            if html is None:
                failed += 1
                continue

            try:
                document = parse_document(url, html)

                if not document.sections:
                    logger.warning(
                        "No useful content found: %s",
                        url,
                    )
                    failed += 1
                    continue

                filename = hashlib.sha256(
                    url.encode("utf-8")
                ).hexdigest()

                output_path = (
                    PROCESSED_DIR / f"{filename}.json"
                )

                temp_path = output_path.with_suffix(".tmp")

                temp_path.write_text(
                    document.model_dump_json(indent=2),
                    encoding="utf-8",
                )

                temp_path.replace(output_path)

                successful += 1

                logger.info(
                    "Parsed %s | Sections: %d",
                    url,
                    len(document.sections),
                )

            except Exception:
                logger.exception(
                    "Parsing failed: %s", url
                )
                failed += 1

    logger.info("----- Ingestion Summary -----")
    logger.info("Unique URLs: %d", len(urls))
    logger.info("Successful: %d", successful)
    logger.info("Failed: %d", failed)

    if successful == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()