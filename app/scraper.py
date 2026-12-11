import hashlib
import logging
import time

from pathlib import Path
from urllib.parse import urlsplit, urlunsplit, urljoin
from urllib.robotparser import RobotFileParser

import httpx

from app.config import (
    RAW_DIR,
    USER_AGENT,
    REQUEST_DELAY,
    REQUEST_TIMEOUT,
)

logger = logging.getLogger(__name__)


def normalize_url(url: str) -> str:
    """Normalize URLs and remove fragments."""

    parsed = urlsplit(url.strip())

    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Invalid URL: {url}")

    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError(f"Invalid URL: {url}")

    return urlunsplit((
        parsed.scheme.lower(),
        parsed.netloc.lower(),
        parsed.path or "/",
        parsed.query,
        "",
    ))


def load_urls(file_path: Path) -> list[str]:
    """Load unique URLs from a text file."""

    urls = []
    seen = set()

    for line in file_path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        line = line.strip()

        if not line or line.startswith("#"):
            continue

        try:
            url = normalize_url(line)
        except ValueError:
            logger.warning("Invalid URL skipped: %s", line)
            continue

        if url in seen:
            logger.info("Duplicate URL skipped: %s", url)
            continue

        seen.add(url)
        urls.append(url)

    return urls


class DocumentationScraper:

    def __init__(self):
        RAW_DIR.mkdir(parents=True, exist_ok=True)

        self.client = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
            follow_redirects=False,
        )

        self.robots_cache = {}
        self.last_request = {}

    @staticmethod
    def get_origin(url: str) -> str:
        parsed = urlsplit(url)
        return f"{parsed.scheme}://{parsed.netloc}"

    def rate_limit(self, url: str, delay: float):
        origin = self.get_origin(url)

        elapsed = (
            time.monotonic()
            - self.last_request.get(origin, 0)
        )

        if elapsed < delay:
            time.sleep(delay - elapsed)

        self.last_request[origin] = time.monotonic()

    def get_robots(self, url: str) -> RobotFileParser:
        origin = self.get_origin(url)

        if origin in self.robots_cache:
            return self.robots_cache[origin]

        robots_url = f"{origin}/robots.txt"

        parser = RobotFileParser()
        parser.set_url(robots_url)

        try:
            self.rate_limit(robots_url, REQUEST_DELAY)
            response = self.client.get(robots_url)

            if response.status_code == 200:
                parser.parse(response.text.splitlines())

            elif response.status_code in (404, 410):
                parser.parse([])

            else:
                parser.disallow_all = True

        except httpx.HTTPError:
            logger.warning(
                "Unable to retrieve robots.txt: %s",
                origin,
            )
            parser.disallow_all = True

        self.robots_cache[origin] = parser

        return parser

    @staticmethod
    def cache_path(url: str) -> Path:
        url_hash = hashlib.sha256(
            url.encode("utf-8")
        ).hexdigest()

        return RAW_DIR / f"{url_hash}.html"

    def fetch(
        self,
        url: str,
        refresh: bool = False,
    ) -> str | None:

        path = self.cache_path(url)

        if path.exists() and not refresh:
            logger.info("Cache hit: %s", url)
            return path.read_text(encoding="utf-8")

        current_url = url

        try:
            for _ in range(6):

                robots = self.get_robots(current_url)

                if not robots.can_fetch(
                    USER_AGENT, current_url
                ):
                    logger.warning(
                        "Blocked by robots.txt: %s",
                        current_url,
                    )
                    return None

                delay = max(
                    REQUEST_DELAY,
                    robots.crawl_delay(USER_AGENT) or 0,
                )

                rate = robots.request_rate(USER_AGENT)

                if rate and rate.requests > 0:
                    delay = max(
                        delay,
                        rate.seconds / rate.requests,
                    )

                self.rate_limit(current_url, delay)

                response = self.client.get(current_url)

                if response.is_redirect:
                    location = response.headers.get("location")

                    if not location:
                        return None

                    current_url = normalize_url(
                        urljoin(current_url, location)
                    )
                    continue

                response.raise_for_status()

                content_type = response.headers.get(
                    "content-type", ""
                ).lower()

                if "html" not in content_type:
                    logger.warning(
                        "Non-HTML page skipped: %s", url
                    )
                    return None

                html = response.text

                temp_path = path.with_suffix(".tmp")
                temp_path.write_text(html, encoding="utf-8")
                temp_path.replace(path)

                logger.info("Downloaded: %s", url)

                return html

            logger.warning("Too many redirects: %s", url)

        except httpx.HTTPStatusError as exc:
            logger.error(
                "HTTP %s: %s",
                exc.response.status_code,
                current_url,
            )

        except (httpx.RequestError, ValueError) as exc:
            logger.error(
                "Request failed: %s | %s",
                current_url,
                exc,
            )

        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.client.close()