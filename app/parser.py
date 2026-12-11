import hashlib
import json

from bs4 import BeautifulSoup, Tag

from app.schemas import ContentBlock, Section, Document


HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}

CLUTTER_SELECTORS = (
    "nav, footer, script, style, noscript, "
    "button, svg, form, "
    "[role='navigation'], "
    ".sidebar, .breadcrumb, .breadcrumbs, "
    ".cookie-banner, .pagination, .headerlink"
)


def clean_text(element: Tag) -> str:
    """Normalize ordinary prose whitespace."""

    return " ".join(
        element.get_text(" ", strip=True).split()
    )


def extract_table(element: Tag) -> str:
    """Convert table rows into structured text."""

    rows = []

    for row in element.find_all("tr"):
        cells = row.find_all(["th", "td"])

        values = [
            clean_text(cell)
            for cell in cells
        ]

        if values:
            rows.append(" | ".join(values))

    return "\n".join(rows)


def parse_document(url: str, html: str) -> Document:
    """Convert HTML into heading-aware documentation."""

    soup = BeautifulSoup(html, "html.parser")

    title = (
        soup.title.get_text(strip=True)
        if soup.title
        else url
    )

    # Select the primary documentation container.
    content = (
        soup.select_one("main article")
        or soup.select_one("article")
        or soup.select_one("[role='main']")
        or soup.select_one("main")
        or soup.body
        or soup
    )

    # Remove clutter without modifying code blocks.
    for element in content.select(CLUTTER_SELECTORS):
        if not element.find_parent("pre"):
            element.decompose()

    sections = []
    current = Section(heading=title)

    def add_block(block_type: str, text: str):
        if text.strip():
            current.blocks.append(
                ContentBlock(
                    type=block_type,
                    text=text,
                )
            )

    def walk(element: Tag, in_note: bool = False):
        nonlocal current

        name = element.name

        if name in HEADINGS:
            if current.blocks:
                sections.append(current)

            heading = clean_text(element)

            current = Section(
                heading=heading or title,
                anchor=element.get("id", ""),
            )

            return

        if name == "pre":
            # Do not strip or normalize code whitespace.
            code = element.find("code")

            text = (
                code.get_text()
                if code is not None
                else element.get_text()
            )

            add_block("code", text)
            return

        if name == "table":
            add_block("table", extract_table(element))
            return

        if name in ("ul", "ol"):
            items = element.find_all(
                "li", recursive=False
            )

            for index, item in enumerate(items, start=1):
                prefix = (
                    f"{index}."
                    if name == "ol"
                    else "-"
                )

                if item.find("pre"):
                    add_block("list", prefix)
                    for child in item.children:
                        if isinstance(child, Tag):
                            walk(child, in_note)
                        elif str(child).strip():
                            add_block(
                                "list",
                                str(child).strip(),
                            )
                else:
                    add_block(
                        "list",
                        f"{prefix} {clean_text(item)}",
                    )

            return

        if name == "p":
            add_block(
                "note" if in_note else "text",
                clean_text(element),
            )
            return

        classes = element.get("class", [])

        is_note = in_note or any(
            value in classes
            for value in (
                "admonition",
                "note",
                "warning",
                "tip",
                "alert",
            )
        )

        if name == "blockquote":
            is_note = True

        children = [
            child
            for child in element.children
            if isinstance(child, Tag)
        ]

        if children:
            for child in element.children:
                if isinstance(child, Tag):
                    walk(child, is_note)
                elif str(child).strip():
                    add_block(
                        "note" if is_note else "text",
                        str(child).strip(),
                    )
        else:
            add_block(
                "note" if is_note else "text",
                clean_text(element),
            )

    walk(content)

    if current.blocks:
        sections.append(current)

    # Hash useful content instead of raw HTML.
    serialized = json.dumps(
        {
            "title": title,
            "sections": [
                section.model_dump()
                for section in sections
            ],
        },
        sort_keys=True,
        ensure_ascii=False,
    )

    content_hash = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    return Document(
        url=url,
        title=title,
        content_hash=content_hash,
        sections=sections,
    )