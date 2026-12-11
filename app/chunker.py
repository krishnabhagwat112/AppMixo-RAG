import uuid

from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.schemas import Document, Chunk


def chunk_document(document: Document) -> list[Chunk]:
    """Create heading-aware chunks without splitting code."""

    if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
        raise ValueError("Invalid chunk overlap configuration")

    chunks: list[Chunk] = []

    for section_index, section in enumerate(document.sections):

        buffer: list[str] = []
        word_count = 0
        chunk_index = 0

        def flush():
            nonlocal buffer, word_count, chunk_index

            if not buffer:
                return

            text = "\n\n".join(buffer)

            chunk_id = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{document.url}:{section_index}:{chunk_index}"
            ))

            chunks.append(
                Chunk(
                    id=chunk_id,
                    url=document.url,
                    title=document.title,
                    heading=section.heading,
                    anchor=section.anchor,
                    text=text,
                    content_hash=document.content_hash,
                )
            )

            chunk_index += 1
            buffer = []
            word_count = 0

        for block in section.blocks:

            if block.type == "code":
                # Preserve the complete code block.
                flush()
                buffer.append(block.text)
                flush()
                continue

            if block.type == "table":
                flush()
                buffer.append(block.text)
                flush()
                continue

            words = block.text.split()

            if len(words) > CHUNK_SIZE:
                flush()

                step = CHUNK_SIZE - CHUNK_OVERLAP

                for start in range(0, len(words), step):
                    part = words[start:start + CHUNK_SIZE]

                    buffer.append(" ".join(part))
                    flush()

                    if start + CHUNK_SIZE >= len(words):
                        break

                continue

            if word_count + len(words) > CHUNK_SIZE:
                flush()

            buffer.append(block.text)
            word_count += len(words)

        flush()

    return chunks