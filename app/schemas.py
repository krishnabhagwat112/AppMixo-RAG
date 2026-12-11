from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ContentBlock(BaseModel):
    """Individual documentation content block."""

    type: Literal["text", "code", "list", "table", "note"]
    text: str


class Section(BaseModel):
    """Documentation section."""

    heading: str
    anchor: str = ""
    blocks: list[ContentBlock] = Field(default_factory=list)


class Document(BaseModel):
    """Cleaned documentation page."""

    url: str
    title: str
    content_hash: str
    sections: list[Section] = Field(default_factory=list)


class Chunk(BaseModel):
    """Searchable documentation chunk."""

    id: str
    url: str
    title: str
    heading: str
    anchor: str = ""
    text: str
    content_hash: str


class QuestionRequest(BaseModel):
    """Incoming API request."""

    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value


class SourceReference(BaseModel):
    """Supporting documentation reference."""

    url: str
    title: str
    heading: str
    anchor: str = ""
    chunk_id: str


class AnswerResponse(BaseModel):
    """Standard API response."""

    answer: str
    refused: bool
    sources: list[SourceReference] = Field(default_factory=list)