from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Chunk(StrictModel):
    id: str
    document_id: str
    ordinal: int
    text: str
    source: str
    page: int | None = None
    section: str | None = None


class Document(StrictModel):
    id: str
    name: str
    sha256: str
    size: int
    created_at: str
    chunks: int
    index_status: Literal["pending", "indexed", "error"]


class Hit(StrictModel):
    chunk: Chunk
    score: float
    method: Literal["bm25", "dense"]


class SearchRequest(StrictModel):
    question: str = Field(min_length=1, max_length=4000)
    method: Literal["bm25", "dense"] = "dense"
    top_k: int = Field(5, ge=1, le=20)


class AskRequest(SearchRequest):
    mode: Literal["documents", "operations"] = "documents"


class Citation(StrictModel):
    chunk_id: str
    source: str
    page: int | None = None
    section: str | None = None
    quote: str


class Claim(StrictModel):
    chunk_id: str
    quote: str = Field(min_length=1, max_length=2000)


class GeneratedAnswer(StrictModel):
    abstain: bool
    claims: list[Claim] = Field(default_factory=list, max_length=10)


class SQLResult(StrictModel):
    query: str
    columns: list[str]
    rows: list[list[str | int | float | None]]
    truncated: bool
    evidence_id: str = "sql:operations"


class Answer(StrictModel):
    answer: str
    abstained: bool
    citations: list[Citation] = Field(default_factory=list)
    passages: list[Hit] = Field(default_factory=list)
    sql: SQLResult | None = None
    route: str = "documents"
    warnings: list[str] = Field(default_factory=list)
    routing_source: Literal["none", "deterministic", "llm", "fallback"] = "none"
    tool_calls: int = 0
