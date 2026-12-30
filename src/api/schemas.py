"""FastAPI Request & Response Pydantic schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request body for POST /query and POST /query/stream."""

    query: str = Field(..., min_length=1, max_length=2000, description="User question.")
    thread_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional conversation thread ID for multi-turn memory.",
    )
    provider: Literal["gemini", "ollama"] | None = Field(
        default=None,
        description="Optional override for LLM provider ('gemini' or 'ollama').",
    )


class CitationResponse(BaseModel):
    """Citation object exposed by the API."""

    doc: str
    page: int | None = None
    source_type: Literal["sql", "rag", "chart"] = "rag"
    excerpt: str = ""
    pdf_url: str | None = None


class QueryResponse(BaseModel):
    """Strict structured JSON response returned by POST /query."""

    thread_id: str
    query: str
    route: Literal["sql_only", "rag_only", "hybrid", "refuse"]
    answer: str
    sql_used: str | None = None
    citations: list[CitationResponse] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    is_grounded: bool = True
    sql_retries: int = 0
    verification_notes: str | None = None
    latency_ms: float = 0.0
    node_timings_ms: dict[str, float] = Field(default_factory=dict)
    retrieved_chunks_count: int = 0
    provider: str = "gemini"


class HealthResponse(BaseModel):
    """System dependency health status."""

    status: Literal["ok", "degraded", "error"]
    postgres: dict[str, Any]
    qdrant: dict[str, Any]
    bm25_loaded: bool
    llm_provider: str
    langfuse_enabled: bool
    pdfs_available: int
