"""LangGraph AgentState TypedDict and internal Pydantic models."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

RouteType = Literal["sql_only", "rag_only", "hybrid", "refuse"]
EMPTY_SQL_RESULT = "Query returned 0 rows."


def _merge_dicts(left: dict[str, float] | None, right: dict[str, float] | None) -> dict[str, float]:
    """Reducer allowing parallel LangGraph branches (sql_agent + rag_agent) to record timings safely."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class AgentState(TypedDict, total=False):
    """Stateful execution payload passed across LangGraph nodes."""

    query: str
    resolved_query: str
    thread_id: str
    conversation_history: list[dict[str, str]]
    query_filters: dict[str, Any]
    guardrail_passed: bool
    guardrail_reason: str | None
    route: RouteType
    route_reason: str | None
    sql_query: str | None
    sql_result: str | None
    sql_rows: list[dict[str, Any]]
    sql_error: str | None
    sql_retries: int
    sql_citations: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    draft_answer: str
    citations: list[dict[str, Any]]
    is_grounded: bool
    verification_notes: str | None
    confidence: float
    final_response: dict[str, Any]
    node_timings_ms: Annotated[dict[str, float], _merge_dicts]


class GuardrailDecision(BaseModel):
    """Structured output for input guardrail classifier."""

    allowed: bool = Field(description="True if safe and in-scope for financial report Q&A.")
    category: Literal["in_scope", "prompt_injection", "out_of_scope", "harmful"] = Field(
        description="Classification category."
    )
    reason: str = Field(description="Brief explanation of the decision.")


class RouterDecision(BaseModel):
    """Structured output for query router."""

    route: RouteType = Field(
        description=(
            "sql_only for exact numeric/tabular/aggregation/comparison queries; "
            "rag_only for qualitative commentary, guidance, risks, strategy; "
            "hybrid when BOTH exact numbers/rankings AND qualitative explanation are needed; "
            "refuse for unanswerable/off-topic/out-of-corpus queries."
        )
    )
    resolved_query: str = Field(
        description="Self-contained query rewriting any follow-up pronouns using conversation history."
    )
    companies: list[str] = Field(
        default_factory=list,
        description="Canonical company names mentioned: 'Apple', 'Microsoft', or empty if unspecified.",
    )
    fiscal_years: list[int] = Field(
        default_factory=list,
        description="4-digit fiscal years mentioned, e.g. [2025].",
    )
    quarters: list[str] = Field(
        default_factory=list,
        description="Quarters mentioned: 'Q1', 'Q2', 'Q3', 'Q4', 'FY'.",
    )
    reason: str = Field(description="One-sentence rationale for the routing decision.")


class SQLGeneration(BaseModel):
    """Structured output for Text-to-SQL generation."""

    sql_query: str = Field(description="A single valid read-only PostgreSQL SELECT query.")
    explanation: str = Field(description="Brief rationale for tables and filters selected.")


class CitationItem(BaseModel):
    """Structured provenance item attached to every factual answer."""

    doc: str = Field(description="PDF filename or SQL source table/doc.")
    page: int | None = Field(default=None, description="1-indexed PDF page number if known.")
    source_type: Literal["sql", "rag", "chart"] = Field(default="rag")
    excerpt: str = Field(default="", description="Short verbatim snippet or SQL row excerpt.")


class SynthesizedAnswer(BaseModel):
    """Strict structured output from Synthesizer node."""

    answer: str = Field(
        description="Clear, concise answer grounded strictly in SQL outputs and retrieved chunks."
    )
    citations: list[CitationItem] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    insufficient_data: bool = Field(
        default=False,
        description="Set True if the provided SQL output and chunks cannot answer the question.",
    )
