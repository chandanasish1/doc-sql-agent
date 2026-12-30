"""Core agent tools: Hybrid RAG (BM25 + Qdrant RRF + Cross-Encoder) & safe read-only Text-to-SQL."""

from __future__ import annotations

import logging
import pickle
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import sqlparse
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
from sentence_transformers import CrossEncoder, SentenceTransformer
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from src.agent.state import EMPTY_SQL_RESULT
from src.config import Settings, get_settings
from src.db import get_readonly_engine
from src.ingestion.vector_indexer import tokenize_financial_text

logger = logging.getLogger(__name__)

# BGE retrieval prompt recommended by BAAI/bge-small-en-v1.5
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Forbidden SQL tokens / functions (defense-in-depth on top of read-only Postgres role)
_FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE|"
    r"COPY|EXECUTE|EXEC|CALL|SET|RESET|LOCK|VACUUM|ANALYZE|REINDEX|CLUSTER|"
    r"INTO\s+OUTFILE|INTO\s+DUMPFILE|PG_SLEEP|PG_READ_FILE|PG_LS_DIR|"
    r"PG_TERMINATE_BACKEND|PG_CANCEL_BACKEND|LO_IMPORT|LO_EXPORT|DBLINK"
    r")\b",
    re.IGNORECASE,
)


class SQLSecurityError(ValueError):
    """Raised when a generated SQL query violates the read-only safety policy."""


def validate_readonly_sql(sql: str, default_limit: int = 200) -> str:
    """Validate that SQL is a single read-only SELECT/CTE query and enforce a safe LIMIT.

    Raises:
        SQLSecurityError: If empty, multi-statement, non-SELECT, or contains write/admin keywords.
    """
    if not sql or not sql.strip():
        raise SQLSecurityError("SQL query is empty.")

    # Strip markdown code fences if an LLM accidentally wrapped the SQL
    cleaned = sql.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    # Strip SQL comments before inspection to prevent comment-based bypasses
    no_comments = sqlparse.format(cleaned, strip_comments=True).strip()
    if not no_comments:
        raise SQLSecurityError("SQL query contains only comments.")

    # Reject multi-statement queries (allow optional single trailing semicolon)
    statements = [s.strip() for s in sqlparse.split(no_comments) if s.strip()]
    if len(statements) != 1:
        raise SQLSecurityError(f"Only a single SQL statement is allowed (got {len(statements)}).")

    stmt_str = statements[0].rstrip(";").strip()
    if ";" in stmt_str:
        raise SQLSecurityError("Multiple statements / embedded semicolons are forbidden.")

    # Parse root statement type
    parsed = sqlparse.parse(stmt_str)
    if not parsed:
        raise SQLSecurityError("Failed to parse SQL statement.")
    first_token = parsed[0].token_first(skip_ws=True, skip_cm=True)
    if first_token is None or first_token.normalized.upper() not in ("SELECT", "WITH"):
        raise SQLSecurityError(
            f"Only SELECT (or WITH ... SELECT) statements are permitted, got '{first_token}'."
        )

    # Reject forbidden DDL/DML/admin keywords anywhere outside single-quoted string literals
    outside_strings = re.sub(r"'(?:''|[^'])*'", "''", stmt_str)
    match = _FORBIDDEN_SQL_KEYWORDS.search(outside_strings)
    if match:
        raise SQLSecurityError(f"Forbidden SQL keyword/function detected: '{match.group(0).upper()}'.")

    # Disallow PostgreSQL system catalogs unless strictly necessary (block pg_shadow / pg_authid / etc.)
    if re.search(r"\b(pg_shadow|pg_authid|pg_roles|pg_user|information_schema)\b", outside_strings, re.I):
        raise SQLSecurityError("Access to system catalogs is forbidden.")

    # Enforce safe row cap if query lacks explicit LIMIT
    if not re.search(r"\bLIMIT\s+\d+\b", outside_strings, re.IGNORECASE):
        stmt_str = f"{stmt_str}\nLIMIT {default_limit}"

    return stmt_str


def execute_safe_sql(
    sql: str,
    engine: Engine | None = None,
    default_limit: int = 200,
) -> tuple[str, list[dict[str, Any]], str]:
    """Validate and execute a read-only SELECT query against PostgreSQL.

    Returns:
        Tuple of (sanitized_sql, rows_as_dicts, formatted_markdown_table).
    """
    safe_sql = validate_readonly_sql(sql, default_limit=default_limit)
    eng = engine or get_readonly_engine()

    with eng.connect() as conn:
        result = conn.execute(text(safe_sql))
        columns = list(result.keys())
        raw_rows = result.fetchmany(default_limit)

    rows = [
        {col: (float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else val) for col, val in zip(columns, r)}
        for r in raw_rows
    ]
    # Keep integers clean for display (e.g. fiscal_year=2025, page_num=1)
    for r in rows:
        for k, v in list(r.items()):
            if isinstance(v, float) and v.is_integer() and k in ("fiscal_year", "page_num", "id"):
                r[k] = int(v)

    formatted = format_sql_rows(columns, rows)
    return safe_sql, rows, formatted


def format_sql_rows(columns: list[str], rows: list[dict[str, Any]]) -> str:
    """Format SQL query results as a clean markdown table for LLM synthesis."""
    if not rows:
        return EMPTY_SQL_RESULT
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows[:50]:
        vals = []
        for c in columns:
            v = row.get(c)
            if isinstance(v, float):
                vals.append(f"{v:,.4f}".rstrip("0").rstrip("."))
            else:
                vals.append(str(v) if v is not None else "NULL")
        body.append("| " + " | ".join(vals) + " |")
    suffix = f"\n*(Showing first 50 of {len(rows)} rows)*" if len(rows) > 50 else ""
    return "\n".join([header, sep, *body]) + suffix


# ---------------------------------------------------------------------------
# Hybrid Retrieval: Dense (Qdrant) + Sparse (BM25) -> RRF (k=60) -> Rerank
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    k: int = 60,
    id_key: str = "chunk_id",
) -> list[dict[str, Any]]:
    """Fuse multiple ranked candidate lists using RRF: sum(1 / (k + rank_i)).

    Ranks are 1-based. Preserves metadata dict from first occurrence and adds `rrf_score`.
    """
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}

    for rlist in ranked_lists:
        for rank_idx, doc in enumerate(rlist, start=1):
            doc_id = str(doc.get(id_key) or f"{doc.get('doc_name')}|p{doc.get('page_num')}|{doc.get('text', '')[:60]}")
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank_idx))
            if doc_id not in items:
                items[doc_id] = dict(doc)

    fused = []
    for doc_id, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        entry = items[doc_id]
        entry["rrf_score"] = round(score, 6)
        fused.append(entry)
    return fused


def _matches_metadata_filters(chunk: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """Check whether a BM25 chunk dict satisfies optional company/year/quarter/doc filters."""
    if not filters:
        return True
    for key, expected in filters.items():
        if expected is None or expected == [] or expected == "":
            continue
        actual = chunk.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _build_qdrant_filter(filters: dict[str, Any] | None) -> Filter | None:
    """Convert metadata filter dict to a Qdrant Filter."""
    if not filters:
        return None
    conditions = []
    for key, expected in filters.items():
        if expected is None or expected == [] or expected == "":
            continue
        if isinstance(expected, (list, tuple, set)):
            conditions.append(FieldCondition(key=key, match=MatchAny(any=list(expected))))
        else:
            conditions.append(FieldCondition(key=key, match=MatchValue(value=expected)))
    return Filter(must=conditions) if conditions else None


@lru_cache(maxsize=1)
def _load_embedder(model_name: str) -> SentenceTransformer:
    # Keep embeddings on CPU so local Ollama receives the full GPU VRAM
    return SentenceTransformer(model_name, device="cpu")


@lru_cache(maxsize=1)
def _load_reranker(model_name: str) -> CrossEncoder:
    # Keep reranker on CPU so local Ollama receives the full GPU VRAM
    return CrossEncoder(model_name, device="cpu")


@lru_cache(maxsize=1)
def _load_qdrant(url: str, api_key: str) -> QdrantClient:
    return QdrantClient(url=url, api_key=api_key or None, timeout=20.0)


@lru_cache(maxsize=1)
def _load_bm25_bundle(path_str: str, mtime: float) -> dict[str, Any]:
    with Path(path_str).open("rb") as f:
        return pickle.load(f)


def check_qdrant_health(settings: Settings | None = None) -> dict[str, Any]:
    """Verify Qdrant connectivity and indexed chunk count."""
    cfg = settings or get_settings()
    try:
        client = _load_qdrant(cfg.qdrant_url, cfg.qdrant_api_key)
        exists = client.collection_exists(cfg.qdrant_collection)
        if not exists:
            return {"status": "ok", "collection": cfg.qdrant_collection, "points": 0, "exists": False}
        info = client.get_collection(cfg.qdrant_collection)
        return {
            "status": "ok",
            "collection": cfg.qdrant_collection,
            "points": int(info.points_count or 0),
            "exists": True,
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


class HybridRetriever:
    """BM25 + Qdrant dense search -> RRF fusion (k=60) -> Cross-Encoder reranking."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def _dense_search(self, query: str, filters: dict[str, Any] | None, top_k: int) -> list[dict[str, Any]]:
        try:
            client = _load_qdrant(self.settings.qdrant_url, self.settings.qdrant_api_key)
            if not client.collection_exists(self.settings.qdrant_collection):
                logger.warning("Qdrant collection '%s' does not exist.", self.settings.qdrant_collection)
                return []
            embedder = _load_embedder(self.settings.embedding_model)
            prefixed = _BGE_QUERY_PREFIX + query if "bge" in self.settings.embedding_model.lower() else query
            qvec = embedder.encode(prefixed, normalize_embeddings=True).tolist()
            qfilter = _build_qdrant_filter(filters)

            # Handle both qdrant-client >= 1.10 (query_points) and older (search)
            if hasattr(client, "query_points"):
                resp = client.query_points(
                    collection_name=self.settings.qdrant_collection,
                    query=qvec,
                    query_filter=qfilter,
                    limit=top_k,
                    with_payload=True,
                )
                hits = resp.points
            else:
                hits = client.search(
                    collection_name=self.settings.qdrant_collection,
                    query_vector=qvec,
                    query_filter=qfilter,
                    limit=top_k,
                    with_payload=True,
                )

            results = []
            for h in hits:
                payload = dict(h.payload or {})
                payload["dense_score"] = round(float(h.score), 6)
                results.append(payload)
            return results
        except Exception as exc:
            logger.error("Dense Qdrant search failed: %s", exc)
            return []

    def _sparse_search(self, query: str, filters: dict[str, Any] | None, top_k: int) -> list[dict[str, Any]]:
        path = self.settings.bm25_index_path
        if not path.exists():
            logger.warning("BM25 index file not found at %s", path)
            return []
        try:
            bundle = _load_bm25_bundle(str(path), path.stat().st_mtime)
            bm25 = bundle["bm25"]
            chunks = bundle["chunks"]
            tokens = tokenize_financial_text(query)
            if not tokens:
                return []
            raw_scores = bm25.get_scores(tokens)
            scored: list[tuple[float, dict[str, Any]]] = []
            for score, chunk in zip(raw_scores, chunks):
                if score <= 0:
                    continue
                if not _matches_metadata_filters(chunk, filters):
                    continue
                scored.append((float(score), chunk))
            scored.sort(key=lambda kv: kv[0], reverse=True)
            out = []
            for score, chunk in scored[:top_k]:
                entry = dict(chunk)
                entry["bm25_score"] = round(score, 6)
                out.append(entry)
            return out
        except Exception as exc:
            logger.error("Sparse BM25 search failed: %s", exc)
            return []

    def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        use_reranker: bool = True,
    ) -> list[dict[str, Any]]:
        """Run hybrid retrieval (dense + BM25 -> RRF -> cross-encoder rerank)."""
        final_k = top_k or self.settings.top_k_final
        dense = self._dense_search(query, filters, self.settings.top_k_dense)
        sparse = self._sparse_search(query, filters, self.settings.top_k_sparse)

        # Fallback: if metadata filter yielded nothing, broaden gracefully without filter
        if not dense and not sparse and filters:
            logger.info("Filtered retrieval returned 0 chunks (%s); retrying unfiltered.", filters)
            dense = self._dense_search(query, None, self.settings.top_k_dense)
            sparse = self._sparse_search(query, None, self.settings.top_k_sparse)

        if not dense and not sparse:
            return []

        fused = reciprocal_rank_fusion([dense, sparse], k=self.settings.rrf_k)
        candidates = fused[: self.settings.top_k_rerank]

        if use_reranker and candidates:
            try:
                reranker = _load_reranker(self.settings.reranker_model)
                pairs = [(query, c["text"]) for c in candidates]
                ce_scores = reranker.predict(pairs)
                for c, s in zip(candidates, ce_scores):
                    c["rerank_score"] = round(float(s), 6)
                    c["score"] = round(float(s), 6)
                candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
            except Exception as exc:
                logger.warning("Cross-encoder reranking failed (%s); falling back to RRF scores.", exc)
                for c in candidates:
                    c["score"] = c["rrf_score"]
        else:
            for c in candidates:
                c["score"] = c["rrf_score"]

        # Return normalized schema expected by AgentState
        return [
            {
                "chunk_id": c.get("chunk_id", ""),
                "text": c.get("text", ""),
                "doc": c.get("doc_name", ""),
                "company": c.get("company", ""),
                "fiscal_year": c.get("fiscal_year"),
                "quarter": c.get("quarter", ""),
                "page": int(c.get("page_num", 1)),
                "score": float(c.get("score", 0.0)),
                "rrf_score": float(c.get("rrf_score", 0.0)),
                "rerank_score": float(c["rerank_score"]) if "rerank_score" in c else None,
            }
            for c in candidates[:final_k]
        ]


def hybrid_retrieve(
    query: str,
    filters: dict[str, Any] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Convenience functional wrapper matching the project specification."""
    return HybridRetriever().retrieve(query=query, filters=filters, top_k=top_k)
