"""FastAPI application with SSE streaming, PostgreSQL checkpointing, and static UI."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from src.agent.graph import build_graph
from src.agent.llm import get_langfuse_handler
from src.agent.tools import check_qdrant_health
from src.api.schemas import CitationResponse, HealthResponse, QueryRequest, QueryResponse
from src.config import get_settings
from src.db import check_postgres_health

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Node-name -> friendly live progress message for SSE UI
_NODE_STATUS_LABELS: dict[str, str] = {
    "input_guardrail": "Checking input safety & scope...",
    "router": "Routing query (SQL / RAG / Hybrid)...",
    "sql_agent": "Inspecting schema & executing read-only SQL...",
    "rag_agent": "Retrieving chunks (BM25 + Qdrant RRF + Cross-Encoder)...",
    "synthesizer": "Synthesizing grounded answer with citations...",
    "grounding_verifier": "Verifying every numeric claim against provenance...",
    "refuse": "Blocked / out-of-scope query...",
}

# Runtime state initialized during FastAPI lifespan
_app_state: dict[str, Any] = {
    "pool": None,
    "checkpointer": None,
    "graphs": {},
}


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize AsyncPostgresSaver checkpointer (with clean fallback to MemorySaver)."""
    settings = get_settings()
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        pool = AsyncConnectionPool(
            conninfo=settings.postgres_psycopg_dsn,
            min_size=1,
            max_size=10,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=False,
        )
        await pool.open(wait=True, timeout=10.0)
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
        _app_state["pool"] = pool
        _app_state["checkpointer"] = checkpointer
        logger.info("Initialized LangGraph AsyncPostgresSaver checkpointer on PostgreSQL.")
    except Exception as exc:
        logger.warning(
            "PostgreSQL checkpointer unavailable (%s); falling back to in-memory MemorySaver.",
            exc,
        )
        _app_state["pool"] = None
        _app_state["checkpointer"] = None

    _app_state["graphs"] = {}
    yield

    pool = _app_state.get("pool")
    if pool is not None:
        await pool.close()
        logger.info("Closed PostgreSQL checkpointer connection pool.")


app = FastAPI(
    title="Multimodal Agentic Document & SQL Intelligence System",
    version="1.0.0",
    description="LangGraph orchestrator combining VLM-extracted PostgreSQL financials, Hybrid RAG (BM25 + Qdrant RRF + Cross-Encoder), citation grounding, and Langfuse tracing.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_graph(provider: str | None = None) -> Any:
    settings = get_settings()
    active = provider or settings.llm_provider
    if active not in _app_state["graphs"]:
        _app_state["graphs"][active] = build_graph(
            checkpointer=_app_state.get("checkpointer"),
            provider=active,  # type: ignore[arg-type]
        )
    return _app_state["graphs"][active]


def _enrich_citations(raw_citations: list[dict[str, Any]]) -> list[CitationResponse]:
    settings = get_settings()
    out: list[CitationResponse] = []
    for c in raw_citations:
        doc = str(c.get("doc") or "")
        page = c.get("page")
        pdf_url = None
        if doc.lower().endswith(".pdf") and (settings.raw_pdf_dir / Path(doc).name).exists():
            encoded = quote(Path(doc).name)
            pdf_url = f"/pdf/{encoded}" + (f"#page={int(page)}" if page else "")
        out.append(
            CitationResponse(
                doc=doc,
                page=int(page) if isinstance(page, (int, float)) else None,
                source_type=c.get("source_type", "rag"),
                excerpt=str(c.get("excerpt") or ""),
                pdf_url=pdf_url,
            )
        )
    return out


def _build_config(thread_id: str, tags: list[str] | None = None) -> dict[str, Any]:
    handler = get_langfuse_handler(session_id=thread_id, tags=tags)
    cfg: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    if handler is not None:
        cfg["callbacks"] = [handler]
    return cfg


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_ui() -> HTMLResponse:
    """Serve the built-in single-page interactive SSE client."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>doc-sql-agent API running. Visit <a href='/docs'>/docs</a>.</h1>")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Check PostgreSQL, Qdrant, BM25 index, and PDF corpus health."""
    settings = get_settings()
    pg = check_postgres_health()
    qd = check_qdrant_health(settings)
    bm25_ok = settings.bm25_index_path.exists()
    pdf_count = len(list(settings.raw_pdf_dir.glob("*.pdf"))) if settings.raw_pdf_dir.exists() else 0

    all_ok = pg.get("status") == "ok" and qd.get("status") == "ok" and bm25_ok
    any_ok = pg.get("status") == "ok" or qd.get("status") == "ok"
    overall = "ok" if all_ok else ("degraded" if any_ok else "error")

    return HealthResponse(
        status=overall,  # type: ignore[arg-type]
        postgres=pg,
        qdrant=qd,
        bm25_loaded=bm25_ok,
        llm_provider=settings.llm_provider,
        langfuse_enabled=settings.langfuse_enabled,
        pdfs_available=pdf_count,
    )


@app.get("/pdf/{filename}", include_in_schema=False)
async def get_pdf(filename: str) -> FileResponse:
    """Safely serve indexed PDFs so citation links open directly to the cited page."""
    settings = get_settings()
    safe_name = Path(filename).name
    target = (settings.raw_pdf_dir / safe_name).resolve()
    root = settings.raw_pdf_dir.resolve()
    if not target.exists() or target.parent != root or target.suffix.lower() != ".pdf":
        raise HTTPException(status_code=404, detail="PDF document not found.")
    return FileResponse(path=str(target), media_type="application/pdf", filename=safe_name)


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest) -> QueryResponse:
    """Execute the LangGraph pipeline synchronously and return strict structured JSON."""
    settings = get_settings()
    thread_id = req.thread_id or f"thread-{uuid.uuid4().hex[:12]}"
    provider = req.provider or settings.llm_provider
    graph = _get_graph(provider)
    config = _build_config(thread_id, tags=["api", "query", provider])

    t0 = time.perf_counter()
    try:
        result_state = await graph.ainvoke({"query": req.query, "thread_id": thread_id}, config=config)
    except Exception as exc:
        logger.exception("Pipeline error on /query")
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    final = result_state.get("final_response") or {}
    return QueryResponse(
        thread_id=thread_id,
        query=req.query,
        route=final.get("route", result_state.get("route", "hybrid")),
        answer=final.get("answer", result_state.get("draft_answer", "")),
        sql_used=final.get("sql_used", result_state.get("sql_query")),
        citations=_enrich_citations(final.get("citations", [])),
        confidence=float(final.get("confidence", 0.0)),
        is_grounded=bool(final.get("is_grounded", False)),
        sql_retries=int(final.get("sql_retries", 0)),
        verification_notes=final.get("verification_notes"),
        latency_ms=elapsed_ms,
        node_timings_ms=final.get("node_timings_ms", {}),
        retrieved_chunks_count=int(final.get("retrieved_chunks_count", 0)),
        provider=provider,
    )


@app.post("/query/stream")
async def query_stream_endpoint(req: QueryRequest) -> EventSourceResponse:
    """Stream live LangGraph node progress and final structured response via SSE."""
    settings = get_settings()
    thread_id = req.thread_id or f"thread-{uuid.uuid4().hex[:12]}"
    provider = req.provider or settings.llm_provider
    graph = _get_graph(provider)
    config = _build_config(thread_id, tags=["api", "stream", provider])

    async def event_generator() -> AsyncIterator[dict[str, str]]:
        t0 = time.perf_counter()
        final_state: dict[str, Any] = {}
        try:
            yield {
                "event": "status",
                "data": json.dumps({"node": "start", "message": "Starting agent graph...", "thread_id": thread_id}),
            }

            async for event in graph.astream_events(
                {"query": req.query, "thread_id": thread_id},
                config=config,
                version="v2",
            ):
                etype = event.get("event", "")
                name = event.get("name", "")
                if etype == "on_chain_start" and name in _NODE_STATUS_LABELS:
                    yield {
                        "event": "status",
                        "data": json.dumps({"node": name, "message": _NODE_STATUS_LABELS[name]}),
                    }
                elif etype == "on_chain_end" and name in _NODE_STATUS_LABELS:
                    output = event.get("data", {}).get("output") or {}
                    if isinstance(output, dict):
                        final_state.update(output)
                        meta: dict[str, Any] = {"node": name}
                        if name == "router" and "route" in output:
                            meta["route"] = output["route"]
                            meta["reason"] = output.get("route_reason", "")
                        elif name == "sql_agent":
                            meta["sql_used"] = output.get("sql_query")
                            meta["sql_error"] = output.get("sql_error")
                            meta["retries"] = output.get("sql_retries", 0)
                        elif name == "rag_agent":
                            meta["chunks_retrieved"] = len(output.get("retrieved_chunks") or [])
                        elif name == "grounding_verifier":
                            meta["is_grounded"] = output.get("is_grounded", False)
                        yield {"event": "node_complete", "data": json.dumps(meta)}
                elif etype == "on_chat_model_stream":
                    # Stream incremental tokens only from synthesizer node
                    tags = event.get("tags") or []
                    meta_info = event.get("metadata") or {}
                    if meta_info.get("langgraph_node") == "synthesizer":
                        chunk = event.get("data", {}).get("chunk")
                        token = getattr(chunk, "content", None)
                        if isinstance(token, str) and token:
                            yield {"event": "token", "data": json.dumps({"token": token})}

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            final = final_state.get("final_response") or {}
            payload = QueryResponse(
                thread_id=thread_id,
                query=req.query,
                route=final.get("route", final_state.get("route", "hybrid")),
                answer=final.get("answer", final_state.get("draft_answer", "")),
                sql_used=final.get("sql_used", final_state.get("sql_query")),
                citations=_enrich_citations(final.get("citations", [])),
                confidence=float(final.get("confidence", 0.0)),
                is_grounded=bool(final.get("is_grounded", False)),
                sql_retries=int(final.get("sql_retries", 0)),
                verification_notes=final.get("verification_notes"),
                latency_ms=elapsed_ms,
                node_timings_ms=final.get("node_timings_ms", {}),
                retrieved_chunks_count=int(final.get("retrieved_chunks_count", 0)),
                provider=provider,
            )
            yield {"event": "final", "data": payload.model_dump_json()}
        except Exception as exc:
            logger.exception("Streaming error on /query/stream")
            yield {"event": "error", "data": json.dumps({"error": str(exc)})}

    return EventSourceResponse(event_generator())
