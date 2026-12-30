"""LangGraph StateGraph wiring: Guardrail -> Router -> [SQL Loop | Hybrid RAG] -> Synthesizer -> Verifier."""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy.exc import SQLAlchemyError

from src.agent.guardrails import has_sql_evidence, run_input_guardrail, verify_grounding
from src.agent.llm import get_query_telemetry, invoke_structured
from src.agent.state import (
    AgentState,
    CitationItem,
    RouterDecision,
    SQLGeneration,
    SynthesizedAnswer,
)
from src.agent.tools import (
    HybridRetriever,
    SQLSecurityError,
    execute_safe_sql,
)
from src.config import get_settings
from src.db import get_schema_context

logger = logging.getLogger(__name__)

_ABSTENTION_MSG = (
    "Insufficient data in indexed reports to answer this question with verified evidence."
)


def _record_timing(node_name: str, started: float) -> dict[str, float]:
    return {node_name: round((time.perf_counter() - started) * 1000.0, 2)}


def build_graph(
    checkpointer: Any | None = None,
    provider: Literal["gemini", "ollama", "hybrid_router"] | None = None,
    use_llm_guardrail: bool = True,
    ollama_model: str | None = None,
) -> Any:
    """Compile the stateful LangGraph workflow.

    Args:
        checkpointer: AsyncPostgresSaver (production) or MemorySaver (local/tests).
        provider: Optional override ('gemini', 'ollama', or 'hybrid_router').
        use_llm_guardrail: Enable secondary LLM scope check after regex rules.
        ollama_model: Optional Ollama model tag override (e.g., for quant ladder benchmarks).
    """
    settings = get_settings()
    active_provider = provider or settings.llm_provider
    is_hybrid_router = active_provider == "hybrid_router"
    retriever = HybridRetriever(settings)

    def _node_provider(node: str, route: str | None = None) -> Literal["gemini", "ollama"]:
        if not is_hybrid_router:
            return active_provider  # type: ignore[return-value]
        if node in ("input_guardrail", "router"):
            return "ollama"
        # Route sql_only, rag_only, and hybrid synthesis directly to Gemini 3.1 Flash-Lite
        # (saves router API calls/tokens at $0 without tanking RAG citation/synthesis accuracy)
        return "gemini"

    # ------------------------------------------------------------------
    # Node 1: Input Guardrail
    # ------------------------------------------------------------------
    def input_guardrail_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["query"]
        decision = run_input_guardrail(
            query,
            provider=active_provider,
            use_llm=use_llm_guardrail,
            ollama_model_override=ollama_model,
        )
        updates: dict[str, Any] = {
            "guardrail_passed": decision.allowed,
            "guardrail_reason": decision.reason,
            "node_timings_ms": _record_timing("input_guardrail", t0),
        }
        if not decision.allowed:
            updates["route"] = "refuse"
            updates["route_reason"] = f"{decision.category}: {decision.reason}"
        return updates

    def route_after_guardrail(state: AgentState) -> str:
        return "router" if state.get("guardrail_passed", False) else "refuse"

    # ------------------------------------------------------------------
    # Node 2: Query Router (resolves follow-ups + extracts metadata filters)
    # ------------------------------------------------------------------
    def router_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["query"]
        history = state.get("conversation_history") or []
        hist_text = "\n".join(
            f"{m.get('role', 'user').upper()}: {m.get('content', '')[:300]}"
            for m in history[-6:]
        )

        router_prov = _node_provider("router")
        messages = [
            SystemMessage(
                content=(
                    "You are a query router for a Multimodal Financial Document & SQL Intelligence System "
                    "indexing **Apple** and **Microsoft** FY2025 (Q1–Q4) quarterly reports.\n"
                    "NOTE: The FY2025 earnings releases ALSO contain **FY2024 prior-year comparative tables, "
                    "Q4 FY2024 Non-GAAP reconciliations (e.g., European State Aid tax charge), and historical "
                    "baseline comparisons** — NEVER refuse questions asking about FY2024 comparative figures "
                    "or reconciliations disclosed inside the FY2025 reports!\n"
                    "Choose the SINGLE best route:\n"
                    "- `sql_only`: Purely quantitative questions requiring exact numbers, sums, averages, "
                    "rankings, min/max quarters, YoY growth, segment revenue, EPS, or chart datapoints.\n"
                    "- `rag_only`: Qualitative questions about strategy, management commentary, risks, "
                    "guidance, product launches, macro headwinds, legal/regulatory disclosures, accounting "
                    "definitions/reconciliations, or 'what drove X' / 'why did X change' explanations when no "
                    "exact dollar lookup is requested.\n"
                    "- `hybrid`: Multi-hop questions needing BOTH exact SQL metrics/comparisons AND "
                    "qualitative explanations/drivers from narrative text (e.g., 'Which quarter had the highest "
                    "revenue and what did management cite?').\n"
                    "- `refuse`: Questions about companies NOT in the corpus (e.g., NVIDIA, Tesla, Amazon), "
                    "future price targets/investment advice, or completely off-topic requests.\n"
                    "If conversation history exists, rewrite pronouns like 'it', 'they', 'that quarter', "
                    "'previous year' into a fully self-contained `resolved_query`."
                )
            ),
            HumanMessage(
                content=(
                    f"Conversation history:\n{hist_text or '(none)'}\n\n"
                    f"Current user query: {query}"
                )
            ),
        ]

        decision: RouterDecision | None = None
        try:
            raw = invoke_structured(
                RouterDecision,
                messages,
                tier="fast",
                provider=router_prov,
                temperature=0.0,
                node_name="router",
                ollama_model_override=ollama_model,
            )
            if isinstance(raw, RouterDecision):
                decision = raw
        except Exception as exc:
            logger.warning("Router structured call failed (%s); defaulting to hybrid.", exc)

        if decision is None:
            decision = RouterDecision(
                route="hybrid",
                resolved_query=query,
                reason="Fallback to hybrid route after router parsing error.",
            )

        return {
            "route": decision.route,
            "route_reason": decision.reason,
            "resolved_query": decision.resolved_query or query,
            "sql_retries": 0,
            "sql_error": None,
            "sql_query": None,
            "sql_result": None,
            "sql_rows": [],
            "sql_citations": [],
            "retrieved_chunks": [],
            # Store extracted filters temporarily on state using metadata dict convention
            "query_filters": {
                "companies": decision.companies,
                "fiscal_years": decision.fiscal_years,
                "quarters": decision.quarters,
            },
            "node_timings_ms": _record_timing("router", t0),
        }

    def route_after_router(state: AgentState) -> list[str] | str:
        route = state.get("route", "hybrid")
        if route == "refuse":
            return "refuse"
        if route == "sql_only":
            return "sql_agent"
        if route == "rag_only":
            return "rag_agent"
        return ["sql_agent", "rag_agent"]

    # ------------------------------------------------------------------
    # Node 3a: Self-Correcting Text-to-SQL Node (max 3 retries)
    # ------------------------------------------------------------------
    def sql_agent_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state.get("resolved_query") or state["query"]
        retries = int(state.get("sql_retries") or 0)
        prev_error = state.get("sql_error")
        prev_sql = state.get("sql_query")

        try:
            schema_ctx = get_schema_context()
        except Exception as exc:
            logger.error("Failed to introspect PostgreSQL schema: %s", exc)
            return {
                "sql_error": f"Database schema unavailable: {exc}",
                "sql_retries": settings.sql_max_retries,
                "sql_result": None,
                "sql_rows": [],
                "node_timings_ms": _record_timing("sql_agent", t0),
            }

        error_feedback = ""
        if prev_error:
            error_feedback = (
                f"\n\n### PREVIOUS ATTEMPT FAILED (Retry {retries}/{settings.sql_max_retries})\n"
                f"Previous SQL:\n```sql\n{prev_sql}\n```\n"
                f"Error traceback:\n```\n{prev_error}\n```\n"
                "Fix the exact syntax, column name, table name, or filter value error above."
            )

        sql_prov = _node_provider("sql_agent")
        messages = [
            SystemMessage(
                content=(
                    "You are an expert PostgreSQL Text-to-SQL engineer.\n"
                    "Generate EXACTLY ONE valid read-only PostgreSQL `SELECT` (or `WITH ... SELECT`) query.\n"
                    "STRICT RULES:\n"
                    "1. Use ONLY the tables, columns, and EXACT categorical strings shown below.\n"
                    "2. Always include `page_num` and `source_doc` in non-aggregated rows (or `ARRAY_AGG`/`STRING_AGG` "
                    "if aggregating) so every figure retains PDF provenance.\n"
                    "3. Use case-insensitive `ILIKE` only when matching metric/segment names if unsure, "
                    "preferring exact values from the list below.\n"
                    "4. For YoY or QoQ changes, use CTEs or `LAG()` / self-joins, and guard divisions with `NULLIF(x, 0)`.\n"
                    "5. Remember `financial_metrics` and `segment_revenue` store BOTH standalone quarters "
                    "(`quarter IN ('Q1','Q2','Q3','Q4')`) AND full-year totals (`quarter = 'FY'`). "
                    "For 'quarter'/'quarterly'/'highest quarter'/'lowest quarter' questions, ALWAYS filter "
                    "`quarter IN ('Q1','Q2','Q3','Q4')`! For 'full-year'/'annual'/'total FY' questions, "
                    "ALWAYS filter `quarter = 'FY'`.\n"
                    "6. Remember monetary figures are normalized to **USD Millions** (EPS is USD, margins are %).\n"
                    "7. For company-wide total revenue, use financial_metrics with metric_name = 'Total Revenue'. "
                    "Use segment_revenue for named business segments or product categories. "
                    "Ranking segment rows by revenue does not rank company-wide quarterly revenue.\n"
                    "8. A metric labeled 'Non-GAAP' is an adjusted measure. Use the exact ordinary metric name for GAAP. "
                    "Metrics labeled 'YTD' are cumulative through that quarter and do not represent standalone-quarter results.\n"
                    "9. NEVER emit DDL/DML (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, etc.) or multiple statements.\n\n"
                    f"{schema_ctx}{error_feedback}"
                )
            ),
            HumanMessage(content=f"Write a PostgreSQL SELECT query to answer:\n{query}"),
        ]

        try:
            gen = invoke_structured(
                SQLGeneration,
                messages,
                tier="primary",
                provider=sql_prov,
                temperature=0.0,
                node_name="sql_agent",
                ollama_model_override=ollama_model,
            )
            candidate_sql = gen.sql_query if isinstance(gen, SQLGeneration) else str(gen)
        except Exception as exc:
            logger.error("SQL LLM generation failed: %s", exc)
            return {
                "sql_error": f"LLM SQL generation error: {exc}",
                "sql_retries": retries + 1,
                "node_timings_ms": _record_timing("sql_agent", t0),
            }

        try:
            safe_sql, rows, formatted = execute_safe_sql(candidate_sql)
            sql_citations: list[dict[str, Any]] = []
            seen_refs: set[tuple[str, int | None]] = set()
            for r in rows[:20]:
                doc = str(r.get("source_doc") or "PostgreSQL")
                page = int(r["page_num"]) if isinstance(r.get("page_num"), (int, float)) else None
                if (doc, page) not in seen_refs:
                    seen_refs.add((doc, page))
                    sql_citations.append(
                        {
                            "doc": doc,
                            "page": page,
                            "source_type": "sql",
                            "excerpt": ", ".join(f"{k}={v}" for k, v in list(r.items())[:5]),
                        }
                    )
            return {
                "sql_query": safe_sql,
                "sql_result": formatted,
                "sql_rows": rows,
                "sql_error": None,
                "sql_citations": sql_citations,
                "node_timings_ms": _record_timing("sql_agent", t0),
            }
        except (SQLSecurityError, SQLAlchemyError, Exception) as exc:
            logger.warning(
                "SQL execution failed (attempt %d/%d): %s",
                retries + 1,
                settings.sql_max_retries,
                exc,
            )
            return {
                "sql_query": candidate_sql,
                "sql_error": str(exc),
                "sql_retries": retries + 1,
                "sql_result": None,
                "sql_rows": [],
                "node_timings_ms": _record_timing("sql_agent", t0),
            }

    def route_after_sql(state: AgentState) -> str:
        if state.get("sql_error") and int(state.get("sql_retries") or 0) < settings.sql_max_retries:
            return "sql_agent"
        return "synthesizer"

    # ------------------------------------------------------------------
    # Node 3b: Hybrid RAG Node (BM25 + Qdrant RRF -> Cross-Encoder)
    # ------------------------------------------------------------------
    def rag_agent_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state.get("resolved_query") or state["query"]
        qfilters = state.get("query_filters") or {}  # type: ignore[typeddict-item]
        companies = qfilters.get("companies") or []
        years = qfilters.get("fiscal_years") or []
        quarters = qfilters.get("quarters") or []

        # Multi-scope retrieval when comparing multiple companies or quarters so neither gets starved!
        all_hits: dict[str, dict[str, Any]] = {}
        scopes: list[dict[str, Any]] = []
        if len(companies) > 1:
            for c in companies:
                sc: dict[str, Any] = {"company": c}
                if len(quarters) == 1:
                    sc["quarter"] = quarters[0]
                if len(years) == 1:
                    sc["fiscal_year"] = years[0]
                scopes.append(sc)
        elif len(quarters) > 1:
            for q in quarters:
                sc = {"quarter": q}
                if len(companies) == 1:
                    sc["company"] = companies[0]
                if len(years) == 1:
                    sc["fiscal_year"] = years[0]
                scopes.append(sc)
        else:
            sc = {}
            if len(companies) == 1:
                sc["company"] = companies[0]
            if len(quarters) == 1:
                sc["quarter"] = quarters[0]
            if len(years) == 1:
                sc["fiscal_year"] = years[0]
            scopes.append(sc)

        per_scope_k = max(3, settings.top_k_final // len(scopes) + 1) if len(scopes) > 1 else settings.top_k_final
        for sc in scopes:
            hits = retriever.retrieve(query=query, filters=sc or None, top_k=per_scope_k)
            for h in hits:
                key = h.get("chunk_id") or f"{h['doc']}:{h['page']}"
                if key not in all_hits or h["score"] > all_hits[key]["score"]:
                    all_hits[key] = h

        ranked = sorted(all_hits.values(), key=lambda x: x["score"], reverse=True)[: max(settings.top_k_final, len(scopes) * 2)]
        return {
            "retrieved_chunks": ranked,
            "node_timings_ms": _record_timing("rag_agent", t0),
        }

    # ------------------------------------------------------------------
    # Node 4: Synthesizer & Citation Verifier
    # ------------------------------------------------------------------
    def synthesizer_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state.get("resolved_query") or state["query"]
        sql_query = state.get("sql_query")
        sql_result = state.get("sql_result")
        sql_error = state.get("sql_error")
        chunks = state.get("retrieved_chunks") or []

        sql_block = "(not executed)"
        if sql_result:
            sql_block = f"SQL Executed:\n```sql\n{sql_query}\n```\nResult:\n{sql_result}"
        elif sql_error:
            sql_block = f"SQL Failed after retries: {sql_error}"

        chunks_block = "\n\n".join(
            f"[Chunk {i+1} | doc={c['doc']} | page={c['page']} | score={c['score']:.3f}]\n{c['text']}"
            for i, c in enumerate(chunks)
        ) or "(no narrative chunks retrieved)"

        # If neither tool returned usable data, abstain cleanly without hallucinating
        has_sql_data = has_sql_evidence(sql_result)
        if not has_sql_data and not chunks:
            return {
                "draft_answer": _ABSTENTION_MSG,
                "citations": [],
                "is_grounded": False,
                "confidence": 0.0,
                "verification_notes": "Both SQL and Hybrid RAG returned empty results.",
                "node_timings_ms": _record_timing("synthesizer", t0),
            }

        route = state.get("route", "hybrid")
        synth_prov = _node_provider("synthesizer", route=route)
        messages = [
            SystemMessage(
                content=(
                    "You are a precision financial analyst synthesizing answers from verified provenance ONLY.\n"
                    "STRICT GROUNDING RULES:\n"
                    "1. Use ONLY numbers and facts explicitly present in the SQL Result and/or Retrieved Chunks below.\n"
                    "2. Do NOT perform unverified mental arithmetic that introduces new numbers not in the context; "
                    "quote exact figures with units (e.g., USD Millions or $ Billions as shown).\n"
                    "3. Cite exact document filenames and 1-indexed PDF page numbers inline (e.g. `[doc.pdf, p. 3]`) "
                    "and populate the `citations` list.\n"
                    "4. If the evidence is insufficient to answer the question accurately, set `insufficient_data=true` "
                    "and explain what is missing."
                )
            ),
            HumanMessage(
                content=(
                    f"Question: {query}\n\n"
                    f"=== SQL EVIDENCE ===\n{sql_block}\n\n"
                    f"=== RETRIEVED DOCUMENT CHUNKS ===\n{chunks_block}"
                )
            ),
        ]

        try:
            synth = invoke_structured(
                SynthesizedAnswer,
                messages,
                tier="primary",
                provider=synth_prov,
                temperature=0.0,
                node_name="synthesizer",
                ollama_model_override=ollama_model,
            )
            if not isinstance(synth, SynthesizedAnswer):
                raise TypeError("Unexpected synthesizer output type.")
        except Exception as exc:
            logger.error("Synthesizer failed: %s", exc)
            return {
                "draft_answer": _ABSTENTION_MSG,
                "citations": [],
                "is_grounded": False,
                "confidence": 0.0,
                "verification_notes": f"Synthesizer error: {exc}",
                "node_timings_ms": _record_timing("synthesizer", t0),
            }

        # Merge LLM citations with guaranteed SQL provenance citations
        citations_out: list[dict[str, Any]] = [
            c.model_dump() if isinstance(c, CitationItem) else dict(c) for c in synth.citations
        ]
        seen = {(c.get("doc"), c.get("page"), c.get("source_type")) for c in citations_out}
        for sc in state.get("sql_citations") or []:
            key = (sc.get("doc"), sc.get("page"), sc.get("source_type"))
            if key not in seen:
                citations_out.append(sc)
                seen.add(key)

        return {
            "draft_answer": synth.answer,
            "citations": citations_out,
            "confidence": float(synth.confidence),
            "verification_notes": "insufficient_data" if synth.insufficient_data else "",
            "node_timings_ms": _record_timing("synthesizer", t0),
        }

    def grounding_verifier_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        draft = state.get("draft_answer") or ""
        citations = list(state.get("citations") or [])
        confidence = float(state.get("confidence") or 0.0)
        route = state.get("route", "hybrid")
        insuff = state.get("verification_notes") == "insufficient_data" or draft == _ABSTENTION_MSG
        grounded, unverified, notes = verify_grounding(
            answer=draft,
            sql_result=state.get("sql_result"),
            retrieved_chunks=state.get("retrieved_chunks") or [],
            insufficient_flag=insuff,
        )

        # Hybrid Router escalation: if local rag_only synthesis fails grounding,
        # re-synthesize on the SAME retrieved evidence with Gemini 3.1 Flash-Lite.
        if is_hybrid_router and not grounded and route == "rag_only":
            query = state.get("resolved_query") or state["query"]
            chunks = state.get("retrieved_chunks") or []
            if chunks:
                chunks_block = "\n\n".join(
                    f"[Chunk {i+1} | doc={c['doc']} | page={c['page']} | score={c['score']:.3f}]\n{c['text']}"
                    for i, c in enumerate(chunks)
                )
                esc_messages = [
                    SystemMessage(
                        content=(
                            "You are a precision financial analyst synthesizing answers from verified provenance ONLY.\n"
                            "STRICT GROUNDING RULES:\n"
                            "1. Use ONLY numbers and facts explicitly present in the Retrieved Chunks below.\n"
                            "2. Do NOT perform unverified mental arithmetic; quote exact figures with units.\n"
                            "3. Cite exact document filenames and 1-indexed PDF page numbers inline (e.g. `[doc.pdf, p. 3]`) "
                            "and populate the `citations` list.\n"
                            "4. If the evidence is insufficient, set `insufficient_data=true`."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Question: {query}\n\n"
                            f"=== PREVIOUS UNGROUNDED DRAFT REJECTED ===\n{notes}\n\n"
                            f"=== RETRIEVED DOCUMENT CHUNKS ===\n{chunks_block}"
                        )
                    ),
                ]
                try:
                    esc_synth = invoke_structured(
                        SynthesizedAnswer,
                        esc_messages,
                        tier="primary",
                        provider="gemini",
                        temperature=0.0,
                        node_name="grounding_escalation",
                    )
                    draft = esc_synth.answer
                    citations = [
                        c.model_dump() if isinstance(c, CitationItem) else dict(c)
                        for c in esc_synth.citations
                    ]
                    confidence = float(esc_synth.confidence)
                    grounded, unverified, notes = verify_grounding(
                        answer=draft,
                        sql_result=state.get("sql_result"),
                        retrieved_chunks=chunks,
                        insufficient_flag=esc_synth.insufficient_data,
                    )
                    notes = f"[escalated_to_gemini] {notes}"
                except Exception as exc:
                    logger.warning("Hybrid grounding escalation to Gemini failed: %s", exc)

        final_answer = draft if grounded else _ABSTENTION_MSG
        confidence = confidence if grounded else 0.0
        citations = citations if grounded else []
        if not grounded and unverified:
            final_answer = (
                f"{_ABSTENTION_MSG} (Verification blocked ungrounded figure(s): {', '.join(unverified)}.)"
            )

        history = list(state.get("conversation_history") or [])
        history.append({"role": "user", "content": state["query"]})
        history.append({"role": "assistant", "content": final_answer})

        t_node = _record_timing("grounding_verifier", t0)
        timings = {**(state.get("node_timings_ms") or {}), **t_node}
        final_resp = {
            "query": state["query"],
            "route": route,
            "answer": final_answer,
            "sql_used": state.get("sql_query"),
            "citations": citations,
            "confidence": round(confidence, 3),
            "is_grounded": grounded,
            "sql_retries": int(state.get("sql_retries") or 0),
            "verification_notes": notes,
            "retrieved_chunks_count": len(state.get("retrieved_chunks") or []),
            "provider": active_provider,
            "node_timings_ms": timings,
            "telemetry": get_query_telemetry(),
        }
        return {
            "is_grounded": grounded,
            "verification_notes": notes,
            "confidence": round(confidence, 3),
            "final_response": final_resp,
            "conversation_history": history[-12:],
            "node_timings_ms": t_node,
        }

    # ------------------------------------------------------------------
    # Node 5: Clean Refusal Node
    # ------------------------------------------------------------------
    def refuse_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not state.get("guardrail_passed", True):
            reason = state.get("guardrail_reason") or "Blocked by input safety guardrail."
        else:
            reason = state.get("route_reason") or "Query outside supported scope."
        msg = (
            f"I cannot fulfill this request. {reason} "
            "Please ask questions about Apple or Microsoft FY2025 quarterly financial reports."
        )
        t_node = _record_timing("refuse", t0)
        timings = {**(state.get("node_timings_ms") or {}), **t_node}
        return {
            "draft_answer": msg,
            "citations": [],
            "is_grounded": True,
            "confidence": 1.0,
            "final_response": {
                "query": state["query"],
                "route": "refuse",
                "answer": msg,
                "sql_used": None,
                "citations": [],
                "confidence": 1.0,
                "is_grounded": True,
                "sql_retries": 0,
                "verification_notes": reason,
                "retrieved_chunks_count": 0,
                "provider": active_provider,
                "node_timings_ms": timings,
                "telemetry": get_query_telemetry(),
            },
            "node_timings_ms": t_node,
        }

    # Wrap the self-correcting SQL retry cycle in a dedicated LangGraph subgraph so
    # hybrid parallel fan-out waits for ALL SQL retries to finish before entering synthesizer.
    sql_sub = StateGraph(AgentState)
    sql_sub.add_node("generate_and_execute_sql", sql_agent_node)
    sql_sub.add_edge(START, "generate_and_execute_sql")
    sql_sub.add_conditional_edges(
        "generate_and_execute_sql",
        route_after_sql,
        {"sql_agent": "generate_and_execute_sql", "synthesizer": END},
    )
    compiled_sql_subgraph = sql_sub.compile()

    def sql_subgraph_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Run self-correcting SQL subgraph and return ONLY SQL-owned keys (safe for parallel fan-out)."""
        out = compiled_sql_subgraph.invoke(state, config=config)
        sql_timing = (out.get("node_timings_ms") or {}).get("sql_agent", 0.0)
        return {
            "sql_query": out.get("sql_query"),
            "sql_result": out.get("sql_result"),
            "sql_rows": out.get("sql_rows") or [],
            "sql_error": out.get("sql_error"),
            "sql_retries": int(out.get("sql_retries") or 0),
            "sql_citations": out.get("sql_citations") or [],
            "node_timings_ms": {"sql_agent": sql_timing},
        }

    # ------------------------------------------------------------------
    # Wire Outer StateGraph
    # ------------------------------------------------------------------
    graph = StateGraph(AgentState)
    graph.add_node("input_guardrail", input_guardrail_node)
    graph.add_node("router", router_node)
    graph.add_node("sql_agent", sql_subgraph_node)
    graph.add_node("rag_agent", rag_agent_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("grounding_verifier", grounding_verifier_node)
    graph.add_node("refuse", refuse_node)

    graph.add_edge(START, "input_guardrail")
    graph.add_conditional_edges(
        "input_guardrail",
        route_after_guardrail,
        {"router": "router", "refuse": "refuse"},
    )
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {
            "sql_agent": "sql_agent",
            "rag_agent": "rag_agent",
            "refuse": "refuse",
        },
    )
    graph.add_edge("sql_agent", "synthesizer")
    graph.add_edge("rag_agent", "synthesizer")
    graph.add_edge("synthesizer", "grounding_verifier")
    graph.add_edge("grounding_verifier", END)
    graph.add_edge("refuse", END)

    cp = checkpointer if checkpointer is not None else MemorySaver()
    return graph.compile(checkpointer=cp)
