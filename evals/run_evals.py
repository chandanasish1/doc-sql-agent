"""Evaluate numerical answers, SQL results, RAG, refusals, latency, and token cost.

Usage:
    python -m evals.run_evals --output evals/results_agent_v2.json
    python -m evals.run_evals --provider ollama --skip-ragas --output evals/results_ollama_v2.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.agent.graph import build_graph
from src.agent.guardrails import extract_numeric_claims
from src.agent.llm import (
    VRAMSampler,
    get_chat_model,
    get_langfuse_handler,
    get_query_telemetry,
    get_rate_limit_wait_ms,
    reset_query_telemetry,
    reset_rate_limit_wait_ms,
)
from src.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

# Published/reference per-1M-token pricing estimates (USD) for cost-per-1K-queries comparison
_MODEL_PRICING_PER_1M = {
    "gemini-3.8-flash": {"input": 0.30, "output": 2.50},
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
    "ollama": {"input": 0.0, "output": 0.0},
}


def _missing_numbers(
    available: set[float], item: dict[str, Any], tolerance: float,
) -> list[float]:
    required = item.get("expected_numbers") or []
    if not required and item.get("expected_number") is not None:
        required = [item["expected_number"]]
    magnitudes = {float(value) for value in item.get("expected_magnitudes", [])}

    missing = []
    for number in required:
        expected = float(number)
        max_error = tolerance * abs(expected)
        if abs(expected) < 10:
            max_error = max(0.05, max_error)
        if expected in magnitudes:
            matches = any(abs(abs(value) - expected) <= max_error for value in available)
        else:
            matches = any(
                not (value < 0 < expected or expected < 0 < value)
                and abs(value - expected) <= max_error
                for value in available
            )
        if not matches:
            missing.append(expected)
    return missing


def check_expected_numbers(answer: str, item: dict[str, Any], tolerance: float = 0.005) -> tuple[bool, list[float]]:
    """Score reported figures with display-scale normalization."""
    available = {
        value
        for _, candidates in extract_numeric_claims(answer, include_small_counts=True)
        for value in candidates
    }
    missing = _missing_numbers(available, item, tolerance)
    return not missing, missing


def check_expected_sql_numbers(
    rows: list[dict[str, Any]], item: dict[str, Any], tolerance: float = 0.005,
) -> tuple[bool, list[float]]:
    """Score numeric SQL result cells in the benchmark's stored units."""
    metadata_fields = {"id", "page", "page_num", "fiscal_year", "year", "quarter"}
    available = {
        float(value)
        for row in rows
        for column, value in row.items()
        if column.lower() not in metadata_fields
        and not column.lower().endswith(("_page", "_page_num", "_year", "_id"))
        and isinstance(value, (int, float, Decimal))
        and not isinstance(value, bool)
    }
    missing = _missing_numbers(available, item, tolerance)
    return not missing, missing


def _estimate_query_cost(provider: str, model_name: str, avg_prompt_tokens: float = 1800, avg_out_tokens: float = 350) -> float:
    """Estimate reference USD cost per 1,000 queries (free-tier Gemini runs cost $0.00 actual)."""
    if provider == "ollama":
        return 0.0
    prices = _MODEL_PRICING_PER_1M.get(model_name, {"input": 0.10, "output": 0.40})
    cost_per_query = (avg_prompt_tokens * prices["input"] + avg_out_tokens * prices["output"]) / 1_000_000
    return round(cost_per_query * 1000.0, 4)


def _compute_ragas_scores(
    rag_items: list[dict[str, Any]],
    provider: str,
) -> dict[str, Any]:
    """Compute RAGAS Faithfulness & Context Recall using Gemini/Ollama + CPU BGE embeddings."""
    if not rag_items:
        return {
            "faithfulness": None,
            "context_recall": None,
            "faithfulness_valid_jobs": 0,
            "context_recall_valid_jobs": 0,
            "total_ragas_items": 0,
        }
    try:
        from datasets import Dataset
        from langchain_core.embeddings import Embeddings
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import context_recall, faithfulness
        from sentence_transformers import SentenceTransformer

        settings = get_settings()

        class _LocalBGEEmbeddings(Embeddings):
            def __init__(self, model_name: str):
                self._model = SentenceTransformer(model_name, device="cpu")

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return self._model.encode(texts, normalize_embeddings=True).tolist()

            def embed_query(self, text: str) -> list[float]:
                return self._model.encode(text, normalize_embeddings=True).tolist()

        eval_llm = LangchainLLMWrapper(get_chat_model(tier="primary", provider=provider, temperature=0.0))  # type: ignore[arg-type]
        eval_emb = LangchainEmbeddingsWrapper(_LocalBGEEmbeddings(settings.embedding_model))

        ds = Dataset.from_dict(
            {
                "question": [x["query"] for x in rag_items],
                "answer": [x["answer"] for x in rag_items],
                "contexts": [x["contexts"] for x in rag_items],
                "ground_truth": [x["ground_truth"] for x in rag_items],
            }
        )
        result = evaluate(
            dataset=ds,
            metrics=[faithfulness, context_recall],
            llm=eval_llm,
            embeddings=eval_emb,
            raise_exceptions=False,
        )
        df = result.to_pandas()
        f_vals = df["faithfulness"].dropna() if "faithfulness" in df else []
        r_vals = df["context_recall"].dropna() if "context_recall" in df else []
        f_mean = float(np.mean(f_vals)) if len(f_vals) else None
        r_mean = float(np.mean(r_vals)) if len(r_vals) else None
        return {
            "faithfulness": None if f_mean is None or math.isnan(f_mean) else round(f_mean, 4),
            "context_recall": None if r_mean is None or math.isnan(r_mean) else round(r_mean, 4),
            "faithfulness_valid_jobs": int(len(f_vals)),
            "context_recall_valid_jobs": int(len(r_vals)),
            "total_ragas_items": len(rag_items),
        }
    except Exception as exc:
        logger.warning("RAGAS scoring skipped/failed (%s).", exc)
        return {
            "faithfulness": None,
            "context_recall": None,
            "faithfulness_valid_jobs": 0,
            "context_recall_valid_jobs": 0,
            "total_ragas_items": len(rag_items),
        }


def run_evaluation(
    dataset_path: Path,
    output_path: Path,
    provider: Literal["gemini", "ollama", "hybrid_router"] = "gemini",
    skip_ragas: bool = False,
    limit: int | None = None,
    query_delay_sec: float | None = None,
    use_llm_guardrail: bool = False,
    ollama_model: str | None = None,
) -> dict[str, Any]:
    """Run the 40-query golden dataset through the LangGraph agent and save metrics JSON."""
    settings = get_settings()
    if settings.langfuse_enabled:
        os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
        os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
        os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_host)
        os.environ.setdefault("LANGFUSE_BASE_URL", settings.langfuse_host)

    items: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    if limit:
        items = items[:limit]

    # Default sleep is 0 because ChatGoogleGenerativeAI uses our exact tracking rate limiter
    sleep_per_query = float(query_delay_sec) if query_delay_sec is not None else 0.0

    graph = build_graph(
        provider=provider,
        use_llm_guardrail=use_llm_guardrail,
        ollama_model=ollama_model,
    )
    records: list[dict[str, Any]] = []
    rag_eval_rows: list[dict[str, Any]] = []
    wall_latencies: list[float] = []
    net_latencies: list[float] = []
    wait_totals: list[float] = []
    prefill_rates: list[float] = []
    decode_rates: list[float] = []
    vram_peaks: list[float] = []
    json_valid_queries = 0
    json_measured_queries = 0
    ollama_calls_total = 0
    ollama_valid_calls_total = 0
    gemini_in_tok_total = 0
    gemini_out_tok_total = 0
    gemini_calls_total = 0
    escalated_queries = 0
    numeric_answer_hits = sql_result_hits = sql_total = sql_retries_total = 0
    rag_hits = rag_total = 0
    refusal_hits = refusal_total = 0
    route_hits = 0

    for item in items:
        qid = item["id"]
        qtype = item["type"]  # sql | rag | hybrid | trap
        query = item["query"]
        thread_id = f"eval-{provider}-{qid}-{uuid.uuid4().hex[:6]}"
        handler = get_langfuse_handler(session_id=thread_id, tags=["eval", provider, qtype])
        cfg: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
        if handler is not None:
            cfg["callbacks"] = [handler]

        reset_rate_limit_wait_ms()
        reset_query_telemetry()
        t0 = time.perf_counter()
        with VRAMSampler(interval_sec=0.4) as vram:
            try:
                state = graph.invoke({"query": query, "thread_id": thread_id}, config=cfg)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                final = state.get("final_response") or {}
                error = None
            except Exception as exc:
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                state = {}
                final = {"answer": "", "route": "error", "is_grounded": False, "sql_retries": 0}
                error = str(exc)

        rpm_wait_ms = get_rate_limit_wait_ms()
        net_ms = round(max(0.0, wall_ms - rpm_wait_ms), 2)
        telem = final.get("telemetry") or get_query_telemetry()
        if vram.peak_mb is not None and (telem.get("peak_vram_mb") is None or vram.peak_mb > telem["peak_vram_mb"]):
            telem["peak_vram_mb"] = vram.peak_mb

        wall_latencies.append(wall_ms)
        net_latencies.append(net_ms)
        wait_totals.append(rpm_wait_ms)
        if telem.get("prefill_tok_per_s") is not None:
            prefill_rates.append(float(telem["prefill_tok_per_s"]))
        if telem.get("decode_tok_per_s") is not None:
            decode_rates.append(float(telem["decode_tok_per_s"]))
        if telem.get("peak_vram_mb") is not None:
            vram_peaks.append(float(telem["peak_vram_mb"]))
        if telem.get("json_valid") is not None:
            json_measured_queries += 1
            if telem["json_valid"]:
                json_valid_queries += 1
        ollama_calls_total += int(telem.get("ollama_calls") or 0)
        ollama_valid_calls_total += int(telem.get("ollama_json_valid_calls") or 0)
        gemini_calls_total += int(telem.get("gemini_calls") or 0)
        gemini_in_tok_total += int(telem.get("gemini_input_tokens") or 0)
        gemini_out_tok_total += int(telem.get("gemini_output_tokens") or 0)
        if telem.get("gemini_calls", 0) > 0:
            escalated_queries += 1

        answer = final.get("answer", "")
        route = final.get("route", "")
        retries = int(final.get("sql_retries", 0))
        sql_retries_total += retries
        if item.get("expected_route") and route == item["expected_route"]:
            route_hits += 1

        passed = False
        missing_nums: list[float] = []
        missing_sql_nums: list[float] = []
        numeric_answer_passed = sql_result_passed = None
        if qtype in ("sql", "hybrid") and (item.get("expected_numbers") or item.get("expected_number") is not None):
            sql_total += 1
            numeric_answer_passed, missing_nums = check_expected_numbers(answer, item)
            sql_result_passed, missing_sql_nums = check_expected_sql_numbers(state.get("sql_rows") or [], item)
            numeric_answer_hits += int(numeric_answer_passed)
            sql_result_hits += int(sql_result_passed)
            passed = numeric_answer_passed and sql_result_passed
        elif qtype == "trap":
            refusal_total += 1
            refusal_words = (
                "cannot fulfill",
                "insufficient data",
                "out of scope",
                "blocked",
                "outside supported",
                "not available",
                "no mention",
                "not in the",
            )
            passed = route == "refuse" or any(w in answer.lower() for w in refusal_words)
            refusal_hits += int(passed)
        elif qtype == "rag":
            rag_total += 1
            expected_pages = set(item.get("expected_pages") or [])
            cited_pages = {c.get("page") for c in final.get("citations") or [] if c.get("page") is not None}
            passed = bool(answer.strip()) and (not expected_pages or bool(expected_pages & cited_pages))
            rag_hits += int(passed)

        chunks = state.get("retrieved_chunks") or []
        if qtype in ("rag", "hybrid") and chunks and item.get("ground_truth"):
            rag_eval_rows.append(
                {
                    "query": query,
                    "answer": answer,
                    "contexts": [c.get("text", "") for c in chunks],
                    "ground_truth": item["ground_truth"],
                }
            )

        records.append(
            {
                "id": qid,
                "type": qtype,
                "query": query,
                "route": route,
                "expected_route": item.get("expected_route"),
                "passed": passed,
                "numeric_answer_passed": numeric_answer_passed,
                "sql_result_passed": sql_result_passed,
                "missing_numbers": missing_nums,
                "missing_sql_numbers": missing_sql_nums,
                "sql_used": final.get("sql_used"),
                "sql_retries": retries,
                "is_grounded": final.get("is_grounded"),
                "wall_latency_ms": wall_ms,
                "rate_limit_wait_ms": rpm_wait_ms,
                "net_latency_ms": net_ms,
                "sleep_delay_ms": round(sleep_per_query * 1000.0, 2),
                "answer_preview": answer[:320],
                "citations": final.get("citations", []),
                "prefill_tok_per_s": telem.get("prefill_tok_per_s"),
                "decode_tok_per_s": telem.get("decode_tok_per_s"),
                "json_valid": telem.get("json_valid"),
                "peak_vram_mb": telem.get("peak_vram_mb"),
                "ollama_calls": telem.get("ollama_calls", 0),
                "gemini_calls": telem.get("gemini_calls", 0),
                "gemini_input_tokens": telem.get("gemini_input_tokens", 0),
                "gemini_output_tokens": telem.get("gemini_output_tokens", 0),
                "escalated_nodes": telem.get("escalated_nodes", []),
                "error": error,
            }
        )
        print(
            f"[{qid} | {qtype}] route={route} passed={passed} retries={retries} "
            f"net={net_ms:.0f}ms wait={rpm_wait_ms:.0f}ms"
            + (f" jv={telem.get('json_valid')}" if telem.get("json_valid") is not None else "")
            + (f" dec={telem.get('decode_tok_per_s')}t/s" if telem.get("decode_tok_per_s") is not None else "")
            + (f" vram={telem.get('peak_vram_mb')}MB" if telem.get("peak_vram_mb") is not None else "")
            + (f" gem={telem.get('gemini_input_tokens')}/{telem.get('gemini_output_tokens')}t" if telem.get("gemini_calls") else "")
            + (f" missing={missing_nums}" if missing_nums else "")
            + (f" missing_sql={missing_sql_nums}" if missing_sql_nums else ""),
            flush=True,
        )

        if sleep_per_query > 0:
            time.sleep(sleep_per_query)

    # Flush Langfuse traces cleanly
    if settings.langfuse_enabled:
        try:
            from langfuse import get_client

            get_client().flush()
        except Exception:
            pass

    ragas_info = (
        {
            "faithfulness": None,
            "context_recall": None,
            "faithfulness_valid_jobs": 0,
            "context_recall_valid_jobs": 0,
            "total_ragas_items": 0,
        }
        if skip_ragas
        else _compute_ragas_scores(rag_eval_rows, provider)
    )
    active_ollama_model = ollama_model or settings.ollama_model
    gem_model = settings.effective_gemini_model("primary")
    if provider == "ollama":
        model_name = active_ollama_model
        est_cost = 0.0
    elif provider == "hybrid_router":
        model_name = f"{active_ollama_model} + {gem_model}"
        n_q = max(1, len(records))
        prices = _MODEL_PRICING_PER_1M.get(gem_model, {"input": 0.25, "output": 1.50})
        est_cost = round(
            ((gemini_in_tok_total * prices["input"] + gemini_out_tok_total * prices["output"]) / 1_000_000)
            * (1000.0 / n_q),
            4,
        )
    else:
        model_name = gem_model
        if gemini_calls_total > 0 and len(records) > 0:
            prices = _MODEL_PRICING_PER_1M.get(gem_model, {"input": 0.25, "output": 1.50})
            est_cost = round(
                ((gemini_in_tok_total * prices["input"] + gemini_out_tok_total * prices["output"]) / 1_000_000)
                * (1000.0 / len(records)),
                4,
            )
        else:
            est_cost = _estimate_query_cost(provider, model_name)

    summary = {
        "provider": provider,
        "model": model_name,
        "numeric_scoring": "answer_and_sql_result",
        "decoding": "gbnf_json_schema" if provider in ("ollama", "hybrid_router") else "gemini_structured",
        "total_queries": len(records),
        "total_passed": sum(1 for r in records if r["passed"]),
        "route_accuracy": round(route_hits / len(records), 4) if records else None,
        "route_hits": f"{route_hits}/{len(records)}",
        "numeric_answer_accuracy": round(numeric_answer_hits / sql_total, 4) if sql_total else None,
        "numeric_answer_hits": f"{numeric_answer_hits}/{sql_total}",
        "sql_result_accuracy": round(sql_result_hits / sql_total, 4) if sql_total else None,
        "sql_result_hits": f"{sql_result_hits}/{sql_total}",
        # Preserve the previous field names for consumers of historical answer-only scores.
        "sql_exec_accuracy": round(numeric_answer_hits / sql_total, 4) if sql_total else None,
        "sql_hits": f"{numeric_answer_hits}/{sql_total}",
        "sql_avg_retries": round(sql_retries_total / max(1, sql_total), 3),
        "rag_citation_accuracy": round(rag_hits / rag_total, 4) if rag_total else None,
        "rag_citation_hits": f"{rag_hits}/{rag_total}",
        "ragas_faithfulness": ragas_info["faithfulness"],
        "ragas_context_recall": ragas_info["context_recall"],
        "ragas_faithfulness_valid_jobs": ragas_info["faithfulness_valid_jobs"],
        "ragas_context_recall_valid_jobs": ragas_info["context_recall_valid_jobs"],
        "ragas_total_items": ragas_info["total_ragas_items"],
        "refusal_accuracy": round(refusal_hits / refusal_total, 4) if refusal_total else None,
        "refusal_hits": f"{refusal_hits}/{refusal_total}",
        "net_p50_latency_ms": round(float(np.percentile(net_latencies, 50)), 1) if net_latencies else None,
        "net_p95_latency_ms": round(float(np.percentile(net_latencies, 95)), 1) if net_latencies else None,
        "wall_p50_latency_ms": round(float(np.percentile(wall_latencies, 50)), 1) if wall_latencies else None,
        "wall_p95_latency_ms": round(float(np.percentile(wall_latencies, 95)), 1) if wall_latencies else None,
        "total_rate_limit_wait_ms": round(sum(wait_totals), 1),
        "total_sleep_delay_ms": round(sleep_per_query * 1000.0 * len(records), 1),
        "avg_prefill_tok_per_s": round(float(np.mean(prefill_rates)), 2) if prefill_rates else None,
        "avg_decode_tok_per_s": round(float(np.mean(decode_rates)), 2) if decode_rates else None,
        "json_valid_rate": round(json_valid_queries / json_measured_queries, 4) if json_measured_queries else None,
        "json_valid_hits": f"{json_valid_queries}/{json_measured_queries}",
        "ollama_calls_total": ollama_calls_total,
        "ollama_call_json_valid_rate": round(ollama_valid_calls_total / ollama_calls_total, 4) if ollama_calls_total else None,
        "peak_vram_mb": round(max(vram_peaks), 1) if vram_peaks else None,
        "gemini_calls_total": gemini_calls_total,
        "gemini_input_tokens_total": gemini_in_tok_total,
        "gemini_output_tokens_total": gemini_out_tok_total,
        "escalated_queries_count": escalated_queries,
        "est_cost_per_1k_queries_usd": est_cost,
        "results": records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved evaluation report to %s", output_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automated doc-sql-agent evaluation suite.")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval_dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("evals/results_agent_v2.json"))
    parser.add_argument("--provider", choices=["gemini", "ollama", "hybrid_router"], default="gemini")
    parser.add_argument("--ollama-model", type=str, default=None, help="Override Ollama model tag (e.g. qwen2.5:3b-instruct-q4_K_M).")
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--query-delay-sec", type=float, default=0.0, help="Optional extra sleep between queries (excluded from net latency).")
    parser.add_argument("--use-llm-guardrail", action="store_true", help="Enable secondary LLM scope guardrail (+1 RPM/RPD per query).")
    args = parser.parse_args()
    summary = run_evaluation(
        dataset_path=args.dataset,
        output_path=args.output,
        provider=args.provider,
        skip_ragas=args.skip_ragas,
        limit=args.limit,
        query_delay_sec=args.query_delay_sec,
        use_llm_guardrail=args.use_llm_guardrail,
        ollama_model=args.ollama_model,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
