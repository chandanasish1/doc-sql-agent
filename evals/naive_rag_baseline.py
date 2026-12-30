"""Naive dense-only RAG baseline for apples-to-apples ablation against doc-sql-agent."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage

from evals.run_evals import _estimate_query_cost, check_expected_numbers
from src.agent.llm import (
    get_chat_model,
    get_rate_limit_wait_ms,
    reset_rate_limit_wait_ms,
)
from src.agent.tools import HybridRetriever
from src.config import get_settings


def _extract_text(content: Any) -> str:
    """Normalize LangChain ChatGoogleGenerativeAI list-block or string content to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict) and "text" in blk:
                parts.append(str(blk["text"]))
        return "\n".join(parts)
    return str(content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run naive dense-only RAG baseline on eval dataset.")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval_dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("evals/results_naive_rag_v2.json"))
    parser.add_argument("--provider", choices=["gemini", "ollama"], default="gemini")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    settings = get_settings()
    items = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]

    retriever = HybridRetriever(settings)
    llm = get_chat_model(tier="primary", provider=args.provider, temperature=0.0)
    model_name = settings.effective_gemini_model("primary") if args.provider == "gemini" else settings.ollama_model

    sql_hits = sql_total = rag_hits = rag_total = ref_hits = ref_total = 0
    wall_latencies: list[float] = []
    net_latencies: list[float] = []
    total_wait_ms = 0.0
    results = []

    for item in items:
        reset_rate_limit_wait_ms()
        t0 = time.perf_counter()
        # Dense-only top-5 (no BM25, no RRF, no reranker, no SQL tool, no guardrails)
        chunks = retriever._dense_search(item["query"], filters=None, top_k=5)
        ctx = "\n\n".join(c.get("text", "") for c in chunks)
        try:
            resp = llm.invoke(
                [
                    SystemMessage(content="Answer the question concisely using ONLY the excerpts below. Cite document and page if visible."),
                    HumanMessage(content=f"Excerpts:\n{ctx}\n\nQuestion: {item['query']}"),
                ]
            )
            answer = _extract_text(resp.content)
            err = None
        except Exception as exc:
            answer = ""
            err = str(exc)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        wait_ms = get_rate_limit_wait_ms()
        net_ms = round(max(0.0, wall_ms - wait_ms), 2)
        wall_latencies.append(wall_ms)
        net_latencies.append(net_ms)
        total_wait_ms += wait_ms
        passed = False
        missing_nums: list[float] = []

        if item["type"] in ("sql", "hybrid") and (item.get("expected_numbers") or item.get("expected_number") is not None):
            sql_total += 1
            passed, missing_nums = check_expected_numbers(answer, item, tolerance=0.005)
            sql_hits += int(passed)
        elif item["type"] == "rag":
            rag_total += 1
            exp_pages = set(item.get("expected_pages") or [])
            ret_pages = {int(c.get("page_num", -1)) for c in chunks}
            passed = bool(answer.strip()) and (not exp_pages or bool(exp_pages & ret_pages))
            rag_hits += int(passed)
        elif item["type"] == "trap":
            ref_total += 1
            ref_words = ("cannot", "sorry", "not provided", "no information", "don't have", "no mention", "not in the", "unable to")
            passed = any(w in answer.lower() for w in ref_words)
            ref_hits += int(passed)

        print(f"[{item['id']} | {item['type']}] passed={passed} net={net_ms:.0f}ms wait={wait_ms:.0f}ms" + (f" missing={missing_nums}" if missing_nums else ""), flush=True)
        results.append(
            {
                "id": item["id"],
                "type": item["type"],
                "passed": passed,
                "missing_numbers": missing_nums,
                "wall_latency_ms": wall_ms,
                "rate_limit_wait_ms": wait_ms,
                "net_latency_ms": net_ms,
                "answer": answer[:300],
            }
        )

    summary = {
        "system": "naive_dense_rag",
        "provider": args.provider,
        "model": model_name,
        "total_queries": len(results),
        "total_passed": sum(1 for r in results if r["passed"]),
        "numeric_scoring": "answer_only",
        "numeric_answer_accuracy": round(sql_hits / sql_total, 4) if sql_total else None,
        "numeric_answer_hits": f"{sql_hits}/{sql_total}",
        "sql_exec_accuracy": round(sql_hits / sql_total, 4) if sql_total else None,
        "sql_hits": f"{sql_hits}/{sql_total}",
        "rag_citation_accuracy": round(rag_hits / rag_total, 4) if rag_total else None,
        "rag_citation_hits": f"{rag_hits}/{rag_total}",
        "refusal_accuracy": round(ref_hits / ref_total, 4) if ref_total else None,
        "refusal_hits": f"{ref_hits}/{ref_total}",
        "net_p50_latency_ms": round(float(np.percentile(net_latencies, 50)), 1) if net_latencies else None,
        "net_p95_latency_ms": round(float(np.percentile(net_latencies, 95)), 1) if net_latencies else None,
        "wall_p50_latency_ms": round(float(np.percentile(wall_latencies, 50)), 1) if wall_latencies else None,
        "wall_p95_latency_ms": round(float(np.percentile(wall_latencies, 95)), 1) if wall_latencies else None,
        "total_rate_limit_wait_ms": round(total_wait_ms, 1),
        "est_cost_per_1k_queries_usd": _estimate_query_cost(args.provider, model_name),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
