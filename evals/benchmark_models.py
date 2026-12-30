"""Side-by-side Frontier (Gemini 3.5 Flash-Lite) vs. Local Ollama (qwen2.5:7b-instruct) benchmark runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.run_evals import run_evaluation


def _fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val * 100:.1f}%"


def _fmt_ms(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.0f} ms"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Gemini vs. local Ollama qwen2.5:7b-instruct.")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval_dataset.json"))
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    gemini = run_evaluation(
        dataset_path=args.dataset,
        output_path=Path("evals/results_gemini.json"),
        provider="gemini",
        skip_ragas=args.skip_ragas,
        limit=args.limit,
    )
    ollama = run_evaluation(
        dataset_path=args.dataset,
        output_path=Path("evals/results_ollama.json"),
        provider="ollama",
        skip_ragas=args.skip_ragas,
        limit=args.limit,
    )

    table = (
        "| System Configuration | Numeric Answer Acc. | SQL Result Acc. | SQL Avg Retries | RAGAS Faithfulness | Context Recall | Refusal Acc. | Wall p95 Latency | Est. Cost / 1K |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
        f"| **Agent v2** ({gemini['model']}) | {_fmt_pct(gemini['numeric_answer_accuracy'])} | "
        f"{_fmt_pct(gemini['sql_result_accuracy'])} | {gemini['sql_avg_retries']} | "
        f"{_fmt_pct(gemini['ragas_faithfulness'])} | {_fmt_pct(gemini['ragas_context_recall'])} | "
        f"{_fmt_pct(gemini['refusal_accuracy'])} | {_fmt_ms(gemini['wall_p95_latency_ms'])} | ${gemini['est_cost_per_1k_queries_usd']:.2f} |\n"
        f"| **Agent v2** (Ollama `{ollama['model']}`) | {_fmt_pct(ollama['numeric_answer_accuracy'])} | "
        f"{_fmt_pct(ollama['sql_result_accuracy'])} | {ollama['sql_avg_retries']} | "
        f"{_fmt_pct(ollama['ragas_faithfulness'])} | {_fmt_pct(ollama['ragas_context_recall'])} | "
        f"{_fmt_pct(ollama['refusal_accuracy'])} | {_fmt_ms(ollama['wall_p95_latency_ms'])} | $0.00 (local GPU) |\n"
    )
    out_md = Path("evals/benchmark_comparison.md")
    out_md.write_text(table, encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
