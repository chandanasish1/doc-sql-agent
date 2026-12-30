"""Sequential 3-point Ollama quantization ladder runner (Q2_K vs Q4_K_M vs Q8_0)."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from evals.run_evals import run_evaluation

OLLAMA_BIN = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")
MODELS = [
    ("Q2_K", "qwen2.5:3b-instruct-q2_K"),
    ("Q4_K_M", "qwen2.5:3b-instruct-q4_K_M"),
    ("Q8_0", "qwen2.5:3b-instruct-q8_0"),
]


def _unload_model(model: str) -> None:
    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=30).read()
        print(f"[ladder] Unloaded {model}", flush=True)
    except Exception as exc:
        print(f"[ladder] Warning unloading {model}: {exc}", flush=True)


def _warmup_and_check_gpu(model: str) -> str:
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(
            {
                "model": model,
                "prompt": "hi",
                "stream": False,
                "keep_alive": "10m",
                "options": {"num_ctx": 4096, "num_predict": 4},
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    urllib.request.urlopen(req, timeout=180).read()
    ps = subprocess.check_output([OLLAMA_BIN, "ps"], text=True, timeout=15).strip()
    print(f"[ladder] ollama ps for {model}:\n{ps}", flush=True)
    return ps


def main() -> None:
    out_dir = Path("evals")
    dataset = Path("data/eval_dataset.json")
    ladder_entries: list[dict[str, Any]] = []

    for quant_label, model_tag in MODELS:
        print(f"\n========== PULLING {model_tag} ({quant_label}) ==========", flush=True)
        subprocess.run([OLLAMA_BIN, "pull", model_tag], check=True)

        t_start = time.perf_counter()
        ps_text = _warmup_and_check_gpu(model_tag)

        tmp_out = out_dir / f"_tmp_quant_{quant_label.lower()}.json"
        summary = run_evaluation(
            dataset_path=dataset,
            output_path=tmp_out,
            provider="ollama",
            skip_ragas=True,
            query_delay_sec=0.0,
            use_llm_guardrail=False,
            ollama_model=model_tag,
        )
        _unload_model(model_tag)
        elapsed_s = round(time.perf_counter() - t_start, 1)

        entry = {
            "quant": quant_label,
            "model": model_tag,
            "gpu_check": "100% GPU" if "100% GPU" in ps_text else ps_text,
            "peak_vram_mb": summary.get("peak_vram_mb"),
            "avg_prefill_tok_per_s": summary.get("avg_prefill_tok_per_s"),
            "avg_decode_tok_per_s": summary.get("avg_decode_tok_per_s"),
            "json_valid_rate": summary.get("json_valid_rate"),
            "json_valid_hits": summary.get("json_valid_hits"),
            "ollama_call_json_valid_rate": summary.get("ollama_call_json_valid_rate"),
            "route_accuracy": summary.get("route_accuracy"),
            "route_hits": summary.get("route_hits"),
            "numeric_scoring": summary.get("numeric_scoring"),
            "numeric_answer_hits": summary.get("numeric_answer_hits"),
            "sql_result_hits": summary.get("sql_result_hits"),
            "sql_exec_accuracy": summary.get("sql_exec_accuracy"),
            "sql_hits": summary.get("sql_hits"),
            "sql_avg_retries": summary.get("sql_avg_retries"),
            "rag_citation_accuracy": summary.get("rag_citation_accuracy"),
            "rag_citation_hits": summary.get("rag_citation_hits"),
            "refusal_accuracy": summary.get("refusal_accuracy"),
            "refusal_hits": summary.get("refusal_hits"),
            "total_passed": summary.get("total_passed"),
            "total_queries": summary.get("total_queries"),
            "net_p50_latency_ms": summary.get("net_p50_latency_ms"),
            "net_p95_latency_ms": summary.get("net_p95_latency_ms"),
            "elapsed_s": elapsed_s,
            "detail_file": str(tmp_out),
        }
        ladder_entries.append(entry)
        print(f"[ladder] {quant_label} DONE in {elapsed_s}s: passed={entry['total_passed']}/40 vram={entry['peak_vram_mb']}MB dec={entry['avg_decode_tok_per_s']}t/s", flush=True)

        # Save incrementally after every tier so progress is never lost
        combined = {
            "family": "qwen2.5:3b-instruct",
            "decoding": "gbnf_json_schema",
            "num_ctx": 4096,
            "num_predict": 512,
            "kv_cache_type": "q8_0",
            "flash_attention": True,
            "ladder": ladder_entries,
        }
        (out_dir / "results_quant_ladder.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")

    print("\n[ladder] ALL 3 QUANTIZATION LEVELS COMPLETE -> evals/results_quant_ladder.json", flush=True)


if __name__ == "__main__":
    main()
