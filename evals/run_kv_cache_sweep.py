"""5-query KV-cache micro-benchmark on qwen2.5:3b-instruct-q4_K_M (f16 vs q8_0 vs q4_0 at num_ctx=4096)."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

OLLAMA_BIN = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")
MODEL = "qwen2.5:3b-instruct-q4_K_M"
KV_TYPES = ["f16", "q8_0", "q4_0"]
NUM_CTX = 4096
BASE_URL = "http://127.0.0.1:11434"

PROMPTS = [
    "Summarize Apple's Q1 FY2025 revenue drivers in two concise sentences.",
    "Explain the difference between GAAP and Non-GAAP operating income in one paragraph.",
    "List three typical forward-looking risk factors for large-cap technology companies.",
    "Write a PostgreSQL SELECT query to find the quarter with the highest total revenue in FY2025.",
    "Compare cloud infrastructure growth drivers versus consumer hardware seasonality in 3 bullet points.",
]


def _wait_ready(timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"{BASE_URL}/api/tags", timeout=2).read()
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Ollama server failed to start in time.")


def _sample_vram_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        return round(float(out.splitlines()[0].strip()), 1) if out else None
    except Exception:
        return None


def _chat(prompt: str) -> dict[str, Any]:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "num_ctx": NUM_CTX,
            "num_predict": 160,
            "temperature": 0.0,
            "repeat_penalty": 1.15,
        },
    }
    req = urllib.request.Request(
        f"{BASE_URL}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=120).read().decode("utf-8"))


def main() -> None:
    results: list[dict[str, Any]] = []

    for kv in KV_TYPES:
        print(f"\n=== KV Cache Sweep: OLLAMA_KV_CACHE_TYPE={kv} (FA=1, num_ctx={NUM_CTX}) ===", flush=True)
        env = os.environ.copy()
        env["OLLAMA_FLASH_ATTENTION"] = "1"
        env["OLLAMA_KV_CACHE_TYPE"] = kv
        proc = subprocess.Popen(
            [OLLAMA_BIN, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait_ready()
            # Warmup so model + KV cache are fully allocated
            _chat("hi")
            ps_out = subprocess.check_output([OLLAMA_BIN, "ps"], text=True, timeout=10).strip()
            print(ps_out, flush=True)

            prefill_tps: list[float] = []
            decode_tps: list[float] = []
            vram_samples: list[float] = []
            for idx, p in enumerate(PROMPTS, 1):
                v0 = _sample_vram_mb()
                if v0 is not None:
                    vram_samples.append(v0)
                resp = _chat(p)
                v1 = _sample_vram_mb()
                if v1 is not None:
                    vram_samples.append(v1)
                pc = int(resp.get("prompt_eval_count") or 0)
                pd = int(resp.get("prompt_eval_duration") or 0) / 1e9
                ec = int(resp.get("eval_count") or 0)
                ed = int(resp.get("eval_duration") or 0) / 1e9
                pt = pc / pd if pd > 0 else 0.0
                dt = ec / ed if ed > 0 else 0.0
                prefill_tps.append(pt)
                decode_tps.append(dt)
                print(f"  [Q{idx}] prefill={pt:.1f} tok/s | decode={dt:.1f} tok/s | vram={v1} MB | eval={ec}t", flush=True)

            # Unload cleanly
            try:
                req = urllib.request.Request(
                    f"{BASE_URL}/api/generate",
                    data=json.dumps({"model": MODEL, "keep_alive": 0}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=20).read()
            except Exception:
                pass

            results.append(
                {
                    "kv_cache_type": kv,
                    "flash_attention": True,
                    "model": MODEL,
                    "num_ctx": NUM_CTX,
                    "queries": len(PROMPTS),
                    "gpu_check": "100% GPU" if "100% GPU" in ps_out else ps_out,
                    "peak_vram_mb": max(vram_samples) if vram_samples else None,
                    "avg_prefill_tok_per_s": round(float(np.mean(prefill_tps)), 2),
                    "avg_decode_tok_per_s": round(float(np.mean(decode_tps)), 2),
                    "ollama_ps_line": ps_out.splitlines()[-1] if ps_out.splitlines() else "",
                }
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(2)

    out_path = Path("evals/results_kv_cache.json")
    out_path.write_text(
        json.dumps(
            {
                "model": MODEL,
                "num_ctx": NUM_CTX,
                "flash_attention": True,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved KV-cache sweep -> {out_path}", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
