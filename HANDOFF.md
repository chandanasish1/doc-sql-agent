# Project Handoff — `doc-sql-agent`

**Workspace:** `c:\Users\chand\Downloads\project 2 agy`
**Date:** 2026-12-30
**Status:** Core codebase, clean ETL rebuild (`729` / `146` / `18` rows, `82` Qdrant/BM25 chunks, 0 VLM calls), `45/45` unit tests, **all final post-patch strict benchmarks (`evals/*_final.json`) including `20/20` serialized RAGAS on both Agent v2 and Hybrid Router**, `README.md` / `INTERVIEW_GUIDE.md` / `docs/learning/` updates, and clean RAM/GPU shutdown are **complete**. Only 1 optional visual item remains: capture a live `http://localhost:8000/` screenshot (`docs/demo_ui.png`) streaming `HYB-01` with clickable PDF citations.

---

## 1. Environment & Running Services

- **Python venv:** `.venv\Scripts\python.exe` (CPython 3.12.4, all `requirements.txt` + CPU `torch` installed).
- **Docker Desktop / Compose:**
  - `project2agy-api` image is **built** and previously verified healthy (`doc-sql-api`, `doc-sql-postgres`, `doc-sql-qdrant`).
  - After the latest server restart, Docker Desktop's Linux engine pipe (`dockerDesktopLinuxEngine`) was not running. Open **Docker Desktop** manually before running `docker compose up -d`.
  - On Windows PowerShell, prepend `C:\Program Files\Docker\Docker\resources\bin` to `$env:PATH` so `docker-credential-desktop` is found during builds.
- **Ollama 0.40.25:** Installed at `%LOCALAPPDATA%\Programs\Ollama\ollama.exe`; `qwen2.5:7b-instruct` (4.7 GB) pulled. Currently **stopped** to keep RAM/VRAM free.
- **`.env`:** Configured with `GEMINI_API_KEY`, `GEMINI_MODEL=gemini-3.1-flash-lite`, `GEMINI_PRIMARY_MODEL=gemini-3.1-flash-lite`, `GEMINI_FAST_MODEL=gemini-3.1-flash-lite`, `GEMINI_RPM_LIMIT=12`, and Langfuse US Cloud (`LANGFUSE_HOST=https://us.cloud.langfuse.com`).
- **RAM Note:** Host has 15.8 GB RAM. Run heavy Python/Ollama jobs sequentially. `SentenceTransformer` and `CrossEncoder` are forced to `device="cpu"` in `src/agent/tools.py`, `src/ingestion/vector_indexer.py`, and `evals/run_evals.py` so Ollama gets full 8 GB RTX 4060 VRAM.

---

## 2. Data & Storage State (Already Loaded)

- **`data/raw_pdfs/` (9 PDFs, 76 pages total):**
  - `AAPL_FY25_Q1_Earnings_Release.pdf` .. `AAPL_FY25_Q4_Earnings_Release.pdf`
  - `AAPL_FY25_10K_Performance_Chart.pdf` (Item 5 5-year cumulative return chart)
  - `MSFT_FY25_Q1_Earnings_Release.pdf` .. `MSFT_FY25_Q4_Earnings_Release.pdf`
- **VLM Extractions (`data/processed/extractions/`):** All 56 visual pages extracted & cached as JSON.
- **PostgreSQL (`doc_sql_agent`):** (rebuilt cleanly via `TRUNCATE` + cached JSON reload on 2026-12-30, 0 VLM calls)
  - `financial_metrics`: 729 rows
  - `segment_revenue`: 146 rows
  - `chart_datapoints`: 18 rows (3 series × 6 dates)
  - Read-only role `doc_sql_reader` verified (`DELETE` blocked by `ReadOnlySqlTransaction`).
- **Qdrant (`earnings_chunks`) + BM25 (`data/processed/bm25_index.pkl`):** 82 chunks rebuilt cleanly (`dim=384`, `BAAI/bge-small-en-v1.5`).

---

## 3. Completed Final Benchmarks, Fixes & Verification (2026-12-30)

- **Unit Tests (`tests/test_tools_and_guardrails.py`):** **45/45 passed** (`pytest -v`).
- **Upgraded 40-Question Dataset (`data/eval_dataset.json`):** 15 SQL (including chart-only `SQL-14` & `SQL-15`), 15 RAG, 5 Hybrid, 5 Traps.
- **Final Clean Rerun Results (`evals/*_final.json`; historical files untouched; `gemini-3.1-flash-lite` ref. pricing `$0.25/1M` in, `$1.50/1M` out; paced at `9 RPM`, `burst=1`, `timeout=90s`, serialized RAGAS `max_workers=1, timeout=300s`):**
  1. **`evals/results_naive_rag_v2_final.json` + `evals/results_naive_rag_v2_rag03_retry_final.json`** (Dense Top-5, answer-only; both raw JSONs preserved untouched):
     - `total_passed`: **`32/40`** (`16/20` numeric, **`15/15` RAG** incl. isolated `RAG-03` retry after 5× Gemini `503`; raw unmodified main run = `31/40`, `14/15`)
     - `refusal_hits`: `1/5 (20%)` raw keyword (`TRAP-02..05` semantically refused)
     - `net_p50 / p95`: `2.18s / 48.12s` (`wall_p50 / p95`: `6.87s / 52.91s`; raw main run = `2.18s / 61.03s` net, `6.87s / 65.24s` wall, `174.3s` pacing wait)
     - **Measured cost / 1K:** **`$1.1213`** across all `40` queries (`155,280 in / 4,022 out`; raw `39` completed calls = `$1.0875/1K`, `150,258 in / 3,956 out`).
  2. **`evals/results_agent_v2_final.json`** (`gemini-3.1-flash-lite`, strict `answer_and_sql_result`):
     - `total_passed`: **`40/40`** | `route_hits`: **`39/40 (97.5%)`** (only `SQL-07` routed `hybrid`)
     - `numeric_answer_hits`: **`20/20 (100%)`** | `sql_result_hits`: **`20/20 (100%)`** (`0.00` avg retries)
     - `rag_citation_hits`: **`15/15 (100%)`** | `ragas_faithfulness`: **`0.9938`** (`20/20` valid) | `ragas_context_recall`: **`0.9583`** (`20/20` valid)
     - `refusal_hits`: **`5/5 (100%)`**
     - `net_p50 / p95`: `8.15s / 119.09s` (`wall_p50 / p95`: `19.62s / 131.43s`, `352.3s` pacing wait)
     - **Measured cost / 1K:** **`$1.6370`** (`93` calls, `170,035 in / 15,314 out`; RAGAS judge `60` calls, `209,076 in / 13,548 out`, `$0.0726`).
  3. **`evals/results_hybrid_router_final.json`** (`qwen2.5:3b-instruct-q8_0` router + `gemini-3.1-flash-lite`, strict):
     - `total_passed`: **`35/40`** | `route_hits`: `36/40 (90.0%)` | `numeric_answer_hits`: `18/20 (90.0%)` | `sql_result_hits`: `15/20 (75.0%)` (`0.00` avg retries)
     - `rag_citation_hits`: **`15/15 (100%)`** | `ragas_faithfulness`: **`0.9889`** (`20/20` valid) | `ragas_context_recall`: **`0.9083`** (`20/20` valid) | `refusal_hits`: **`5/5 (100%)`**
     - `json_valid_hits`: `38/38 (100%)` | `net_p50 / p95`: `10.37s / 123.66s` (`wall_p50 / p95`: `14.05s / 128.14s`, `52.8s` pacing wait)
     - **Measured cost / 1K:** **`$1.2339`** (`51` calls, `129,498 in / 11,320 out`; `-24.6%` vs full Gemini; RAGAS judge `60` calls, `176,248 in / 14,676 out`, `$0.0661`).
     - Failures: `HYB-02`/`HYB-05` misrouted to `rag_only` (prose right, SQL skipped), `HYB-03` filtered `segment_name='Microsoft Cloud'` (prose right, SQL empty), `SQL-14` misrouted to `refuse`, `SQL-09` rewrote `resolved_query` to Apple Q1 instead of Microsoft Q3.
  4. **`evals/results_ollama_gbnf_7b_final.json`** (`qwen2.5:7b-instruct`, GBNF, strict):
     - `total_passed`: `15/40` | `route_hits`: `28/40 (70.0%)` | `numeric_answer_hits`: `7/20` | `sql_result_hits`: `9/20` | strict both: `5/20` (`2.00` avg retries)
     - `rag_citation_hits`: `5/15 (33.3%)` | `refusal_hits`: `5/5 (100%)` | `json_valid`: `20/38` q / `79/123 (64.2%)` calls
     - `prefill / decode`: `3,611 / 43.6 tok/s` | `peak_vram_mb`: `6,010 MB` | `net_p50 / p95`: `15.09s / 63.80s` | `$0.00`.
  5. **`evals/results_quant_ladder_final.json`** (`qwen2.5:3b-instruct`, GBNF, strict):
     - `Q2_K`: `4/40` | `route`: `6/40 (15.0%)` | `ans/sql`: `0/20 / 0/20` | `rag`: `0/15` | `refusal`: `4/5` | `jv`: `38/38 (100%)` | `vram`: `2,893 MB` | `6,787 / 39.3 tok/s`
     - `Q4_K_M`: `6/40` | `route`: `35/40 (87.5%)` | `ans/sql`: `3/20 / 1/20` | `rag`: `0/15` (`15/15` empty `citations`) | `refusal`: `5/5` | `jv`: `21/38` (`66.4%` calls) | `vram`: `3,543 MB` | `6,805 / 78.3 tok/s`
     - `Q8_0`: `11/40` | `route`: `36/40 (90.0%)` | `ans/sql`: `6/20 / 3/20` | `rag`: `3/15` (`10/15` empty `citations`) | `refusal`: `5/5` | `jv`: `31/38` (`87.4%` calls) | `vram`: `5,405 MB` | `5,565 / 54.4 tok/s`
  - **Historical files retained untouched:** `results_naive_rag_v2.json`, `results_agent_v2_pre_patch.json`, `results_agent_v2.json`, `results_agent_v2_rag15_retry.json`, `results_hybrid_router.json`, `results_ollama_v2.json`, `results_ollama_gbnf_7b.json`, `results_quant_ladder.json`, and `results_kv_cache.json` (`f16`/`q8_0`/`q4_0` hardware micro-benchmark).
- **Key Fixes Applied:**
  - `src/agent/guardrails.py`: Extended `_NON_CLAIM_PATTERNS` to strip dates (`\b\d{1,2}/\d{1,2}/\d{2,4}\b`), `\bS&P\s*500\b`, and `\b5-Year\b` — resolved false blocks on `SQL-14` & `SQL-15`.
  - `src/agent/llm.py`: Added `num_predict=512`, `repeat_penalty=1.15`, `num_ctx=4096`, `keep_alive="10m"`, and `timeout=240.0` to `ChatOllama` — eliminated the 900s greedy repetition loop on `SQL-01` (dropped to 40s).
  - `evals/run_evals.py`: Updated `_MODEL_PRICING_PER_1M["gemini-3.1-flash-lite"]` to `{"input": 0.25, "output": 1.50}`.
- **Docker `api` Verification (Prior to Server Restart / Final Rebuild):**
  - Previous check returned `status=ok`, `segment_revenue: 146`, `chart_datapoints: 18`, `qdrant: 82`, `bm25_loaded: true`, `langfuse_enabled: true`, `pdfs_available: 9` (`financial_metrics` subsequently reloaded cleanly from `722` → `729` rows on 2026-12-30).
  - `POST http://localhost:8000/query/stream` (`HYB-01`) streamed the full SSE lifecycle (`input_guardrail` → `router` [`hybrid`] → parallel `rag_agent` + `sql_agent` → `synthesizer` → `grounding_verifier` [`is_grounded=true`] → `final`).
- **README & Visuals:**
  - `README.md`, `INTERVIEW_GUIDE.md`, and `docs/learning/` (`08`, `09`, `foundations/08`) updated with the 2026-12-30 final strict rerun metrics (`40/40` Agent v2, `35/40` Hybrid Router, `32/40` Naive RAG v2 incl. isolated `RAG-03` retry [raw `31/40`], `15/40` Ollama 7B GBNF, `4/40`–`11/40` 3B Quant Ladder; measured costs `$1.1213` vs `$1.6370` vs `$1.2339` vs `$0.00`).
  - `docs/langfuse_trace_waterfall.png` generated from live Langfuse Cloud v2 observations API (hybrid trace `a8fae92c89134373f0d8c275e641ac40`) and embedded under the opening paragraph of `README.md`.

---

## 4. Exact Next Step to Finish

1. Open **Docker Desktop** on Windows so the Linux engine starts.
2. Start the stack and verify health:
   ```powershell
   $env:PATH = "C:\Program Files\Docker\Docker\resources\bin;$env:PATH"
   & "C:\Program Files\Docker\Docker\resources\cli-plugins\docker-compose.exe" up -d
   curl.exe -s http://localhost:8000/health
   ```
3. Open `http://localhost:8000/` in the browser, run `HYB-01` (*"Which quarter had Apple's highest total revenue in FY2025, what was the exact figure, and what drove that performance according to CEO Tim Cook?"*), capture a screenshot (or 60s demo GIF) showing the streamed hybrid answer + clickable PDF citations, save it as `docs/demo_ui.png` (or `.gif`), and replace the pending placeholder line under the opening paragraph in `README.md` with:
   ```markdown
   ![Doc-SQL Agent Live SSE Streaming Demo](docs/demo_ui.png)
   ```
