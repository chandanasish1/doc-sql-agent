# Project Handoff — `doc-sql-agent`

**Workspace:** `c:\Users\chand\Downloads\project 2 agy`
**Date:** 2026-12-24
**Status:** Core codebase, multimodal ETL, PostgreSQL + Qdrant + BM25 population, all 3 benchmarks (`Naive RAG v2`, `Agent v2 gemini-3.1-flash-lite` + RAGAS, `Agent v2 Ollama qwen2.5:7b-instruct`), Docker `api` build/verification, exact cost recomputation from Langfuse v2 API, 9-column `README.md` table, and `docs/langfuse_trace_waterfall.png` are **complete**. Only 1 remaining item: start Docker Desktop and capture the live `http://localhost:8000/` screenshot (`docs/demo_ui.png`) streaming `HYB-01` with clickable PDF citations, then embed it in `README.md`.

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
- **PostgreSQL (`doc_sql_agent`):**
  - `financial_metrics`: 722 rows
  - `segment_revenue`: 146 rows
  - `chart_datapoints`: 18 rows (3 series × 6 dates)
  - Read-only role `doc_sql_reader` verified (`DELETE` blocked by `ReadOnlySqlTransaction`).
- **Qdrant (`earnings_chunks`) + BM25 (`data/processed/bm25_index.pkl`):** 82 chunks indexed (`dim=384`, `BAAI/bge-small-en-v1.5`, avg chunk `494.8` tokens).

---

## 3. Completed Benchmarks, Fixes & Verification

- **Unit Tests (`tests/test_tools_and_guardrails.py`):** **37/37 passed** (`pytest -v`).
- **Upgraded 40-Question Dataset (`data/eval_dataset.json`):** 15 SQL (including chart-only `SQL-14` & `SQL-15`), 15 RAG, 5 Hybrid, 5 Traps.
- **Final Measured Results (`gemini-3.1-flash-lite` ref. pricing: `$0.25/1M` input, `$1.50/1M` output):**
  1. **`evals/results_naive_rag_v2.json`** (Dense Top-5, `gemini-3.1-flash-lite`):
     - `total_passed`: `32/40` | `sql_exec_accuracy`: `16/20 (80.0%)` | `rag_citation_accuracy`: `15/15 (100%)`
     - `refusal_accuracy`: `1/5 (20%)` raw keyword (semantically `5/5`)
     - `net_p50 / p95`: `1.8s / 22.1s` (`wall_p50 / p95`: `5.0s / 25.1s`)
     - `est_cost_per_1k_queries_usd`: **`$0.72`** (`tiktoken` on actual `bm25_index.pkl` avg chunk `494.8 tok × 5` + prompt + logged answers ≈ `2,518 in / 58 out` per query).
  2. **`evals/results_agent_v2_pre_patch.json`** (archived `gemini-3.1-flash-lite` + RAGAS result using the original numeric rubric):
     - `total_passed`: **`39/40`** | `route_accuracy`: **`39/40 (97.5%)`**
     - `sql_exec_accuracy`: **`19/20 (95.0%)`** (`0.00` avg retries; only miss is `SQL-11`, which got the exact `21.5435 pp` diff but omitted the two individual margins)
     - `rag_citation_accuracy`: **`15/15 (100%)`** | `ragas_faithfulness`: **`0.9922`** (`16/20` valid jobs) | `ragas_context_recall`: **`0.9561`** (`19/20` valid jobs)
     - `refusal_accuracy`: **`5/5 (100%)`**
     - `net_p50 / p95`: `9.4s / 53.6s` (`wall_p50 / p95`: `15.6s / 57.2s`, `123.1s` total RPM pacing wait)
     - `est_cost_per_1k_queries_usd`: **`$1.62`** (measured from Langfuse Cloud v2 observations API `2026-12-23T09:00–10:00Z`: `93` generations across `38` LLM traces, `167,318 in / 15,286 out`, amortized across all 40 queries; `$1.70/1K` across LLM traces).
  3. **`evals/results_ollama_v2.json`** (Ollama `qwen2.5:7b-instruct`, local RTX 4060, `num_predict=512`, `repeat_penalty=1.15`):
     - `total_passed`: `16/40` | `route_accuracy`: `22/40 (55.0%)` | `sql_exec_accuracy`: `6/20 (30.0%)` (`2.05` avg retries)
     - `rag_citation_accuracy`: `6/15 (40%)` | `refusal_accuracy`: `4/5 (80%)`
     - `net_p50 / p95`: `26.5s / 64.3s` | `est_cost_per_1k_queries_usd`: `$0.00`
- **Key Fixes Applied:**
  - `src/agent/guardrails.py`: Extended `_NON_CLAIM_PATTERNS` to strip dates (`\b\d{1,2}/\d{1,2}/\d{2,4}\b`), `\bS&P\s*500\b`, and `\b5-Year\b` — resolved false blocks on `SQL-14` & `SQL-15`.
  - `src/agent/llm.py`: Added `num_predict=512`, `repeat_penalty=1.15`, `num_ctx=4096`, `keep_alive="10m"`, and `timeout=240.0` to `ChatOllama` — eliminated the 900s greedy repetition loop on `SQL-01` (dropped to 40s).
  - `evals/run_evals.py`: Updated `_MODEL_PRICING_PER_1M["gemini-3.1-flash-lite"]` to `{"input": 0.25, "output": 1.50}`.
- **Docker `api` Verification (Prior to Server Restart):**
  - `GET http://localhost:8000/health` returned `status=ok`, `financial_metrics: 722`, `segment_revenue: 146`, `chart_datapoints: 18`, `qdrant: 82`, `bm25_loaded: true`, `langfuse_enabled: true`, `pdfs_available: 9`.
  - `POST http://localhost:8000/query/stream` (`HYB-01`) streamed the full SSE lifecycle (`input_guardrail` → `router` [`hybrid`] → parallel `rag_agent` + `sql_agent` → `synthesizer` → `grounding_verifier` [`is_grounded=true`] → `final`).
- **README & Visuals:**
  - `README.md` updated with aligned Quickstart Step 5 filenames (`results_naive_rag_v2.json`, `results_agent_v2.json`, `results_ollama_v2.json`), a trimmed **9-column** benchmark table (`0.99 / 0.96` RAGAS, `$0.72` vs `$1.62` vs `$0.00`), full methodology footnotes, and failure-mode log.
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
