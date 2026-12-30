# Multimodal Agentic Document & SQL Intelligence System (`doc-sql-agent`)

Standard RAG pipelines break on real enterprise reports: quantitative metrics live in complex multi-column tables and visual charts, while qualitative explanations, product launches, and risk factors live in narrative prose. **`doc-sql-agent`** decouples **VLM visual ETL**, **deterministic read-only PostgreSQL execution**, and **cited hybrid retrieval (BM25 + Qdrant RRF + Cross-Encoder)** inside a stateful **LangGraph** orchestrator with **Langfuse** observability and **FastAPI SSE** streaming.

> **Trace Observability**
>
> ![Langfuse Cloud Trace Waterfall — Hybrid Query (AAPL + MSFT FY2025)](docs/langfuse_trace_waterfall.png)

---

## Architecture

```mermaid
flowchart TD
    subgraph ETL["Offline Multimodal ETL Pipeline"]
        PDF["9 Official SEC EDGAR PDFs\n(AAPL & MSFT FY25 Q1–Q4 + 10-K Chart)"]
        PROC["PyMuPDF Processor\n(Text + Visual Page Classifier + 150-DPI PNG)"]
        VLM["Gemini 3.1 Flash-Lite VLM\n(Pydantic JSON Schema + Unit Normalizer)"]
        PG[("PostgreSQL\nfinancial_metrics · segment_revenue · chart_datapoints\n+ LangGraph Checkpoints")]
        CHUNK["Semantic Chunker\n(512 tokens, 64 overlap, doc + page metadata)"]
        QD[("Qdrant Dense Vectors\nBAAI/bge-small-en-v1.5")]
        BM["BM25 Sparse Index\n(rank-bm25 pickle)"]

        PDF --> PROC
        PROC -->|Tables & Charts| VLM --> PG
        PROC -->|Narrative Text| CHUNK
        CHUNK --> QD
        CHUNK --> BM
    end

    subgraph RUNTIME["Online LangGraph Runtime (FastAPI + SSE)"]
        Q["User Query (with thread_id)"]
        GR["1. Input Guardrail\n(Injection Rules + Scope Classifier)"]
        RT["2. Query Router\n(Resolves follow-ups & filters)"]
        SQL["3a. Self-Correcting Text-to-SQL\n(doc_sql_reader · AST guard · max 3 retries)"]
        RAG["3b. Hybrid RAG\n(Qdrant + BM25 → RRF k=60 → Cross-Encoder)"]
        SYN["4. Synthesizer\n(Provenance-only Pydantic JSON)"]
        VER["5. Grounding Verifier\n(Verifies every number or abstains)"]
        REF["Clean Refusal"]
        LF["Langfuse CallbackHandler\n(Latency · Tokens · Cost · Traces)"]

        Q --> GR
        GR -->|Blocked| REF
        GR -->|Allowed| RT
        RT -->|sql_only| SQL
        RT -->|rag_only| RAG
        RT -->|hybrid| SQL
        RT -->|hybrid| RAG
        SQL -->|Error, retries < 3| SQL
        SQL --> SYN
        RAG --> SYN
        SYN --> VER
        VER -.-> LF
    end

    PG -.-> SQL
    QD -.-> RAG
    BM -.-> RAG
```

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Orchestration & Memory** | `langgraph`, `langgraph-checkpoint-postgres` (`AsyncPostgresSaver`), `psycopg` v3 |
| **LLM & VLM Layer** | `google-genai` (`gemini-3.1-flash-lite`, free-tier paced at 12 RPM) & local **Ollama** (`qwen2.5:7b-instruct`, `qwen2.5:3b-instruct`) |
| **Retrieval & Storage** | **PostgreSQL 16** (read-only role `doc_sql_reader`), **Qdrant**, `rank-bm25`, `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **PDF & Vision ETL** | `pymupdf`, `Pillow`, `pydantic` v2 |
| **Serving & UI** | `fastapi`, `uvicorn`, `sse-starlette`, built-in single-page HTML/JS SSE client |
| **Observability & Evals** | `langfuse` (`CallbackHandler`), `ragas` (Gemini + local BGE embeddings, zero OpenAI key) |
| **Infra & Testing** | **Docker Compose** (`api` + `postgres` + `qdrant`), `pytest` |

---

## Corpus (`data/raw_pdfs/`)

Authentic **SEC EDGAR** filings for **Apple Inc.** (`CIK 0000320193`) and **Microsoft Corp.** (`CIK 0000789019`), **Fiscal Year 2025 Q1–Q4** (Exhibit 99.1 earnings releases rendered via headless Chromium + Apple FY25 Form 10-K Stock Performance Chart):

- `AAPL_FY25_Q1_Earnings_Release.pdf` .. `AAPL_FY25_Q4_Earnings_Release.pdf`
- `AAPL_FY25_10K_Performance_Chart.pdf` (Item 5 5-year cumulative total return graph)
- `MSFT_FY25_Q1_Earnings_Release.pdf` .. `MSFT_FY25_Q4_Earnings_Release.pdf`

All monetary figures are normalized to **USD Millions** (EPS in `USD`, margins/growth in `%`, shares in `Shares Millions`).

---

## PostgreSQL Schema (`sql/init.sql`)

Three normalized tables with `UNIQUE` keys for idempotent `ON CONFLICT DO UPDATE` reloads, plus a dedicated **SELECT-only** role (`doc_sql_reader`, `default_transaction_read_only = on`, `statement_timeout = 5s`):

1. `financial_metrics(company, fiscal_year, quarter, metric_name, value, unit, page_num, source_doc)`
2. `segment_revenue(company, fiscal_year, quarter, segment_name, revenue, yoy_growth_pct, page_num, source_doc)`
3. `chart_datapoints(company, fiscal_year, quarter, chart_title, x_label, y_value, unit, page_num, source_doc)`

---

## Quickstart

### 1. Configure Environment

```bash
cp .env.example .env
# Add your GEMINI_API_KEY (and optional LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY)
```

### 2. Start Infrastructure & API (`Docker Compose`)

```bash
docker compose up --build -d
curl http://localhost:8000/health
```

### 3. Run Offline Multimodal ETL Pipeline

```bash
# Run locally inside .venv (or via: docker compose exec api python -m src.ingestion.run_pipeline)
python -m src.ingestion.run_pipeline
```

### 4. Open Live SSE UI & Test Endpoints

- Web UI: `http://localhost:8000/`
- Swagger Docs: `http://localhost:8000/docs`
- Streaming API:

```bash
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "Which quarter had Apple highest FY2025 revenue and what did Tim Cook highlight?"}'
```

### 5. Run Tests, Evals & Model Benchmark

```bash
# Unit & integration tests (no API keys required)
pytest -v

# Naive RAG baseline vs. Agent v2 (40 golden QA pairs in data/eval_dataset.json)
python -m evals.naive_rag_baseline --output evals/results_naive_rag_v2.json
python -m evals.run_evals --output evals/results_agent_v2.json

# Local Ollama qwen2.5:7b-instruct benchmark (GBNF grammar-constrained decoding)
ollama pull qwen2.5:7b-instruct
python -m evals.run_evals --output evals/results_ollama_gbnf_7b.json --provider ollama --ollama-model qwen2.5:7b-instruct --skip-ragas --query-delay-sec 0

# 3-point quantization ladder (Q2_K / Q4_K_M / Q8_0) & KV-cache sweep (f16 / q8_0 / q4_0)
python -m evals.run_quant_ladder
python -m evals.run_kv_cache_sweep

# Cost-aware hybrid router (local 3B Q8_0 router + Gemini 3.1 Flash-Lite synthesis/SQL)
python -m evals.run_evals --output evals/results_hybrid_router.json --provider hybrid_router --ollama-model qwen2.5:3b-instruct-q8_0 --skip-ragas --query-delay-sec 0
```

---

## Benchmarking Results

The [Gemini Agent v2 run](evals/results_agent_v2.json) used the corrected cache and strict numerical grading. Each SQL or hybrid item required the expected numbers in both the SQL results and the final answer. Numeric result checks compare returned cells. Metric identity and narrative support need their own checks.

Before the run, the three PostgreSQL data tables were refreshed from the corrected local cache in one transaction with zero vision API calls. The clean load produced 729 metric rows, 146 segment rows, and 18 chart points. Existing deployments need a clean reload or a migration because upserts can leave an old key behind when a metric is renamed.

Measured on the upgraded **40-question evaluation set** (`data/eval_dataset.json`: 15 SQL including cross-quarter SUMs, QoQ %, Services share %, MIN+delta, cross-company OCF margin, and 2 chart-only `chart_datapoints` queries `SQL-14`–`SQL-15`; 15 RAG; 5 Hybrid; 5 Traps).

| System Configuration | Passed | Route Acc. | Numeric Pass Rate (SQL Retries) | RAG Page Check | RAGAS (Faith / Recall) | Refusal Acc. | Net p50 / p95 | Est. Cost / 1K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Naive RAG v2 (`gemini-3.1-flash-lite`, Dense Top-5) | 32/40 | — | 16/20 (80.0%) | 15/15 (100%) | — | 1/5 (20%)\* | 1.8s / 22.1s | \$0.72† |
| **Agent v2** (`gemini-3.1-flash-lite`, strict)‡ | **39/40** | **39/40 (97.5%)** | **20/20 (100%, 0.00)** | **14/15 (93.33%)** | **0.9250 / 0.9561**¶ | **5/5 (100%)** | 8.37s / 72.94s | **\$1.5956**† |
| **Hybrid Router** (`qwen2.5:3b-q8_0` router + Gemini)‡‡ | **37/40** | 36/40 (90.0%) | 17/20 (85.0%, 0.00) | **15/15 (100%)** | — (skipped) | **5/5 (100%)** | 11.3s / 61.4s | **\$1.21**† |
| **Agent v2** (Ollama `7B`, Prompt-only JSON)\*\* | 16/40 | 22/40 (55.0%) | 6/20 (30.0%, 2.05) | 6/15 (40%) | — (skipped) | 4/5 (80%) | 26.5s / 64.3s | \$0.00 (local) |
| **Agent v2** (Ollama `7B`, GBNF Schema)†† | 18/40 | 25/40 (62.5%) | 9/20 (45.0%, 2.00) | 4/15 (26.7%) | — (skipped) | **5/5 (100%)** | 31.4s / 76.3s | \$0.00 (local) |

*Naive RAG, Hybrid Router, and local Ollama, quantization, and KV-cache runs use the pre-patch cache and rubric and document retrieval and inference tradeoffs.*

- \* **Naive RAG refusal** scored `1/5` under the keyword check. The other four answers used semantically equivalent refusal wording.
- † **Reference model API cost per 1K queries** uses $0.25 per million input tokens and $1.50 per million output tokens. It excludes RAGAS judge calls.
  - **Naive RAG v2 (`results_naive_rag_v2.json`):** 1 LLM call/query; raw token counts were not logged, so cost is estimated via `tiktoken` (`cl100k_base`) on the actual `bm25_index.pkl` average chunk (`494.8 tok × 5`) + prompt + logged answers (`~2,518 in / 58 out` per query → **`\$0.72/1K`**).
  - **Agent v2** used `165,302` input and `14,998` output tokens in `92` recorded Gemini calls. Amortized over 40 queries, this gives **$1.5956 per 1K**.
  - **Hybrid Router** recorded `128,295` input and `10,804` output tokens in `51` calls, estimated at **$1.21 per 1K** in its historical run.
- ‡ **Agent v2** passed every strict SQL and hybrid item. `SQL-07` passed both numerical checks but took the hybrid route. `RAG-15` abstained after Gemini disconnected. Net latency excludes `111.5017 s` of logged client pacing across 40 queries. Wall p50 and p95 were `14.8633 s` and `72.9402 s`.
- **Connectivity retest.** [`RAG-15` passed on an isolated retry](evals/results_agent_v2_rag15_retry.json) and cited page 5 of Microsoft's FY2025 Q4 release. Across the full run and the retry, all 40 distinct questions passed. The table reports the original full run.
- ‡‡ **Hybrid Router** used local `qwen2.5:3b-instruct-q8_0` for routing and Gemini for SQL generation and synthesis. Its wall p50 and p95 were `11.5 s` and `61.4 s`.
- ¶ **RAGAS** used Gemini and CPU BGE embeddings. Faithfulness averaged `0.9250` across **15/20** valid jobs and context recall averaged `0.9561` across **19/20** valid jobs. The other jobs timed out.
- \*\* **Ollama Prompt-only (`results_ollama_v2.json`):** Ran with identical prompts (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `num_ctx=4096`) plus decoding guards (`num_predict=512`, `repeat_penalty=1.15`).
- †† **Ollama GBNF (`results_ollama_gbnf_7b.json`):** Passes `schema.model_json_schema()` directly to Ollama's native `format` parameter (llama.cpp GBNF grammar decoding). Improved route accuracy **+7.5 pp**, SQL+Hybrid **+15.0 pp**, and refusals **+20.0 pp**.

---

## LLM Inference & Systems Engineering

All local experiments were executed sequentially on an **RTX 4060 Laptop GPU (8 GB VRAM)** with `SentenceTransformer` and `CrossEncoder` pinned to `device="cpu"`, `OLLAMA_FLASH_ATTENTION=1`, `num_ctx=4096`, `num_predict=512`, `repeat_penalty=1.15`, and `100% GPU` offload verified via `ollama ps`.

### 1. Native GBNF Constrained Decoding (`qwen2.5:7b-instruct`)

Passing `schema.model_json_schema()` directly to Ollama's native `format` parameter (llama.cpp GBNF grammar) replaces brittle prompt-only JSON parsing:

| Decoding Mode | Passed | Route Acc. | SQL+Hyb Acc. | Refusal Acc. | RAG Citations | Call JSON Valid | Prefill / Decode | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prompt-only JSON (`results_ollama_v2.json`) | 16/40 | 22/40 (55.0%) | 6/20 (30.0%) | 4/5 (80%) | 6/15 (40.0%) | — | — | — |
| **Native GBNF** (`results_ollama_gbnf_7b.json`) | **18/40** | **25/40 (62.5%)** | **9/20 (45.0%)** | **5/5 (100%)** | 4/15 (26.7%) | 60.7% (74/122) | 3,239 / 36.8 tok/s | 5,963 MB |

**Key lesson:** GBNF guarantees *syntactically valid JSON tokens*, **not** completion within `num_predict=512` — all remaining invalid calls on `7B` were verbose `resolved_query` fields or multi-CTE SQL queries that hit `eval_count=512` and truncated mid-string.

### 2. 3-Point Quantization Ladder (`qwen2.5:3b-instruct`, GBNF)

| Quant Tag | Peak VRAM | Prefill / Decode | JSON Valid (Q / Call) | Route Acc. | SQL+Hyb | RAG | Passed | Net p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`Q2_K`** | **2,583 MB** | 5,094 / 37.7 tok/s | **38/38** / **100%** | 7/40 (17.5%) | 0/20 (3.00) | 0/15 | 5/40 | 24.7s / 43.5s |
| **`Q4_K_M`** | 3,586 MB | **5,274** / **69.9 tok/s** | 24/38 / 74.6% | 33/40 (82.5%) | 4/20 (2.25) | 0/15\* | 9/40 | 14.2s / 42.1s |
| **`Q8_0`** | 4,841 MB | 5,118 / 52.6 tok/s | 33/38 / 92.5% | **36/40 (90.0%)** | **7/20 (1.90)** | **4/15** | **16/40** | **13.0s / 39.6s** |

- **Quantization collapse (`Q2_K`):** GBNF kept syntax at `100%` (`38/38`), yet 2-bit weight compression collapsed routing (`17.5%`) and SQL (`0/20`) — demonstrating why syntax checks never substitute for task evals.
- **\*Why `3B Q4_K_M` scored `0/15` on RAG:** Not truncation — **15/15** RAG answers emitted `"citations": []` because `SynthesizedAnswer.citations` uses `default_factory=list`, which GBNF legally permits even when inline text was grounded (`13/15` had `json_valid=true` and `is_grounded=true`).
- **Surprise winner (`Q8_0`):** At `4.8 GB` VRAM, `qwen2.5:3b-instruct-q8_0` outperformed `7B` on routing (**`90.0%` vs `62.5%`**) and matched the old `7B` total score (`16/40`) at **half the p50 latency** (`13.0s` vs `26.5s`).

### 3. KV-Cache Quantization Sweep (`qwen2.5:3b-instruct-q4_K_M`, `num_ctx=4096`)

5-query micro-benchmark with `OLLAMA_FLASH_ATTENTION=1` ([results_kv_cache.json](evals/results_kv_cache.json)):

| `OLLAMA_KV_CACHE_TYPE` | Peak VRAM | Avg Prefill | Avg Decode | Takeaway |
| --- | --- | --- | --- | --- |
| **`f16`** | 3,491 MB (`2.2 GB` Ollama) | 1,476 tok/s | **85.5 tok/s** | Highest decode speed on 3B at 4K ctx |
| **`q8_0`** | 3,451 MB (`-40 MB`) | **1,634 tok/s** | 82.1 tok/s (`-3.9%`) | Best overall balance (fastest prefill, safer headroom) |
| **`q4_0`** | **3,414 MB** (`-77 MB`) | 1,339 tok/s | 79.8 tok/s (`-6.6%`) | Diminishing VRAM savings at `num_ctx=4096` for 3B |

### 4. Cost-Aware Hybrid Model Router (`3B Q8_0` + `Gemini 3.1 Flash-Lite`)

The full-Gemini reference for this historical comparison is the [archived pre-patch Agent v2 run](evals/results_agent_v2_pre_patch.json).

Routing the **high-frequency, narrow-schema `query_router` call** to local `qwen2.5:3b-instruct-q8_0` (`$0`, `38/38 = 100%` valid JSON) while delegating `sql_only`, `rag_only`, and `hybrid` synthesis to `gemini-3.1-flash-lite` delivers a clean cost/accuracy Pareto point ([results_hybrid_router.json](evals/results_hybrid_router.json)):

- **API Cost / 1K Queries:** `$1.62` → **`$1.21`** (**`-25.5%` reduction**; `167,318 → 128,295` input tok, `15,286 → 10,804` output tok)
- **Gemini API Calls:** `93` → **`51`** (**`-45.2%` fewer remote calls**)
- **RPM Pacing Wait:** `123.1s` → **`9.0s`** (**`-92.7%`** less throttling wait) | **Wall p50:** `15.6s` → **`11.5s`** (**`-26.3%`** faster)
- **Accuracy Delta:** `37/40` vs. `39/40` (`-2` queries from `3` routing misses vs. full Gemini), while preserving **`15/15 (100%)` RAG citations**, **`5/5 (100%)` refusals**, and **`0.00` avg SQL retries**.

---

## Engineering Guardrails & Failure-Mode Log

Key bugs caught and hardened during evaluation:

1. **Output Verifier False Blocks on Chart Dates & Index Names (`SQL-14` / `SQL-15`)**: Both chart-only `chart_datapoints` queries generated exact SQL (`218.0` and `291.0/233.0/58.0`), but `src/agent/guardrails.py` falsely flagged `500` (from `"S&P 500"`) and `27` (from `"9/27/25"`) as ungrounded figures. **Fix:** Extended `_NON_CLAIM_PATTERNS` to strip dates (`\b\d{1,2}/\d{1,2}/\d{2,4}\b`), `\bS&P\s*500\b`, and `\b5-Year\b`, lifting Agent v2 SQL accuracy from `17/20 (85.0%)` to **`19/20 (95.0%)`**.
2. **Local Ollama Greedy Repetition Loop (`SQL-01`: 900s Timeout)**: Under `temperature=0.0` with no token cap or repetition penalty, `qwen2.5:7b-instruct` entered an infinite JSON repetition loop inside `with_structured_output(RouterDecision)`, stalling `SQL-01` for `900,216 ms`. **Fix:** Added `num_predict=512` and `repeat_penalty=1.15` to `ChatOllama` in `src/agent/llm.py`, dropping `SQL-01` from `900s` to `40s` and allowing all 40 queries to finish in 21m41s.
3. **Host RAM/VRAM Contention on 16 GB Laptops**: Loading SentenceTransformer/CrossEncoder on GPU alongside Ollama starved the 8 GB RTX 4060 VRAM. **Fix:** Forced CPU placement (`device="cpu"`) for embedding/reranker models in `tools.py`, `vector_indexer.py`, and `run_evals.py` so Ollama retains 100% GPU offload (`4.6 GB` VRAM).
4. **Parallel Fan-Out State Collision (`InvalidUpdateError`)**: Hybrid queries run `sql_agent` and `rag_agent` concurrently; writing the full `node_timings_ms` dict from both branches collides without a reducer. **Fix:** Annotated `node_timings_ms` with a dict-merge reducer (`_merge_dicts`) so parallel branch latencies compose cleanly.
5. **Metric-Name Fragmentation (`Total net sales` vs. `Total Revenue`)**: Apple reports `"Total net sales"` and `"Gross margin"` while Microsoft reports `"Total revenue"` and `"Operating income"`. **Fix:** Canonical alias mapping in `vlm_extractor.py` + live `DISTINCT metric_name` injection inside `src/db.py:get_schema_context()`.
6. **Defense-in-Depth Read-Only SQL**: LLM-generated SQL passes both `sqlparse` AST/single-statement/keyword validation (allowing forbidden words only inside string literals) **and** executes under the PostgreSQL `doc_sql_reader` role (`default_transaction_read_only = on`, `5s` statement timeout).
7. **Standalone Q2 cash flow and six-month YTD cash flow shared a key.** Apple's $53,887 million six-month figure could overwrite the standalone Q2 result. The corrected cache labels the cumulative observation `Operating Cash Flow (6M YTD)`.
8. **GAAP and adjusted results shared a key.** Apple's FY2024 Q4 adjusted diluted EPS of $1.64 could overwrite GAAP EPS of $0.97. The corrected cache labels adjusted EPS, income and tax figures as non-GAAP and keeps the reported GAAP values under their own names.
9. **Answer-only grading hid incorrect SQL.** The historical `HYB-01` answer had Apple's $124,300 million company-wide figure from prose, even though SQL returned $69,138 million in iPhone sales. The agent evaluator now records SQL-result and final-answer checks separately and requires both on numerical items.
10. **The verifier lost signs and mistook some populated results for empty ones.** It now preserves signed numbers, reads ungrouped amounts such as `124300` as one number, and recognizes the exact empty-result message so `60 rows` remains valid evidence.

## Known Limitations & v3 Roadmap

- Add explicit period start and end dates and reporting basis, with documented GAAP/YTD precedence and conflict review for the roughly 30 remaining colliding keys.
- Run SQL first on dependent hybrid questions, then scope retrieval to the company and period the SQL result identifies.
- Use LLM entailment to grade each claim against its cited passage, with document and page validation before grading.

---

## Project Structure

```text
doc-sql-agent/
├── data/
│   ├── raw_pdfs/                  # 9 authentic SEC EDGAR FY25 PDFs (AAPL & MSFT + 10-K chart)
│   └── eval_dataset.json          # 40 verified golden QA pairs (15 SQL, 15 RAG, 5 Hybrid, 5 Traps)
├── sql/
│   └── init.sql                   # Normalized 3-table schema + UNIQUE keys + read-only role
├── src/
│   ├── config.py                  # Pydantic BaseSettings (.env management)
│   ├── db.py                      # SQLAlchemy engines (admin + read-only) & schema introspection
│   ├── ingestion/
│   │   ├── pdf_processor.py       # PyMuPDF text + visual table/chart classifier + 150-DPI PNG
│   │   ├── vlm_extractor.py       # Gemini VLM -> Pydantic JSON + unit normalization
│   │   ├── sql_loader.py          # Idempotent PostgreSQL UPSERT loader
│   │   ├── vector_indexer.py      # 512-tok semantic chunker -> Qdrant + BM25 pickle
│   │   └── run_pipeline.py        # Offline ETL CLI orchestrator
│   ├── agent/
│   │   ├── llm.py                 # Gemini / Ollama factory + Langfuse CallbackHandler
│   │   ├── state.py               # TypedDict AgentState + structured output models
│   │   ├── tools.py               # Hybrid RAG (RRF k=60 + Cross-Encoder) & safe SQL executor
│   │   ├── guardrails.py          # Input injection/scope guard + output numeric verifier
│   │   └── graph.py               # LangGraph StateGraph + 3-retry SQL loop + checkpointing
│   └── api/
│       ├── schemas.py             # FastAPI Pydantic contracts
│       ├── main.py                # /query, /query/stream (SSE), /health, /pdf/{name}
│       └── static/index.html      # Single-page live SSE demo client
├── evals/
│   ├── naive_rag_baseline.py      # Dense-only baseline for ablation
│   ├── run_evals.py               # SQL result and answer checks, RAGAS, refusals, latency and cost
│   ├── run_quant_ladder.py        # 3-point Q2_K / Q4_K_M / Q8_0 GBNF quantization ladder
│   ├── run_kv_cache_sweep.py      # KV-cache f16 / q8_0 / q4_0 micro-benchmark
│   └── benchmark_models.py        # Gemini 3.1 Flash-Lite vs. local Ollama Qwen2.5-7B
├── tests/
│   └── test_tools_and_guardrails.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```
