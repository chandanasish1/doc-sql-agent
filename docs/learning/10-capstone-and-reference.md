# 10. Capstone lab and the complete project map

The best test of your understanding is to predict a failure and then reproduce it. In this lab you will recover the exact revenue from the saved extraction, run the right and wrong SQL, and connect the outcomes to what the synthesis and grader did. The lab uses Python's built-in SQLite module. It gives you the SQL behavior needed for these small examples using a database in memory. The application itself uses PostgreSQL, whose types, syntax, features and execution environment differ.

## Lab 1. Verify two observations by hand

Open the Q1 earnings release at page 3 and find the total net sales line and iPhone line. Write down each value, unit, period, and label. Now open the saved extraction for the page and look for two collections, `financial_metrics` and `segment_revenue`. Use the normalized labels as you find them. Move back to page 1 and find the reported total amount and Tim Cook's comments. Which pieces of evidence could a person use to answer the demo question? [Apple Q1 release](../../data/raw_pdfs/AAPL_FY25_Q1_Earnings_Release.pdf) · [Extracted page 3](../../data/processed/extractions/AAPL_FY25_Q1_Earnings_Release_p003.json)

**Checkpoint.** Page 3 has Apple FY2025 Q1 total net sales of 124,300 USD millions and iPhone sales of 69,138 USD millions. The values have different metric labels. Page 1 supports the headline total and quotes Cook highlighting the holiday lineup and Apple Intelligence enabled by Apple silicon. The text is evidence of what Cook highlighted. It gives no quantitative causal allocation of revenue to those items.

## Lab 2. Rebuild just enough of the database to debug the benchmark

Copy this PowerShell block into a terminal opened in the project root. Pause to read the body before running it. Predict both amounts. The database lives in memory and disappears when Python exits. The script only reads the saved JSON files, so no server or model call is involved.

```powershell
@'
import json
import sqlite3
from pathlib import Path


def load_cached_rows(collection, identity_fields):
    rows_by_identity = {}
    cache_dir = Path("data/processed/extractions")
    for path in sorted(cache_dir.glob("*.json")):
        page = json.loads(path.read_text(encoding="utf-8"))
        for row in page[collection]:
            identity = tuple(row[field] for field in identity_fields)
            rows_by_identity[identity] = row
    return list(rows_by_identity.values())


metrics = load_cached_rows(
    "financial_metrics",
    ("company", "fiscal_year", "quarter", "metric_name", "unit", "source_doc"),
)
segments = load_cached_rows(
    "segment_revenue",
    ("company", "fiscal_year", "quarter", "segment_name", "source_doc"),
)

db = sqlite3.connect(":memory:")
db.row_factory = sqlite3.Row
db.execute("""
    CREATE TABLE financial_metrics (
        company TEXT, fiscal_year INTEGER, quarter TEXT, metric_name TEXT,
        value REAL, unit TEXT, page_num INTEGER, source_doc TEXT
    )
""")
db.execute("""
    CREATE TABLE segment_revenue (
        company TEXT, fiscal_year INTEGER, quarter TEXT, segment_name TEXT,
        revenue REAL, page_num INTEGER, source_doc TEXT
    )
""")
db.executemany("""
    INSERT INTO financial_metrics
    VALUES (:company, :fiscal_year, :quarter, :metric_name, :value, :unit, :page_num, :source_doc)
""", metrics)
db.executemany("""
    INSERT INTO segment_revenue
    VALUES (:company, :fiscal_year, :quarter, :segment_name, :revenue, :page_num, :source_doc)
""", segments)

correct_rows = db.execute("""
    SELECT quarter, metric_name, value, unit, page_num, source_doc
    FROM financial_metrics
    WHERE company = 'Apple' AND fiscal_year = 2025
      AND quarter IN ('Q1', 'Q2', 'Q3', 'Q4')
      AND metric_name = 'Total Revenue' AND unit = 'USD Millions'
    ORDER BY value DESC
""").fetchall()

wrong_row = db.execute("""
    SELECT quarter, segment_name, revenue, page_num, source_doc
    FROM segment_revenue
    WHERE company = 'Apple' AND fiscal_year = 2025
      AND quarter IN ('Q1', 'Q2', 'Q3', 'Q4')
    ORDER BY revenue DESC
    LIMIT 1
""").fetchone()

print(f"Loaded {len(metrics)} metric rows and {len(segments)} segment rows")
print("Quarterly totals, largest first:")
for row in correct_rows:
    print(row["quarter"], row["value"], row["unit"])
if correct_rows:
    print("Winning observation in the selected rows:", dict(correct_rows[0]))
else:
    print("No rows match the current filters.")
print("Incorrect tool result for this question:", dict(wrong_row))
db.close()
'@ | .\.venv\Scripts\python.exe -
```

The first output shows the number of metric and segment rows reconstructed from the current cache. The sorted total revenues should come back as Q1 124300, Q4 102466, Q2 95359, and Q3 94036 in USD millions. The segment query should give Q1 iPhone revenue of 69138. Both returned observations point to the same Q1 file and page 3. This is the wrong branch of the table, even though the page, year and quarter are right.

### What each block teaches you

- `load_cached_rows` turns many JSON files into one set of rows for a collection. The tuple is a composite identity containing the fields the project's loader uses. An assignment into the dictionary replaces the previous row with the same identity. Sorting filenames makes the iteration order explicit. Real ingestion uses a database uniqueness constraint and upsert in addition to batch deduplication.
- `sqlite3.connect(":memory:")` creates an independent database for the lesson. `CREATE TABLE` defines column names and types. This miniature schema supports the two queries being demonstrated.
- `executemany` uses each dictionary as a set of **bound parameters** for an insert. `:company` is a placeholder whose value is passed separately. This technique is used in the ingestion loader. It differs from the agent's text-to-SQL path, where a model supplies an entire query that must be checked before execution.
- The first `SELECT` retrieves the actual comparison set, making it possible to eyeball all four values before trusting the winner. Adding `LIMIT 1` would give only the highest. The second `SELECT` reproduces the saved benchmark's selection logic and additionally returns `segment_name` to show what the value represents.
- `db.row_factory = sqlite3.Row` makes returned rows accessible using column names. `dict(row)` turns a result into an ordinary Python dictionary for inspection. Printing the row rather than the amount alone keeps the metric and source visible.

**Change one thing.** Remove the entire `AND quarter IN (...)` line from the first query and predict the highest row. Add the filter back, then replace `ORDER BY value DESC` with `ORDER BY value ASC` in the first query. Explain how these changes alter the question answered. Finally, replace the total revenue filter with `Diluted EPS` while keeping `USD Millions` and observe what the unit condition does. The `if correct_rows` block handles this empty-result case before reading index zero. These experiments reinforce that SQL correctness starts with the evidence set.

## Lab 3. Read and critique the saved benchmark

```powershell
@'
import json
from pathlib import Path

result_path = Path("evals/results_agent_v2_pre_patch.json")
run = json.loads(result_path.read_text(encoding="utf-8"))
case = next(row for row in run["results"] if row["id"] == "HYB-01")
print("Passed:", case["passed"])
print("Route:", case["route"])
print("Generated SQL:", case["sql_used"])
print("Answer preview:", case["answer_preview"])
for citation in case["citations"]:
    print(citation["source_type"], citation["doc"], citation["page"], citation["excerpt"])
'@ | .\.venv\Scripts\python.exe -
```

The historical output shows `Passed: True`, route `hybrid`, the segment lookup, a final answer preview reporting $124.3 billion, and the recorded citations. The retrieved earnings passage can account for the expected amount in the answer. The current grader also checks the actual SQL rows. In the new run `HYB-01` used company-wide revenue and passed both checks. A claim-to-source check is still a separate step. [Historical record](../../evals/results_agent_v2_pre_patch.json#L872) · [Current run](../../evals/results_agent_v2.json) · [Grader](../../evals/run_evals.py)

## Lab 4. Design an improved workflow on paper

First write a typed statement of the numerical intent, such as `{company: Apple, fiscal_year: 2025, period_kind: quarter, metric: Total Revenue, comparison: maximum}`. Compare it with your SQL output. Check that the source page carries the fact and the result includes the winning quarter. Next write the narrative retrieval intent `{company: Apple, fiscal_year: 2025, quarter: Q1, topic: management commentary}` where `Q1` comes from the structured tool. Ask how to test each stage without an LLM.

You can implement the typed plan with fixed SQL templates for the most common lookups, such as maximum or total by period, and let the model fill allowed parameters. A validation test can run the template over controlled rows with Q1, Q4, FY, segments, units, and duplicates. A retrieval test can require the Q1 document and passage among the retrieved hits. A synthesis test can feed a known SQL row and passage and require an answer to attach each claim to suitable evidence. Such a design trades some open-ended SQL flexibility for predictable behavior on recurring questions. Keep a fallback strategy for questions outside the templated capabilities.

If you construct this workflow by hand first, libraries become easier to place. Begin with the SQLite query and a paragraph you read yourself. Write a Python function that returns a dictionary with answer and source page. Serve that function over a simple API. Add one text search method and inspect its results before adding a generation model. Only after the single path works add routing, another evidence branch, and a verifier. This sequence exposes the problem each layer solves and gives you a working checkpoint at every change.

## Project map by source file

| Question | Start reading here | Look for |
| --- | --- | --- |
| Where do settings and credentials enter? | [src/config.py](../../src/config.py), [.env.example](../../.env.example) | Settings defaults, environment, paths and connection strings. |
| How does a PDF become data? | [run_pipeline.py](../../src/ingestion/run_pipeline.py), [pdf_processor.py](../../src/ingestion/pdf_processor.py), [vlm_extractor.py](../../src/ingestion/vlm_extractor.py) | Manifest, visual selection, structured extraction, normalization, cache. |
| How are records stored and deduplicated? | [init.sql](../../sql/init.sql), [sql_loader.py](../../src/ingestion/sql_loader.py), [db.py](../../src/db.py) | Keys, indexes, upserts, database engines and schema prompt. |
| How do model calls work? | [llm.py](../../src/agent/llm.py), [state.py](../../src/agent/state.py) | Provider adapters, output schemas, rate limiting, telemetry. |
| What is the runtime workflow? | [graph.py](../../src/agent/graph.py), [guardrails.py](../../src/agent/guardrails.py) | Router, branches, SQL loop, synthesis and evidence verification. |
| Which code implements search? | [vector_indexer.py](../../src/ingestion/vector_indexer.py), [tools.py](../../src/agent/tools.py) | Chunking, embedding points, lexical bundle, RRF and reranker. |
| Where do browser requests go? | [main.py](../../src/api/main.py), [schemas.py](../../src/api/schemas.py), [index.html](../../src/api/static/index.html) | HTTP endpoints, request validation, events, links and results. |
| What runs together? | [Dockerfile](../../Dockerfile), [docker-compose.yml](../../docker-compose.yml) | Image build, server command, networking, ports and persistent storage. |
| How were results measured? | [tests](../../tests/test_tools_and_guardrails.py), [eval harness](../../evals/run_evals.py), [baseline](../../evals/naive_rag_baseline.py), [model benchmark runner](../../evals/benchmark_models.py) | Assertions, scoring, latency, token costs, provider comparisons. |

## Dependency and software reference

This table covers the direct Python requirements, their main supporting libraries, and the external programs referenced by the project. You can use it to answer “what does this dependency do?” while reading the imports. [Requirements as declared](../../requirements.txt)

| Technology | What it contributes |
| --- | --- |
| Python 3.12, PowerShell, `venv`, `pip` | Runtime for project code, shell for commands, isolated package environment, dependency installer. |
| `pydantic` | Data models, runtime validation, JSON schema export, serialization. |
| `pydantic-settings` and `python-dotenv` | Settings loading and `.env` parsing support. The app defines settings using `BaseSettings`. |
| `httpx` | HTTP client library in the dependency stack. The main model and database code uses their adapters rather than importing it directly in those call sites. |
| `tenacity` | Retry logic and exponential backoff on visual extraction requests. |
| `google-genai` | Direct Gemini SDK for the visual page request. |
| `langchain-core` | Model messages, runnable interfaces, callbacks and in-process request pacing. |
| `langchain-google-genai`, `langchain-ollama` | LangChain adapters for Gemini and local Ollama model calls. |
| `langgraph` | State machine for routing, fan-out, retries, and completion. |
| `langgraph-checkpoint-postgres`, `psycopg[binary,pool]` | Persistent graph state in PostgreSQL, PostgreSQL protocol driver, and connection-pool support. |
| PostgreSQL 16 and SQLAlchemy | Relational data server and Python engines/transaction interface used in this repo. |
| `sqlparse` | Tokenization, statement splitting and formatting used as part of SQL validation. |
| Qdrant and `qdrant-client` | Dense vector server and Python client. |
| `rank-bm25` | Calculates lexical relevance over the saved tokenized corpus. |
| `sentence-transformers`, Hugging Face model tooling, PyTorch | Embedding and cross-encoder APIs, model files/tokenization stack, and numeric inference engine. |
| BGE Small English v1.5 and MiniLM cross-encoder | Model weights used for dense embeddings and reranking respectively. |
| `numpy` | Numerical arrays and operations, including evaluation means and percentiles. |
| `pymupdf` | Opens PDFs, reads page text, detects layout features and makes page pixmaps. |
| `Pillow` | Declared image library. The shown page-to-PNG workflow uses PyMuPDF directly. |
| `fastapi`, Starlette, `uvicorn`, `sse-starlette` | HTTP app framework, underlying ASGI building blocks, serving process, stream response helper. |
| HTML, CSS, JavaScript | Page structure, appearance and browser interaction. The request and SSE parser are plain JavaScript. |
| `langfuse` | Optional remote trace and generation telemetry via callbacks. |
| `ragas`, `datasets` | RAG evaluation metrics and the tabular question/answer/context/reference inputs they consume. |
| `pytest`, `pytest-asyncio` | Tests and async test support. |
| Docker Desktop, Docker and Docker Compose | Local container runtime, image and container management, orchestration of the API and data services. |
| Gemini, Ollama, Qwen2.5, llama.cpp backend | Hosted generative model family, local serving program, local model family, and inference backend referenced by the Ollama experiments. |
| `nvidia-smi`, `ollama ps`, Flash Attention, GBNF | GPU memory monitoring, serving placement inspection, attention implementation setting, and constrained decoding mechanism. |
| Chromium, SEC EDGAR, PNG and PDF | Report rendering provenance in the project notes, original filing source, and the document/image formats used in ingestion. |
| `curl`, VS Code or your editor, and standard Python modules | Ways to call a local endpoint, read/edit source, and do ordinary file I/O, JSON, logging, regex, subprocess and timing work. Editor choice is independent of the program. |

## Test yourself by teaching it back

Pick a fresh question: “What were Microsoft’s operating cash flow and revenue for FY2025, and what was its margin?” Describe a row for each input. Explain why you select `FY`, why the answer has a percentage, and what sources you would attach. Then pick a narrative question and explain what changes in the evidence path. Finally, take a hybrid question where one branch determines which document should be searched and draw the dependency in the graph. When you can make those predictions and the results match, you are learning how the system works.

[Return to the course index](README.md) · [Interview guide](../../INTERVIEW_GUIDE.md)
