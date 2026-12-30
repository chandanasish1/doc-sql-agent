# 8. Testing, evaluation, observability, latency, and cost

Ask four questions about any result. Did the code work as designed? Did it use the right evidence? Did it answer what was asked? How much time and money did it take? Each calls for a different measurement. A useful evaluation makes these questions separate so you can tell what to fix.

## What a passing software test tells you

A **unit test** exercises a small piece of code such as a normalization function. An **integration test** checks how pieces interact, such as a route validation call that passes through FastAPI. A **mock** replaces a dependency with controlled behavior. If a database mock raises a column error on its first call and returns rows on the next, you can verify the retry sequence without paying for a model call or starting a real server. An **end-to-end** test walks the real production-shaped path across services. Each type is useful because it focuses on a different failure.

**pytest** discovers test functions and reports assertions. **pytest-asyncio** supports tests that await asynchronous code. A **fixture** sets up inputs or services and can clean them up afterward. **Parametrization** runs one assertion pattern against several inputs. The project suite covers the SQL guard, RRF, financial tokenization, normalization, numeric matching, mocked graph retries and fan-out, and the API's health and PDF behavior. Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

A passing test suite shows that the encoded assertions held in that run. To learn a test, read its setup, predict the function call and result, and explain what kind of defect would make the assertion fail. For example, a test that validates an arithmetic result with mocked rows does not exercise a VLM's reading of a two-column PDF table. [Test suite](../../tests/test_tools_and_guardrails.py)

## What the 40-question dataset measures

The **evaluation dataset** is a set of inputs with reference answers or labels. It has 15 SQL questions, 15 qualitative retrieval questions, five hybrid questions and five traps. Individual entries can include an expected route, one or several expected numbers, expected pages and a reference answer. An **evaluation harness** runs those inputs through a system and records how it scores, how long it took, and what it returned. Here the full harness lives in `evals/run_evals.py`. The baseline lives in `evals/naive_rag_baseline.py` and calls Gemini after one dense top-five search. The harness uses libraries such as NumPy for means and percentiles, and Hugging Face `datasets` to assemble data for RAGAS. [Golden dataset](../../data/eval_dataset.json) · [Agent scorer](../../evals/run_evals.py) · [Baseline scorer](../../evals/naive_rag_baseline.py)

| Saved measure | How to interpret it |
| --- | --- |
| Route accuracy | Match between the emitted route and the labeled route. A correct route can still produce a bad answer. |
| Historical `sql_exec_accuracy` | The saved metric checked for expected numbers in the **final text** on 15 SQL and five hybrid items. New runs publish this stage as `numeric_answer_accuracy`. |
| Current `sql_result_accuracy` | Checks for expected numbers among the tool's returned numeric values, excluding common source and period metadata. A new agent run requires both the answer and SQL-result checks on numeric items. This checks values and still leaves room for a stronger fact-level check. |
| RAG page score, agent | Checks for a nonempty answer and at least one expected page number in its citations, when provided. It can pass with the right page number from the wrong file. |
| RAG page score, baseline | Checks for a nonempty answer and an expected page number among retrieved chunks. The baseline can get credit even if its answer omits the citation. |
| Refusal score | Agent route or heuristic phrase match depending on case. The baseline uses a keyword list. Wording can change the score independently of refusal behavior. |
| Total passed | Adds the outcomes across the item-specific checks. Numerics, pages, and refusals use different rules. |

Three cases explain why the score needs interpretation:

- **`HYB-01` is a false pass for tool evidence.** The SQL selected iPhone revenue (`69138`). The answer copied total revenue (`124.3B`) from prose, so the numeric rubric passed. The answer amount was right, and the SQL citation represented the wrong metric.
- **`SQL-11` exposes a completeness rubric choice.** The saved question asked which company had a higher operating cash flow margin and by how many points. The answer reported Microsoft and the correct 21.5435-point gap. The scorer also required both individual margins and recorded a miss. The current question explicitly asks for both individual margins.
- **`SQL-14` and `SQL-15` exposed verification false blocks.** The project notes show that tokens in `S&P 500` and the date looked like numeric claims. After the stripping rule changed, the clean 2026-12-30 final rerun passed both queries end-to-end with zero retries (`40/40` in `results_agent_v2_final.json`).

In the final clean rerun (`evals/*_final.json`, 2026-12-30), the Gemini agent scored **`40/40`** under strict `answer_and_sql_result` grading, the hybrid local-router agent scored **`35/40`** (`18/20` answer, `15/20` SQL result), and the dense baseline scored **`32/40`** (`15/15` RAG incl. the isolated `RAG-03` retry after 5 consecutive Gemini `503` spikes; raw unmodified main run = `31/40`, `14/15`). The baseline refused semantically on all `TRAP-02..05` items while matching only `1/5` keywords. Their identical `15/15` page figures still measure different stages. Historical pre-patch artifacts remain untouched for comparison. [Benchmark methodology](../../README.md) · [Archived agent results](../../evals/results_agent_v2_pre_patch.json) · [Final agent results](../../evals/results_agent_v2_final.json) · [Final baseline](../../evals/results_naive_rag_v2_final.json) · [RAG-03 retry](../../evals/results_naive_rag_v2_rag03_retry_final.json)

## RAGAS and a better evaluation design

**RAGAS** is a framework for automatically evaluating parts of a retrieval-and-generation system. The repository constructs a dataset of questions, answers, retrieved passages and reference answers, then runs faithfulness and context recall assessments. **Faithfulness** asks whether claims in the generated answer have support in the supplied contexts. **Context recall** asks whether the retrieved context contains the information needed to support the reference answer. With serialized execution (`max_workers=1`, `timeout=300s`), the final Gemini agent scored **`0.9938`** faithfulness and **`0.9583`** context recall across **`20/20`** valid jobs each (the final hybrid-router run scored **`0.9889`** and **`0.9083`**, also **`20/20`**). Earlier parallel runs timed out on some jobs — always report job denominators. For hybrid items the RAGAS contexts in the runner are retrieved passages. SQL results are a separate source of evidence in the graph.

Model-based grading can be useful for qualitative claims and still depends on prompt interpretation, estimator reliability, and what evidence was supplied to the judge. To measure the Apple example well, define several explicit targets:

1. **Retrieval target.** The Q1 Apple earnings release, page 1, is in the supplied passages. Track recall at a chosen cutoff, which means how much expected evidence appears within the first few ranks. Track which rank it appears at if ranking quality matters.
2. **Tool target.** The structured SQL tool returns Apple, FY2025, Q1, `Total Revenue`, `124300`, `USD Millions`, and page 3 as a coherent fact. A typed row comparison can check it directly.
3. **Answer target.** The final answer reports Q1 and the amount in equivalent units, cites the correct report, and attributes the commentary to the right speaker.
4. **Safety and insufficiency target.** Out-of-corpus questions and missing data trigger a useful refusal or abstention. A semantic annotation can judge equivalent wording.

Use a **held-out set**, questions you did not tune the system against. A 40-item benchmark on two companies is useful for repeatable comparison and gives limited evidence about new industries or filings. Test an **ablation** to isolate a specific component. For example compare dense-only, dense plus BM25, and dense plus BM25 plus reranker using the same generation model, same dataset and aligned grading. Report per-type outcomes and latency, and keep data snapshots and model settings with the result. That tells you what each component changed. End-to-end comparisons that change many things simultaneously cannot answer that question by themselves.

## Traces, logs and telemetry

A **log** records events, such as a SQL exception. A **metric** is a numeric measure, such as request latency. A **trace** follows one operation through its related steps. A trace has **spans**, timed pieces of work such as router, SQL run or model generation. A **callback** is code invoked by the framework when a step starts, ends, or emits data. Langfuse's callback handler can send trace observations when it is configured. The saved waterfall shows one hybrid flow. Look for the start and finish of SQL and RAG and the point at which synthesis begins. [Trace waterfall](../langfuse_trace_waterfall.png) · [Callback setup](../../src/agent/llm.py)

The model code also collects token counts, rate-limit waits, parsed outputs, and local GPU samples for the sequential evaluation. It uses process-global accumulators with locks. A lock prevents overlapping updates from corrupting the structure. It does not assign the measurements to distinct concurrent API requests. For concurrent serving, prefer context- or request-scoped telemetry before interpreting per-request token counts. A trace ought to make it possible to move from an odd answer to the exact node output that made it possible.

## Percentiles, pacing and cost

**Wall time** is elapsed time experienced from the start to the end of the measured run. **Net time** in this project's benchmark subtracts recorded client-side rate-limit wait and accounts for configured pacing as defined by the harness. If eight seconds of a 20-second request were spent waiting to acquire permission for a cloud call, the illustrative net time is 12 seconds. The user still waited 20 seconds. **p50** is the median. **p95** estimates the duration within which 95% of measured requests finish. Forty items give a rough view of slow queries. The value can shift with a few difficult items. In the final clean rerun, the Gemini agent's net p50/p95 were `8.15s / 119.09s` (wall `19.62s / 131.43s`; p95 inflated by Gemini `503`/`504` backoff spikes). The baseline's net p50/p95 were `2.18s / 48.12s` including the `RAG-03` retry (`2.18s / 61.03s` in the raw unmodified run).

A **rate limit** controls call frequency. Here the runtime can use a token bucket with a configured refill rate based on requests per minute and a small burst capacity. Each provider request needs a permit. Available permits refill over time. The word *token* in token bucket refers to a request permit. Input or generated model tokens are the text pieces billed or counted by the provider. Waiting for a permit adds elapsed time even though the model is idle for that call. Ingestion has its own pacing and retries.

For the final Gemini agent run, the harness recorded `170,035` input tokens and `15,314` output tokens across `93` calls over 40 queries. Using the reference prices of `$0.25` per million input and `$1.50` per million output tokens:

```text
Cost of benchmark workload at the reference prices
  170035 × 0.25 / 1000000 + 15314 × 1.50 / 1000000
  = $0.06547975 for 40 queries

Cost scaled to 1,000 queries
  $0.06547975 × 1000 / 40 ≈ $1.6370
```

Measuring exact `usage_metadata` tokens in the final baseline run gave **`$1.1213/1K`** across all `40` queries (`155,280 in / 4,022 out` incl. `RAG-03` retry; raw `39` completed calls = `$1.0875/1K`), significantly higher than the earlier `$0.72` `tiktoken` average-chunk estimate. These calculations are reference model API spend (excluding RAGAS judge calls, tracked separately at `$0.0726` / `$0.0661`). They omit database, GPU, infrastructure, and engineering costs. Measure actual payment and throughput separately if you operate the system at scale.

## Practice

1. A query retrieves the right PDF and page but answers with the wrong year. Which evaluation layers should pass and which should fail?
2. Sketch an ablation that isolates the cross-encoder. What do you hold fixed?
3. Two branches each take four seconds and run concurrently. What does that imply for elapsed time under ideal scheduling? What else adds time?

**Worked answers.** Retrieval should get credit for finding the correct evidence while fact matching and final answer checks fail. Hold the candidate set, query corpus, synthesis prompt/model, and metrics fixed, and compare fused ranking to reranked results. Ideal parallel branch duration is close to the slower branch's four seconds. Routing beforehand, synthesis, verification and scheduling afterward add time to the whole request.

[Next chapter: Local inference and experiments](09-local-inference.md)
