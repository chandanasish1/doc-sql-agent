# 6. LangGraph, tools, state, and grounding

Imagine writing the application as a script that always does the same thing: call a model, search five passages, and answer. That is close to the dense baseline. As soon as you want to answer a pure numerical question, look up multiple sources in parallel, and retry a failed database statement, it becomes helpful to make the workflow and its choices explicit.

## Read the graph as a map of decisions

A **node** in this graph is a callable that receives state and gives back a dictionary of updates. An **edge** connects a completed step to the next one. A **conditional edge** chooses which step to run from state. **State** is the workflow's working record. LangGraph knows which keys are expected because the code defines `AgentState`. In `build_graph`, Python functions close over settings, providers and a retriever. The final graph is compiled, which prepares it to run with its nodes, edges, state rules and checkpoint mechanism.

```text
START → input_guardrail
         ├─ blocked → refuse → END
         └─ allowed → router
                      ├─ refuse → refuse → END
                      ├─ sql_only → SQL subgraph ──────────┐
                      ├─ rag_only → RAG agent ─────────────┼→ synthesizer → verifier → END
                      └─ hybrid → SQL subgraph and RAG ────┘
```

This is called an **agentic workflow** because model outputs affect tool choice, query formation, and correction. The workflow programmer fixes the routes, permissions, limits and steps. A *tool* here is a capability exposed through code, such as executing validated SQL or searching the retrieval indexes. The model can formulate a request for that capability. Python executes it. The project does not require unrestricted tool control to be agentic.

| Node | It reads | It produces |
| --- | --- | --- |
| Input guardrail | The current `query` | Allow/deny decision and a reason. |
| Router | Current question and recent history | Route, rewritten question, company/year/quarter hints. |
| SQL branch | Rewritten question, live database context, previous failure when present | SQL string, raw and formatted rows, error, SQL citations, attempt count. |
| RAG branch | Rewritten question and selected metadata filters | Ranked source chunks. |
| Synthesizer | Question and both available kinds of evidence | Draft answer, citations, confidence and insufficiency signal. |
| Grounding verifier | Draft, evidence and insufficiency flag | Verified or abstained final response, timings and updated conversation history. |

[Graph implementation](../../src/agent/graph.py) · [State and structured responses](../../src/agent/state.py)

## Walk through one request by looking at state

1. The API starts with a dictionary such as `{"query": "Which quarter ...?", "thread_id": "thread-example"}`. The graph configuration also carries the thread ID used for checkpoint lookup. The `query` is the user's input for this turn.
2. Input checks apply simple deterministic patterns first. If enabled, a model classifier checks scope after those rules. That classifier can fail and the code falls back to the rule decision. The API typically enables the extra classifier. The benchmark harness defaults to deterministic checks at this stage and still uses its model router. A refusal tells the user the system could not grant the request within its scope. An abstention means the evidence was inadequate for a verified response.
3. The router sees recent user and assistant messages to interpret follow-ups. Consider “How about Microsoft?” after “What was Apple’s FY2025 Q1 total revenue?” The router can rewrite it as “What was Microsoft’s FY2025 Q1 total revenue?” If it carries over the wrong period, both evidence branches can answer the wrong question consistently. If the model fails to return the expected router object, the code has a hybrid fallback. The router also resets several evidence keys so a new normal query starts with fresh tool results.
4. For hybrid, SQL and retrieval get the resolved question. The SQL branch gets real table definitions and values, asks the model for a candidate, validates it, executes it, and packages up the evidence. The retrieval branch uses the router's metadata hints and returns passages. SQL generation has to choose the necessary filters from the question and schema. The retrieval hints are not themselves applied by the SQL tool.
5. The synthesizer adds important results from both branches to its prompt. It can flag insufficiency. In the absence of any usable SQL or retrieved text, the graph can abstain directly. The final verifier inspects the draft and evidence, then returns the selected final answer and appends an exchange to the history.

Notice that this project usually retrieves immediately on the rewritten question. It doesn't have an explicit edge that takes the winning quarter from SQL and then filters retrieval by that quarter. If you ask for the best period's commentary, a different design can first resolve the winning period then retrieve within it. That can improve evidence scope at the cost of extra sequential dependency. For a broad query asking two independent questions, parallel execution can still make sense.

## Retry loops, parallelism, and the timing reducer

A **retry** repeats work after a recoverable failure. Here the SQL subgraph has a conditional loop. If model generation or validation or execution fails, the branch records `sql_error` and increments the count. The next generation call can receive the earlier SQL and error as feedback. The default threshold of three bounds the number of failed attempts, including the first attempt. A schema-introspection failure exits early at the cap. A successful query that returns zero rows or the wrong financial facts does not automatically trigger this loop. This is why a reliability metric such as number of execution errors is distinct from semantic accuracy.

Both SQL and RAG write `node_timings_ms`. Suppose one produces `{"sql_agent": 720}` and the other `{"rag_agent": 380}` during the same step. There is no sensible single value to overwrite that field with. A **reducer** merges updates, giving a dictionary with both keys. For other fields, each branch returns the keys it owns. The SQL retry loop is packaged in a separate subgraph, so the parent graph sees the SQL branch complete after the loop finishes. This keeps synthesis from seeing premature SQL state during a parallel run. Timings for repeated nodes can reflect the most recent record for a key rather than the sum of all attempts. Look at wall time and traces for total contribution. [Reducer](../../src/agent/state.py) · [SQL retry and graph wiring](../../src/agent/graph.py)

## What is remembered and where?

A **checkpoint** records state associated with a thread, so calls can resume or use prior history. The API tries to initialize `AsyncPostgresSaver` with a psycopg connection pool. If startup cannot establish the checkpoint service, the graph falls back to a `MemorySaver` for its compiled graph. A process restart can clear that fallback memory. The app compiles and caches graphs by provider. Actual response behavior also depends on API authorization and which thread ID is supplied. A caller-chosen thread ID is an identifier. An authenticated system would separately verify who may access that thread.

There are two very different sorts of stored data here. Financial facts and chart values are ingested into the data schema. Checkpoints store runtime state and history. RAG passages do not need to live in conversion memory. The router sees the last six messages and truncates message text to 300 characters as coded. The final verifier keeps the last twelve messages in its history update. This is short rolling context. A very long conversation can lose detail, and a wrong past answer can influence how a follow-up gets rewritten. [Checkpoint startup](../../src/api/main.py) · [History handling](../../src/agent/graph.py)

## Citations, confidence, and the grounding check

**Evidence** is the data actually available to support the answer. **Provenance** links evidence back to its origin. **Citation** is the link or label shown to a reader. **Grounding** is the relationship between the claim and what the cited evidence actually supports. Each can fail separately. A PDF can open correctly and still have nothing to do with the claim beside it.

The synthesizer emits an answer, citations, a confidence value, and an insufficient-data flag. The SQL branch also extracts citations from scalar `page_num` and `source_doc` columns in returned rows and the synthesizer merges them in. Aggregate arrays and arbitrary output aliases can make this incomplete. The numeric verifier gathers values from formatted SQL results and retrieved text. It extracts candidate numbers from the answer, strips dates and certain names, converts among possible scales, and looks for signed matches within tolerance. It accepts a relative tolerance of 1.5% with an absolute floor of 0.05. This can catch a completely unsupported figure, and it can still accept an incorrect unit, period, or relationship when a similar figure appears elsewhere in the evidence.

Try this reasoning exercise. A report says FY2025 Q1 total revenue was $124.3 billion and another row says a completely different metric was $95.4 billion. The answer claims Q1 total revenue was $95.4 billion. The verifier can find `95.4` in its pool. For a human-quality verification, compare the full fact `(company, fiscal period, metric, value, unit, source)` and enforce the relationship in the original table. For prose, check that the cited passage actually supports the statement rather than just mentioning the company or a similar topic.

On an answer without detected numeric claims, available evidence can be enough to mark the result grounded. Confidence comes from the model on grounded answers and is not a calibrated probability of correctness. Calibration would require comparing confidence values to actual success rates on held-out items. A refusal uses its own status conventions, so `is_grounded=true` in a refusal does not imply a financial fact was independently verified. [Numeric verifier](../../src/agent/guardrails.py) · [Synthesis and final-response logic](../../src/agent/graph.py)

## Practice by tracing a bad answer

Imagine the system answers a question about Apple's best quarter with the Q1 amount but cites a Q4 passage. Trace the possible failures in order. What state would you inspect if the router selected Q4? If the router selected no quarter? If RAG retrieved the right chunk and the model cited a different one? How would you test each stage separately?

**Worked answer.** Inspect `resolved_query` and `query_filters` for route errors, inspect `sql_rows` for the selected winner and whether SQL used the company-wide metric, then inspect the retrieved chunk metadata before synthesis. If the correct evidence was present, inspect `citations` and the final text. A regression can require the right metric row, Q1 passage from the expected PDF, and the narrative attributed to the correct speaker. A test that only looks for the number in the final answer permits the observed `HYB-01` failure.

[Next chapter: The browser, API and Docker](07-api-and-deployment.md)
