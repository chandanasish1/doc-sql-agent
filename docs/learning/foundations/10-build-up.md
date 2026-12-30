# 10. Put the ideas together

Try explaining this project without any product names first. A program turns PDFs into financial facts and searchable passages. A user asks a question. One part decides which kind of evidence is needed. Another part calculates or retrieves it. A writer uses the provided evidence to answer. A last check decides whether the answer has enough support. Once you understand those jobs, adding PostgreSQL, Qdrant and LangGraph to the explanation is a matter of naming which software does which job.

## A complete walk from source to answer

### Before the request

1. PyMuPDF reads the available text from a PDF page and can turn the page into an image. The text and image retain different kinds of information. The ingestion code knows the filename and page number.
2. Gemini receives a page image and instructions and proposes facts. Pydantic checks their structure. Python normalizes period labels, metric names, amounts and units as implemented by the ingestion code. The project saves these as JSON and loads company, segment and chart records into PostgreSQL.
3. The page text is split into chunks and tagged with identifying fields. BM25 uses lexical terms. BGE creates vectors. Qdrant stores the vectors and relevant metadata. The system now has a searchable representation of the report and a separate set of numerical facts.

### When the user asks

1. The browser sends a question to FastAPI. The graph receives the question and a thread ID. An initial check can refuse some requests. The router chooses the kind of work and can turn a follow-up into a standalone question.
2. For a hybrid question about the highest revenue quarter plus management's comments, the workflow runs the SQL and RAG branches. The SQL generator uses the database schema and actual labels as context. PostgreSQL runs the validated SQL. In the other branch, retrieval looks for passages that match the question, combines two rankings, and uses a cross-encoder to refine the shortlist.
3. The answer model receives the resulting evidence. It drafts a response with citations. The verifier tries to check numeric support and abstains when its rules cannot verify a result. FastAPI sends the final response and citation links to the browser. The user can inspect the reports.

## Read the information passed between components

This table gives you a way to reason through the thing you cannot see in a demo. At each boundary, ask whether the receiving part got what it needs to do its job.

| Component | Input it can use | Output you would inspect | Failure to recognize |
| --- | --- | --- | --- |
| PDF processor | Page representation | Extracted words, PNG, metadata | Text layer omits a chart point or its columns lose alignment. |
| Vision extraction | Page image and instructions | Proposed records | Model copies the comparison year or wrong metric. |
| Normalization and load | Raw amount and unit with period/source | Queryable row | Unit conversion changes meaning or a duplicate sneaks in. |
| Router | Question and history | Route, standalone question, filters | Misreads “that quarter” and passes the wrong period. |
| SQL tool | Candidate query | Returned rows and source fields | SQL is valid but visits `segment_revenue` for company-wide revenue. |
| Retriever | Question, filters, indexed chunks | Ranked passage texts and metadata | Ranks a similar Q4 quote ahead of the required Q1 quote. |
| Synthesizer | Question and evidence | Draft claims and citations | Selects a plausible detail from the wrong piece of evidence. |
| Verifier | Draft and available evidence | Accepted or abstained result | Matches the same number under a different metric. |
| API and browser | Final response and event data | Displayed answer, status, PDF links | Shows a status timeline while final response parsing fails. |

The project’s real Q1 failure is instructive because the final answer contains the correct amount. It is entirely possible to start debugging at the wrong end if you look only at the answer. The record-level check reveals the mix-up immediately. The [offline capstone](../10-capstone-and-reference.md) gives you runnable Python and simple SQL to recreate this without provider calls. You will see Q1 `124300` from the company table and Q1 `69138` from the segment table. Both have the same page provenance. The metric is the distinguishing information.

## How would you build a smaller version yourself?

**Build 1 · Facts and a function.** Write four dictionaries yourself. Each holds company, quarter, metric, value and unit. Write a function that filters total revenue and returns the greatest eligible number with its quarter. Add an FY row and an iPhone row and prove they don't alter the result. At this stage, your only technologies are Python and its ordinary data structures. You learn types, predicates, identity, and the difference between amount and meaning.

**Build 2 · Storage and queries.** Save the rows to JSON so they survive the process. Next load them into a small database. Make the same comparison in SQL. Inspect what happens with a missing quarter and two copies of the same period. You learn file representation, query semantics, keys and persistence. SQLite is enough to practice these ideas locally. PostgreSQL gives the real app a dedicated database service and permissions model.

**Build 3 · Search and provenance.** Store three or four short text passages with document names and page numbers. Write a basic word-match search. Inspect which passages it returns for wording that uses a synonym. Now you have a concrete reason for trying vector search. Compare whether search found the useful passage before adding a model to write an answer.

**Build 4 · Put a model at one boundary.** Give the model one real row and one passage and ask it for a cited answer. Check the answer manually. Try asking about a number not in the evidence. Compare the return value with and without a structured output schema. You learn the distinction between data availability, response structure, and faithful generation.

**Build 5 · Route and serve.** Start a small API with one route and a known question. Add SQL-only and search-only paths, then combine them deliberately. Decide whether they can run together or whether one needs the other's result. Add an input check, failure handling, and a test for the wrong metric. Only then add progress events, tracing, and a shared checkpoint store if those features solve a problem you have observed.

Each build has something you can verify by hand before adding complexity. This lets you recognize what the technology is doing when you later read code that uses FastAPI, LangGraph, SQLAlchemy or Qdrant to implement the same jobs on a larger scale.

## Test your understanding without a script

Pick an unfamiliar question, such as “How did Microsoft's FY2025 operating cash flow margin compare to Apple's, and what did Microsoft say about cloud demand?” Explain the following in order:

1. What should you calculate, with what two inputs and units for each company?
2. Why should it use `FY` rather than Q4 alone? How will you carry the sources of both inputs?
3. What part of the question requires prose? Which passages should search exclude?
4. What would a correct-looking but wrong answer look like? How could you test for that failure at the stage that caused it?

**One worked approach.** Compute operating cash flow divided by total revenue for each company's full fiscal year, then compare the resulting percentages in percentage points. Keep records for the flows and revenue separately so the calculation can be audited. Search Microsoft's reports for the commentary about cloud demand; the question would benefit from a period clarification if a particular quarter's commentary is expected. A wrong answer could use quarterly cash flow with full-year revenue, give a percentage while calling it percentage points, or cite Apple commentary for Microsoft's demand. Match structured facts and narrative claims to their actual units and sources before writing the final response.

When the reasoning is comfortable, read the function or service performing the corresponding task. You should be able to predict at least one input, output and failure mode before opening it. That is a better measure of foundational understanding than reciting a list of libraries.

[Foundations course index](README.md) · [Implementation handbook](../README.md) · [Source and dependency map](../10-capstone-and-reference.md)
