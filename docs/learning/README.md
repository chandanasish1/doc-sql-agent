# Learn the financial-report agent from scratch

This is a course built around the project on your computer. You can start with no Python, databases, web development, finance, or machine learning. The goal is to become able to read the code, predict what it will do, and investigate when it behaves differently. Keep the [interview guide](../../INTERVIEW_GUIDE.md) for a later recap.

**Begin with the [foundations course](foundations/README.md).** It teaches the underlying ideas slowly, from basic programming and data to database theory, model learning, and system design. Use the chapters below as implementation references alongside it.

## Where to start

Picture a person working with a spreadsheet and a stack of earnings releases. Someone asks which quarter Apple made the most revenue in and what its CEO said about the results. The person sorts four spreadsheet rows, opens the right earnings release, reads a paragraph, and gives the reader the page references. The project automates that sequence. The difficulty lies in giving the computer the same understanding of which four rows count and which paragraph supports the answer.

Throughout the course, follow two facts about the same report. **124,300** is the amount in millions of dollars on the total net sales line. **69,138** is the iPhone amount in millions of dollars. Both are real numbers on page 3. A system that finds the right number but attaches it to the wrong label can sound convincing and still be wrong. When you learn a new component, ask what it does to preserve the distinction. [Apple Q1 source](../../data/raw_pdfs/AAPL_FY25_Q1_Earnings_Release.pdf)

## The route through the course

| Chapter | You will learn to |
| --- | --- |
| [1. Programs, files, Python, and data](01-python-and-data.md) | Run a program, read Python, inspect a real cache file, and explain JSON and schemas. |
| [2. Earnings reports and multimodal ingestion](02-reports-and-ingestion.md) | Read a financial table, follow PyMuPDF and Gemini vision, and explain why normalization and provenance matter. |
| [3. Databases, PostgreSQL, and SQL](03-databases-and-sql.md) | Filter, sort, aggregate and compute on project rows. Understand keys, indexes, transactions, drivers, and text-to-SQL. |
| [4. Models, tokens, and structured output](04-language-and-vision-models.md) | Explain what an LLM does, what it learns in training, what happens during inference, and how Gemini and Ollama connect to Python. |
| [5. Retrieval and RAG](05-search-and-rag.md) | Build the intuition and math for chunking, embeddings, cosine similarity, BM25, Qdrant, RRF and cross-encoder reranking. |
| [6. LangGraph, tools, and grounding](06-workflow-and-grounding.md) | Trace node inputs and outputs, memory, parallel branches, retry logic, citations, and the limits of verification. |
| [7. The browser, HTTP, API, and Docker](07-api-and-deployment.md) | Follow a click through HTML, JavaScript, FastAPI, Uvicorn, SSE, and the Compose services that make the app run. |
| [8. Testing, evaluation, and observability](08-testing-and-evaluation.md) | Read pytest, traces and benchmark artifacts, calculate cost and latency, and design graders that catch real failures. |
| [9. Local inference and experiments](09-local-inference.md) | Explain Qwen, GPUs, quantization, GBNF, prefill, decode, KV cache, and the actual cost-quality-latency results. |
| [10. End-to-end lab and dependency map](10-capstone-and-reference.md) | Reproduce the demo from cached data, diagnose the real wrong-metric bug, and locate every major tool and declared dependency. |

## Two jobs the system does

```text
PREPARE THE REPORTS
   PDF pages
     ├── see the layouts → extract financial facts → PostgreSQL
     └── read the text → build passage indexes → Qdrant and BM25

ANSWER A QUESTION
   Browser → FastAPI → LangGraph
     → choose the kind of evidence
     → query the database, search passages, or use both
     → draft, check, cite, return
```

Reading the user's question happens **online**, while the request is active. Processing the original reports happens **offline**, ahead of time. Offline preparation can still call Gemini over the network. These two jobs have different error modes. Offline, you can store the wrong amount under a plausible label. Online, you can retrieve the wrong row even when the stored amount is right.

## How to work through it

Use each chapter as a study session. Before running an example, write down what you think it will print. When the code surprises you, identify the line and the exact value that changed. Use one variable at a time when experimenting. The chapters contain practice questions and worked answers so you can check your thinking while studying alone.

The small Python labs assume you open PowerShell in the project folder. The repository already has a `.venv`, which is explained in chapter 1. Most exercises run entirely on your computer using the saved PDFs and JSON. The end-to-end lab builds a temporary SQLite database in memory from the extraction cache. You can learn the core workflow before needing Docker or an API key.

The published result files describe earlier runs. Where a result comes from a saved artifact, the chapter identifies it as historical. Where a lab uses a simplified stand-in, the chapter explains what the real project does. The last chapter links back to the owning code so you can inspect the current behavior.
