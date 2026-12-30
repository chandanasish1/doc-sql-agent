# 7. The browser, HTTP, FastAPI, streaming, and Docker

The workflow could run from a Python script. A server lets someone use it from the browser. This chapter follows what happens between a button click and the Python graph, then explains how the server finds its databases and models.

## URL, server, API, and HTTP

A **server** is a process that answers requests. The browser is a **client**. They use a protocol, a convention that defines how to exchange requests and responses. Here that protocol is HTTP. A URL like `http://localhost:8000/health` contains `http` as the protocol, `localhost` as the host, `8000` as the port, and `/health` as the path. `localhost` refers to the machine or container where the request originates. A **port** is a numbered endpoint used to distinguish services at a host.

An **API** defines which operations the service exposes and how to call them. In this app, `GET /health` reads a status report. `POST /query` sends a JSON question and receives a JSON answer. A request can contain headers, such as `Content-Type: application/json`, to describe the body. A status code describes the response outcome. In a typical request, `200` means success, `404` means the resource was absent, `422` appears for invalid input data, and `500` indicates an unexpected server-side failure. An HTTP success can carry an application-level abstention because the server handled the request correctly and determined it could not verify an answer.

| Path | Purpose |
| --- | --- |
| `GET /` | Serves the web page. |
| `GET /health` | Returns connectivity and data artifact checks. |
| `GET /docs` | Serves interactive documentation from FastAPI's OpenAPI schema. |
| `POST /query` | Runs the graph and sends one structured response after completion. |
| `POST /query/stream` | Streams progress events and sends a final structured response. |
| `GET /pdf/{filename}` | Serves a PDF from the project's source document folder. |

## The browser code

HTML defines elements such as the question field, button, provider selector, and answer area. CSS controls how those elements look. JavaScript reads the input, sends the network request, and changes the **DOM**, the browser's in-memory representation of the page. This app ships one HTML file with CSS and JavaScript included. A click calls `runQuery()`. It calls `fetch('/query/stream', ...)`, sends JSON with the question, provider, and thread ID, and updates visible elements as events arrive. The provider selector accepts Gemini and Ollama. The `hybrid_router` mode is available through runtime configuration or the evaluation CLI. The API's per-request provider enum covers Gemini and Ollama.

Follow the value `thread_id`. The browser holds it for a session, sends it with later questions, and FastAPI provides it to LangGraph's checkpoint configuration. That is why the backend can retrieve prior state for a follow-up. A PDF citation enters the UI as a `pdf_url`, often ending at `#page=3`. The server receives the PDF path request. The fragment is interpreted by the browser's viewer to open the page. The UI can show the generated SQL as text, which helps you audit a result like `HYB-01`. [Browser source](../../src/api/static/index.html) · [Request models](../../src/api/schemas.py)

## The server code and async

**FastAPI** is a Python framework that maps HTTP requests to functions. `@app.post("/query")` registers a route. A request with missing or invalid fields can fail validation before the node graph runs. Pydantic describes `QueryRequest` and `QueryResponse`. **Starlette** provides underlying web functionality and streaming/middleware building blocks. **Uvicorn** is the server process that listens on a port and translates HTTP input to **ASGI**, a Python interface for asynchronous web apps. The line `src.api.main:app` means import the module and start serving the `app` object.

An asynchronous function can yield control while waiting on I/O, which is work such as network reads. `async def query_endpoint(...)` awaits the compiled graph's asynchronous invocation. The startup **lifespan** code initializes network resources for use across requests and closes the checkpoint pool during shutdown. Async improves how the server handles waiting. A long model inference or CPU-heavy step still takes compute time. Some graph nodes use synchronous functions or clients, so effective concurrency depends on how those calls run and on shared resource limits.

**CORS** refers to browser rules that control whether a page from one origin may access a response from another. The application sets permissive CORS settings for the demo. CORS rules do not establish who a caller is. Real multi-user serving needs its own authentication and permission boundaries. The PDF endpoint resolves the requested file and checks it is an existing `.pdf` within the configured folder. [Application and startup](../../src/api/main.py)

## Server-Sent Events, step by step

If `/query` takes ten seconds, the browser normally waits ten seconds for the JSON result. `/query/stream` keeps the response open and sends events as work progresses. **Server-Sent Events** are a server-to-client event format carried over an HTTP response. The browser can display a progress timeline while waiting. `sse-starlette` wraps the server's event generator in an SSE response.

An event can look like this while the response is open:

```text
event: node_complete
data: {"node":"router","route":"hybrid"}

event: node_complete
data: {"node":"rag_agent","chunks_retrieved":5}

```

A read from the network can stop anywhere in an event, so the JavaScript buffers bytes, decodes text, splits complete event blocks, and keeps the incomplete tail for the next read. This app uses `fetch` and manually reads the response stream because the request sends JSON with `POST`. The server maps graph lifecycle events to `status`, `node_complete`, `final`, and error events. It also has logic for forwarding synthesizer `token` events when emitted, while the UI code handles the final answer and progress timeline. The verified answer users see comes from the `final` event. This is how you distinguish progressive status from independently displaying draft tokens. A WebSocket can support ongoing two-way messaging on one connection. The current request needs one question sent up and a sequence of updates sent back. [Streaming endpoint](../../src/api/main.py) · [Event parser](../../src/api/static/index.html)

## Docker and how the services find each other

A **Dockerfile** is the recipe for an image. An **image** contains the application and runtime filesystem layers. A **container** is a running instance of an image. Docker lets the app run with the defined Python environment on a Linux container even when you control it from Windows. Docker Desktop provides a desktop environment for running those containers. The project's Dockerfile uses two stages. The builder installs Python dependencies and CPU PyTorch into a virtual environment. The runtime stage copies that environment and application files and runs the server as an ordinary `appuser`. This avoids shipping the builder's whole compiler environment in the final image.

**Compose** defines the cooperating services and their settings. In this repo it runs three containers. The API listens on the host's port 8000 by default, PostgreSQL uses 5432, and Qdrant exposes HTTP on 6333 plus 6334 for gRPC. The Python Qdrant code connects using its configured URL. The API container uses `postgres` and `qdrant` as hostnames on the Compose network. From a host Python process, `localhost` and the published ports reach those same services. The API targets host Ollama via `host.docker.internal:11434`. Ollama runs separately from the three defined Compose services. Cloud Gemini is reached over the network using credentials from settings.

```text
Windows browser → localhost:8000 → API container
  API container → postgres:5432 → Postgres container and its volume
  API container → qdrant:6333  → Qdrant container and its volume
  API container → host.docker.internal:11434 → host Ollama, when selected
  API container → Gemini service, when selected
```

A named **volume** preserves data independent of one container instance. PostgreSQL and Qdrant each have a named volume. A **bind mount** exposes a path from the host. The API mounts `./data` as `/app/data`, so its PDFs, page manifest, extraction cache and BM25 file are available from the host directory. The `hf_cache` volume holds model cache data in the API container. Host and container can see different data if you run from different Compose projects or point settings at a different instance. Using a context where you know which store you are inspecting prevents confusing “the code runs” with “the intended corpus is loaded.” [Compose services](../../docker-compose.yml) · [Image recipe](../../Dockerfile)

## Work out the failure from the observed symptom

| Symptom | What to check first |
| --- | --- |
| Browser cannot connect | API process/container is up and port 8000 is mapped. |
| HTTP response begins and reports an error event | The request reached the API. Inspect which graph node was last to complete. |
| API starts but SQL has zero rows | Connection is working. Check the database instance, ingestion and expected row counts. |
| Qdrant is reachable but search is empty | Check collection name, points count, filters, and model selection. |
| Follow-up forgets earlier context | Check thread ID, saver initialization, provider selection, and server restart. |
| App displays `ok` but a query fails | `/health` checks service connectivity and artifacts such as BM25 file presence. A working inference provider and answer quality require their own checks. |

## Practice

Explain the journey of `{"query":"What was Apple's Q1 FY2025 revenue?"}` from browser to the SQL branch and back. Include an HTTP path, route function, schema, graph, service connection, and browser display. Then explain why an API started inside Docker uses `postgres` where a script on Windows might use `localhost`.

**Worked answer.** JavaScript sends a JSON body to `/query/stream`. Uvicorn hands it to FastAPI. `QueryRequest` validates the body. FastAPI calls the graph with a thread ID and streams node events. The SQL node sends validated SQL to Postgres via the read-only engine. The final graph answer becomes `QueryResponse`, and the stream handler writes it into the answer area. `postgres` is a Compose service name visible inside the container network. `localhost` on Windows refers to the host and reaches the container only through a published port.

[Next chapter: Testing and evaluation](08-testing-and-evaluation.md)
