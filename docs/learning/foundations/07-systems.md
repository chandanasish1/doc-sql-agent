# 7. How many parts become one system

You now know how an individual part can accept input and return a result. To make the project work, you have to connect parts that may run at different times, in different processes, or on different machines. A **system** is those cooperating parts plus the rules for how they communicate and recover when something fails.

## Start with two programs on the same computer

Program A has a question written as text. Program B knows how to answer questions. If they are ordinary functions in the same Python process, A can call B and pass a Python string. A browser and a Python server are separate processes, possibly on separate machines. The browser needs to send data across a communication channel. Both ends need an agreement on how it will be represented and what it means.

That agreement is an **API**, or application programming interface. In this project, the web API says “send a `POST` request to `/query` with a JSON body containing a question and receive a JSON response containing the answer and citations.” **HTTP** is the protocol used to package and transfer that request and response. A **protocol** specifies the rules of the conversation. A request has a method, path, headers and optional body. Here `POST` is the method, `/query` is the path, a header can say the body is JSON, and the body contains the actual question.

```json
{"query": "What was Apple's total revenue in FY2025 Q1?"}
```

On the server, the text is decoded into a request object. Pydantic can check the required `query` field. FastAPI maps this request to a Python route function. Uvicorn is the process that listens for HTTP requests and interfaces with the Python web app. The browser does not execute the SQL itself. It displays the server's response and lets you open cited documents. These responsibilities matter when something fails. A malformed JSON request can fail before a model ever sees it. A bad database query can fail after the API has accepted the question.

### Host, port, and path are three different choices

In `http://localhost:8000/health`, `localhost` names the current machine from the caller's viewpoint. `8000` identifies the endpoint inside the host. `/health` names an operation of that service. One computer can run many processes that listen on different ports. The API is one server, PostgreSQL is another and Qdrant is another. The Python app is a server to the browser and a client to the databases and model services. “Client” and “server” describe roles in one relationship.

## Why it works · Workflow is control flow with shared state

Suppose your Python script always calls the same functions in order. You can read from top to bottom. This project needs branching. A number request uses SQL, a prose request needs retrieval, a combined one needs both, and an unsupported one can be refused. A **graph** describes tasks as nodes and allowed paths as edges. **LangGraph** runs this map. The model can help decide an edge by returning a route. The allowed routes and what each route does are written into the workflow.

```text
Question → check scope → choose route
                             ├─ number    → SQL ──────────┐
                             ├─ narrative → search ───────┼→ draft → verify → answer
                             └─ both      → SQL + search ─┘
```

**State** is the current working record. The browser starts it with a question and identifier. The router adds a route and a rewritten question. The SQL branch adds rows and maybe a failure reason. The search branch adds passages. The answer step reads whatever applies. The difference between the code and the state is the difference between a blank form and the details filled in for this particular user question. The code says which nodes can run. The state contains the actual values those nodes are working on.

A **checkpoint** stores working state so a later invocation can continue a thread. The API can store checkpoints in PostgreSQL, with an in-memory fallback in the implementation. The **thread ID** lets it look up exchanges belonging to the same conversation. A follow-up such as “What about Microsoft?” depends on the prior request being known. The router can use some of that history to produce a standalone question. That is persistence and context assembly. The language model does not need to update its weights to respond to a follow-up.

### Parallel work, sequencing, and joins

If you independently need a total and a narrative that are already scoped to the same quarter, tasks can run side by side. If SQL takes two seconds and search four seconds, their ideal combined elapsed time is about four seconds rather than six. Actual scheduling and shared compute change that. The point is that elapsed time follows dependencies. An independent step can overlap. A dependent step has to wait.

For “what did Cook say in the winning quarter?”, there is a good reason to run SQL first: it tells you which quarter to search. The current project runs its SQL and RAG branches in parallel on the rewritten question. It can work if search finds the right passage anyway. Passing the actual winning quarter to search would enforce the intended dependency. This is a design choice you can argue about using both correctness and time.

When two tasks finish independently, their outputs must be combined. In a LangGraph state dictionary both code branches write timing information. If one tries to replace the whole timings dictionary, the other branch's entries could conflict. A **reducer** states how to merge updates. Here it keeps the SQL and RAG timing entries together. A retry loop lives within the SQL branch so the outer workflow sees its final result after the attempts complete.

## Waiting, streaming, and feedback

A function may wait for network I/O, input or a disk file. **Async** programming lets one task give the computer a chance to work on other ready tasks while it waits. An `await` is a point where that can happen. This is distinct from making a heavy model calculation itself faster. It helps the server manage waiting and respond to several clients while work is underway.

For a normal answer endpoint the server can wait until everything is done, then send one response. **Server-Sent Events**, or SSE, keep the HTTP response open and send named messages during the work. The project's browser code can display “router completed” and “search completed” before the final answer arrives. It is like receiving progress updates instead of staring at a blank page while the same work happens. The final answer should still come from the verified result; progress is evidence of where the process is, not evidence of the financial claim.

## Docker · package and connect the processes

A Docker **image** contains a filesystem and the instructions for starting the program. A **container** is a running instance of an image with its own process environment and network view. **Docker Compose** starts the API, PostgreSQL, and Qdrant services and arranges their network names and storage. Each container has its own idea of `localhost`. The API container uses a service name such as `postgres` to reach the database container. The Windows browser uses a published host port to reach the API.

If a container stops, data placed only in the wrong temporary location can vanish when the container is replaced. A **volume** is storage attached separately from that container instance. The project uses database volumes and puts the host's shared project data folder into the API container with a bind mount. This is why a PDF can live on disk while the connected server changes, and why pointing to a new PostgreSQL volume can give you an empty database even with unchanged Python source. [Web, network and Docker implementation](../07-api-and-deployment.md)

## Check your understanding

Suppose the homepage opens, but the app cannot retrieve any Qdrant passages. Which communication link have you seen working? Can you infer that the dense index is populated? What would you inspect next?

**Check.** The browser reached the API server and received the webpage. That result tells you little about the API-to-Qdrant connection or its data. Inspect the configured Qdrant host, collection, point count, model and filters. Checking separate links is more informative than saying “the server works” or “the app is broken.”

[Next lesson · How to know the system works](08-reliability.md)
