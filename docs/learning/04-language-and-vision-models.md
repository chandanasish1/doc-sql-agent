# 4. Models, tokens, and structured output

When your project asks Gemini to route a question or write SQL, a model receives input and generates output. When it asks BGE for an embedding, a different kind of output comes back: a vector used for search. Spend time distinguishing these jobs. All three components below use learned models, and their outputs solve different problems.

| Model role | Input | Output used by this project |
| --- | --- | --- |
| Generative language model | Instructions, question, schema and possibly evidence | A route, SQL string, or answer object. |
| Vision-language model | Page image plus text instructions | Structured records inferred from the page. |
| Embedding model | A passage or query as text | One vector whose distance from other vectors helps order search results. |
| Cross-encoder reranker | The query and one passage together | One relevance score for the pair. |

## Take one generation step apart

Suppose the task is to complete “The highest revenue quarter was …”. Think about several next pieces of text, such as `Q`, `the`, or `Apple`. A language model assigns each allowed next token a score based on its input so far. A **token** is a unit from a vocabulary, often part of a word, punctuation, or a sequence of digits. Exact splits depend on the tokenizer. A phrase can use several tokens and number strings need not split at intuitive boundaries. Model context limits and API usage count tokens. The project's chunker estimates them with a word-count rule of thumb, a separate operation.

1. A **tokenizer** maps pieces of text to token IDs, which are integers.
2. A model maps token IDs to internal vectors and processes the sequence with layers of computation. A simple mental picture is that each position gets a representation informed by the surrounding input it is allowed to attend to.
3. The model produces a vector of scores called **logits**, one per candidate next token.
4. A decoding rule chooses the next token. The model appends it and repeats until a stopping rule, such as an end token or maximum generation length.

So a model that emits SQL is generating symbols conditioned on your instructions, schema and example data. It does not have the database engine's internal semantics built into the execution of that string. PostgreSQL is the component that executes the SQL. Turning a question into fluent SQL and executing a correct calculation are separate stages you can inspect.

## Training, inference, and why RAG helps

**Parameters** are numbers learned during training. At a high level, training presents examples, scores errors, and changes the parameters to improve performance under the training objective. Next-token prediction is a common core objective for language models. Post-training can make a model better at following instructions and producing particular styles of answers. Exact provider training recipes can differ.

**Inference** uses the learned parameters to process fresh inputs and produce an output. This project uses pretrained models for inference. It does not train a new model on the nine PDFs. Adding a filing to the corpus adds stored facts and passage vectors. It lets the system supply new evidence at inference time. **Fine-tuning** would update model parameters on examples, which is a different mechanism and can serve different goals. For this system, retrieval makes the update traceable to a document, even though retrieval and the answer can still be wrong.

This also explains a **hallucination**. Generating the string that best fits a pattern does not automatically make the string true. A model may know that earnings reports often talk about services growth and confidently insert it into an answer about the wrong quarter. Providing evidence, imposing a schema, and checking output each reduce different failure modes. None of these steps is a replacement for validating the source facts.

## Attention at the level you need for this project

The strongest beginner intuition is that word meaning depends on the other words. In “Apple's revenue increased,” the surrounding words suggest a company. In “the apple fell from the tree,” they suggest a fruit. Transformer layers build context-sensitive representations using **attention**. Each position produces a query, a key, and a value representation. The query measures how much to use each accessible key. Attention combines the corresponding values according to those scores. Position information helps the model distinguish order. Several layers apply this together with additional learned transformations.

For autoregressive generation, a generated token can use earlier tokens and the given prompt. In a common decoder model, the keys and values for earlier positions can be saved and reused when generating the next token. That's the **KV cache** you'll see in chapter 9. Here “query” means an internal attention vector. Elsewhere in this project, a query can mean a user's question, a PostgreSQL statement, or Qdrant search. The meanings come from the component using the word.

If the prompt doubles in length, the model has more input to process. A larger context window allows more input, while model calls can still be expensive. Adding unnecessary passages can consume that budget and bury a decisive sentence among distractions. The project retrieves a small evidence set and truncates some inputs. The best input is one that covers the needed evidence at a manageable length.

## A prompt is an input contract

The system message tells the model its task and the behavior expected of it. The human message carries the question and context. A SQL prompt includes real table names, a small sample, available categorical values, and prior failure feedback when available. A synthesis prompt includes the result table and text passages. The visual prompt supplies page context plus image bytes. Prompt wording influences the output. It is probabilistic control, while Python, the database role, and schemas provide separate programmatic controls.

At low or zero temperature, implementations generally favor likely next tokens strongly, often using greedy selection at zero. This can reduce variability in routing and SQL. Repeating a call can still yield differences across models, deployments, inputs, and execution conditions. Deterministic control in Python, such as always rejecting a missing request field, has a different kind of guarantee.

### Three properties to check independently

Suppose the router should return a route and a rewritten question.

```json
{
  "route": "sql_only",
  "resolved_query": "What was Apple's total revenue in FY2025 Q1?",
  "reason": "The question asks for a numeric lookup."
}
```

1. **JSON syntax.** Can a JSON parser read it? A missing closing quote fails here.
2. **Schema conformance.** Are the required fields present, with correct allowed values and types? `route: "search_everywhere"` can be valid JSON and still fail the router schema.
3. **Correctness.** Does the selected route suit the user's intent? The object above is shaped correctly. It would still be wrong if the actual user asked what Tim Cook said. The schema describes legal outputs. The evidence and task define correct ones.

With Gemini, the runtime code uses LangChain's structured-output interface and obtains the parsed object and the raw response metadata. With Ollama, it passes the Pydantic model's JSON schema through Ollama's `format` option and then calls `model_validate_json` on the response. Constrained decoding can limit which next tokens are allowed. It can still stop partway through a legal string if the model reaches its output limit. An optional citation list can remain empty while satisfying the schema. In both paths, your Python graph decides which tool function to execute. [Provider and parsing code](../../src/agent/llm.py) · [Structured-output classes](../../src/agent/state.py)

## Which software is doing the work?

- **Gemini** is the hosted model family. The configured default in this repository is `gemini-3.1-flash-lite`. The ingestion uses its visual capability and the hosted runtime uses structured generation for agent nodes. Treat the repository setting as the fact you need here.
- **`google-genai`** is the Python SDK used to send PNG bytes, instructions and response schema directly to the hosted vision API during ingestion.
- **LangChain Core** supplies common interfaces for messages, runnable model calls, callbacks, and rate limiting. **`langchain-google-genai`** and **`langchain-ollama`** adapt the hosted or local model services to that interface. **LangGraph** organizes the workflow that calls them.
- **Ollama** is the local inference server and CLI. **Qwen2.5** is the model family it serves for this project. Running a different quantized weight file changes the model available to the server. The graph still sends prompts through the adapter.
- **Pydantic** declares and checks data models. Some schemas are used for API messages, some for model output, and some for extraction records. This does not make Pydantic an inference engine.

## Practice

1. Classify these operations as training, inference, or ordinary programming: asking Gemini to read a PNG, dividing a stored number by a thousand, embedding a new chunk, adjusting a model's weights on examples.
2. Write a JSON response that is valid syntax but fails a route schema. Then write one that passes the schema but chooses the wrong route for a qualitative question.
3. Imagine Q1 page 1 and Q4 page 1 both mention Apple Intelligence. What information must the downstream system retain so the model can tell them apart?

**Worked answers.** The Gemini and embedding calls are inference. Division is ordinary programming. Updating weights is training. A route outside the allowed set fails the schema even in valid JSON. A `sql_only` decision can pass schema validation for a narrative question. Filename, company, fiscal year, quarter, page, and sufficient text context make the Q1 and Q4 passages distinguishable.

[Next chapter: Search and RAG](05-search-and-rag.md)
