# 9. Local inference, quantization, and the model experiments

The application can send generation requests to hosted Gemini or to Ollama running on the laptop. The laptop experiments ask a practical question: how much work can a smaller local model handle before reliability drops, and how does that affect time and cost?

## CPU, GPU, RAM, and VRAM

A **CPU** is a general-purpose processor that runs the operating system, Python, database services, and many different tasks. A **GPU** is designed for large amounts of parallel numeric computation, such as the matrix operations in transformer inference. **RAM** is ordinary working memory. **VRAM** is memory on the GPU. Keeping model weights and intermediate tensors on the GPU can avoid slower movement between host and device and allow the GPU to do more of the computation. The saved experiments ran on a laptop RTX 4060 with 8 GB of VRAM. The embedding and cross-encoder models in the agent were placed on CPU so the local generator had GPU headroom.

**Ollama** is the program that loads and serves the local model. The project connects through `ChatOllama` at the configured URL. Its local runs used Qwen2.5 instruction-tuned models. The `3B` and `7B` labels refer broadly to billions of parameters. Parameter count is a capacity and resource signal. Model family, training, prompt fit and precision can change actual task performance. CUDA is NVIDIA's GPU compute ecosystem. The project's Python wrapper does not implement CUDA kernels, attention, or model weights. It asks a model server to run inference and reads back timing metadata. The benchmark tooling used `ollama ps` to check the serving placement and `nvidia-smi` to sample device memory.

## Why reduce numerical precision?

A float or integer representation uses a certain number of bits. Imagine a ruler that can mark each millimeter versus one limited to centimeters. The coarser ruler needs fewer distinct increments, but you lose the ability to distinguish nearby lengths. **Quantization** makes a similar trade when representing model weights. Implementations often quantize blocks of weights using a scale and compact code values, then compute with an appropriate kernel. A named quantization variant has overhead and may mix precisions, so its real size differs from `parameter count × nominal bits`.

A rough illustration: three billion 16-bit numbers alone take six billion bytes. Three billion weights at four nominal bits would take around 1.5 billion bytes before representation overhead. Serving takes additional memory for the KV cache, activation buffers, runtime state, and other GPU users. A file that fits on disk can still fail to fit with a long live context. Higher compression can save space and hurt accuracy. Speed can change non-monotonically because support for a particular quantized kernel, memory bandwidth, or dequantization work differs. The local experiments measured all three instead of assuming that a smaller file is faster or better.

## Prefill, decode, context, and KV cache

When a prompt arrives, **prefill** processes the input tokens. This builds representations for the context, and much of that work can be parallelized across input positions. **Decode** produces output tokens successively. A new token depends on preceding tokens, so generation has an inherent sequential component. A result might report 3,000 prompt tokens per second and 36 output tokens per second. Those measure different phases. If a model has 1,200 prompt tokens and writes 180 output tokens at those rates, the illustration gives about 0.4 seconds of prefill and 5 seconds of decoding before other overhead. Time to first token also includes queuing, prompt handling, model load, and network time when applicable. End-to-end response time includes the rest of the workflow.

The **context window** limits how much token history the model can use for a request. The Ollama wrapper configures `num_ctx=4096`. `num_predict=512` separately caps output generation. A long prompt can consume context and a verbose result can consume generation budget. A SQL candidate cut off halfway through a string leaves an incomplete object even if every emitted prefix complied with the grammar. Look at output length and stop metadata when investigating this. `keep_alive="10m"` asks the server to keep the loaded model resident for reuse, which can reduce cold starts and keep memory allocated. The wrapper also adds a repetition penalty and a request timeout.

The **KV cache** stores past attention keys and values. When a new token queries earlier positions, inference can reuse those prepared values. This saves repeated work, and memory grows with cached context and the number of sequences. Very roughly, storage is proportional to `2 × layers × cached tokens × KV heads × head dimension × bytes per value × sequences`, before overhead and implementation choices. The `2` comes from keys plus values. Quantizing those cached representations is different from quantizing the model's weights. **Flash Attention** refers to attention implementations designed to reduce slow memory movement through how they organize the computation. The saved benchmarks set the corresponding Ollama flag. Whether it helps in a particular setup depends on the backend and hardware.

## Experiment 1. Prompt-only versus grammar-constrained JSON

Prompt-only generation asks the model to return JSON and then parses what it says. A model can emit a preface, omit a closing brace, select an illegal route label, or ramble. **GBNF** is a grammar format used by the llama.cpp backend to express valid token sequences. This project sends a Pydantic JSON schema through Ollama's `format` parameter. The generation path constrains the next tokens to an allowed structure, then Python validates the returned object. Shape can improve while answer quality remains weak. Optional fields with defaults can still be omitted or left empty.

| Saved Ollama 7B mode | Total passed | Route | SQL/hybrid answer numbers | RAG page score | Net p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt-only | 16/40 | 22/40 | 6/20 | 6/15 | 26.5 s |
| GBNF schema | 18/40 | 25/40 | 9/20 | 4/15 | 31.4 s |

This improved some metrics and reduced others. In the GBNF run 74 of 122 model calls passed the initial JSON validation. Only 14 of 38 model-handled queries had every tracked call valid. Per-call validity and per-query all-call validity use different denominators. The project documents cases that reached the output cap. Increasing an output cap might reduce truncation while raising latency. A shorter schema and concise SQL prompt can reduce length demand. The appropriate change depends on which node is getting cut off and how often.

[Prompt-only results](../../evals/results_ollama_v2.json) · [GBNF results](../../evals/results_ollama_gbnf_7b.json) · [Structured model calls](../../src/agent/llm.py)

## Experiment 2. Quantized Qwen 3B weights

The ladder held the model family, context, decoding configuration and benchmark set fixed and varied the quantized weights. These are the saved results for that machine and configuration:

| Weight variant | Peak sampled GPU memory | Decode speed | Route | SQL/hybrid answer numbers | Passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Q2_K` | 2,583 MiB | 37.7 tok/s | 7/40 | 0/20 | 5/40 |
| `Q4_K_M` | 3,586 MiB | 69.9 tok/s | 33/40 | 4/20 | 9/40 |
| `Q8_0` | 4,841 MiB | 52.6 tok/s | 36/40 | 7/20 | 16/40 |

The smallest weight variant had the lowest memory use and the poorest task score. `Q2_K` still had 38/38 model-handled queries with schema-valid calls. That makes a sharp lesson: **valid structure and correct behavior are different measurements**. In the `Q4_K_M` run, all 15 RAG answers had empty citation arrays, which the current schema allows. That hurts the RAG page score independently of whether the text sounds appropriate. The `Q8_0` run routed well enough to motivate using it just for routing, even though all-local synthesis and SQL still underperformed in the benchmark. [Quantization ladder](../../evals/results_quant_ladder.json) · [Experiment runner](../../evals/run_quant_ladder.py)

## Experiment 3. KV-cache precision

This five-prompt micro-benchmark held the Qwen 3B Q4 weights and 4,096-token context setting fixed, then changed the cache's representation. It warmed the model, sampled reported GPU memory, and measured averages for prefill and decode. It used different prompts and a shorter output cap than the full agent benchmark.

| Cache representation | Peak sampled GPU memory | Mean prefill | Mean decode |
| --- | ---: | ---: | ---: |
| `f16` | 3,491 MiB | 1,476 tok/s | 85.5 tok/s |
| `q8_0` | 3,451 MiB | 1,634 tok/s | 82.1 tok/s |
| `q4_0` | 3,414 MiB | 1,339 tok/s | 79.8 tok/s |

The largest measured saving from these cache choices was around 77 MiB in this setup. The observed decode speed declined as the cache became smaller. Changing the context length, hardware, batch size or model can change the trade-off. Because the micro-benchmark samples memory around calls and has five prompts, use the figures as measured observations rather than exact upper bounds or universal model rankings. [Cache sweep results](../../evals/results_kv_cache.json) · [Sweep script](../../evals/run_kv_cache_sweep.py)

## Experiment 4. Use the local model for the small decision

A router returns one of four labels, a few metadata fields, and a rewritten question. SQL generation and synthesis require more detailed understanding. The `hybrid_router` provider setup uses local Ollama for routing and, when enabled, the optional model input classifier. It uses Gemini for the SQL generation and synthesis stages. The evaluation had 38 local routing calls. The historical comparison records 51 Gemini calls in the split configuration against 93 in the all-Gemini run. The saved `escalated_queries_count` increments for any recorded Gemini call on a query, so it includes ordinary hosted work in this configuration. It does not isolate cases that escalated after a failed grounding attempt.

| Saved configuration | Passed | Net p50 | Wall p50 | Reference model API cost per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| All Gemini | 39/40 | 9.4 s | 15.6 s | $1.62 |
| Local router plus Gemini | 37/40 | 11.3 s | 11.5 s | $1.21 |

The split cost estimate is about 25% lower. The net median increased while the wall median fell because there was less measured cloud pacing. This is a useful engineering result because the definition of “faster” depends on whether you care about raw processing or elapsed time experienced by a user. The quality difference and the wall p95 also belong in that decision. Local hardware inference has no per-call provider charge in these benchmarks and still uses machine resources. [Hybrid-router results](../../evals/results_hybrid_router.json) · [Provider selection](../../src/agent/graph.py)

## Practice

1. Explain why the smallest quantized model can produce the most valid JSON and the worst task accuracy.
2. A request reaches exactly 512 output tokens and its JSON ends inside a string. Where do you investigate before blaming the database?
3. Why does prefill throughput alone tell you little about how long an answer takes?
4. How would you decide whether to put routing on the laptop and keep synthesis on Gemini?

**Worked answers.** The grammar restricts structure while the weights influence which valid response is selected. The 512-token result suggests checking the generation cap, finish metadata and prompt or schema verbosity. End-to-end latency also depends on decode, model load, I/O, retrieval, SQL, retries and rate limiting. Measure route and downstream answer accuracy, model spend, elapsed percentiles, machine headroom, and failure modes on the same dataset and serving configuration.

[Next chapter: Capstone lab and dependency map](10-capstone-and-reference.md)
