# 9. Why models use time and memory

Take two practical questions. Why can a bigger model run out of laptop memory? Why can the model read a long prompt quickly and then write the answer slowly? You can answer both by separating what must be stored from what must be computed at each step.

## Compute and memory are different resources

The **processor** executes operations. **Memory** stores values the processor needs, including model weights and intermediate results. A CPU is flexible and runs the operating system and many different kinds of work. A GPU is designed to apply many numerical operations in parallel, which suits the arrays used in neural networks. **RAM** typically refers to main system working memory. **VRAM** is memory available on the GPU. Keeping the required data and computation on the GPU can avoid moving it back and forth to host memory. Model weights, the attention cache, working buffers, and other applications can all compete for the same VRAM.

Think of inference as repeatedly using a giant book of rules and a smaller worksheet where you keep recent results. The book is the model's stored weights. The worksheet is request-specific working data. If the book alone fills your desk, the worksheet has nowhere to go. A model's downloaded file size gives some information about the book, but it doesn't include all of the memory the server needs while answering. The project kept the embedding and reranking models on CPU so that the local Qwen inference run had more GPU memory available.

## Why it works · Bits, precision and quantization

One **bit** holds two possible states. A group of two bits has four possible patterns. A group of four bits has sixteen. A larger number of bits can distinguish more values within a representation. Mapping many precise values to a small set saves storage if you can tolerate the lost distinctions.

For a toy example, suppose weights come from a range between −1 and 1 and your representation can store only `−1`, `0`, or `1`. An original weight of `0.47` might round to `0`, while `0.55` might round to `1`. Using these coarse approximations changes the outcome of computations that depended on subtle differences in weights. Real **quantization** schemes are more careful. They often group weights, store a scale per group, and allow different precisions for different parts of the model. The toy example shows the trade-off: smaller representation, less exact information about the original parameters.

If a model has three billion weights and each uses 16 bits, those weights occupy roughly six billion bytes before overhead. At four bits each that rough arithmetic gives one and a half billion bytes. Published quantized variants have overhead, and real memory use includes the rest of the serving process. Reducing bytes can speed some computations by reducing memory traffic, and it can slow others if a representation is harder to unpack or the hardware handles a different format better. Actual model quality and latency are things you measure rather than deduce from bit count alone.

## Why reading and writing have different speeds

The **prompt** is the text and context the model gets at the start. **Prefill** processes the prompt tokens. With the original prompt already available, a serving engine can do many of the numerical operations across input positions together. During **decode**, the model generates the next output token, then uses that new token to generate the following one. Each new choice depends on the result immediately before it. That dependency limits how much ordinary autoregressive generation can run in parallel across output positions.

Imagine a request with 1,000 input tokens processed at 2,000 input tokens per second. Prefill accounts for half a second. If the model writes 100 output tokens at 20 tokens per second, decoding accounts for five seconds. A stopwatch on the whole application also sees provider calls, searching, JSON validation, SQL execution and possibly retries or queuing. **Tokens per second** describe a phase. **Time to first token** describes how long until generation first reaches the caller. **End-to-end latency** describes all the work the user waits for.

The **context window** is how much token history the model can work with in a request. The **generation limit** caps how many tokens it writes. They are separate limits. In this project the local experiments commonly used a configured 4,096-token context and a 512-token generation cap. If the answer must be one JSON object and it reaches the output cap while still in a string, you can end up with text that began in the right format and never finished.

## Why reuse is possible · The KV cache

Recall that a transformer can represent past positions as attention keys and values. When producing a new token, the model needs access to past information in order to pay attention to it. It can keep the keys and values from earlier positions and reuse them. This saved working data is the **KV cache**, short for key-value cache. The cache avoids recomputing those representations for the same context and takes memory as the sequence grows. Larger contexts and more concurrent sequences require more of that memory, all else equal.

There are two different compression experiments in this project.

- **Weight quantization** compresses the model's learned numbers. It affects the large set of values used repeatedly for inference.
- **Cache quantization** compresses request-specific stored attention state. It changes how much memory is used to retain earlier attention information during generation.

**Flash Attention** is an approach to implementing attention efficiently by organizing computation to reduce memory movement. You can learn the architecture idea independently of the implementation setting. The cache and attention settings affect different parts of the same work. The project's small KV-cache benchmark holds the model fixed while changing cache representation so it can measure that trade at a fixed context size.

## How a grammar helps and where it stops helping

Ordinary model decoding chooses tokens based on their scores and decoding rules. With **grammar-constrained decoding**, the engine filters candidates to ones that can continue a permitted form. For JSON, after a colon you can start a string, number, object, array or permitted literal. The schema can further constrain the valid fields and allowed choices. **GBNF** is associated with this grammar mechanism in the local model path. In this project an Ollama call can receive the JSON schema in its `format` parameter.

Consider the legal output choices `sql_only` and `rag_only`. A grammar can stop the model from writing `ask_a_friend` as the route. It cannot choose the correct label for a question that is difficult to interpret. That depends on the model and its input. Also, the grammar can allow the start of a long string while a hard output limit stops generation before the end of it. After decoding, Python still validates the returned data. The reported local experiments show why you should measure valid JSON and task accuracy separately.

## Why a smaller local model might still be useful

Routing asks for a small decision and a structured explanation. Writing accurate SQL over real financial rows and synthesizing multiple sources demands detailed output. The project measured a configuration that uses local Qwen for routing and hosted Gemini for the heavier generation. Doing the route locally can save hosted model calls. It can also introduce wrong routes, which change what the answer model receives. Whether it's worthwhile depends on the full workflow's accuracy, wall time, GPU headroom and API spend. Model size, valid JSON rate, and token speed are signals. They answer different questions. [Local benchmark values and code](../09-local-inference.md)

## Check your understanding

You can reduce the maximum generated tokens from 512 to 128. Does that reduce the size of the model's weights? How might the latency and failure rate change for a request that needs a long valid SQL object? If the smallest model produces valid JSON every time but chooses the wrong route, what experiment would you run?

**Check.** The weights are unchanged. Some outputs end sooner, reducing decode time, while long outputs can truncate and cause validation failures or retries. Compare task accuracy and route labels across models on the same questions and output schema. Inspect which questions differ. Check whether the schema and decoding are working before using more compression or changing the generation cap.

[Next lesson · Put the ideas together](10-build-up.md)
