# 5. What machine learning and language models learn

The project uses rules you can read in Python, such as dividing an amount by a thousand, and models whose behavior came from training. Start by understanding the difference between writing a rule yourself and learning a rule from examples.

## A tiny model you can reason about

Imagine you want to predict a cost based on hours of work. One possible rule is `prediction = base_cost + rate × hours`. You chose the shape of the rule. The two numbers `base_cost` and `rate` are its **parameters**. If you know examples of hours and billed costs, you can try different parameter values and see how closely their predictions match the examples.

With a base of 10 and a rate of 4, five hours predicts 30. If the observed cost was 35, the prediction is off by 5. A **loss function** turns the error into a number the training system tries to reduce. One choice is squared error. For this example the loss is `(30 − 35)² = 25`. Changing the rate to 5 makes the prediction for this example 35 and the loss zero. You would check many examples rather than setting the rate from one observation. A rate that fits one point might be bad for every other point.

This is the simplest useful picture of **machine learning**. Choose a model family. Supply observations or training signals. Adjust parameters so it does better under a defined objective. **Training** is the adjustment process. **Inference** uses the resulting parameters for a new input. In your project, Gemini or Qwen is already trained. Asking it a question, supplying a new PDF, or adding context is inference. The project can retrieve a newly ingested fact while keeping the model's parameters as they were.

## Why it works · Parameters, gradients, and layers

Many models learn by comparing a prediction with a target and adjusting parameters a little at a time. A **gradient** tells you how the loss changes when you nudge parameters. Imagine walking down a slope toward lower error. A learning rate controls how big a change you make at each step. Real training runs repeat this over many batches of examples. With numerous layers, **backpropagation** computes how an error cue travels through the operations, so each parameter receives a gradient. We use the end product of that process in this project.

A **neural network** composes many learned transformations. A layer takes numbers in and produces different numbers. A simple unit can multiply selected inputs by learned weights, add an offset, and apply a nonlinear operation. Combining many such operations lets the model learn relationships more flexible than the one straight-line costs formula. A **weight** is a parameter that influences one of the transformations. All the values together occupy memory and determine the model's output given an input. A `3B` label tells you there are roughly three billion parameters. It says little by itself about accuracy on your financial task.

## How text becomes a prediction

Computers do these calculations on numbers, so language must be represented numerically. A **tokenizer** breaks text into pieces and assigns them IDs. A token can be a full word, part of a word, punctuation, or a piece of a number. The vocabulary defines which IDs exist. The model turns IDs into internal vectors. A **vector** is simply an ordered list of numbers. Internal representations can change at every layer based on the token's context.

Imagine the beginning of a sentence `Apple reported`. A model trained to predict next tokens might give relatively high scores to completions related to financial news when the rest of the prompt contains terms such as earnings and Q1. It computes one score per candidate token. These scores are called **logits**. A transformation called **softmax** can turn a collection of logits into probabilities: exponentiate each score and divide by the sum of all exponentiated scores. The probabilities then add to one. A decoding strategy chooses which token to append. The model repeats the process with that output now in its input history. This is called **autoregressive generation**. It generates a sequence from earlier context, one step after another.

Language model pretraining commonly learns to predict next tokens from large quantities of text or related data. Training on examples makes it good at patterns, including syntax and plausible wording. Post-training can help the model follow instructions. The objective of generating a likely continuation does not independently verify which Apple quarter contains a particular fact. If a model writes a fluent answer without sufficiently relevant evidence, it can report something unsupported. This is the failure often called a **hallucination**.

## Attention in ordinary language and one calculation

Read “Apple disclosed the services figure in its release.” To understand “its,” you look back to “Apple.” In a transformer, **attention** lets one position combine information from other accessible positions. It builds three representations for attention operations, usually called **query**, **key**, and **value**. The query represents what a position looks for. The key helps determine how relevant another position is to that query. The value is the information that gets mixed into the result. Learned parameters produce those representations. They do not contain manual labels such as `this is a pronoun rule`.

Suppose after comparing a query with available keys you get attention weights of 0.75 and 0.25 for two positions. If their illustrative value vectors are `[8, 4]` and `[0, 4]`, the weighted mixture is `[0.75 × 8 + 0.25 × 0, 0.75 × 4 + 0.25 × 4]`, or `[6, 4]`. The representation now draws more strongly on the first value. In a real transformer several heads can attend in different ways, and several layers transform the sequence. Telling a language model that a prompt has a `query` uses a different meaning of the word from an attention query vector.

For causal language generation, attention only uses the prompt and earlier generated positions for the next prediction. Once previous keys and values have been computed, a serving engine can often save and reuse them. That is the theory behind the **KV cache** in lesson 9.

## Vision, prompts, and structured outputs

A vision-language model can condition its answer on an image and text. A common architecture turns image regions into learned numerical representations and exposes them to a model that can also use text. The engineering point is that it receives visual evidence about layout and plot position that bare strings can omit. Its output is still an inference from that evidence. If it guesses a chart endpoint from the line height, the number carries that uncertainty.

A **prompt** is the input request plus whatever instructions and context you give the model. In your agent the model might receive a question, table names, and allowed output shape. A prompt can ask for a route or SQL statement. In some providers the app can enforce a tighter output shape using a response schema or grammar. Think of a form with allowed fields. Completing it neatly is one success. Filling it with the right decision is another.

```json
{"route": "sql_only", "resolved_query": "What was Apple's total revenue in FY2025 Q1?"}
```

This is understandable JSON. It is a plausible route decision for that numerical question. The real router also expects fields defined by its own schema, including a reason. If asked “What products did Tim Cook highlight?”, a complete object with `sql_only` could still make the wrong decision. JSON validity answers “can you read it?” Schema validation answers “does it follow the form?” Task correctness answers “does it solve the actual problem?” Keep those questions separate.

**Gemini** is a hosted model family used for generation and visual extraction. **Qwen** is the family used in the local model experiments. **Ollama** is the local serving program that loads model weights and accepts requests. A model is the learned calculation. A serving program receives prompts, runs inference and returns answers. The SDK and LangChain model adapters help Python communicate with those services. [Model and provider implementation](../04-language-and-vision-models.md)

## Check your understanding

You upload a new earnings PDF and the system can answer questions about it. What changed between ingestion and the next question? What would need to change for you to call that training? Why can a prompt produce plausible SQL and still pick the wrong financial metric?

**Check.** The prepared facts and indexed passages changed. The new prompt can supply the new evidence during inference. Training would update parameters using an objective and training signal. A plausible SQL string follows language and database conventions. The intended correspondence between the user's metric and the selected column or table is a separate semantic decision.

[Next lesson · Search and relevance](06-search.md)
