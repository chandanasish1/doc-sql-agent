# Foundations for the financial-report agent

You can start here even if you have never written a program. The goal is to understand the ideas well enough to design a small version yourself and explain why it works. The [implementation handbook](../README.md) is the second layer. It answers which classes, services, and settings this particular project uses once the underlying ideas make sense.

## How to study one lesson

Read the first part and explain it aloud in ordinary language. Then read **Why it works**, where the same idea becomes more precise. Work through the small check before reading its answer. The theory sections build on one another, so it is fine to spend several sessions on the first few lessons. The order follows dependencies in your understanding. You do not need to run a server or pay for a model call to do the early lessons.

| Lesson | The underlying question |
| --- | --- |
| [1. Facts, meanings, and evidence](01-facts.md) | What turns a bare number into a fact we can verify or calculate with? |
| [2. What a program actually does](02-programs.md) | How do instructions, data, memory, functions, and files fit together? |
| [3. Representation, schemas, and PDF extraction](03-representation.md) | How does information change form, and what can be lost at each step? |
| [4. Databases and relational thinking](04-databases.md) | How do tables, keys, queries, and transactions give us reliable answers about structured facts? |
| [5. What machine learning and language models learn](05-models.md) | What is a parameter, what changes during training, and how does a model generate one token? |
| [6. How a search engine decides what is relevant](06-search.md) | How do words, vectors, ranking, and evidence selection fit together? |
| [7. How many parts become one system](07-systems.md) | What are processes, services, APIs, workflows, memory, and streaming? |
| [8. How to know if the system works](08-reliability.md) | What can tests, measurements, and evidence checks tell us about correctness? |
| [9. Why models use time and memory](09-inference.md) | What do CPU, GPU, model weights, quantization, and cache size change? |
| [10. Put the ideas together](10-build-up.md) | Can I reason through the real project or design a smaller version myself? |

## The one question we will keep coming back to

> Which of Apple's four FY2025 quarters had the highest company-wide revenue, and what did Tim Cook highlight about that quarter?

You could answer this with paper and a calculator. You would read four numbers from four reports, compare the same metric each time, find the winning quarter, and open its management commentary. The project turns those human actions into software. As you learn each part, ask what it receives, what it changes, and what evidence it hands to the next part. That question is the thread through the course.

[Begin with Lesson 1](01-facts.md)
