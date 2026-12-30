# 6. How a search engine decides what is relevant

Consider these three teaching passages. They are simplified notes, so you can focus on the mechanics of search.

| Passage | Text |
| --- | --- |
| A | Apple Q1 FY2025. Management highlighted the holiday product lineup and Apple Intelligence. |
| B | Microsoft Q1 FY2025. Management discussed growing customer adoption of cloud services. |
| C | Apple Q4 FY2025. Management discussed the latest iPhone lineup. |

Now ask, “What did Apple management highlight in Q1?” Humans use the words *Apple*, *Q1*, *management*, and *highlight* together and choose A. Another question, “What did Microsoft say about cloud demand?” should find B even though `demand` is missing from the passage. This gives us two search ideas. Match distinctive words and also look for similar meaning.

## What gets searched?

A **chunk** is a small span of document text, such as one or more paragraphs from a page. Searching a whole report as one item makes it hard to identify the relevant portion. Searching isolated words or sentences can remove the nearby label, speaker or qualification. A chunk tries to preserve enough context while keeping irrelevant text manageable. The project adds source, period and page information to chunks. These details are called **metadata**, meaning data that describes another item. If you search for Apple Q1, you can use those fields to restrict candidates before relying on a ranker. After search you can also use the metadata to cite the exact report.

An **index** is prepared data that helps retrieve information later. Think about the back of a textbook where a keyword points to several pages. Building the index once makes repeated lookup easier. The project prepares two indexes for the same chunks. One tracks words and their statistics. The other stores vectors representing the chunks.

## Keyword search · why one matched word can matter more

Take the word `management`. It appears in all three teaching passages. Matching it does little to tell the passages apart. `cloud` appears only in B, so it offers a stronger clue. A rare term can carry more information about what you want. At the same time, seeing `cloud` once in a focused paragraph may matter more than seeing it once in a full page of unrelated text. Repeating `cloud` twenty times in a passage also should not make the passage twenty times as useful.

**BM25** is a ranking formula that captures those ideas. It gives weight to rare query terms, rewards term matches with diminishing returns, and adjusts for passage length. It scores each candidate based on the query. The project uses a library called `rank-bm25` and stores the prepared data in a file. This is **lexical** search because it depends on terms or words. It is particularly helpful for names, exact product terms and report identifiers.

## Meaning-based search · start with two-dimensional arrows

Imagine two made-up dimensions for text. One tracks a cloud topic and the other a product lineup topic. Use `[1, 0]` for a pure cloud direction and `[0, 1]` for a pure product direction. Think of them as arrows drawn on a graph. Our question about cloud demand should point toward passage B even though the exact phrasing is cloud adoption. Real embedding models learn hundreds of dimensions from training signals. Their individual coordinates generally lack tidy names like our toy dimensions. The picture of nearby directions is still helpful.

An **embedding** is a vector that represents the content of a text for tasks such as similarity search. The project uses BGE to encode chunks when the index is built and to encode a new user query when it arrives. A relevant result is one whose vector compares favorably with the query vector. **Qdrant** stores chunk vectors and their metadata and serves ranked similarity searches. The model creates the vector. The database stores and searches it. Store and query vectors must live in the same learned coordinate space, which is why changing the embedding model usually means rebuilding the vector index.

### Why it works · Cosine similarity as a measurement of direction

The **dot product** of two equal-length vectors is the sum of multiplying matching entries. If the query is `[1, 0]` and one candidate is `[0.8, 0.6]`, the dot product is `1 × 0.8 + 0 × 0.6 = 0.8`. The dot product changes if you make a vector longer without turning it. **Cosine similarity** divides by the lengths of both vectors to compare their directions. In this example both lengths are one, so the cosine is also 0.8. For query `[1, 0]` and candidate `[0, 1]`, the dot product and cosine are zero. The directions are perpendicular. An embedding engine may normalize vectors to length one so the dot product already expresses cosine similarity.

High similarity means the model's learned geometry places texts close in direction. It does not prove a passage supports every claim in a question or answer. “Microsoft reported a decline in cloud demand” and “Microsoft reported an increase in cloud demand” can be very close in topic while saying opposite things. Ranking gets you candidates to read. You still need to read the language and inspect the evidence.

## From two rankings to the final evidence

Suppose search by meaning ranks A, C, B. Search by words ranks A, B, C. Both think A belongs first. The raw scores have different scales, so the project combines **ranks**. **Reciprocal rank fusion**, or RRF, gives each result `1 / (60 + rank)` from each list where it appears, then adds the contributions. A passage ranked first twice receives `2 / 61`, about 0.0328. One ranked first only once receives `1 / 61`, about 0.0164. The combined result uses agreement between lists without treating BM25 scores and cosine scores as if they were the same quantity.

The project then **reranks** shortlisted passages with a **cross-encoder**. A dense embedding can be computed for each document independently in advance. A cross-encoder reads the query and each candidate as a pair at request time. It can pay closer attention to the difference between `What did Cook say in Q1?` and `What did Cook say in Q4?`. Reading every candidate as a pair would cost more work, so it reranks a shortlist. Larger candidate lists can recover more relevant evidence while adding compute and prompt length. **Top-k** simply means keep the highest-ranked `k` items after a stage.

## RAG · information must reach the model

**Retrieval** finds evidence. **Generation** puts the answer into words. **Retrieval-augmented generation**, or RAG, supplies retrieved passages to the generator. Imagine giving a person an open-book question and handpicking the pages they can consult. A strong writer cannot use a decisive page that was never handed over. It can also ignore a decisive page that was handed over. Retrieval quality and answer quality need different measurements.

For a question like “Which quarter had peak revenue and what did Cook highlight?”, the best tool for the first half can be a database query. The second half needs search. In this project **hybrid retrieval** means mixing keyword and vector search. A **hybrid route** means the workflow uses SQL plus text retrieval. The same word appears because both involve combining approaches, but they refer to different levels. [Retrieval and ranking implementation](../05-search-and-rag.md)

## Check your understanding

Imagine passage A is in the original files but never reaches the synthesis prompt. Which component should you investigate before changing the answer-writing model? If A reaches the prompt and a Q4 statement appears in the answer, what changes in your diagnosis?

**Check.** First trace chunking, encoding, filters, candidate lists, fusion, reranking, and the selection cutoff. One of those could have removed A. If A reached the prompt, inspect the input scope, passage order, synthesis decision and claim verification. The observed failure at the end is similar. The place to fix it depends on what each component actually received and returned.

[Next lesson · How the parts become one system](07-systems.md)
