# 5. Search, embeddings, BM25, and RAG

Suppose you ask “What did management say about cloud demand?” Microsoft might phrase its answer using “customer adoption of our cloud services.” A person recognizes the relationship. Exact word overlap helps, and some relevant passages use different words. This project runs two searches because their ranking signals solve different parts of the same problem.

## An index starts with what you choose to store

Document search often retrieves **chunks**. A chunk is one span of text that the answer model can read. An entire earnings release could be large and cover unrelated topics. A single sentence can omit a date, speaker, or qualification. The project builds chunks on each page, prefers paragraphs and sentences, and falls back to word wrapping for large units. It estimates tokens as about 1.3 times the number of whitespace-separated words. The configuration targets 512 estimated tokens with about 64 of overlap. These are targets. A kept overlap unit can be longer than intended, and a metadata header adds length.

Overlap gives the next chunk a bit of its predecessor so a boundary is less likely to break the sense. Starting a chunk with `[Apple FY2025 Q1 | ... p.1]` also puts document identity in the searchable text. Chunk metadata separately carries identity and period, so databases and answer code can use those fields without parsing prose. The indexer uses all pages with usable extracted text, including pages with tables. If the PDF exposes only a picture, text extraction alone gives the text index much less to work with. [Chunking and metadata code](../../src/ingestion/vector_indexer.py)

Metadata matters twice. You can filter candidate chunks to Apple FY2025 Q1, and you can cite the selected chunk using its source and page. A preferred chunk size balances retrieving focused evidence, keeping enough context, and fitting within the downstream embedding model and prompt. An experiment on chunk size should measure recall, citation quality and latency on held-out questions.

## Dense retrieval and cosine similarity

An **embedding** is a list of numbers, also called a vector. The real project uses BAAI's `bge-small-en-v1.5` through `SentenceTransformer`. The saved index has 384 dimensions, meaning 384 numbers per text embedding. The coordinates are learned features. You generally cannot give each coordinate a human name like “cloud” or “revenue.” For intuition, imagine a toy world where the first coordinate roughly tracks cloud topic and the second tracks a totally different topic. A cloud query `[1, 0]` points more in the direction of `[0.8, 0.6]` than of `[0, 1]`.

The **dot product** multiplies corresponding coordinates and adds the products. In the toy example `[1, 0] · [0.8, 0.6] = 0.8`. **Cosine similarity** divides the dot product by the two vector lengths. The lengths in that example are already one, so the cosine is 0.8. For `[1, 0]` versus `[0, 1]`, the cosine is zero because the directions are perpendicular. The code normalizes embeddings, so vector comparisons can focus on direction. A higher score means the embedding model regards the pair as more similar. That is evidence of potential relevance, not a probability that the final answer is correct.

At ingestion time the project encodes the passage text in batches. At request time it encodes a query, adding a retrieval-specific BGE instruction prefix for the configured BGE family. **Sentence Transformers** exposes the encoding interface. Its underlying model stack uses libraries such as Transformers and PyTorch for tokenization and tensor computations. A **tensor** is an array of numbers with dimensions, such as a batch of vector representations. The code runs these inference models on CPU. [Dense search](../../src/agent/tools.py) · [Embedding index construction](../../src/ingestion/vector_indexer.py)

**Qdrant** is the server storing the dense search index. A **collection** groups related records with a vector dimension and comparison distance. One **point** has an ID, a vector, and a payload of fields, such as the chunk text and source. The configured collection uses cosine similarity. Payload indexes are created for fields such as company, year and page. They help apply metadata conditions. Vector databases can use approximate nearest-neighbor indexes to avoid comparing a query with every vector at large scale. The repo creates its collection and payload indexes but does not demonstrate a retrieval speed win from a specific ANN algorithm at the size of this corpus.

## Sparse retrieval and BM25

The sparse branch cares about terms that appear in each chunk. Think of an enormous vector with a coordinate for every word. A passage uses only a small fraction of the vocabulary, so most coordinates are zero in that mental model. The actual `rank_bm25` implementation keeps term statistics. The project tokenizes text with a regex, lowercases the results, and preserves some forms such as `10-K`, `FY25`, and decimals as single matches. That tokenization is separate from the model tokenizer.

BM25 asks three useful questions:

1. **How unusual is the term across the corpus?** A distinctive name such as `Copilot` often tells you more than a common word such as `the`. Inverse document frequency captures this intuition.
2. **How often does the term appear in the passage?** A match repeated a few times can be stronger evidence. Saturation prevents repeated occurrences from making the score grow without bound in proportion to count.
3. **How long is the passage?** A long passage has more opportunities to contain a word by chance. Length normalization adjusts the contribution of its term counts.

Conceptually, a term contributes roughly `IDF(term) × adjusted_term_frequency`, and BM25 adds contributions for query terms. The BM25 Okapi formula uses parameters commonly called `k1` and `b` to shape saturation and length normalization. The code uses the library's defaults. `rank_bm25` scores the stored corpus in process and the app filters the resulting chunks by metadata. This is suitable for a small corpus and has a different cost profile from a distributed inverted-index service. An **inverted index** is a structure that maps terms to documents containing them, like a book's index maps words to pages.

The project writes a serialized BM25 bundle and the corresponding chunk payloads to `bm25_index.pkl`. **Serialization** means turning an in-memory object into a form that can be stored and loaded. Pickle is Python-specific and expects a trusted artifact. The file stores re-usable search state. It should have controlled provenance in a system that accepts external inputs. [BM25 tokenizer and writer](../../src/ingestion/vector_indexer.py) · [BM25 search](../../src/agent/tools.py)

## How the two lists become one

The dense and sparse scores come from different scoring systems. A cosine score of `0.82` and a BM25 score of `7.3` carry different meanings. Rather than compare the raw numbers, **reciprocal rank fusion** uses the list positions. With `k = 60`, the contribution from a position is `1 / (60 + rank)` and rank starts at one. A passage that ranks second in both lists receives `1/62 + 1/62`, around `0.03226`. A passage at first place in only one list gets `1/61`, around `0.01639`. A missing appearance contributes zero. That is how agreement across search systems can promote a passage.

Then the project applies a **cross-encoder**, a model called `ms-marco-MiniLM-L-6-v2`. A dense embedding search can compare a query vector with passage vectors computed earlier because each side is encoded separately. The cross-encoder reads each query-passage pair together at search time. It can inspect interactions such as whether “margin” refers to operating margin in the passage or a different financial measure. That improves its ability to rank a small candidate set, while repeated pair inference costs work. It scores relevance. A high score alone cannot certify that a quote proves a claim.

```text
Question
  ├─ dense Qdrant search → up to 20 hits
  └─ sparse BM25 search  → up to 20 hits
                  ↓
          merge ranks by chunk ID
                  ↓
       rerank up to 15 fused candidates
                  ↓
         select typically five passages
                  ↓
        supply them to the answer model
```

Those limits are configurable. The two searches within a `retrieve()` call currently execute in sequence. A hybrid **question** can run the whole retrieval node alongside the whole SQL node. Within retrieval, if both indexes return zero under the chosen filters, it tries unfiltered search. For multi-company or multi-quarter questions the RAG node can run separate scopes, then merge and trim their candidates. Several scopes can mean more work and final results can still favor one scope. The query, metadata filters and list sizes work together to determine what evidence is available downstream. [Retrieval settings](../../src/config.py) · [RAG node](../../src/agent/graph.py)

## RAG is retrieval plus generation

Take a passage list that contains Apple FY2025 Q1 page 1 and Microsoft FY2025 Q1 page 1. The retrieval part has found potential evidence. The generation part receives the passages and must choose which supports the question. Cite the actual source match and keep it attached to the corresponding claim. Common failure patterns are measurable at different points:

| Symptom | First thing to inspect |
| --- | --- |
| The correct page never appears in candidates | Chunk creation, embedding/search results, lexical tokens, and metadata filters. |
| The page appears at rank 18 but never reaches synthesis | Fusion and rerank cutoffs, reranker behavior, and result trimming. |
| The passage reaches the model and gets ignored | Prompt assembly, passage order, model output, and whether the passage answers the full question. |
| The model cites the wrong document at the same page number | Citation generation and the grader's matching criteria. |
| The model quotes a correct idea from the wrong quarter | Evidence scope, follow-up resolution, and fact-to-source verification. |

## Practice

1. Compute the RRF score for a passage ranked third in dense and first in BM25 at `k = 60`. Compare it with a passage ranked first only in dense.
2. Think of when BM25 might beat dense search, and when dense might beat BM25. Pick examples from a financial report.
3. Why does changing the embedding model usually require rebuilding the dense index?
4. Why can retrieving one document at page 1 look successful when another report's page 1 was needed?

**Worked answers.** `1/63 + 1/61` is about `0.03227`, above `1/61`. Exact model names or filing identifiers can favor lexical search. Paraphrases with few shared words can favor dense search. A new embedding model can change both the coordinate space and the dimension. The query and indexed passage embeddings must be comparable. Page numbers repeat across documents, so source identity and passage support belong in the evaluation.

[Next chapter: LangGraph, tools and grounding](06-workflow-and-grounding.md)
