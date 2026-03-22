# Lab 04: Hybrid Search Engine

## Objective

Build and deploy a hybrid search engine that combines Pinecone (vector search) with BM25 (keyword search) to provide high-quality retrieval over a document collection. Optionally apply contextual retrieval enrichment using Gemini.


---

## Learning Goals

- Set up and use Pinecone for vector search at scale
- Implement BM25 scoring for keyword-based retrieval
- Build hybrid search with weighted scoring and Reciprocal Rank Fusion (RRF)
- Understand when vector search vs. keyword search excels
- Apply contextual retrieval to improve chunk quality
- Deploy as a search API

---

## What You Will Build

A search API that:

1. Accepts documents and splits them into chunks
2. Indexes chunks with both embeddings (Pinecone) and keyword indices (BM25)
3. Accepts natural language queries
4. Performs parallel vector + keyword search
5. Combines results using weighted scoring
6. Returns ranked results with scores and metadata

---

## Architecture

```
                    Indexing Pipeline
                    ================

POST /index ──> [Chunk Document] ──> [Generate Embeddings] ──> Pinecone
    { doc }              │                                        (vectors)
                         └──────> [Tokenize] ──> BM25 Index
                                                   (keywords)


                    Search Pipeline
                    ===============

POST /search ──> [Embed Query] ──> Pinecone Search ───────┐
    { query }          │                                  │
                       └──────> BM25 Search ──────────────┤
                                                          │
                                                    Merge & Rank
                                                    (weighted score)
                                                          │
                                                          v
                                                    Ranked Results
```

---

## Prerequisites

- Pinecone account and API key (free tier provides 1 index)
- Google AI API key (`GOOGLE_API_KEY`) -- free tier for contextual retrieval (optional)
- `sentence-transformers` (Python) or Ollama (TypeScript) for local embeddings -- free, no API key needed
- Python 3.11+ or Node.js 20+

---

## Step 1: Set Up Pinecone

### Task

Create a Pinecone index for storing document embeddings.

### Requirements

- Index name: `hybrid-search-lab`
- Dimensions: 384 (matches `all-MiniLM-L6-v2` embeddings)
- Metric: cosine
- Spec: serverless, AWS us-east-1
- Check if the index already exists before creating it
- Return a reference to the index for use in later steps

### Hints

- **Python:** Use `pinecone.Pinecone(api_key=...)`. Check `pc.list_indexes()`, create with `pc.create_index(name, dimension, metric, spec=ServerlessSpec(...))`. Get index handle with `pc.Index(name)`. Install: `pinecone`.
- **TypeScript:** Use `new Pinecone({apiKey})`. Check `pc.listIndexes()`, create with `pc.createIndex({name, dimension, metric, spec: {serverless: {...}}})`. Get handle with `pc.index(name)`. Note: after creating, wait a few seconds for the index to be ready. Install: `@pinecone-database/pinecone`.

### How to verify

- Running the setup function creates the index (or confirms it exists).
- You can see the index in the Pinecone dashboard.

---

## Step 2: Implement Document Indexing

### Task

Build a pipeline that splits documents into chunks, generates embeddings, and upserts them to Pinecone.

### Functions to implement

1. **`chunk_document(text, chunk_size=500, overlap=100)`** — Split text into overlapping chunks. For each chunk:
   - Try to break at sentence boundaries (last `.` in the chunk) if the break point is past 50% of chunk_size
   - Generate a unique ID (e.g., MD5 hash of chunk text)
   - Track metadata: chunk index, start/end character positions
   - Return list of chunk objects

2. **`get_embeddings_batch(texts)`** — Embed a batch of texts using your local embedding model. Return list of float arrays.

3. **`index_document(doc_id, title, text)`** — Full pipeline:
   - Chunk the document
   - Batch-embed all chunks (batch size ~64)
   - Build Pinecone vectors with ID format `{doc_id}_{chunk_id}`, values (embeddings), and metadata (doc_id, title, text, chunk_index)
   - Upsert to Pinecone in batches of 100
   - Return stats: doc_id, chunks_indexed, total_chars

### Hints

- **Python:** Use `sentence-transformers` SentenceTransformer. `model.encode(texts, normalize_embeddings=True)` handles batching efficiently.
- **TypeScript:** Use Ollama's `/api/embeddings` endpoint. Ollama processes one text at a time, so loop through.
- Pinecone's `upsert()` accepts a list of `{id, values, metadata}` objects.

### How to verify

- `chunk_document("a long text...")` produces overlapping chunks of roughly `chunk_size` characters.
- `index_document(...)` reports the correct number of chunks indexed.
- Pinecone dashboard shows vectors in your index.

---

## Step 3: Implement BM25

### Task

Build an in-memory BM25 index that runs alongside Pinecone for keyword search.

### Class to implement: `BM25Index`

**Constructor parameters:** `k1=1.5`, `b=0.75`

**Internal state:**
- `documents` — map of doc_id to {text, tokens, term_frequency_map, metadata}
- `doc_lengths` — map of doc_id to token count
- `avg_doc_length` — running average
- `df` — document frequency counter (how many docs contain each term)
- `total_docs` — count

**Methods:**

1. **`tokenize(text)`** (static) — Lowercase, extract `[a-z0-9]+` tokens, remove common English stop words (the, a, an, is, are, was, were, in, on, at, to, for, of, and, or, but, not, with, this, that, it). Return token list.

2. **`add_document(doc_id, text, metadata)`** — Tokenize, store document, update df for each unique term, update avg_doc_length.

3. **`search(query, limit=10)`** — BM25 scoring:
   - Tokenize the query
   - For each query token that exists in df:
     - Compute IDF: `log((N - df + 0.5) / (df + 0.5) + 1)` where N = total_docs
     - For each document containing this token:
       - TF score: `tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))`
       - Add `idf * tf_score` to the document's total score
   - Sort by score descending, return top `limit` results with {id, text, metadata, score}

### How to verify

- Add a few documents, search for a word that appears in one but not others — that document should rank first.
- Search for a word not in any document — returns empty results.
- Scores are positive numbers; more relevant documents score higher.

---

## Step 4: Build Hybrid Search

### Task

Combine Pinecone vector search with BM25 keyword search using two fusion methods: weighted scoring and Reciprocal Rank Fusion (RRF).

### Functions to implement

1. **`embed_query(query)`** — Embed a search query using your embedding model.

2. **`vector_search(query_embedding, limit=20)`** — Query Pinecone with the embedding vector, return results with {id, text, metadata, vector_score}.

3. **`keyword_search(query, limit=20)`** — Search the BM25 index, return results with {id, text, metadata, bm25_score}.

4. **`hybrid_search(query, limit=10, vector_weight=0.7, bm25_weight=0.3)`** — Weighted fusion:
   - Run both searches (fetch 3x `limit` candidates from each)
   - Normalize each score set to [0, 1] using min-max normalization
   - Merge all candidate IDs
   - Compute: `hybrid_score = vector_weight * norm_vector + bm25_weight * norm_bm25` (use 0 for missing scores)
   - Return top `limit` results with hybrid_score, vector_score, and bm25_score

5. **`rrf_search(query, limit=10, k=60)`** — Reciprocal Rank Fusion:
   - Run both searches
   - For each result in each list: `rrf_score += 1 / (k + rank + 1)` where rank is 0-based position
   - Sum scores for items appearing in both lists
   - Sort by rrf_score descending
   - Return top `limit` with rrf_score

### RRF vs. Weighted: when to use which

- **Weighted** requires score normalization and assumes scores are comparable after normalization. Works well when you can tune the weights.
- **RRF** only uses rank positions, not raw scores. More robust when score distributions differ wildly between systems. The `k` parameter (typically 60) controls how much early ranks are favored.

### How to verify

- Index a few documents, then search. Results should come from both Pinecone and BM25.
- A query with specific technical terms should benefit from BM25 (exact matching).
- A conceptual/paraphrased query should benefit from vector search (semantic similarity).
- Try different `vector_weight`/`bm25_weight` values and observe ranking changes.

---

## Step 5: Add Contextual Retrieval (Optional)

### Task

Use Gemini to enrich each chunk with a contextual prefix before indexing. This prepends a 1-2 sentence description of where the chunk fits within the overall document, significantly improving retrieval quality.

### Function to implement

**`enrich_chunk_with_context(document_title, full_document, chunk)`** — Send a prompt to Gemini asking it to write a 1-2 sentence prefix explaining what the chunk is about in context of the whole document. Return `"{prefix}\n\n{chunk}"`.

**`index_with_contextual_retrieval(doc_id, title, text)`** — Same as `index_document()` but:
- Enrich each chunk before embedding
- Store the enriched text in Pinecone metadata
- Also index enriched text in BM25

### Hints

- Send the document title, first ~3000 chars of the full document, and the chunk to Gemini.
- Use `gemini-2.0-flash` for speed and cost efficiency.
- This adds latency at indexing time but improves retrieval quality significantly.

### How to verify

- Compare search results with and without contextual enrichment on the same document.
- Enriched chunks should have more descriptive text that helps with both keyword and semantic search.

---

## Step 6: Build API and Deploy

### Task

Create an HTTP API and deploy it.

### Endpoints to implement

**`POST /index`**
- Request: `{ "doc_id": string, "title": string, "text": string }`
- Index the document in both Pinecone and BM25. Return stats.

**`POST /search`**
- Request: `{ "query": string, "limit": int (default 10), "vector_weight": float (default 0.7), "bm25_weight": float (default 0.3), "method": "weighted" | "rrf" }`
- Return: `{ "results": [...], "count": int }`

**`GET /health`**
- Return: `{ "status": "ok", "bm25_docs": int }`

### Hints

- **Python:** FastAPI + uvicorn. Install: `fastapi`, `uvicorn`, `pinecone`, `sentence-transformers`.
- **TypeScript:** Hono + `@hono/node-server`. Install: `hono`, `@hono/node-server`, `@pinecone-database/pinecone`.

### How to verify

```bash
# Index a document
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "doc1",
    "title": "Introduction to Hybrid Search",
    "text": "Hybrid search combines the strengths of vector-based semantic search with traditional keyword-based search. Vector search excels at understanding meaning and context, while keyword search is better at exact term matching and handling rare terms. By combining both approaches with weighted scoring, hybrid search achieves better recall and precision than either method alone."
  }'

# Weighted hybrid search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "how does semantic search work with keywords", "limit": 5}'

# RRF search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "vector and keyword combination", "limit": 5, "method": "rrf"}'
```

---

## Deliverables

- [ ] Pinecone index with document embeddings
- [ ] BM25 keyword index with proper tokenization
- [ ] Hybrid search API with weighted scoring
- [ ] Both weighted and RRF fusion methods implemented
- [ ] Deployed to Railway or Render

---

## Extension Challenges

1. **Compare RRF vs. weighted scoring** -- Run the same queries with both methods and document which performs better for different query types (specific terms vs. conceptual questions).

2. **Add Cohere Rerank** -- After hybrid search retrieves top-K candidates, rerank them using the Cohere Rerank API (`rerank-v3.5`) for improved precision.

3. **Implement contextual retrieval** -- Use the contextual retrieval approach from Step 5 to enrich chunks before indexing. Compare retrieval quality with and without enrichment.

4. **Add metadata filtering** -- Extend the search API to accept metadata filters (e.g., `{"category": "api-docs"}`) and apply them to both Pinecone and BM25 searches.

---

## References

- [Pinecone Documentation](https://docs.pinecone.io/)
- [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- [BM25 Explained](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- [Sentence Transformers](https://www.sbert.net/)
- [Ollama Embeddings](https://ollama.com/blog/embedding-models)
