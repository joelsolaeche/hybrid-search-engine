# Day 4: Vector Databases, Embeddings & Semantic Search (8h)

## Learning Objectives

By the end of this day, participants will be able to:

- Understand embeddings at a deep level (geometry, distance metrics, dimensionality)
- Work with Pinecone and PostgreSQL+pgvector in production scenarios
- Implement BM25 keyword search and understand when it outperforms semantic search
- Build hybrid search systems that combine vector and keyword approaches
- Apply contextual retrieval and reranking patterns for higher accuracy
- Build and deploy a hybrid search engine

---

## Table of Contents

1. [Embeddings Deep Dive](#1-embeddings-deep-dive-15h)
2. [Vector Databases](#2-vector-databases-15h)
3. [BM25 & Keyword Search](#3-bm25--keyword-search-1h)
4. [Hybrid Search Architecture](#4-hybrid-search-architecture-15h)
5. [Advanced Retrieval Patterns](#5-advanced-retrieval-patterns-1h)
6. [Lab 04: Hybrid Search Engine](#6-lab-04-hybrid-search-engine-15h)

---

## 1. Embeddings Deep Dive (1.5h)

### 1.1 How Embeddings Work

An embedding is a dense vector representation of text (or images, audio, etc.) in a continuous vector space. Semantically similar inputs land near each other in this space.

**From tokens to vectors**: An embedding model processes input text through a transformer architecture, then maps the final hidden state to a fixed-dimensional vector. This vector encodes the "meaning" of the input.

**Semantic space and distance metrics**:

| Metric | Formula | Range | Best For |
|--------|---------|-------|----------|
| **Cosine similarity** | dot(A,B) / (norm(A) * norm(B)) | [-1, 1] | Normalized comparisons (most common) |
| **Dot product** | sum(A[i] * B[i]) | (-inf, inf) | When magnitude matters |
| **Euclidean distance** | sqrt(sum((A[i] - B[i])^2)) | [0, inf) | Absolute distance in space |

In practice, **cosine similarity** dominates because it is scale-invariant. Two documents about "machine learning" will have high cosine similarity regardless of length.

**Dimensionality and its impact**:
- Higher dimensions = more expressive capacity, but slower search and more storage
- 256 dimensions: lightweight, fast, slightly lossy
- 1024 dimensions: good balance for most use cases
- 3072 dimensions: highest fidelity, expensive to store and search

<details>
<summary>Python: Computing Distance Metrics</summary>

```python
import numpy as np

def cosine_similarity(a: list[float], b: list[float]) -> float:
    a_np, b_np = np.array(a), np.array(b)
    return float(np.dot(a_np, b_np) / (np.linalg.norm(a_np) * np.linalg.norm(b_np)))

def euclidean_distance(a: list[float], b: list[float]) -> float:
    return float(np.linalg.norm(np.array(a) - np.array(b)))

def dot_product(a: list[float], b: list[float]) -> float:
    return float(np.dot(a, b))

# Example
emb_a = [0.1, 0.3, 0.5, 0.7]
emb_b = [0.2, 0.4, 0.4, 0.8]

print(f"Cosine similarity: {cosine_similarity(emb_a, emb_b):.4f}")
print(f"Euclidean distance: {euclidean_distance(emb_a, emb_b):.4f}")
print(f"Dot product:        {dot_product(emb_a, emb_b):.4f}")
```

</details>

<details>
<summary>TypeScript: Computing Distance Metrics</summary>

```typescript
function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

function euclideanDistance(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += (a[i] - b[i]) ** 2;
  }
  return Math.sqrt(sum);
}

function dotProduct(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

// Example
const embA = [0.1, 0.3, 0.5, 0.7];
const embB = [0.2, 0.4, 0.4, 0.8];

console.log(`Cosine similarity: ${cosineSimilarity(embA, embB).toFixed(4)}`);
console.log(`Euclidean distance: ${euclideanDistance(embA, embB).toFixed(4)}`);
console.log(`Dot product:        ${dotProduct(embA, embB).toFixed(4)}`);
```

</details>

### 1.2 Embedding Models Comparison

#### Free Options (Primary Recommendations)

| Model | Dimensions | Speed | Quality | Cost | Notes |
|-------|-----------|-------|---------|------|-------|
| **sentence-transformers (all-MiniLM-L6-v2)** | 384 | Fast | Good | Free (local) | Python, no API key needed |
| **Ollama embeddings (all-minilm)** | 384 | Fast | Good | Free (local) | Both Python & TypeScript, runs via Ollama |
| **Ollama embeddings (nomic-embed-text)** | 768 | Fast | Very Good | Free (local) | Higher quality, both languages |
| **Pinecone inference** | 1024 | Fast | Good | Free (included in Pinecone free tier) | No extra cost if using Pinecone |

#### Paid Alternatives (if budget available)

| Model | Dimensions | Speed | Quality | Cost | Notes |
|-------|-----------|-------|---------|------|-------|
| **Voyage AI (voyage-3)** | 1024 | Fast | Excellent | Paid | Top-tier for code and text |
| **OpenAI (text-embedding-3-small)** | 1536 | Fast | Good | $0.02/1M tokens | Best cost/quality ratio |
| **OpenAI (text-embedding-3-large)** | 3072 | Medium | Very Good | $0.13/1M tokens | Supports dimension reduction |
| **Cohere (embed-v3)** | 1024 | Fast | Excellent | Paid | Strong multilingual support |

**Choosing a model**: For this course, use **sentence-transformers** (Python) or **Ollama embeddings** (TypeScript/Python) -- both are free and run locally with no API key. For higher quality at no cost, try **nomic-embed-text** via Ollama. The paid options (Voyage AI, OpenAI, Cohere) offer best-in-class quality if your project has budget.

<details>
<summary>Python: Generating Embeddings (Free, Local)</summary>

```python
# --- sentence-transformers (Primary - Free, Local) ---
# pip install sentence-transformers
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')  # Downloads model on first run (~80MB)

# Single text
query_embedding = model.encode(["How do I reset my password?"])[0]  # numpy array, length 384

# Batch of documents
docs = [
    "Password reset can be done from the settings page.",
    "Contact support for account lockout issues.",
    "Two-factor authentication adds an extra security layer.",
]
doc_embeddings = model.encode(docs)  # numpy array, shape (3, 384)

# Higher quality model (still free)
model_hq = SentenceTransformer('nomic-ai/nomic-embed-text-v1.5', trust_remote_code=True)
hq_embeddings = model_hq.encode(docs)  # numpy array, shape (3, 768)


# --- Ollama Embeddings (Alternative - Free, Local) ---
# Requires: ollama pull all-minilm
import requests

def ollama_embed(text: str, model: str = "all-minilm") -> list[float]:
    response = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": model, "prompt": text},
    )
    return response.json()["embedding"]  # list[float], length 384

# Single text
query_embedding = ollama_embed("How do I reset my password?")

# Batch (loop or use nomic-embed-text for higher quality)
doc_embeddings = [ollama_embed(doc) for doc in docs]

# With nomic-embed-text (768 dims, higher quality):
# ollama pull nomic-embed-text
query_embedding_hq = ollama_embed("How do I reset my password?", model="nomic-embed-text")
```

</details>

<details>
<summary>TypeScript: Generating Embeddings (Free, Local via Ollama)</summary>

```typescript
// --- Ollama Embeddings (Primary - Free, Local) ---
// Requires: ollama pull all-minilm (or: ollama pull nomic-embed-text)

async function getEmbedding(text: string, model = "all-minilm"): Promise<number[]> {
  const response = await fetch("http://localhost:11434/api/embeddings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, prompt: text }),
  });
  const data = (await response.json()) as { embedding: number[] };
  return data.embedding; // length 384 for all-minilm, 768 for nomic-embed-text
}

// Single text
const queryEmbedding = await getEmbedding("How do I reset my password?");

// Batch of documents
const docs = [
  "Password reset can be done from the settings page.",
  "Contact support for account lockout issues.",
  "Two-factor authentication adds an extra security layer.",
];
const docEmbeddings = await Promise.all(docs.map((doc) => getEmbedding(doc)));

// Higher quality with nomic-embed-text (768 dims):
const hqEmbedding = await getEmbedding(
  "How do I reset my password?",
  "nomic-embed-text"
);
```

</details>

### 1.3 Practical Embedding Strategies

**Chunking before embedding**: Embedding models have input length limits and perform better on focused text. Chunk documents before embedding.

| Chunk Size | Pros | Cons |
|-----------|------|------|
| ~128 tokens | Precise retrieval | Loses context, many chunks |
| ~256 tokens | Good balance | Standard choice |
| ~512 tokens | More context per chunk | Less precise matching |
| ~1024 tokens | Fewer chunks to search | May dilute relevance |

**Metadata enrichment**: Attach metadata (file path, section title, language, date) to each chunk. This enables filtered search later.

**Embedding code vs natural language**: Code and natural language occupy different regions of embedding space. Use models trained on code (e.g., nomic-embed-text handles both code and text well) for code search. For mixed content, embed code with its surrounding comments and docstrings.

**Matryoshka embeddings**: Some models support dimensionality reduction -- a high-dimensional embedding can be truncated to fewer dimensions with minimal quality loss. This trades storage and speed for fidelity. The nomic-embed-text model supports Matryoshka dimensions natively.

---

## 2. Vector Databases (1.5h)

### 2.1 Pinecone

Pinecone is a fully managed vector database. No infrastructure to maintain, scales to billions of vectors. **Pinecone offers a generous free tier** (up to 2GB storage, 100K vectors) which is sufficient for this course and most prototyping.

**Setup and configuration:**

```bash
pip install pinecone
# or
npm install @pinecone-database/pinecone
```

<details>
<summary>Python: Complete Pinecone Operations</summary>

```python
from pinecone import Pinecone, ServerlessSpec
import time

# --- Initialize ---
pc = Pinecone(api_key="your-api-key")  # or use PINECONE_API_KEY env var

# --- Create Index ---
index_name = "document-search"

if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=384,  # Must match your embedding model (384 for all-MiniLM-L6-v2, 768 for nomic-embed-text)
        metric="cosine",  # "cosine", "euclidean", or "dotproduct"
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1",
        ),
    )
    # Wait for index to be ready
    while not pc.describe_index(index_name).status["ready"]:
        time.sleep(1)

index = pc.Index(index_name)

# --- Upsert Vectors ---
# Single vector
index.upsert(
    vectors=[
        {
            "id": "doc-001",
            "values": [0.1, 0.2, 0.3, ...],  # 384-dim embedding (from all-MiniLM-L6-v2)
            "metadata": {
                "source": "faq.md",
                "section": "billing",
                "text": "You can cancel your subscription at any time...",
            },
        }
    ],
    namespace="production",  # Optional: isolate data per tenant/environment
)

# Batch upsert (recommended for large datasets)
vectors_batch = [
    {
        "id": f"doc-{i:04d}",
        "values": embeddings[i],
        "metadata": {"source": sources[i], "text": texts[i]},
    }
    for i in range(len(texts))
]

# Upsert in batches of 100
for i in range(0, len(vectors_batch), 100):
    batch = vectors_batch[i : i + 100]
    index.upsert(vectors=batch, namespace="production")


# --- Query ---
results = index.query(
    vector=query_embedding,       # 384-dim query vector
    top_k=10,                     # Number of results
    include_metadata=True,        # Return metadata with results
    namespace="production",
    filter={                      # Metadata filtering
        "section": {"$eq": "billing"},
    },
)

for match in results["matches"]:
    print(f"Score: {match['score']:.4f} | {match['metadata']['text'][:80]}...")


# --- Metadata Filtering ---
# Pinecone supports rich filter expressions:

# Equality
filter = {"category": {"$eq": "billing"}}

# Numeric range
filter = {"price": {"$gte": 10, "$lte": 100}}

# In list
filter = {"language": {"$in": ["python", "typescript"]}}

# Compound (AND)
filter = {
    "$and": [
        {"category": {"$eq": "billing"}},
        {"date": {"$gte": "2024-01-01"}},
    ]
}


# --- Delete ---
# By ID
index.delete(ids=["doc-001", "doc-002"], namespace="production")

# By metadata filter
index.delete(
    filter={"source": {"$eq": "deprecated.md"}},
    namespace="production",
)

# Delete entire namespace
index.delete(delete_all=True, namespace="staging")


# --- Index Stats ---
stats = index.describe_index_stats()
print(f"Total vectors: {stats['total_vector_count']}")
print(f"Namespaces: {stats['namespaces']}")
```

</details>

<details>
<summary>TypeScript: Complete Pinecone Operations</summary>

```typescript
import { Pinecone } from "@pinecone-database/pinecone";

// --- Initialize ---
const pc = new Pinecone({ apiKey: "your-api-key" });

// --- Create Index ---
const indexName = "document-search";

const existingIndexes = await pc.listIndexes();
if (!existingIndexes.indexes?.some((idx) => idx.name === indexName)) {
  await pc.createIndex({
    name: indexName,
    dimension: 384, // Must match your embedding model (384 for all-minilm, 768 for nomic-embed-text)
    metric: "cosine",
    spec: {
      serverless: {
        cloud: "aws",
        region: "us-east-1",
      },
    },
  });

  // Wait for readiness
  await new Promise((resolve) => setTimeout(resolve, 5000));
}

const index = pc.index(indexName);

// --- Upsert Vectors ---
await index.namespace("production").upsert([
  {
    id: "doc-001",
    values: [0.1, 0.2, 0.3 /* ... 384 dims */],
    metadata: {
      source: "faq.md",
      section: "billing",
      text: "You can cancel your subscription at any time...",
    },
  },
]);

// Batch upsert
const vectors = texts.map((text, i) => ({
  id: `doc-${i.toString().padStart(4, "0")}`,
  values: embeddings[i],
  metadata: { source: sources[i], text },
}));

// Upsert in batches of 100
for (let i = 0; i < vectors.length; i += 100) {
  const batch = vectors.slice(i, i + 100);
  await index.namespace("production").upsert(batch);
}


// --- Query ---
const results = await index.namespace("production").query({
  vector: queryEmbedding,
  topK: 10,
  includeMetadata: true,
  filter: {
    section: { $eq: "billing" },
  },
});

for (const match of results.matches) {
  const text = (match.metadata?.text as string) ?? "";
  console.log(`Score: ${match.score?.toFixed(4)} | ${text.slice(0, 80)}...`);
}


// --- Delete ---
await index.namespace("production").deleteOne("doc-001");

await index.namespace("production").deleteMany({
  filter: { source: { $eq: "deprecated.md" } },
});

// Delete entire namespace
await index.namespace("staging").deleteAll();


// --- Index Stats ---
const stats = await index.describeIndexStats();
console.log(`Total vectors: ${stats.totalRecordCount}`);
console.log(`Namespaces:`, stats.namespaces);
```

</details>

**Serverless vs pod-based**:
- **Serverless**: Pay per query, auto-scales, best for variable workloads. Recommended for most new projects.
- **Pod-based**: Fixed capacity, lower latency at scale, predictable costs. Choose when you have consistent high-volume traffic.

### 2.2 PostgreSQL + pgvector

If you already run PostgreSQL, pgvector lets you add vector search without another service.

**Setup:**

```sql
-- Enable the extension (requires pgvector installed on the server)
CREATE EXTENSION IF NOT EXISTS vector;

-- Create a table with a vector column
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    metadata JSONB,
    embedding vector(384),  -- Dimension must match your model (384 for all-MiniLM-L6-v2)
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Create an index for fast similarity search
-- HNSW: faster queries, more memory, recommended for most cases
CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- IVFFlat: less memory, requires training, good for very large datasets
-- CREATE INDEX ON documents USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
```

<details>
<summary>Python: pgvector with psycopg2</summary>

```python
import psycopg2
from pgvector.psycopg2 import register_vector
import json

# --- Connect ---
conn = psycopg2.connect(
    host="localhost",
    database="mydb",
    user="postgres",
    password="password",
)
register_vector(conn)

# --- Insert ---
def insert_document(content: str, embedding: list[float], metadata: dict = None):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (content, embedding, metadata)
            VALUES (%s, %s, %s)
            RETURNING id
            """,
            (content, embedding, json.dumps(metadata) if metadata else None),
        )
        conn.commit()
        return cur.fetchone()[0]


# --- Vector Search ---
def vector_search(query_embedding: list[float], top_k: int = 5, filter_metadata: dict = None) -> list[dict]:
    with conn.cursor() as cur:
        # Basic vector search with cosine distance
        if filter_metadata:
            cur.execute(
                """
                SELECT id, content, metadata, 1 - (embedding <=> %s::vector) AS similarity
                FROM documents
                WHERE metadata @> %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (query_embedding, json.dumps(filter_metadata), query_embedding, top_k),
            )
        else:
            cur.execute(
                """
                SELECT id, content, metadata, 1 - (embedding <=> %s::vector) AS similarity
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (query_embedding, query_embedding, top_k),
            )

        rows = cur.fetchall()
        return [
            {
                "id": row[0],
                "content": row[1],
                "metadata": row[2],
                "similarity": float(row[3]),
            }
            for row in rows
        ]


# --- Distance Operators ---
# <=>  Cosine distance
# <->  Euclidean distance (L2)
# <#>  Negative inner product (for dot product similarity)

# Euclidean distance search
# SELECT *, embedding <-> %s::vector AS distance FROM documents ORDER BY distance LIMIT 5;

# Inner product search
# SELECT *, (embedding <#> %s::vector) * -1 AS similarity FROM documents ORDER BY embedding <#> %s::vector LIMIT 5;
```

</details>

<details>
<summary>TypeScript: pgvector with Drizzle ORM</summary>

```typescript
import { drizzle } from "drizzle-orm/node-postgres";
import { pgTable, serial, text, jsonb, index } from "drizzle-orm/pg-core";
import { vector } from "drizzle-orm/pg-core";  // Drizzle supports vector type
import { sql } from "drizzle-orm";
import { Pool } from "pg";

// --- Schema ---
const documents = pgTable(
  "documents",
  {
    id: serial("id").primaryKey(),
    content: text("content").notNull(),
    metadata: jsonb("metadata"),
    embedding: vector("embedding", { dimensions: 384 }),
  },
  (table) => ({
    embeddingIdx: index("embedding_idx").using(
      "hnsw",
      table.embedding.op("vector_cosine_ops")
    ),
  })
);

// --- Connect ---
const pool = new Pool({
  connectionString: "postgresql://postgres:password@localhost:5432/mydb",
});
const db = drizzle(pool);

// --- Insert ---
async function insertDocument(
  content: string,
  embedding: number[],
  metadata?: Record<string, unknown>
): Promise<number> {
  const result = await db
    .insert(documents)
    .values({ content, embedding, metadata })
    .returning({ id: documents.id });
  return result[0].id;
}

// --- Vector Search (raw SQL for similarity) ---
async function vectorSearch(
  queryEmbedding: number[],
  topK = 5
): Promise<Array<{ id: number; content: string; similarity: number }>> {
  const embeddingStr = `[${queryEmbedding.join(",")}]`;

  const results = await db.execute(sql`
    SELECT id, content, metadata,
           1 - (embedding <=> ${embeddingStr}::vector) AS similarity
    FROM documents
    ORDER BY embedding <=> ${embeddingStr}::vector
    LIMIT ${topK}
  `);

  return results.rows.map((row: any) => ({
    id: row.id,
    content: row.content,
    similarity: parseFloat(row.similarity),
  }));
}
```

</details>

<details>
<summary>TypeScript: pgvector with raw pg client</summary>

```typescript
import { Pool } from "pg";

const pool = new Pool({
  connectionString: "postgresql://postgres:password@localhost:5432/mydb",
});

async function setup(): Promise<void> {
  const client = await pool.connect();
  try {
    await client.query("CREATE EXTENSION IF NOT EXISTS vector");
    await client.query(`
      CREATE TABLE IF NOT EXISTS documents (
        id SERIAL PRIMARY KEY,
        content TEXT NOT NULL,
        metadata JSONB,
        embedding vector(384),
        created_at TIMESTAMPTZ DEFAULT NOW()
      )
    `);
    await client.query(`
      CREATE INDEX IF NOT EXISTS documents_embedding_idx
      ON documents USING hnsw (embedding vector_cosine_ops)
      WITH (m = 16, ef_construction = 64)
    `);
  } finally {
    client.release();
  }
}

async function insertDocument(
  content: string,
  embedding: number[],
  metadata?: Record<string, unknown>
): Promise<number> {
  const embStr = `[${embedding.join(",")}]`;
  const result = await pool.query(
    `INSERT INTO documents (content, embedding, metadata)
     VALUES ($1, $2::vector, $3)
     RETURNING id`,
    [content, embStr, metadata ? JSON.stringify(metadata) : null]
  );
  return result.rows[0].id;
}

async function vectorSearch(
  queryEmbedding: number[],
  topK = 5,
  metadataFilter?: Record<string, unknown>
): Promise<
  Array<{ id: number; content: string; metadata: unknown; similarity: number }>
> {
  const embStr = `[${queryEmbedding.join(",")}]`;

  let query: string;
  let params: unknown[];

  if (metadataFilter) {
    query = `
      SELECT id, content, metadata,
             1 - (embedding <=> $1::vector) AS similarity
      FROM documents
      WHERE metadata @> $3
      ORDER BY embedding <=> $1::vector
      LIMIT $2
    `;
    params = [embStr, topK, JSON.stringify(metadataFilter)];
  } else {
    query = `
      SELECT id, content, metadata,
             1 - (embedding <=> $1::vector) AS similarity
      FROM documents
      ORDER BY embedding <=> $1::vector
      LIMIT $2
    `;
    params = [embStr, topK];
  }

  const result = await pool.query(query, params);
  return result.rows.map((row) => ({
    id: row.id,
    content: row.content,
    metadata: row.metadata,
    similarity: parseFloat(row.similarity),
  }));
}
```

</details>

**Indexing strategies:**

| Index Type | Build Time | Query Time | Memory | Best For |
|-----------|-----------|-----------|--------|----------|
| **None (exact)** | None | O(n) | Low | < 10K vectors |
| **IVFFlat** | Medium | Fast | Low | Large datasets, memory-constrained |
| **HNSW** | Slow | Very Fast | High | Most production use cases |

**When to choose pgvector over a dedicated vector DB**: If you already run PostgreSQL, pgvector avoids adding another service. It handles millions of vectors well. Choose a dedicated vector DB (Pinecone, Qdrant, Weaviate) when you need billions of vectors, advanced sharding, or do not already use PostgreSQL.

### 2.3 Comparison Matrix

| Feature | Pinecone | pgvector | ChromaDB |
|---------|----------|----------|----------|
| **Hosting** | Fully managed | Self-hosted or managed Postgres | Embedded (in-process) |
| **Scale** | Billions of vectors | Millions of vectors | Thousands of vectors |
| **Metadata Filtering** | Advanced ($and, $or, ranges) | Full SQL (JSONB @>, indexes) | Basic key-value |
| **Index Types** | Proprietary (automatic) | IVFFlat, HNSW | HNSW |
| **Cost** | Free tier available; paid: pay-per-query (serverless) or pods | Postgres hosting cost (free self-hosted) | Free (open source) |
| **Latency** | ~50ms P99 | Depends on setup | < 10ms (local) |
| **Best For** | Production SaaS, multi-tenant | Teams already on Postgres | Prototyping, notebooks |
| **Hybrid Search** | Metadata filters only | Full-text via tsvector | Basic |
| **Backup/Recovery** | Managed | Postgres tooling | Manual |

---

## 3. BM25 & Keyword Search (1h)

### 3.1 Understanding BM25

BM25 (Best Matching 25) is the standard algorithm for keyword-based search. It is an evolution of TF-IDF.

**TF-IDF foundations**:
- **Term Frequency (TF)**: How often does the term appear in the document?
- **Inverse Document Frequency (IDF)**: How rare is the term across all documents?
- A term that appears frequently in one document but rarely across the corpus is highly discriminative.

**BM25 scoring (simplified)**:

```
score(D, Q) = SUM over each query term t:
    IDF(t) * (tf(t, D) * (k1 + 1)) / (tf(t, D) + k1 * (1 - b + b * |D| / avgdl))
```

Where:
- `k1` (typically 1.2-2.0): controls term frequency saturation
- `b` (typically 0.75): controls document length normalization
- `|D|`: document length
- `avgdl`: average document length across the corpus

The key insight: BM25 has **diminishing returns** for term frequency. Repeating a word 100 times does not score 100x better than once. This makes it more robust than raw TF-IDF.

**When keyword search beats semantic search**:
- Exact terms: product names, error codes, API endpoints
- Proper nouns: "John Smith", "Pinecone", "pgvector"
- Code identifiers: function names, variable names, class names
- Dates and numbers: "2024-03-15", "error 404"
- Acronyms: "HNSW", "BM25", "LLM"

### 3.2 Implementation

<details>
<summary>Python: BM25 with rank_bm25</summary>

```python
from rank_bm25 import BM25Okapi
import re

# --- Tokenization ---
def tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer. For production, use spaCy or similar."""
    return re.findall(r'\w+', text.lower())


# --- Build BM25 Index ---
documents = [
    "Python is a popular programming language for machine learning.",
    "TypeScript adds static types to JavaScript for better tooling.",
    "Neo4j is a graph database that uses Cypher as its query language.",
    "PostgreSQL with pgvector enables vector similarity search in SQL.",
    "BM25 is a ranking function used in information retrieval.",
    "Pinecone is a managed vector database for production workloads.",
]

tokenized_docs = [tokenize(doc) for doc in documents]
bm25 = BM25Okapi(tokenized_docs)


# --- Search ---
def bm25_search(query: str, top_k: int = 5) -> list[dict]:
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    # Get top-k indices
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:  # Only include matches
            results.append({
                "document": documents[idx],
                "score": float(scores[idx]),
                "index": idx,
            })
    return results


# Example
results = bm25_search("vector database SQL")
for r in results:
    print(f"  Score: {r['score']:.4f} | {r['document'][:60]}...")

# Output:
#   Score: 1.2345 | PostgreSQL with pgvector enables vector similarity search...
#   Score: 0.8765 | Pinecone is a managed vector database for production work...
```

</details>

<details>
<summary>TypeScript: BM25 Implementation</summary>

```typescript
// --- Simple BM25 Implementation ---
class BM25 {
  private docs: string[][];
  private docCount: number;
  private avgDocLength: number;
  private docFreqs: Map<string, number>;  // term -> number of docs containing it
  private docLengths: number[];
  private k1: number;
  private b: number;

  constructor(documents: string[][], k1 = 1.5, b = 0.75) {
    this.docs = documents;
    this.docCount = documents.length;
    this.k1 = k1;
    this.b = b;

    // Compute document lengths
    this.docLengths = documents.map((doc) => doc.length);
    this.avgDocLength =
      this.docLengths.reduce((a, b) => a + b, 0) / this.docCount;

    // Compute document frequencies
    this.docFreqs = new Map();
    for (const doc of documents) {
      const uniqueTerms = new Set(doc);
      for (const term of uniqueTerms) {
        this.docFreqs.set(term, (this.docFreqs.get(term) ?? 0) + 1);
      }
    }
  }

  private idf(term: string): number {
    const df = this.docFreqs.get(term) ?? 0;
    return Math.log(
      (this.docCount - df + 0.5) / (df + 0.5) + 1
    );
  }

  score(queryTerms: string[]): number[] {
    const scores = new Array(this.docCount).fill(0);

    for (const term of queryTerms) {
      const idfScore = this.idf(term);

      for (let i = 0; i < this.docCount; i++) {
        const tf = this.docs[i].filter((t) => t === term).length;
        const docLen = this.docLengths[i];

        const numerator = tf * (this.k1 + 1);
        const denominator =
          tf + this.k1 * (1 - this.b + this.b * (docLen / this.avgDocLength));

        scores[i] += idfScore * (numerator / denominator);
      }
    }

    return scores;
  }
}


// --- Tokenize ---
function tokenize(text: string): string[] {
  return text.toLowerCase().match(/\w+/g) ?? [];
}


// --- Usage ---
const documents = [
  "Python is a popular programming language for machine learning.",
  "TypeScript adds static types to JavaScript for better tooling.",
  "Neo4j is a graph database that uses Cypher as its query language.",
  "PostgreSQL with pgvector enables vector similarity search in SQL.",
  "BM25 is a ranking function used in information retrieval.",
  "Pinecone is a managed vector database for production workloads.",
];

const tokenizedDocs = documents.map(tokenize);
const bm25 = new BM25(tokenizedDocs);

function bm25Search(
  query: string,
  topK = 5
): Array<{ document: string; score: number }> {
  const queryTokens = tokenize(query);
  const scores = bm25.score(queryTokens);

  const indexed = scores
    .map((score, i) => ({ score, i }))
    .filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);

  return indexed.map(({ score, i }) => ({
    document: documents[i],
    score,
  }));
}

const results = bm25Search("vector database SQL");
for (const r of results) {
  console.log(`  Score: ${r.score.toFixed(4)} | ${r.document.slice(0, 60)}...`);
}
```

</details>

<details>
<summary>PostgreSQL: Built-in Full-Text Search</summary>

```sql
-- Add a tsvector column for full-text search
ALTER TABLE documents ADD COLUMN tsv tsvector;

-- Populate from content
UPDATE documents SET tsv = to_tsvector('english', content);

-- Create a GIN index for fast full-text search
CREATE INDEX documents_tsv_idx ON documents USING gin(tsv);

-- Auto-update tsvector on insert/update
CREATE OR REPLACE FUNCTION update_tsv() RETURNS TRIGGER AS $$
BEGIN
    NEW.tsv := to_tsvector('english', NEW.content);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER tsv_update BEFORE INSERT OR UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION update_tsv();

-- Search with ranking
SELECT id, content,
       ts_rank(tsv, plainto_tsquery('english', 'vector database')) AS rank
FROM documents
WHERE tsv @@ plainto_tsquery('english', 'vector database')
ORDER BY rank DESC
LIMIT 10;

-- Phrase search
SELECT * FROM documents
WHERE tsv @@ phraseto_tsquery('english', 'vector similarity search');

-- Combine with vector search (hybrid in SQL)
SELECT id, content,
       1 - (embedding <=> query_vec::vector) AS vector_score,
       ts_rank(tsv, query_tsq) AS text_score,
       0.7 * (1 - (embedding <=> query_vec::vector)) + 0.3 * ts_rank(tsv, query_tsq) AS hybrid_score
FROM documents,
     (SELECT '[0.1, 0.2, ...]'::vector AS query_vec,
             plainto_tsquery('english', 'vector database') AS query_tsq) q
WHERE tsv @@ query_tsq OR (embedding <=> query_vec) < 0.5
ORDER BY hybrid_score DESC
LIMIT 10;
```

</details>

### 3.3 When to Use What

| Scenario | Best Approach | Why |
|----------|--------------|-----|
| "How do I reset my password?" | Semantic | Concept matching: "reset" ~ "change" ~ "update" |
| "error ECONNREFUSED port 5432" | BM25 | Exact error code and port number |
| "authentication flow" | Semantic | Conceptual search across paraphrases |
| "function handleWebhook" | BM25 | Exact identifier name |
| "payments team on-call" | Hybrid | "payments team" is exact; "on-call" is conceptual |
| User-facing search bar | Hybrid | Users type a mix of keywords and natural language |

Rule of thumb: **if the query contains proper nouns, code identifiers, or exact terms, BM25 should be part of the pipeline**.

---

## 4. Hybrid Search Architecture (1.5h)

### 4.1 Combining Vector + Keyword

Two main strategies for combining results:

**Weighted scoring:**

```
finalScore = alpha * vectorScore + (1 - alpha) * bm25Score
```

Where alpha is typically 0.5--0.7. Requires normalizing both score distributions to the same range first.

**Reciprocal Rank Fusion (RRF):**

```
RRF_score(d) = SUM over each ranker r:
    1 / (k + rank_r(d))
```

Where `k` is a constant (typically 60). RRF is rank-based, so it does not require score normalization. It is simpler and often works just as well.

### 4.2 Implementation

<details>
<summary>Python: Complete Hybrid Search System</summary>

```python
import numpy as np
from rank_bm25 import BM25Okapi
from dataclasses import dataclass
from typing import Optional

from sentence_transformers import SentenceTransformer


@dataclass
class Document:
    id: str
    content: str
    metadata: dict


@dataclass
class SearchResult:
    document: Document
    score: float
    vector_score: float
    text_score: float


class HybridSearchEngine:
    """Combines vector similarity search with BM25 keyword search."""

    def __init__(
        self,
        alpha: float = 0.6,  # Weight for vector search
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.alpha = alpha
        self.model = SentenceTransformer(embedding_model)  # Free, local

        self.documents: list[Document] = []
        self.embeddings: list[list[float]] = []
        self.bm25: Optional[BM25Okapi] = None
        self.tokenized_docs: list[list[str]] = []

    def add_documents(self, documents: list[Document]):
        """Index a batch of documents."""
        self.documents.extend(documents)

        # Generate embeddings (free, local)
        texts = [doc.content for doc in documents]
        new_embeddings = self.model.encode(texts).tolist()
        self.embeddings.extend(new_embeddings)

        # Build BM25 index
        new_tokenized = [self._tokenize(doc.content) for doc in documents]
        self.tokenized_docs.extend(new_tokenized)
        self.bm25 = BM25Okapi(self.tokenized_docs)

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Hybrid search combining vector and BM25."""
        if not self.documents:
            return []

        # Vector search (free, local)
        query_embedding = self.model.encode([query])[0].tolist()
        vector_scores = self._compute_vector_scores(query_embedding)

        # BM25 search
        bm25_scores = self._compute_bm25_scores(query)

        # Normalize scores to [0, 1]
        vector_scores = self._normalize(vector_scores)
        bm25_scores = self._normalize(bm25_scores)

        # Combine with weighted scoring
        combined_scores = [
            self.alpha * v + (1 - self.alpha) * b
            for v, b in zip(vector_scores, bm25_scores)
        ]

        # Rank and return top-k
        scored_indices = sorted(
            range(len(combined_scores)),
            key=lambda i: combined_scores[i],
            reverse=True,
        )[:top_k]

        return [
            SearchResult(
                document=self.documents[i],
                score=combined_scores[i],
                vector_score=vector_scores[i],
                text_score=bm25_scores[i],
            )
            for i in scored_indices
            if combined_scores[i] > 0
        ]

    def _compute_vector_scores(self, query_embedding: list[float]) -> list[float]:
        """Cosine similarity between query and all document embeddings."""
        query = np.array(query_embedding)
        scores = []
        for emb in self.embeddings:
            doc = np.array(emb)
            similarity = np.dot(query, doc) / (np.linalg.norm(query) * np.linalg.norm(doc))
            scores.append(float(similarity))
        return scores

    def _compute_bm25_scores(self, query: str) -> list[float]:
        """BM25 scores for the query against all documents."""
        tokens = self._tokenize(query)
        return list(self.bm25.get_scores(tokens))

    @staticmethod
    def _normalize(scores: list[float]) -> list[float]:
        """Normalize scores to [0, 1] using min-max scaling."""
        if not scores:
            return scores
        min_s, max_s = min(scores), max(scores)
        if max_s == min_s:
            return [0.0] * len(scores)
        return [(s - min_s) / (max_s - min_s) for s in scores]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        import re
        return re.findall(r'\w+', text.lower())


# --- Reciprocal Rank Fusion Alternative ---
def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Combine multiple ranked lists using RRF.

    Each ranked_list is a list of (doc_id, score) tuples, sorted by score descending.
    """
    rrf_scores: dict[str, float] = {}

    for ranked_list in ranked_lists:
        for rank, (doc_id, _score) in enumerate(ranked_list, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (k + rank)

    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


# --- Usage ---
engine = HybridSearchEngine(alpha=0.6)

docs = [
    Document("1", "Python is widely used for machine learning and data science.", {"topic": "programming"}),
    Document("2", "TypeScript provides type safety for JavaScript applications.", {"topic": "programming"}),
    Document("3", "pgvector adds vector similarity search to PostgreSQL.", {"topic": "databases"}),
    Document("4", "BM25 is the standard algorithm for keyword-based search.", {"topic": "search"}),
]

engine.add_documents(docs)
results = engine.search("vector search in PostgreSQL", top_k=3)

for r in results:
    print(f"Score: {r.score:.4f} (vec: {r.vector_score:.4f}, bm25: {r.text_score:.4f})")
    print(f"  {r.document.content[:80]}...")
```

</details>

<details>
<summary>TypeScript: Complete Hybrid Search System</summary>

```typescript
interface Document {
  id: string;
  content: string;
  metadata: Record<string, unknown>;
}

interface SearchResult {
  document: Document;
  score: number;
  vectorScore: number;
  textScore: number;
}

class HybridSearchEngine {
  private alpha: number;
  private documents: Document[] = [];
  private embeddings: number[][] = [];
  private bm25: BM25 | null = null; // BM25 class from Section 3

  constructor(alpha = 0.6) {
    this.alpha = alpha;
  }

  async addDocuments(docs: Document[]): Promise<void> {
    this.documents.push(...docs);

    // Generate embeddings (free, local via Ollama)
    const texts = docs.map((d) => d.content);
    const newEmbeddings = await Promise.all(texts.map((t) => getEmbedding(t)));
    this.embeddings.push(...newEmbeddings);

    // Rebuild BM25 index
    const allTokenized = this.documents.map((d) => tokenize(d.content));
    this.bm25 = new BM25(allTokenized);
  }

  async search(query: string, topK = 10): Promise<SearchResult[]> {
    if (this.documents.length === 0) return [];

    // Vector search (free, local via Ollama)
    const queryEmbedding = await getEmbedding(query);
    let vectorScores = this.documents.map((_, i) =>
      cosineSimilarity(queryEmbedding, this.embeddings[i])
    );

    // BM25 search
    let bm25Scores = this.bm25!.score(tokenize(query));

    // Normalize
    vectorScores = normalize(vectorScores);
    bm25Scores = normalize(bm25Scores);

    // Combine
    const combined = vectorScores.map(
      (v, i) => this.alpha * v + (1 - this.alpha) * bm25Scores[i]
    );

    // Rank
    const indices = combined
      .map((score, i) => ({ score, i }))
      .filter((item) => item.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);

    return indices.map(({ score, i }) => ({
      document: this.documents[i],
      score,
      vectorScore: vectorScores[i],
      textScore: bm25Scores[i],
    }));
  }
}

function normalize(scores: number[]): number[] {
  const min = Math.min(...scores);
  const max = Math.max(...scores);
  if (max === min) return scores.map(() => 0);
  return scores.map((s) => (s - min) / (max - min));
}


// --- Reciprocal Rank Fusion ---
function reciprocalRankFusion(
  rankedLists: Array<Array<{ id: string; score: number }>>,
  k = 60
): Array<{ id: string; score: number }> {
  const rrfScores = new Map<string, number>();

  for (const list of rankedLists) {
    for (let rank = 0; rank < list.length; rank++) {
      const { id } = list[rank];
      rrfScores.set(id, (rrfScores.get(id) ?? 0) + 1 / (k + rank + 1));
    }
  }

  return Array.from(rrfScores.entries())
    .map(([id, score]) => ({ id, score }))
    .sort((a, b) => b.score - a.score);
}


// --- Usage ---
async function main() {
  const engine = new HybridSearchEngine(0.6);

  await engine.addDocuments([
    { id: "1", content: "Python is widely used for ML.", metadata: {} },
    { id: "2", content: "TypeScript provides type safety.", metadata: {} },
    { id: "3", content: "pgvector adds vector search to PostgreSQL.", metadata: {} },
    { id: "4", content: "BM25 is the standard for keyword search.", metadata: {} },
  ]);

  const results = await engine.search("vector search in PostgreSQL", 3);
  for (const r of results) {
    console.log(
      `Score: ${r.score.toFixed(4)} (vec: ${r.vectorScore.toFixed(4)}, bm25: ${r.textScore.toFixed(4)})`
    );
    console.log(`  ${r.document.content.slice(0, 80)}...`);
  }
}
```

</details>

### 4.3 Contextual Retrieval

Standard chunking loses context. A chunk like "The function returns a list of users" tells you nothing about which function or which service.

**Contextual retrieval** adds context to each chunk before embedding:

1. For each chunk, ask an LLM: "Given this full document, provide a brief context for the following chunk."
2. Prepend the context to the chunk text
3. Embed the context-enriched chunk

This significantly improves retrieval accuracy because the embedding now captures the chunk's role within the document.

<details>
<summary>Python: Contextual Retrieval</summary>

```python
import os
import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
llm = genai.GenerativeModel("gemini-2.0-flash")


def add_context_to_chunk(document: str, chunk: str) -> str:
    """Use Gemini to generate context for a chunk within its document."""
    response = llm.generate_content(
        f"""<document>
{document}
</document>

Here is a chunk from that document:
<chunk>
{chunk}
</chunk>

Provide a brief context (1-2 sentences) that situates this chunk within the document. Focus on:
- What section or topic this belongs to
- Key entities or concepts referenced
- Any important context that would help understand this chunk in isolation

Return ONLY the context, nothing else."""
    )

    context = response.text.strip()
    return f"{context}\n\n{chunk}"


def contextual_chunking_pipeline(document: str, chunks: list[str]) -> list[str]:
    """Enrich all chunks with document-level context."""
    enriched = []
    for chunk in chunks:
        enriched_chunk = add_context_to_chunk(document, chunk)
        enriched.append(enriched_chunk)
    return enriched


# Example
document = """
# Authentication Service API

## Overview
The auth service handles user login, registration, and token management.

## Endpoints

### POST /login
Authenticates a user with email and password. Returns a JWT access token
and a refresh token. The access token expires in 15 minutes.

### POST /register
Creates a new user account. Requires email, password, and name.
Sends a verification email via the notification service.

### POST /refresh
Exchanges a valid refresh token for a new access token.
"""

chunks = [
    "Authenticates a user with email and password. Returns a JWT access token and a refresh token. The access token expires in 15 minutes.",
    "Creates a new user account. Requires email, password, and name. Sends a verification email via the notification service.",
    "Exchanges a valid refresh token for a new access token.",
]

enriched = contextual_chunking_pipeline(document, chunks)

# enriched[0] might become:
# "This chunk describes the POST /login endpoint of the Authentication Service API,
# which handles user authentication and JWT token issuance.
#
# Authenticates a user with email and password. Returns a JWT access token
# and a refresh token. The access token expires in 15 minutes."
```

</details>

<details>
<summary>TypeScript: Contextual Retrieval</summary>

```typescript
import { GoogleGenerativeAI } from "@google/generative-ai";

const genAI = new GoogleGenerativeAI(process.env.GOOGLE_API_KEY!);
const llm = genAI.getGenerativeModel({ model: "gemini-2.0-flash" });

async function addContextToChunk(
  document: string,
  chunk: string
): Promise<string> {
  const response = await llm.generateContent(
    `<document>
${document}
</document>

Here is a chunk from that document:
<chunk>
${chunk}
</chunk>

Provide a brief context (1-2 sentences) that situates this chunk within the document. Focus on:
- What section or topic this belongs to
- Key entities or concepts referenced
- Any important context that would help understand this chunk in isolation

Return ONLY the context, nothing else.`
  );

  const context = response.response.text()?.trim() ?? "";
  return `${context}\n\n${chunk}`;
}

async function contextualChunkingPipeline(
  document: string,
  chunks: string[]
): Promise<string[]> {
  // Process chunks in parallel (with concurrency limit)
  const concurrencyLimit = 5;
  const enriched: string[] = new Array(chunks.length);

  for (let i = 0; i < chunks.length; i += concurrencyLimit) {
    const batch = chunks.slice(i, i + concurrencyLimit);
    const results = await Promise.all(
      batch.map((chunk) => addContextToChunk(document, chunk))
    );
    for (let j = 0; j < results.length; j++) {
      enriched[i + j] = results[j];
    }
  }

  return enriched;
}
```

</details>

Reference: [Contextual Retrieval technique](https://www.anthropic.com/news/contextual-retrieval) (originally described by Anthropic; we use Gemini as the LLM here)

---

## 5. Advanced Retrieval Patterns (1h)

### 5.1 Query Transformation

Raw user queries are often suboptimal for retrieval. Transform them before searching.

**Query expansion**: Generate multiple reformulations of the query and search with all of them.

<details>
<summary>Python: Query Expansion</summary>

```python
import os
import json
import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
llm = genai.GenerativeModel("gemini-2.0-flash")


def expand_query(query: str, n_expansions: int = 3) -> list[str]:
    """Generate multiple reformulations of a query for broader recall."""
    response = llm.generate_content(
        f"""Generate {n_expansions} alternative phrasings of this search query.
Each should capture the same intent but use different words/perspectives.
Return a JSON array of strings.

Query: {query}

Return ONLY the JSON array."""
    )

    expansions = json.loads(response.text)
    return [query] + expansions  # Include original


def multi_query_search(
    engine: HybridSearchEngine,
    query: str,
    top_k: int = 10,
) -> list[SearchResult]:
    """Search with expanded queries and deduplicate results."""
    queries = expand_query(query)
    all_results: dict[str, SearchResult] = {}

    for q in queries:
        results = engine.search(q, top_k=top_k)
        for r in results:
            doc_id = r.document.id
            if doc_id not in all_results or r.score > all_results[doc_id].score:
                all_results[doc_id] = r

    return sorted(all_results.values(), key=lambda r: r.score, reverse=True)[:top_k]
```

</details>

**HyDE (Hypothetical Document Embeddings)**: Instead of embedding the query directly, ask the LLM to generate a hypothetical answer, then embed that answer. The hypothetical answer is closer in embedding space to actual relevant documents than the query itself.

<details>
<summary>Python: HyDE</summary>

```python
def hyde_search(
    engine: HybridSearchEngine,
    query: str,
    top_k: int = 10,
) -> list[SearchResult]:
    """Generate a hypothetical answer and use it for retrieval."""
    response = llm.generate_content(
        f"""Write a short, factual paragraph that would answer this question.
Write as if you are an expert. Do not hedge or say "I don't know."

Question: {query}"""
    )

    hypothetical_answer = response.text

    # Search using the hypothetical answer as the query
    return engine.search(hypothetical_answer, top_k=top_k)
```

</details>

<details>
<summary>TypeScript: HyDE</summary>

```typescript
async function hydeSearch(
  engine: HybridSearchEngine,
  query: string,
  topK = 10
): Promise<SearchResult[]> {
  const response = await llm.generateContent(
    `Write a short, factual paragraph that would answer this question.
Write as if you are an expert. Do not hedge or say "I don't know."

Question: ${query}`
  );

  const hypotheticalAnswer = response.response.text() ?? query;

  return engine.search(hypotheticalAnswer, topK);
}
```

</details>

### 5.2 Reranking

Initial retrieval (vector search, BM25, or hybrid) casts a wide net. Reranking refines the results using a more expensive, more accurate model.

**Why reranking improves results**:
- Bi-encoder (embedding models): Encode query and document independently. Fast but cannot model fine-grained query-document interactions.
- Cross-encoder (reranking models): Process query and document together. Slow but captures nuanced relevance signals.

A common pipeline: Retrieve 50-100 candidates with embeddings, then rerank the top candidates with a cross-encoder to get the final top-10.

<details>
<summary>Python: Reranking with Cohere</summary>

```python
import cohere

co = cohere.Client()


def rerank_results(
    query: str,
    documents: list[str],
    top_n: int = 10,
) -> list[dict]:
    """Rerank documents using Cohere's reranking model."""
    response = co.rerank(
        query=query,
        documents=documents,
        model="rerank-english-v3.0",
        top_n=top_n,
    )

    return [
        {
            "index": result.index,
            "document": documents[result.index],
            "relevance_score": result.relevance_score,
        }
        for result in response.results
    ]


# Integration with hybrid search
def search_with_reranking(
    engine: HybridSearchEngine,
    query: str,
    initial_k: int = 50,
    final_k: int = 10,
) -> list[dict]:
    """Two-stage retrieval: hybrid search then rerank."""
    # Stage 1: Broad retrieval
    initial_results = engine.search(query, top_k=initial_k)
    documents = [r.document.content for r in initial_results]

    # Stage 2: Rerank
    reranked = rerank_results(query, documents, top_n=final_k)

    return [
        {
            "document": initial_results[r["index"]].document,
            "hybrid_score": initial_results[r["index"]].score,
            "rerank_score": r["relevance_score"],
        }
        for r in reranked
    ]
```

</details>

**Using an LLM as reranker**: For cases where you do not want an additional API dependency, an LLM like Gemini can rerank results.

<details>
<summary>Python: Gemini as Reranker</summary>

```python
def llm_rerank(
    query: str,
    documents: list[str],
    top_n: int = 5,
) -> list[int]:
    """Use Gemini to rerank documents by relevance."""
    doc_list = "\n".join(
        f"[{i}] {doc[:200]}" for i, doc in enumerate(documents)
    )

    response = llm.generate_content(
        f"""Given this query: "{query}"

Rank these documents by relevance. Return ONLY a JSON array of document indices, most relevant first. Return at most {top_n} indices.

Documents:
{doc_list}"""
    )

    indices = json.loads(response.text)
    return indices[:top_n]
```

</details>

### 5.3 Chunking Strategies for Code

Code requires different chunking strategies than natural language.

**Function/class-level chunking**: Parse the code and chunk at function or class boundaries. Each chunk is a self-contained unit.

**AST-based chunking**: Use the Abstract Syntax Tree to understand code structure. Chunk by module, class, function, or logical block.

<details>
<summary>Python: AST-Based Chunking</summary>

```python
import ast
from dataclasses import dataclass


@dataclass
class CodeChunk:
    type: str          # "function", "class", "module_level"
    name: str
    content: str
    file_path: str
    start_line: int
    end_line: int
    dependencies: list[str]  # imported names used in this chunk


def chunk_python_file(file_path: str) -> list[CodeChunk]:
    """Parse a Python file into semantic code chunks."""
    with open(file_path) as f:
        source = f.read()

    tree = ast.parse(source)
    lines = source.splitlines()
    chunks = []

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
            start = node.lineno - 1
            end = node.end_lineno
            content = "\n".join(lines[start:end])

            # Extract dependencies (names referenced in the function)
            deps = set()
            for child in ast.walk(node):
                if isinstance(child, ast.Name):
                    deps.add(child.id)

            chunks.append(CodeChunk(
                type="function",
                name=node.name,
                content=content,
                file_path=file_path,
                start_line=node.lineno,
                end_line=end,
                dependencies=list(deps),
            ))

        elif isinstance(node, ast.ClassDef):
            start = node.lineno - 1
            end = node.end_lineno
            content = "\n".join(lines[start:end])

            chunks.append(CodeChunk(
                type="class",
                name=node.name,
                content=content,
                file_path=file_path,
                start_line=node.lineno,
                end_line=end,
                dependencies=[],
            ))

    return chunks


# --- Enriched Code Chunks for Embedding ---
def prepare_code_chunk_for_embedding(chunk: CodeChunk) -> str:
    """Create an embedding-friendly representation of a code chunk."""
    metadata_header = (
        f"File: {chunk.file_path}\n"
        f"Type: {chunk.type}\n"
        f"Name: {chunk.name}\n"
        f"Lines: {chunk.start_line}-{chunk.end_line}\n"
        f"Dependencies: {', '.join(chunk.dependencies[:10])}\n"
        f"---\n"
    )
    return metadata_header + chunk.content
```

</details>

<details>
<summary>TypeScript: AST-Based Chunking</summary>

```typescript
import * as ts from "typescript";
import * as fs from "fs";

interface CodeChunk {
  type: "function" | "class" | "interface" | "variable";
  name: string;
  content: string;
  filePath: string;
  startLine: number;
  endLine: number;
  exports: boolean;
}

function chunkTypeScriptFile(filePath: string): CodeChunk[] {
  const source = fs.readFileSync(filePath, "utf-8");
  const sourceFile = ts.createSourceFile(
    filePath,
    source,
    ts.ScriptTarget.Latest,
    true
  );

  const chunks: CodeChunk[] = [];

  function visit(node: ts.Node): void {
    // Functions
    if (ts.isFunctionDeclaration(node) && node.name) {
      const start = sourceFile.getLineAndCharacterOfPosition(node.getStart());
      const end = sourceFile.getLineAndCharacterOfPosition(node.getEnd());
      chunks.push({
        type: "function",
        name: node.name.text,
        content: node.getText(sourceFile),
        filePath,
        startLine: start.line + 1,
        endLine: end.line + 1,
        exports: hasExportModifier(node),
      });
    }

    // Classes
    if (ts.isClassDeclaration(node) && node.name) {
      const start = sourceFile.getLineAndCharacterOfPosition(node.getStart());
      const end = sourceFile.getLineAndCharacterOfPosition(node.getEnd());
      chunks.push({
        type: "class",
        name: node.name.text,
        content: node.getText(sourceFile),
        filePath,
        startLine: start.line + 1,
        endLine: end.line + 1,
        exports: hasExportModifier(node),
      });
    }

    // Interfaces
    if (ts.isInterfaceDeclaration(node) && node.name) {
      const start = sourceFile.getLineAndCharacterOfPosition(node.getStart());
      const end = sourceFile.getLineAndCharacterOfPosition(node.getEnd());
      chunks.push({
        type: "interface",
        name: node.name.text,
        content: node.getText(sourceFile),
        filePath,
        startLine: start.line + 1,
        endLine: end.line + 1,
        exports: hasExportModifier(node),
      });
    }

    ts.forEachChild(node, visit);
  }

  visit(sourceFile);
  return chunks;
}

function hasExportModifier(node: ts.Node): boolean {
  const modifiers = ts.canHaveModifiers(node)
    ? ts.getModifiers(node)
    : undefined;
  return modifiers?.some((m) => m.kind === ts.SyntaxKind.ExportKeyword) ?? false;
}

function prepareCodeChunkForEmbedding(chunk: CodeChunk): string {
  return [
    `File: ${chunk.filePath}`,
    `Type: ${chunk.type}`,
    `Name: ${chunk.name}`,
    `Lines: ${chunk.startLine}-${chunk.endLine}`,
    `Exported: ${chunk.exports}`,
    "---",
    chunk.content,
  ].join("\n");
}
```

</details>

**Sliding window with overlap**: When you cannot or do not want to parse structure, use overlapping windows. Include file path, language, and line numbers as metadata.

**Metadata-enriched chunks**: Regardless of chunking strategy, always attach:
- File path
- Programming language
- Line numbers (start, end)
- Parent scope (class name, module name)
- Import/dependency information

This metadata enables filtered search ("search only in Python files in the auth/ directory").

---

## 6. Lab 04: Hybrid Search Engine (1.5h)

See `labs/lab04-hybrid-search.md` for the full lab instructions and starter code.

**Lab objective**: Build a hybrid search engine that combines vector search (Pinecone or pgvector) with BM25 keyword search, and includes contextual retrieval for improved accuracy.

**Deliverables**:
1. Document ingestion pipeline with chunking and embedding
2. Dual search paths: vector search and BM25
3. Score combination (weighted or RRF)
4. Contextual retrieval using Gemini for chunk enrichment
5. A comparison showing hybrid vs. vector-only vs. BM25-only results

---

## Exercise: Search System Design

Design a search architecture for a **developer documentation site** (think: Stripe docs or Vercel docs).

Consider:
- Which embedding model and vector database would you choose? Why?
- How would you chunk documentation pages (which contain prose, code blocks, tables, and API references)?
- What search strategy would you use for the search bar (users type both natural language questions and exact API names)?
- How would you handle documentation updates (re-indexing strategy)?
- How would you evaluate search quality?

---

## Extra Exercises

1. **Contextual retrieval implementation**: Take a set of 20+ documentation pages, chunk them, and implement contextual retrieval using Gemini. Compare retrieval accuracy (precision@5) against standard chunking for 10 test queries.

2. **Code search engine**: Build a code search engine for a real open-source repository. Use AST-based chunking, embed with nomic-embed-text (free via Ollama), and implement hybrid search. Test with queries like "function that handles authentication" and "parseConfig".

3. **Semantic vs BM25 vs hybrid comparison**: Create a test set of 20 queries and 100 documents. Run all three search approaches and measure precision@5 and recall@10. Document which query types each approach handles best.

4. **Reciprocal Rank Fusion**: Replace the weighted scoring in your hybrid search engine with Reciprocal Rank Fusion. Compare the results quality against weighted scoring on the same test set. Experiment with different values of k (20, 60, 100).
