# Hybrid Search Engine

A hybrid search API that combines Pinecone (vector search) with BM25 (keyword search) to provide high-quality retrieval over document collections.

**Live:** https://hybrid-search-engine-1cii.onrender.com

## Architecture

```
                Indexing Pipeline
                ================

POST /index ──> [Chunk Document] ──> [Generate Embeddings] ──> Pinecone
    { doc }              │              (Pinecone Inference)     (vectors)
                         └──────> [Tokenize] ──> BM25 Index
                                                   (keywords)


                Search Pipeline
                ===============

POST /search ──> [Embed Query] ──> Pinecone Search ───────┐
    { query }          │                                   │
                       └──────> BM25 Search ───────────────┤
                                                           │
                                                     Merge & Rank
                                                     (weighted / RRF)
                                                           │
                                                           v
                                                     Ranked Results
```

## API Endpoints

### `GET /health`

Returns service status and BM25 document count.

### `POST /index`

Index a document into both Pinecone and BM25.

```bash
curl -X POST https://hybrid-search-engine-1cii.onrender.com/index \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "doc1",
    "title": "Introduction to Hybrid Search",
    "text": "Your document text here..."
  }'
```

### `POST /search`

Search with weighted hybrid scoring (default) or Reciprocal Rank Fusion.

```bash
# Weighted hybrid search
curl -X POST https://hybrid-search-engine-1cii.onrender.com/search \
  -H "Content-Type: application/json" \
  -d '{"query": "how does semantic search work", "limit": 5}'

# RRF search
curl -X POST https://hybrid-search-engine-1cii.onrender.com/search \
  -H "Content-Type: application/json" \
  -d '{"query": "BM25 term frequency", "limit": 5, "method": "rrf"}'

# Custom weights
curl -X POST https://hybrid-search-engine-1cii.onrender.com/search \
  -H "Content-Type: application/json" \
  -d '{"query": "keyword matching", "limit": 5, "vector_weight": 0.5, "bm25_weight": 0.5}'
```

## Project Structure

| File | Description |
|------|-------------|
| `pinecone_setup.py` | Pinecone index creation and connection |
| `indexing.py` | Document chunking, embedding (Pinecone Inference), and upsert |
| `bm25.py` | In-memory BM25 keyword search index |
| `hybrid_search.py` | Weighted scoring and Reciprocal Rank Fusion |
| `main.py` | FastAPI application with all endpoints |

## How It Works

1. **Document Indexing**: Documents are split into overlapping chunks (~500 chars), embedded using Pinecone's `multilingual-e5-large` model (1024 dimensions), and stored in both Pinecone (vectors) and an in-memory BM25 index (keywords).

2. **Hybrid Search**: Queries run against both search systems in parallel:
   - **Vector search** (Pinecone) captures semantic similarity — good for conceptual/paraphrased queries
   - **Keyword search** (BM25) captures exact term matches — good for specific terms, names, codes

3. **Result Fusion**: Two methods available:
   - **Weighted scoring** (default): Normalizes both score sets to [0,1] and combines with configurable weights (default 70% vector, 30% BM25)
   - **RRF (Reciprocal Rank Fusion)**: Uses rank positions instead of raw scores — more robust when score distributions differ

## Tech Stack

- **Python** + **FastAPI**
- **Pinecone** — vector database + inference API for embeddings
- **BM25** — custom in-memory implementation
- Deployed on **Render** (free tier)

## Running Locally

```bash
# Install dependencies
uv sync

# Set environment variable
echo "PINECONE_API_KEY=your-key-here" > .env

# Run the server
uv run python main.py
```

Server starts at `http://localhost:8000`.

## Environment Variables

| Variable | Description |
|----------|-------------|
| `PINECONE_API_KEY` | Your Pinecone API key |
