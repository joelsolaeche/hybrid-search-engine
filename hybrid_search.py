"""Step 4: Hybrid search — weighted scoring and Reciprocal Rank Fusion."""

from indexing import embedding_model, get_embeddings_batch
from pinecone_setup import get_pinecone_client, setup_index
from bm25 import BM25Index


# Global BM25 index (populated when documents are indexed)
bm25_index = BM25Index()

# Pinecone index reference (lazy-loaded)
_pinecone_index = None


def get_pinecone_index():
    global _pinecone_index
    if _pinecone_index is None:
        pc = get_pinecone_client()
        _pinecone_index = setup_index(pc)
    return _pinecone_index


def embed_query(query: str) -> list[float]:
    """Embed a search query."""
    return get_embeddings_batch([query])[0]


def vector_search(query_embedding: list[float], limit: int = 20) -> list[dict]:
    """Query Pinecone with an embedding vector."""
    index = get_pinecone_index()
    results = index.query(vector=query_embedding, top_k=limit, include_metadata=True)

    return [
        {
            "id": match.id,
            "text": match.metadata.get("text", ""),
            "metadata": dict(match.metadata),
            "vector_score": match.score,
        }
        for match in results.matches
    ]


def keyword_search(query: str, limit: int = 20) -> list[dict]:
    """Search the BM25 index."""
    results = bm25_index.search(query, limit=limit)
    return [
        {
            "id": r["id"],
            "text": r["text"],
            "metadata": r["metadata"],
            "bm25_score": r["score"],
        }
        for r in results
    ]


def _min_max_normalize(scores: list[float]) -> list[float]:
    """Normalize scores to [0, 1] using min-max."""
    if not scores:
        return []
    min_s, max_s = min(scores), max(scores)
    if max_s == min_s:
        return [1.0] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]


def hybrid_search(
    query: str,
    limit: int = 10,
    vector_weight: float = 0.7,
    bm25_weight: float = 0.3,
) -> list[dict]:
    """Weighted fusion: normalize both score sets and combine."""
    candidates = limit * 3
    query_embedding = embed_query(query)

    vec_results = vector_search(query_embedding, limit=candidates)
    kw_results = keyword_search(query, limit=candidates)

    # Normalize scores
    vec_scores_raw = [r["vector_score"] for r in vec_results]
    kw_scores_raw = [r["bm25_score"] for r in kw_results]

    vec_norm = _min_max_normalize(vec_scores_raw)
    kw_norm = _min_max_normalize(kw_scores_raw)

    # Build lookup maps: id -> normalized score
    vec_map = {r["id"]: norm for r, norm in zip(vec_results, vec_norm)}
    kw_map = {r["id"]: norm for r, norm in zip(kw_results, kw_norm)}

    # Collect all candidate info
    all_docs = {}
    for r in vec_results:
        all_docs[r["id"]] = {"text": r["text"], "metadata": r["metadata"]}
    for r in kw_results:
        all_docs[r["id"]] = {"text": r["text"], "metadata": r["metadata"]}

    # Compute hybrid scores
    all_ids = set(vec_map) | set(kw_map)
    scored = []
    for doc_id in all_ids:
        v = vec_map.get(doc_id, 0.0)
        k = kw_map.get(doc_id, 0.0)
        hybrid_score = vector_weight * v + bm25_weight * k
        scored.append({
            "id": doc_id,
            "text": all_docs[doc_id]["text"],
            "metadata": all_docs[doc_id]["metadata"],
            "hybrid_score": round(hybrid_score, 4),
            "vector_score": round(vec_map.get(doc_id, 0.0), 4),
            "bm25_score": round(kw_map.get(doc_id, 0.0), 4),
        })

    scored.sort(key=lambda x: x["hybrid_score"], reverse=True)
    return scored[:limit]


def rrf_search(query: str, limit: int = 10, k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion: combine by rank position, not raw scores."""
    candidates = limit * 3
    query_embedding = embed_query(query)

    vec_results = vector_search(query_embedding, limit=candidates)
    kw_results = keyword_search(query, limit=candidates)

    # Compute RRF scores: 1 / (k + rank + 1), rank is 0-based
    rrf_scores: dict[str, float] = {}
    all_docs = {}

    for rank, r in enumerate(vec_results):
        rrf_scores[r["id"]] = rrf_scores.get(r["id"], 0.0) + 1 / (k + rank + 1)
        all_docs[r["id"]] = {"text": r["text"], "metadata": r["metadata"]}

    for rank, r in enumerate(kw_results):
        rrf_scores[r["id"]] = rrf_scores.get(r["id"], 0.0) + 1 / (k + rank + 1)
        all_docs[r["id"]] = {"text": r["text"], "metadata": r["metadata"]}

    # Sort and return
    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:limit]
    return [
        {
            "id": doc_id,
            "text": all_docs[doc_id]["text"],
            "metadata": all_docs[doc_id]["metadata"],
            "rrf_score": round(score, 6),
        }
        for doc_id, score in ranked
    ]


if __name__ == "__main__":
    from indexing import chunk_document

    # Populate BM25 with the same sample chunks that are in Pinecone
    sample_text = (
        "Hybrid search combines the strengths of vector-based semantic search "
        "with traditional keyword-based search. Vector search excels at understanding "
        "meaning and context, while keyword search is better at exact term matching "
        "and handling rare terms. By combining both approaches with weighted scoring, "
        "hybrid search achieves better recall and precision than either method alone. "
        "The vector component uses dense embeddings generated by transformer models "
        "to capture semantic similarity between queries and documents. These embeddings "
        "map text into a high-dimensional space where similar meanings cluster together. "
        "The keyword component uses algorithms like BM25 to score documents based on "
        "term frequency and inverse document frequency. BM25 is particularly effective "
        "for queries containing specific technical terms, product names, or codes that "
        "may not be well-represented in the embedding space. Reciprocal Rank Fusion "
        "and weighted scoring are two common methods for combining results from both "
        "search systems into a single ranked list."
    )

    chunks = chunk_document(sample_text)
    for chunk in chunks:
        bm25_index.add_document(
            f"doc1_{chunk['id']}", chunk["text"], {"doc_id": "doc1", "chunk_index": chunk["chunk_index"]}
        )
    print(f"BM25 loaded with {bm25_index.total_docs} chunks\n")

    # Test weighted hybrid search
    print("=== Weighted Hybrid: 'how does semantic search work' ===")
    for r in hybrid_search("how does semantic search work", limit=3):
        print(f"  {r['id'][:20]}... hybrid={r['hybrid_score']} vec={r['vector_score']} bm25={r['bm25_score']}")

    # Test RRF search
    print("\n=== RRF: 'BM25 term frequency scoring' ===")
    for r in rrf_search("BM25 term frequency scoring", limit=3):
        print(f"  {r['id'][:20]}... rrf={r['rrf_score']}")
