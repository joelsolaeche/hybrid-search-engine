"""Step 5: FastAPI hybrid search API."""

from fastapi import FastAPI
from pydantic import BaseModel

from indexing import chunk_document, index_document
from hybrid_search import bm25_index, hybrid_search, rrf_search

app = FastAPI(title="Hybrid Search Engine")


# ---------- Request/Response models ----------

class IndexRequest(BaseModel):
    doc_id: str
    title: str
    text: str


class SearchRequest(BaseModel):
    query: str
    limit: int = 10
    vector_weight: float = 0.7
    bm25_weight: float = 0.3
    method: str = "weighted"  # "weighted" | "rrf"


# ---------- Endpoints ----------

@app.get("/health")
def health():
    return {"status": "ok", "bm25_docs": bm25_index.total_docs}


@app.post("/index")
def index_doc(req: IndexRequest):
    # 1. Index in Pinecone (chunk + embed + upsert)
    stats = index_document(req.doc_id, req.title, req.text)

    # 2. Also index chunks in BM25
    chunks = chunk_document(req.text)
    for chunk in chunks:
        bm25_index.add_document(
            f"{req.doc_id}_{chunk['id']}",
            chunk["text"],
            {"doc_id": req.doc_id, "title": req.title, "chunk_index": chunk["chunk_index"]},
        )

    return {
        "doc_id": req.doc_id,
        "chunks_indexed": stats["chunks_indexed"],
        "total_chars": stats["total_chars"],
        "bm25_docs": bm25_index.total_docs,
    }


@app.post("/search")
def search(req: SearchRequest):
    if req.method == "rrf":
        results = rrf_search(req.query, limit=req.limit)
    else:
        results = hybrid_search(
            req.query,
            limit=req.limit,
            vector_weight=req.vector_weight,
            bm25_weight=req.bm25_weight,
        )

    return {"results": results, "count": len(results)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
