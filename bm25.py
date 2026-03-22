"""Step 3: BM25 keyword search index."""

import math
import re
from collections import Counter


STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "and", "or", "but", "not", "with", "this", "that", "it",
})


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: dict[str, dict] = {}  # doc_id -> {text, tokens, tf, metadata}
        self.doc_lengths: dict[str, int] = {}
        self.avg_doc_length: float = 0.0
        self.df: Counter = Counter()  # term -> number of docs containing it
        self.total_docs: int = 0

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Lowercase, extract [a-z0-9]+ tokens, remove stop words."""
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return [t for t in tokens if t not in STOP_WORDS]

    def add_document(self, doc_id: str, text: str, metadata: dict | None = None):
        """Tokenize and store a document, updating df and avg_doc_length."""
        tokens = self.tokenize(text)
        tf = Counter(tokens)

        self.documents[doc_id] = {
            "text": text,
            "tokens": tokens,
            "tf": tf,
            "metadata": metadata or {},
        }
        self.doc_lengths[doc_id] = len(tokens)

        # Update document frequency for each unique term
        for term in tf:
            self.df[term] += 1

        self.total_docs += 1
        self.avg_doc_length = sum(self.doc_lengths.values()) / self.total_docs

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """BM25 scoring over all documents."""
        query_tokens = self.tokenize(query)
        scores: dict[str, float] = {}

        for token in query_tokens:
            if token not in self.df:
                continue

            # IDF: log((N - df + 0.5) / (df + 0.5) + 1)
            df = self.df[token]
            idf = math.log((self.total_docs - df + 0.5) / (df + 0.5) + 1)

            for doc_id, doc in self.documents.items():
                tf = doc["tf"].get(token, 0)
                if tf == 0:
                    continue

                doc_len = self.doc_lengths[doc_id]
                # TF score: tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))
                tf_score = (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_length)
                )

                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf_score

        # Sort by score descending, return top limit
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]
        return [
            {
                "id": doc_id,
                "text": self.documents[doc_id]["text"],
                "metadata": self.documents[doc_id]["metadata"],
                "score": score,
            }
            for doc_id, score in ranked
        ]


if __name__ == "__main__":
    # Quick verification
    bm25 = BM25Index()

    bm25.add_document("chunk_1", "Vector search uses dense embeddings to find semantically similar documents.")
    bm25.add_document("chunk_2", "BM25 is a keyword-based ranking algorithm using term frequency and inverse document frequency.")
    bm25.add_document("chunk_3", "Hybrid search combines vector and keyword approaches for better retrieval.")

    print("=== Search: 'BM25 term frequency' ===")
    for r in bm25.search("BM25 term frequency"):
        print(f"  {r['id']}: score={r['score']:.4f} | {r['text'][:60]}...")

    print("\n=== Search: 'semantic similarity' ===")
    for r in bm25.search("semantic similarity"):
        print(f"  {r['id']}: score={r['score']:.4f} | {r['text'][:60]}...")

    print("\n=== Search: 'nonexistent foobar' ===")
    results = bm25.search("nonexistent foobar")
    print(f"  Results: {len(results)} (expected 0)")
