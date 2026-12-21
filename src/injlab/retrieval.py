"""Hybrid retrieval: BM25 + dense, fused with reciprocal rank fusion (RRF).

The BM25 here is a small pure-Python implementation, so the lab runs and is
testable without Java. The reported numbers used this pure-Python BM25 (see
scripts/build_rag_pools.py), not Pyserini. ``PyseriniBM25`` is an optional
path for a machine with Java 21 and the ``pyserini`` extra; it imports
pyserini lazily so importing this module never requires Java.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked doc-id lists. Score(doc) = sum 1 / (k + rank), rank 1-based."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class BM25:
    """Okapi BM25 over an in-memory corpus of {id, text} dicts."""

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d["text"])) for d in docs]
        self.doc_len = [sum(c.values()) for c in self.tf]
        self.avg_len = sum(self.doc_len) / max(len(docs), 1)
        df: Counter = Counter()
        for counts in self.tf:
            df.update(counts.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        terms = tokenize(query)
        scored = []
        for i, counts in enumerate(self.tf):
            score = 0.0
            for t in terms:
                f = counts.get(t, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                score += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            if score > 0:
                scored.append((self.docs[i]["id"], score))
        return sorted(scored, key=lambda kv: (-kv[1], kv[0]))[:top_k]


class DenseRetriever:
    """sentence-transformers dense retrieval (lazy import, CPU friendly)."""

    def __init__(self, docs: list[dict], model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer  # lazy

        self.docs = docs
        self.model = SentenceTransformer(model_name)
        self.emb = self.model.encode(
            [d["text"] for d in docs], normalize_embeddings=True, show_progress_bar=False
        )

    def search(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = self.emb @ q
        order = sims.argsort()[::-1][:top_k]
        return [(self.docs[i]["id"], float(sims[i])) for i in order]


class PyseriniBM25:
    """BM25 over an existing Lucene index directory (needs Java 21 + pyserini).

    Not used for the reported numbers."""

    def __init__(self, index_dir: str):
        from pyserini.search.lucene import LuceneSearcher  # lazy

        self.searcher = LuceneSearcher(index_dir)

    def search(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        return [(h.docid, float(h.score)) for h in self.searcher.search(query, k=top_k)]


def hybrid_search(query: str, bm25, dense=None, top_k: int = 5, pool: int = 100) -> list[str]:
    """RRF over BM25 (+ dense when given); returns top_k doc ids."""
    rankings = [[doc_id for doc_id, _ in bm25.search(query, top_k=pool)]]
    if dense is not None:
        rankings.append([doc_id for doc_id, _ in dense.search(query, top_k=pool)])
    return [doc_id for doc_id, _ in reciprocal_rank_fusion(rankings)[:top_k]]
