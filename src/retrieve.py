"""Retrieval: dense (ChromaDB), sparse (BM25), hybrid (Reciprocal Rank Fusion), and cross-encoder reranking."""
import re
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from src.config import CANDIDATES, RERANKER_MODEL, TOP_K
from src.index import get_device, get_store, load_chunks

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the of and or to in on for with by is are was were be been this that these those
it its as at from which what who how does do did can could would should into than then their there they
we our you your i about over under between using use used paper authors""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Hit:
    chunk_id: str
    text: str
    metadata: dict
    score: float
    sources: list = field(default_factory=list)


class Retriever:
    """mode: 'dense' | 'bm25' | 'hybrid' | 'hybrid_rerank' | 'dense_rerank'"""

    def __init__(self, strategy: str = "recursive"):
        self.strategy = strategy
        self.store = get_store(strategy)
        self.chunks = load_chunks(strategy)
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["text"] + " " + c["title"]) for c in self.chunks])
        self._reranker = None

    # --- individual retrievers ---
    def dense(self, query: str, k: int) -> list[Hit]:
        results = self.store.similarity_search_with_score(query, k=k)
        # Chroma returns cosine distance; similarity = 1 - distance
        return [Hit(d.id or d.metadata["chunk_id"], d.page_content, d.metadata, 1 - dist, ["dense"])
                for d, dist in results]

    def sparse(self, query: str, k: int) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        hits = []
        for i in top:
            c = self.chunks[i]
            meta = {kk: vv for kk, vv in c.items() if kk != "text"}
            hits.append(Hit(c["chunk_id"], c["text"], meta, float(scores[i]), ["bm25"]))
        return hits

    @staticmethod
    def rrf(result_lists: list[list[Hit]], k: int, c: int = 60) -> list[Hit]:
        """Reciprocal Rank Fusion: score = sum 1/(c + rank)."""
        fused: dict[str, Hit] = {}
        for hits in result_lists:
            for rank, h in enumerate(hits, start=1):
                if h.chunk_id not in fused:
                    fused[h.chunk_id] = Hit(h.chunk_id, h.text, h.metadata, 0.0, [])
                fused[h.chunk_id].score += 1.0 / (c + rank)
                fused[h.chunk_id].sources += h.sources
        return sorted(fused.values(), key=lambda h: h.score, reverse=True)[:k]

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(RERANKER_MODEL, device=get_device())
        scores = self._reranker.predict([(query, h.text) for h in hits])
        for h, s in zip(hits, scores):
            h.score = float(s)
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]

    # --- public API ---
    def search(self, query: str, mode: str = "hybrid_rerank", k: int = TOP_K) -> list[Hit]:
        if mode == "dense":
            return self.dense(query, k)
        if mode == "bm25":
            return self.sparse(query, k)
        if mode == "hybrid":
            return self.rrf([self.dense(query, CANDIDATES), self.sparse(query, CANDIDATES)], k)
        if mode == "dense_rerank":
            return self.rerank(query, self.dense(query, CANDIDATES), k)
        if mode == "hybrid_rerank":
            pool = self.rrf([self.dense(query, CANDIDATES), self.sparse(query, CANDIDATES)], CANDIDATES)
            return self.rerank(query, pool, k)
        raise ValueError(f"unknown mode {mode}")


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What is indirect prompt injection?"
    r = Retriever("recursive")
    for h in r.search(q):
        m = h.metadata
        print(f"[{h.score:.3f}] {m['filename']} p.{m['page']} ({h.chunk_id}) {h.text[:120]!r}")
