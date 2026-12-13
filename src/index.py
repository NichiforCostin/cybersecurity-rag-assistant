"""Embedding generation + ChromaDB vector store (one collection per chunking strategy).

Run:  python -m src.index
"""
import json
import time

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CHROMA_DIR, EMBEDDING_MODEL, PROCESSED_DIR, STRATEGIES

BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "


def get_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


_EMB = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _EMB
    if _EMB is None:
        _EMB = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": get_device()},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
            query_encode_kwargs={"normalize_embeddings": True, "prompt": BGE_QUERY_PROMPT},
        )
    return _EMB


def load_chunks(strategy: str) -> list[dict]:
    with open(PROCESSED_DIR / f"chunks_{strategy}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def to_document(c: dict) -> Document:
    meta = {k: v for k, v in c.items() if k != "text"}
    return Document(page_content=c["text"], metadata=meta, id=c["chunk_id"])


def get_store(strategy: str) -> Chroma:
    return Chroma(
        collection_name=f"papers_{strategy}",
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def build(strategy: str) -> None:
    chunks = load_chunks(strategy)
    store = get_store(strategy)
    existing = store.get(include=[])["ids"]
    if existing:
        store.delete(ids=existing)
    docs = [to_document(c) for c in chunks]
    t0 = time.time()
    batch = 256
    for i in range(0, len(docs), batch):
        part = docs[i:i + batch]
        store.add_documents(part, ids=[d.id for d in part])
    dim = len(get_embeddings().embed_query("test"))
    print(f"{strategy:>9}: {len(docs)} chunks indexed in {time.time() - t0:.1f}s (dim={dim})")


def main():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Embedding model: {EMBEDDING_MODEL} on {get_device()}")
    for s in STRATEGIES:
        build(s)


if __name__ == "__main__":
    main()
