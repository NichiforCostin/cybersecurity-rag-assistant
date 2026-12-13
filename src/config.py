"""Central configuration for the RAG research assistant."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = ROOT / "data" / "papers"
PAPERS_CSV = ROOT / "data" / "papers.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
CHROMA_DIR = ROOT / "data" / "chroma"
EVAL_DIR = ROOT / "eval"

# Chunking (characters). ~1000 chars is roughly 200-250 tokens.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Models
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OLLAMA_MODEL = "llama3.1:8b"

# Retrieval
TOP_K = 5
CANDIDATES = 20  # how many candidates hybrid/rerank look at before cutting to TOP_K

STRATEGIES = ("fixed", "recursive")
DEFAULT_STRATEGY = "fixed"   # best Recall@5 in our evaluation
DEFAULT_MODE = "hybrid_rerank"
