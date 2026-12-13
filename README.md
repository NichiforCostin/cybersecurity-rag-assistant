# Cybersecurity Research Assistant (RAG)

Mid-term project for CSML2 Generative AI. A Retrieval-Augmented Generation system that answers
questions about 24 cybersecurity papers (adversarial ML, malware detection, intrusion detection,
LLM security, hardware attacks) and cites the **file, page and chunk** behind every answer.

## Architecture

```
PDFs ─► PyPDFLoader ─► cleaning + metadata ─► chunking (fixed | recursive)
     ─► BGE-small embeddings ─► ChromaDB
Query ─► dense (Chroma) + BM25 ─► Reciprocal Rank Fusion ─► cross-encoder rerank
      ─► guard (no relevant passage → "not found") ─► Llama 3.1 8B (Ollama) ─► answer + citations
```

| Requirement | Where |
|---|---|
| FR1 multiple PDFs (24 papers) | `data/papers/`, upload in `app.py` |
| FR2 ingestion: extraction, cleaning, metadata | `src/ingest.py` |
| FR3 fixed vs recursive chunking | `src/ingest.py`, compared in `src/evaluate.py` |
| FR4 embeddings (BGE, SentenceTransformers) | `src/index.py` |
| FR5 vector database (ChromaDB) | `src/index.py` |
| FR6 QA interface | `app.py` (Streamlit) |
| FR7 citations: filename, page, chunk id | `src/generate.py` |
| FR8 hallucination mitigation | reranker-score guard + grounded prompt in `src/generate.py` |
| FR9 Precision@K / Recall@K | `src/evaluate.py`, `eval/validation.json` |
| Bonus 1 hybrid BM25 + dense | `src/retrieve.py` |
| Bonus 2 cross-encoder reranking | `src/retrieve.py` |
| Bonus 3 agentic RAG (LLM query decomposition) | `src/generate.py` (`--agentic`, toggle in the app) |

## Installation (Windows)

Requirements: Python 3.12, Git, [Ollama](https://ollama.com).

```powershell
ollama pull llama3.1:8b
cd rag-project
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Optional, NVIDIA GPU: `pip install torch --index-url https://download.pytorch.org/whl/cu128`
(after the step above) makes embedding and reranking faster. CPU works fine.

## Usage

```powershell
python scripts/download_papers.py   # fetch the 24 PDFs from arXiv -> data/papers/
python -m src.ingest            # extract, clean, chunk  -> data/processed/
python -m src.index             # embed + store in ChromaDB -> data/chroma/
python -m src.evaluate --guard  # Precision@5 / Recall@5 table -> eval/results/
python -m src.answer_eval      # LLM answers for all 52 questions -> eval/results/answers.csv
python -m src.answer_eval --agentic   # same with agentic query decomposition
python -m src.generate "What fraction of Copilot programs were vulnerable?"
streamlit run app.py            # web interface on http://localhost:8501 (file watcher off via .streamlit/config.toml)
```

## Dataset

24 arXiv papers (2013–2024), 308 content pages after removing reference sections.
Chunk size 1000 characters, overlap 150. Fixed: 1,726 chunks; recursive: 1,877 chunks.
Validation set: 44 questions with gold pages, plus 8 unanswerable questions.

## References

See `references.md` (IEEE style) and `references.bib` (BibTeX) for the 24 papers.
