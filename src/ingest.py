"""Document ingestion: PDF extraction, cleaning, metadata, and chunking.

Run:  python -m src.ingest
Writes data/processed/pages.jsonl and data/processed/chunks_<strategy>.jsonl
"""
import csv
import json
import re
import unicodedata
from collections import Counter

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, PAPERS_CSV, PAPERS_DIR, PROCESSED_DIR

REFERENCES_RE = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography)\s*$", re.IGNORECASE)
ARXIV_STAMP_RE = re.compile(r"arXiv:\d{4}\.\d{4,5}(v\d+)?\s*\[[^\]]+\]\s*\d{1,2}\s+\w{3}\s+\d{4}")
PAGE_NUMBER_RE = re.compile(r"^\s*(page\s*)?\d{1,3}\s*(of\s*\d{1,3})?\s*$", re.IGNORECASE)


def load_metadata() -> dict:
    with open(PAPERS_CSV, encoding="utf-8") as f:
        return {row["arxiv_id"]: row for row in csv.DictReader(f)}


def find_repeated_lines(pages: list[str], min_share: float = 0.5) -> set[str]:
    """Lines that appear on at least `min_share` of pages are running headers/footers."""
    if len(pages) < 4:
        return set()
    counts = Counter()
    for text in pages:
        counts.update({ln.strip() for ln in text.splitlines() if 3 < len(ln.strip()) < 120})
    return {ln for ln, c in counts.items() if c / len(pages) >= min_share}


def alpha_ratio(s: str) -> float:
    return sum(ch.isalpha() for ch in s) / max(len(s), 1)


def clean_page(text: str, repeated: set[str]) -> str:
    text = unicodedata.normalize("NFKC", text)              # ligatures (ﬀ -> ff) etc.
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)    # control characters
    text = ARXIV_STAMP_RE.sub("", text)
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s in repeated or PAGE_NUMBER_RE.match(s):
            continue
        if len(s) > 3 and alpha_ratio(s) < 0.4:              # figure axes / table debris
            continue
        lines.append(s)
    text = "\n".join(lines)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # re-join hyphenated words
    text = re.sub(r"(?<![.!?:;])\n(?=[a-z])", " ", text)  # join broken sentence lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def ingest_paper(pdf_path, meta: dict) -> list[dict]:
    docs = PyPDFLoader(str(pdf_path)).load()
    raw = [d.page_content for d in docs]
    repeated = find_repeated_lines(raw)
    pages, in_references = [], False
    for i, text in enumerate(raw):
        if in_references:
            break
        # stop at the reference list: it adds noise but no answers
        kept = []
        for ln in text.splitlines():
            if REFERENCES_RE.match(ln) and i > 0:
                in_references = True
                break
            kept.append(ln)
        cleaned = clean_page("\n".join(kept), repeated)
        if len(cleaned) < 50:
            continue
        pages.append({
            "arxiv_id": meta["arxiv_id"],
            "title": meta["title"],
            "year": int(meta["year"]),
            "topic": meta["topic"],
            "filename": pdf_path.name,
            "page": i + 1,  # 1-based, matches the PDF viewer
            "text": cleaned,
            "raw_chars": len(text),
        })
    return pages


def make_splitter(strategy: str):
    if strategy == "fixed":
        # pure fixed-size windows: no structural separators
        return CharacterTextSplitter(separator="", chunk_size=CHUNK_SIZE,
                                     chunk_overlap=CHUNK_OVERLAP, strip_whitespace=True)
    if strategy == "recursive":
        return RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                              separators=["\n\n", "\n", ". ", " ", ""])
    raise ValueError(strategy)


def chunk_pages(pages: list[dict], strategy: str) -> list[dict]:
    splitter = make_splitter(strategy)
    chunks = []
    for p in pages:
        pieces = [t for t in splitter.split_text(p["text"]) if len(t) >= 80 and alpha_ratio(t) >= 0.5]
        for j, piece in enumerate(pieces):
            meta = {k: v for k, v in p.items() if k not in ("text", "raw_chars")}
            chunks.append({
                **meta,
                "chunk_id": f"{p['arxiv_id']}-p{p['page']}-{strategy[0]}{j}",
                "strategy": strategy,
                "text": piece,
            })
    return chunks


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata()
    all_pages = []
    for pdf in sorted(PAPERS_DIR.glob("*.pdf")):
        meta = metadata.get(pdf.stem)
        if meta is None:
            print(f"skip {pdf.name}: not in papers.csv")
            continue
        pages = ingest_paper(pdf, meta)
        print(f"{pdf.name}: {len(pages)} pages kept")
        all_pages.extend(pages)
    with open(PROCESSED_DIR / "pages.jsonl", "w", encoding="utf-8") as f:
        for p in all_pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    raw = sum(p["raw_chars"] for p in all_pages)
    clean = sum(len(p["text"]) for p in all_pages)
    print(f"\nPapers: {len({p['arxiv_id'] for p in all_pages})} | pages: {len(all_pages)} | "
          f"chars raw {raw:,} -> clean {clean:,}")
    for strategy in ("fixed", "recursive"):
        chunks = chunk_pages(all_pages, strategy)
        with open(PROCESSED_DIR / f"chunks_{strategy}.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        avg = sum(len(c["text"]) for c in chunks) / len(chunks)
        print(f"{strategy:>9}: {len(chunks)} chunks, avg {avg:.0f} chars")


if __name__ == "__main__":
    main()
