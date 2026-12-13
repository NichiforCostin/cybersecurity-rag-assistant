"""Grounded answer generation with a local LLM (Ollama) and source citations.

Hallucination mitigation (FR8) works at two levels:
  1. Retrieval guard: if the best reranker score is below a threshold, the system answers
     "not found" without calling the LLM at all.
  2. Prompt guard: the LLM is instructed to use only the numbered context and to reply with a
     fixed sentence when the context does not contain the answer.
"""
import re
from dataclasses import dataclass

from src.config import DEFAULT_STRATEGY, OLLAMA_MODEL, TOP_K
from src.retrieve import Hit, Retriever

NOT_FOUND = "I could not find this information in the indexed papers."
# Cross-encoder (ms-marco) logits: below this the best chunk is very unlikely to be relevant.
# Calibrated with `python -m src.evaluate --guard`: unanswerable max 0.18, answerable min 2.19.
MIN_RERANK_SCORE = 1.0

SYSTEM_PROMPT = f"""You are a research assistant for cybersecurity papers.
Answer the question using ONLY the context passages labelled [S1], [S2], ...
Rules:
- Cite every claim with its passage label, e.g. [S1] or [S2][S4]. Use only these labels;
  numbers like [8] inside the passages are the papers' own references, never copy them.
- You may combine and compare information from several passages (e.g. for comparison questions).
- Do not use outside knowledge. Do not invent numbers, names or results.
- If the passages are only partly relevant, answer the part they support and say what is missing.
- Only if NONE of the passages is relevant to the question, reply exactly: "{NOT_FOUND}"
- Be concise: at most 6 sentences."""

DECOMPOSE_PROMPT = """Break the user's question into 1 to 3 short, standalone search queries that
together cover everything needed to answer it (one query per paper, method or sub-question).
If the question is simple, return it unchanged as a single query.
Return only the queries, one per line, without numbering or extra text."""


@dataclass
class Answer:
    question: str
    text: str
    citations: list[dict]   # passages actually cited by the LLM
    hits: list[Hit]         # all retrieved passages
    grounded: bool
    queries: list = None    # search queries used (agentic mode)


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        m = h.metadata
        blocks.append(f"[S{i}] (Paper: {m['title']} ({m['year']}), page {m['page']})\n{h.text}")
    return "\n\n".join(blocks)


def get_llm(model: str = OLLAMA_MODEL, temperature: float = 0.0):
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model, temperature=temperature, num_ctx=8192)


def citation(h: Hit, n: int) -> dict:
    m = h.metadata
    return {"n": n, "filename": m["filename"], "page": m["page"], "chunk_id": h.chunk_id,
            "title": m["title"], "score": round(h.score, 3), "explicit": True}


def decompose(question: str, llm) -> list[str]:
    """Agentic step: the LLM plans which searches to run."""
    text = llm.invoke([("system", DECOMPOSE_PROMPT), ("human", question)]).content
    queries = [re.sub(r"^[\s\-*\d.)]+", "", ln).strip() for ln in text.splitlines()]
    queries = [q for q in queries if len(q) > 5][:3]
    return queries or [question]


def agentic_search(question: str, retriever: Retriever, llm, mode: str, k: int):
    """Decompose -> retrieve per sub-query -> merge (keep best score per chunk)."""
    queries = decompose(question, llm)
    per_query = max(3, k // len(queries) + 1)
    merged: dict[str, Hit] = {}
    original = retriever.search(question, mode=mode, k=per_query)
    guard_score = original[0].score if original else float("-inf")
    for h in original:
        merged[h.chunk_id] = h
    for q in [q for q in queries if q.lower() != question.lower()]:
        for h in retriever.search(q, mode=mode, k=per_query):
            if h.chunk_id not in merged or h.score > merged[h.chunk_id].score:
                merged[h.chunk_id] = h
    hits = sorted(merged.values(), key=lambda h: h.score, reverse=True)[: k + 3]
    return hits, queries, guard_score


def answer(question: str, retriever: Retriever, mode: str = "hybrid_rerank",
           k: int = TOP_K, llm=None, agentic: bool = False) -> Answer:
    llm_needed = llm or None
    queries = [question]
    if agentic:
        llm_needed = llm_needed or get_llm()
        hits, queries, guard_score = agentic_search(question, retriever, llm_needed, mode, k)
    else:
        hits = retriever.search(question, mode=mode, k=k)
        guard_score = hits[0].score if hits else float("-inf")
    uses_reranker = mode.endswith("rerank")
    # guard on the ORIGINAL question, so a generated sub-query cannot bypass it
    if not hits or (uses_reranker and guard_score < MIN_RERANK_SCORE):
        return Answer(question, NOT_FOUND, [], hits, grounded=False, queries=queries)

    llm = llm_needed or get_llm()
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", f"Context:\n{build_context(hits)}\n\nQuestion: {question}"),
    ]
    text = llm.invoke(messages).content.strip()

    if NOT_FOUND.lower().rstrip(".") in text.lower() and len(text) < len(NOT_FOUND) + 40:
        return Answer(question, NOT_FOUND, [], hits, grounded=False, queries=queries)

    # keep only valid [S#] labels; drop any bare [n] copied from the papers' reference lists
    text = re.sub(r"\[(\d{1,3})\]", "", text)
    cited = sorted({int(n) for n in re.findall(r"\[S(\d+)\]", text) if 1 <= int(n) <= len(hits)})
    citations = [citation(hits[n - 1], n) for n in cited]
    grounded = bool(citations)
    if not citations:
        # the LLM forgot the [S#] labels: show the top passages it was given, marked as such
        citations = [{**citation(h, i), "explicit": False} for i, h in enumerate(hits[:3], start=1)]
    return Answer(question, text, citations, hits, grounded=grounded, queries=queries)


def format_answer(a: Answer) -> str:
    out = [a.text, ""]
    if a.citations:
        out.append("Sources:" if a.grounded else "Sources (retrieved, not cited inline):")
        for c in a.citations:
            out.append(f"  [S{c['n']}] {c['filename']}, page {c['page']}, chunk {c['chunk_id']}")
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    agentic = "--agentic" in args
    q = " ".join(a for a in args if a != "--agentic") or "What is indirect prompt injection?"
    a = answer(q, Retriever(DEFAULT_STRATEGY), agentic=agentic)
    if agentic:
        print("Search queries:", a.queries)
    print(format_answer(a))
