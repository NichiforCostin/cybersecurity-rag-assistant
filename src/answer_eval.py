"""End-to-end answer evaluation with the LLM (hallucination analysis).

For every validation question it generates an answer and records:
  - answerable questions: did the system answer (not refuse)? does at least one cited passage
    come from a gold page (citation correctness)? does the answer contain the key facts?
  - unanswerable questions: did the system correctly refuse?

Run:  python -m src.answer_eval            (needs Ollama running with llama3.1:8b)
      python -m src.answer_eval --agentic  (same, with agentic query decomposition)
Writes eval/results/answers.csv and prints a summary. Rows flagged `review` are the
candidates for the hallucination case analysis in the report.
"""
import re
import time

import pandas as pd

from src.config import DEFAULT_MODE, DEFAULT_STRATEGY, EVAL_DIR
from src.evaluate import load_validation
from src.generate import NOT_FOUND, answer, get_llm
from src.retrieve import Retriever

NUM_RE = re.compile(r"\d[\d,.]*%?")


def key_terms(reference: str) -> set[str]:
    """Numbers in the reference answer are the most checkable facts."""
    return {n.rstrip(".,").replace(",", "") for n in NUM_RE.findall(reference)}


def main():
    import sys
    agentic = "--agentic" in sys.argv
    retriever = Retriever(DEFAULT_STRATEGY)
    llm = get_llm()
    rows = []
    questions = load_validation()
    for i, q in enumerate(questions, start=1):
        t0 = time.time()
        a = answer(q["question"], retriever, mode=DEFAULT_MODE, llm=llm, agentic=agentic)
        refused = a.text == NOT_FOUND
        row = {"id": q["id"], "answerable": q["answerable"], "question": q["question"],
               "answer": a.text, "refused": refused, "inline_citations": a.grounded, "seconds": round(time.time() - t0, 1),
               "cited": "; ".join(f"{c['filename']} p{c['page']} {c['chunk_id']}" for c in a.citations)}
        if q["answerable"]:
            gold = {(q["arxiv_id"], p) for p in q["gold_pages"]}
            cites_gold = a.grounded and any((c["chunk_id"].split("-p")[0], c["page"]) in gold for c in a.citations)
            terms = key_terms(q["answer"])
            found = {t for t in terms if t in a.text.replace(",", "")}
            row.update({
                "reference": q["answer"],
                "citation_correct": cites_gold,
                "numbers_matched": f"{len(found)}/{len(terms)}" if terms else "",
                "review": bool(refused or not cites_gold or (terms and len(found) < len(terms))),
            })
        else:
            row.update({"correct_refusal": refused, "review": not refused})
        rows.append(row)
        print(f"[{i}/{len(questions)}] {q['id']} refused={refused} ({row['seconds']}s)")

    df = pd.DataFrame(rows)
    out = EVAL_DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / ("answers_agentic.csv" if agentic else "answers.csv"), index=False, encoding="utf-8-sig")

    ans, una = df[df.answerable], df[~df.answerable]
    print("\n=== Answer evaluation ===")
    print(f"Answerable questions answered (not refused): {(~ans.refused).mean():.1%}")
    print(f"Answers citing a gold page:                 {ans.citation_correct.mean():.1%}")
    print(f"Unanswerable questions correctly refused:   {una.correct_refusal.mean():.1%}")
    print(f"Average time per question:                  {df.seconds.mean():.1f}s")
    print(f"Rows to review for hallucination analysis:  {int(df.review.sum())}")
    print(f"Saved {out / ('answers_agentic.csv' if agentic else 'answers.csv')}")


if __name__ == "__main__":
    main()
