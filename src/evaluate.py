"""Retrieval evaluation (FR9): Precision@K, Recall@K, Hit@K, MRR on eval/validation.json.

Relevance is defined at page level: a retrieved chunk is relevant if it comes from the gold
paper and from one of the gold pages (pages where the answer is explicitly stated).
  Precision@K = relevant chunks in top-K / K
  Recall@K    = gold pages covered by the top-K chunks / number of gold pages
  Hit@K       = 1 if at least one relevant chunk is in the top-K
  MRR         = 1 / rank of the first relevant chunk

Run:  python -m src.evaluate            (retrieval metrics for every configuration)
      python -m src.evaluate --guard    (also: reranker scores for answerable vs unanswerable)
"""
import argparse
import json
import time

import pandas as pd

from src.config import EVAL_DIR, STRATEGIES, TOP_K
from src.retrieve import Retriever

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


def load_validation():
    with open(EVAL_DIR / "validation.json", encoding="utf-8") as f:
        return json.load(f)


def score_question(hits, q, k):
    gold = {(q["arxiv_id"], p) for p in q["gold_pages"]}
    rel = [(h.metadata["arxiv_id"], h.metadata["page"]) in gold for h in hits[:k]]
    covered = {(h.metadata["arxiv_id"], h.metadata["page"]) for h in hits[:k]} & gold
    first = next((i + 1 for i, r in enumerate(rel) if r), None)
    return {
        "precision": sum(rel) / k,
        "recall": len(covered) / len(gold),
        "hit": float(any(rel)),
        "mrr": 1 / first if first else 0.0,
        "paper_hit": float(any(h.metadata["arxiv_id"] == q["arxiv_id"] for h in hits[:k])),
    }


def evaluate(k=TOP_K, strategies=STRATEGIES, modes=MODES):
    questions = [q for q in load_validation() if q["answerable"]]
    rows, per_question = [], []
    for strategy in strategies:
        retriever = Retriever(strategy)
        for mode in modes:
            t0 = time.time()
            scores = []
            for q in questions:
                s = score_question(retriever.search(q["question"], mode=mode, k=k), q, k)
                scores.append(s)
                per_question.append({"strategy": strategy, "mode": mode, "id": q["id"], **s})
            df = pd.DataFrame(scores)
            rows.append({
                "chunking": strategy, "retrieval": mode,
                f"Precision@{k}": df.precision.mean(), f"Recall@{k}": df.recall.mean(),
                f"Hit@{k}": df.hit.mean(), "MRR": df.mrr.mean(),
                f"PaperHit@{k}": df.paper_hit.mean(),
                "sec/query": (time.time() - t0) / len(questions),
            })
            print(f"{strategy:>9} | {mode:<13} | P@{k} {df.precision.mean():.3f} | "
                  f"R@{k} {df.recall.mean():.3f} | Hit {df.hit.mean():.3f} | MRR {df.mrr.mean():.3f}")
    return pd.DataFrame(rows), pd.DataFrame(per_question)


def guard_scores(strategy="recursive"):
    """Top reranker score per question: used to calibrate the 'not found' threshold."""
    retriever = Retriever(strategy)
    out = []
    for q in load_validation():
        hits = retriever.search(q["question"], mode="hybrid_rerank", k=1)
        out.append({"id": q["id"], "answerable": q["answerable"], "top_score": hits[0].score,
                    "top_chunk": hits[0].chunk_id})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--guard", action="store_true")
    args = ap.parse_args()
    results_dir = EVAL_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary, per_q = evaluate(k=args.k)
    summary.to_csv(results_dir / f"retrieval_k{args.k}.csv", index=False)
    per_q.to_csv(results_dir / f"per_question_k{args.k}.csv", index=False)
    print("\n" + summary.to_markdown(index=False, floatfmt=".3f"))

    if args.guard:
        g = guard_scores()
        g.to_csv(results_dir / "guard_scores.csv", index=False)
        print("\nTop reranker score (answerable vs unanswerable):")
        print(g.groupby("answerable").top_score.describe().to_markdown(floatfmt=".2f"))


if __name__ == "__main__":
    main()
