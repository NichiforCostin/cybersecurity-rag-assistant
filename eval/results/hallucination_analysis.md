# Answer evaluation and hallucination analysis

Run on the author's laptop (Windows, RTX 3060, Llama 3.1 8B via Ollama), configuration: fixed chunking + hybrid retrieval + cross-encoder rerank, top-5, after the update-2 prompt (passage labels [S#]). 44 answerable + 8 unanswerable validation questions.

## Summary

| Metric | Standard RAG | Agentic RAG (query decomposition) |
|---|---|---|
| Answerable questions answered (not refused) | 100% | 100% |
| Answers citing a gold page (automatic, strict) | 84.1% | 77.3% |
| Answers with inline [S#] citations | 100% | 97.7% |
| Unanswerable questions correctly refused | 100% (8/8) | 100% (8/8) |
| Average latency per question | 4.9 s | 8.4 s |
| Rows flagged for manual review | 8 | 11 |
| **Manual verdict: fully correct** | **42/44 (95.5%)** | **38/44 (86.4%)** |
| Partially correct / incomplete | 1 (Q37) | 5 (Q02, Q08, Q11, Q37, Q42) |
| Wrong (hallucinated claim) | 1 (Q02) | 1 (Q02, mixed with the correct answer) |

The automatic "gold page" check is strict: gold pages were chosen before the run, and the paper often repeats the same fact on other pages (abstract, introduction, conclusion). Manual review found that most flagged rows are correct answers citing such a page.

## Error categories (manual review of flagged rows)

**1. Correct answer, strict metric false negative** (no hallucination). Q04 (FGSM described from the Carlini-Wagner paper, which restates it), Q06 (Amazon/Google rates cited from the abstract, p1, not in the gold list), Q17 (triggers cited from p8 instead of the figure caption on p9), Q28 agentic (46 names), Q43/Q44 (correct 73.3% and 0%, the number check expected extra details such as "11 of 15"). Lesson: page-level gold sets should list every page that states the fact.

**2. Retrieval failure leading to a hallucinated attribution** (real hallucination). Q02, "Which optimization method did Szegedy et al. use?". The gold page (1312.6199 p5, box-constrained L-BFGS) was not in the top-5. The retrieved passages came from other papers that *mention* Szegedy et al. next to the fast gradient sign method, and the LLM wrongly attributed FGSM to Szegedy. Cause: the question names the authors, not the paper title; chunks carry the title but not author names. Mitigation: add author names to chunk metadata and to the BM25 text; lower trust when the cited passage's paper differs from the paper the question is about.

**3. Incomplete answers.** Q37 lists Vicuna-7B/13B but omits Guanaco (the retrieved chunk only names Vicuna). In agentic mode Q08 says the exact success rate is "not provided" (it is 100%, on pages not retrieved), Q11 says the number of shadow models is not stated (it is 100, on p9), Q42 gives true facts (96% precision / 79% recall) but misses the definition (189 rules, 50 CWEs). The model correctly said what was missing instead of inventing it: the grounding prompt worked, retrieval did not.

**4. Citation-format errors.** Before update-2, Llama copied the paper's own reference number ("KAISER [8]") as if it were a source. Fixed by labelling passages [S1]..[Sk] and stripping bare [n] markers. One agentic answer (Q23) wrote "(S2)" instead of "[S2]"; the system then falls back to listing the top passages as "retrieved, not cited inline".

**5. Over-strict refusal on synthesis questions.** Before update-2, the comparison question "FGSM vs Carlini-Wagner" was refused although both papers were retrieved. After relaxing the prompt (answer the supported part, refuse only if nothing is relevant), it answers. With agentic decomposition it still describes C-W only partly: a remaining limitation for multi-document synthesis with an 8B model.

## Agentic RAG: what it does and does not help

Agentic mode retrieves for the original question plus 1–3 LLM-generated sub-queries and merges up to 8 passages. It helps multi-part and comparison questions (more diverse sources), but on single-fact questions the extra passages dilute the context and the 8B model picks the wrong passage more often (Q08, Q11, Q42), and latency nearly doubles. Recommendation: keep standard RAG as default and enable agentic mode for comparison questions (as the UI toggle does).

## Refusal guard

All 16 unanswerable runs were refused, every time by the retrieval guard (best cross-encoder score below 1.0) before the LLM was called. Calibration: unanswerable questions max 0.18, answerable questions min 2.19.
