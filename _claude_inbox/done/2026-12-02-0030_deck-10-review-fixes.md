# Deck 10 (RAG lecture 3) review: 20 findings waiting to be fixed

**Bring this up at the start of the next session here.**

On 2026-12-02 the instructor asked to review `llms/04_rag/10_rag_generation_eval` and to save the findings so the work
continues later. Everything is in `llms/04_rag/10_rag_generation_eval_REVIEW.md` (Q16-Q35, with evidence and a
proposed fix for each). Nothing in the deck has been changed yet.

The three that need the instructor's choice, with the recommendation in brackets:

- Q17: the cold-open failure did not happen with real models (rebuild it on the one real failure, dates removed)
- Q19: the two-search question has no answer in the corpus (replace it with an answerable one, measured first)
- Q26: deck 09 and deck 10 disagree on the 2019 revision (change deck 09 to deck 10's texts)

Files: `llms/04_rag/10_rag_generation_eval.tex`, `llms/04_rag/py_src/l43_*.py`, `llms/04_rag/py_src/l43_review_probe.py`,
`llms/04_rag/results/l43_review_probe.json`, and for Q26 `llms/04_rag/py_src/l42_data.py`.

When handled, move this file to `_claude_inbox/done/` with one line on what was done.


**Handled 2026-12-02:** all of Q16-Q35 fixed together with the instructor's 19 comments (C1-C19); Q17 and Q19 kept as labelled illustrations, Q26 changed deck 09. See the REVIEW file.
