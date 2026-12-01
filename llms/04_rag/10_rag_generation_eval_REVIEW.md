# Review of deck 10 (`10_rag_generation_eval`, RAG lecture 3), 2026-12-02

Status: **findings only, nothing changed in the deck.** To be worked through in a later session.
Slide numbers refer to the 68-page PDF as of 2026-12-02 (footer numbers = PDF pages).

The structure and the hand-computed metrics (recall@k, MRR, nDCG 4.631 / 4.762 = 0.973, context precision example)
hold up. The main problem is the one deck 09 had (`_learnings/2026-12-01-2358_one-repeated-word-decided-the-keyword-experiment.md`):
several results labelled "measured" rest on model outputs written by hand, and real models behave differently.

Evidence: `py_src/l43_review_probe.py` (35 calls, $0.0029, GPT-4o mini at temperature 0 or 1 and GPT-6.1 Terra at
low reasoning; prompts fixed before the first call), replies in `results/l43_review_probe.json`, costs in
`results/l43_calls.jsonl`. One or a few calls per case, so these are checks, not statistics.

## Wrong or contradictory

**Q16 - slide 3 contradicts slides 36-37.** Slide 3: "Every sentence is supported by a chunk that was actually
retrieved." Slides 36-37 score the same answer at faithfulness 3/4 = 0.75, because "the same setting applies to every
press" is supported by nothing. *Fix:* "Three of its four statements are supported by retrieved chunks."

**Q17 - the cold-open failure did not happen with real models (slides 2-4, 24).** Slide 14's contract prompt, and
a plain "answer using the context" prompt on the measured dense top 5, both with the dates in the chunk text:
**6 of 6 runs answered correctly** (2.5 bar, raised to 3.2 after twenty minutes; GPT-4o mini and GPT-6.1 Terra).
With the dates removed from the two revision chunks: GPT-4o mini answered "The Lori press should run at 2.5 bar during
the pressing stage, as indicated in the context." (wrong, a real captured failure); Terra answered 2.5 and said the
context conflicts. Slide 24's "the model quotes it, cites it correctly, and is wrong" is also not a measured run.
*Recommended:* rebuild the cold open on the real GPT-4o mini failure. The lesson becomes "the dates have to reach the
prompt", which sets up the metadata filter and slide 9's "include the metadata line". Label it as one run.

**Q18 - HyDE result comes from a hand-written passage (slides 59-60, "Real measurement").** `l43_data.HYDE_DOCUMENT`
shares `held`, `degrees`, `humidity`, `and`, `at` with the answer chunk; it ranks 1 under both methods. Real passages
(HyDE prompt from Gao et al., 2022: "Please write a passage to answer the question"):

| Search text | Embeddings (query: / passage: prefix) | BM25 |
|---|---|---|
| the question | 4 | 19 (tied last with VAC-400 at 0.000) |
| hand-written passage | 1 / 1 | 1 (3.857) |
| GPT-4o mini passage (long, "10°C to 15°C") | 4 / 3 | 5 (4.526) |
| GPT-6.1 Terra passage ("around 12°C") | 4 / 3 | 8 (0.447) |

*Fix:* show the real passages and ranks; the honest lesson is that HyDE helped BM25 a lot and embeddings barely, on
one question. Slide 59's example passage becomes a real one.

**Q19 - the two-search question has no answer in the corpus (slide 61).** "What pressure does the press that
replaced the PRS-220 run at?" needs PRS-400's pressure; no chunk states it. The second "needed" chunk (index 0) is
about the Lori press, and nothing links PRS-400 to the Lori press. A grounded system should answer "I do not know".
*Recommended:* a two-step question the corpus can answer, e.g. "Why was the press that the PRS-400 replaced taken
out of service?" (chunk 8 PRS-400 replaces PRS-220 + chunk 14 PRS-220 withdrawn after the 2019 recall). Measure both
retrievers before writing the slide; the current slide's "ranks 1 and 8" must be re-measured for the new question.

**Q20 - Ragas judge comparison mixes metrics (slide 43, recap slide 68).** Text: "purpose-built pipeline agrees 0.95
on faithfulness ... asking which is better agrees 0.40 - worse than flipping a coin." 0.40 is GPT Ranking on
**answer relevance**; on faithfulness it is 0.54 (Ragas paper Table 1: Ragas 0.95 / 0.78 / 0.70, GPT Score
0.72 / 0.52 / 0.63, GPT Ranking 0.54 / 0.40 / 0.52). Like for like: 0.95 vs 0.54 (faithfulness), 0.78 vs 0.40
(answer relevance). 0.40 is 20 of 50 pairs (roughly 0.28-0.54), so "worse than a coin" is not shown. The judge was
gpt-3.5-turbo-16k (2023); GPT Ranking was told the metric's definition, not just "which is better". The paper also says
the answer pairs were often very subtle. *Fix:* compare per metric, drop the coin claim, add the model and year.

**Q21 - the score floor rests on a chunk-to-chunk cosine (slides 11, 16).** 0.767 is one pair (press chunk vs
gloves). The floor applies to question-to-chunk scores. Measured best score per question:

- 17 answerable questions (the 8 "asked", the 8 "copied", the cold-open question): 0.774-0.919, median 0.878
- 8 questions the corpus cannot answer (staff count, salary, director, canteen, price, capital of Armenia, email
  password, packaging supplier): 0.709-0.821, median 0.770

They overlap. A floor at 0.767 lets 4 of the 8 unanswerable questions through; 0.80 blocks 7 of 8 but also blocks 2
answerable ones. Slide 11's "usable range is 0.77 to 1.00": over all chunk pairs the minimum is 0.716 (median 0.805).
*Fix:* slide 16's watchbox with these numbers (the floor is a trade-off, measure it on questions); slide 11 says
"one unrelated pair scores 0.767" without the range claim.

**Q22 - context precision is described as context relevance (slides 35, 46).** Slide 35's box "Context precision:
was the context worth the tokens it cost?" and slide 46's row "costs too much -> context precision: how much of the
prompt earned its tokens" describe sentence-level **context relevance** (slide 40). Context precision (slide 41) is
about **order**. On the cold-open context they disagree: context relevance 2/6 = 0.33, context precision@5 =
(1/1 + 2/3) / 2 = 0.83 (relevant chunks at ranks 1 and 3). Ragas docs (checked via Context7 2026-12-02): the main
context precision metrics use a reference answer (`LLMContextPrecisionWithReference`); "Context Relevance" still exists
as a separate metric (NVIDIA metrics, judge rates 0/1/2). So "originally called context relevance" and slide 35's
"all three can be computed without a reference answer" need rewording. *Fix:* slide 35's third box is context
relevance, with context precision named as its order-aware relative; slide 46's row says context relevance.

**Q23 - "the cold open, scored" (slide 47).** "The only number that looked bad was context relevance" ignores
faithfulness 0.75. "Answer relevance: high" was never computed; real back-questions give 0.932 (probe). *Fix:* put
0.93 in, and reword the takeaway (faithfulness did flag one claim, just not the wrong one).

**Q24 - "no metric in this lecture catches this" (slide 23).** "Because every metric asks 'is the answer supported
by the context?'": recall, MRR and nDCG do not ask that. Comparing the answer with a written reference answer
(answer correctness) would catch the wrong pressure; the deck never mentions reference-based answer metrics.
*Fix:* "no metric that compares the answer with the context"; one line or one frame on reference answers.

**Q25 - "Using these judges" (slide 45).** "Every metric above is built from yes/no checks on single statements":
answer relevance is question generation plus a cosine. The other two bullets repeat slide 44. *Fix:* merge 44 and 45
into one frame and correct the claim.

**Q26 - deck 09 and deck 10 disagree on the revisions.** Same question ("What pressure should the Lori press run
at?"). Deck 09 (frames "The case reranking cannot solve" / "Measured on the two revisions", slides 48-49 of the 76-page
version): rev 2 (2019-03-11) "held at **2.0** bar for the whole pressing cycle", and the superseded revision scores
**higher**, 0.8760 vs 0.8680. Deck 10 (slides 2, 14, 23) and `rag_demo.py`: rev 2 "held at **2.5** bar", and the
current revision scores higher, 0.874 vs 0.872. `rag_demo.py --no-filter` puts rev 2 first. *Recommended:* change deck
09 (`l42_data.REVISIONS`) to deck 10's texts and re-measure its frame; changing deck 10 instead would re-open its
whole cold open (recall@1, MRR, nDCG).

**Q27 - "What all of that actually produces" (slide 13).** "This is the literal string ... three chunks" shows two
blocks; `rag_demo.py` prints a third ([3] pasteurisation). The footer path `ml/ch17_rag/rag_demo.py` is now
`llms/04_rag/rag_demo.py`. The demo uses its own 6-document corpus, so its filtered context differs from slide 24's
(PRS-400 there, press 2.5 bar and brining on slide 24). *Fix:* paste the real output, fix the path, say the demo
corpus is smaller.

## Right conclusion, hand-written input

**Q28 - answer relevance (slide 39, "Real cosines").** The reconstructed questions are hand-written
(`l43_data.AR_GOOD_BACKQUESTIONS`, one of them nearly the original question, 0.994) and the slide does not say so.
Real ones (GPT-4o mini, Ragas prompt "Generate a question for the given answer", temperature 1, 3 each): good answer
0.957, vague answer 0.845 (deck: 0.948 vs 0.790). The gap shrinks from 0.16 to 0.11; the conclusion holds.

**Q29 - eval-set trap (slides 50, 52).** The "generated" questions are hand-written. A real generator (slide 49's
instruction, GPT-4o mini) reproduces the trap: recall@1 8/8 for BM25 and 8/8 for embeddings. Slide 52's first fix
("ask as a factory worker who has never read this document would ask, using none of its technical terms") measured:
recall@1 5/8 for BM25 and 5/8 for embeddings, between the copied (8/8) and the hand-paraphrased (0/8, 3/8) sets.
Worth adding to slide 52.

## Structure and small things

- **Q30 - slide 58** repeats deck 09's query rewriting (slides 20-22 there, added 2026-11-19). Make it a one-line
  callback. "And the other one?" is also ambiguous with three presses (PRS-220, PRS-400, PRS-380), the drift trap
  deck 09's slide 22 warns about.
- **Q31 - slide 63 and recap (slide 68).** Graph RAG is now deck 11 (video 11): turn slide 63 into a pointer. The
  recap has no paramgreen "Next:" box (`ml/SLIDE_STYLE.md`); add one pointing to deck 11. The provenance block still
  says "End of the chapter".
- **Q32 - Outline (slide 5).** `\section{Beyond the naive pipeline}` sits before the "Running it for real" transition,
  so the Outline misses "Running it for real" and its three slides fall under "Beyond". Same fix as deck 09's Q10.
- **Q33 - slide 40.** "Two thirds of what you paid for did nothing" counts the rev 2 sentence, which the deck blames
  for the wrong answer.
- **Q34 - slide 9.** The table says "best chunk first, next best last"; the watchbox says "sort by score".
- **Q35 - small:**
  - slide 60 "lands last": tied last with the VAC-400 chunk (rank 19 or 20 depends on the tie-break; deck 09 says
    17 of 18 for the same case);
  - slide 44 "LLM-11, later": internal deck name (`llms/13_evaluation/LLM11_evaluation`), use the video or topic;
  - layout: slide 18's last bullet touches the footnote, slide 39's legend overlaps the y label, slide 43's bar labels
    overlap.

Checked and fine: slide 8's token numbers (128 chunks of 800 characters, 11 fit in 2,000 tokens, 150-343 tokens
except the last partial chunk); slide 67's "SQL tool, the homework of video 05" (it is in
`03_tools_agents/05_tool_calls_solution.ipynb`).

## Notes for the session that does this

- `10_rag_generation_eval_notes.pdf` is still a plain copy of the clean PDF (`cmp` on 2026-12-02), so the compile can
  refresh it (`compile-deck` step 1b). Check again before compiling.
- Q26 changes `l42_data.REVISIONS`, which `l42_rerank_figs.py` (figure `l42_13_revisions`) and `l42_probe.py` read.
  `l42_rerank_figs.py` raises at line ~304 ("the trapbox quotes 0.008, superseded higher") until the frame text and the
  quoted numbers are updated together; deck 09's trapbox and "What actually fixes it" frame then need rewording.
- Fix the hand-written inputs the way deck 09 was fixed: a script with fixed prompts writes `results/*.json`, the data
  module reads it, figure scripts assert the numbers the slides quote.
- Recommended answers if the instructor says "do all": Q17 real failure, Q19 new answerable question, Q26 change
  deck 09.
