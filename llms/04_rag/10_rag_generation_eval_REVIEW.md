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

---

# Round 2: the instructor's own comments in the notes PDF (19), 2026-12-02 12:05

Source: `10_rag_generation_eval_notes.pdf`, 19 highlight annotations (no ink), dumped with pymupdf. Backup of the
commented PDF: scratchpad `10_notes_with_review_comments_backup.pdf`; it is kept in the repo as
`10_rag_generation_eval_notes_review1.pdf` before the notes copy is refreshed. Comment text verbatim (typos kept).
"Q" = the matching finding from round 1 above.

| C | Page | Slide | Highlighted | Comment (verbatim) | Q | Planned fix |
|---|---|---|---|---|---|---|
| C1 | 8 | How much actually fits | the two plots | "this slide is a bit too overwhelmints and plits as welli guess" | - | One plot per slide, bigger fonts. Keep "chunks that fit"; the token-cost histogram becomes one sentence (or its own slide). |
| C2 | 9 | Where in the prompt matters | "A widely reproduced result (Liu et al., 2023)" | "maybe do a bit more lit review on this and store results in some slide" | Q34 | Literature review on lost-in-the-middle since 2023 (replications, newer long-context models, fixes), saved to `_knowledge/` and summarised on 1-2 slides with sources. |
| C3 | 14 | The prompt is a contract | the contract prompt | "not sure why we have 2 examples of prompts on consecquent slides" | Q27 | Merge slides 13 and 14: one real prompt (pasted from `rag_demo.py` output), with the three instructions labelled on it. |
| C4 | 16 | Making the refusal reachable | "Ours would have to sit above 0.767" | "maybe add a few slides in appendix on the issue of unrelated vecotrs having high cosine and why that happens" | Q21 | Appendix: measured cosine distribution on our corpus, why (anisotropy, low-temperature contrastive training; e5's own model card), what to do (rank, not absolute; floor measured on questions). |
| C5 | 17 | What a citation does and does not prove | the title | "i like transition slides pls have more of them, here would have been suitable as well" | - | Transition before this frame, and more transitions at sub-topic boundaries across the deck. Record the preference in `ml/SLIDE_STYLE.md`. |
| C6 | 22 | Failure 2: right answer, wrong citation | "test whether that passage actually supports that sentence" | "how would that be tested?" | - | New frame: how citation support is checked (an NLI model or an LLM judge per sentence-passage pair, ALCE's citation recall/precision), with a measured run on the slide's example. |
| C7 | 28 | recall@k over the whole set | "Ignore the flat orange line for now - it comes back in two sections" | "then dont include it" | - | Drop the "copied" line from this figure; it appears in the eval-set section. |
| C8 | 31 | nDCG, computed | "nDCG, computed" | "pls show equation and explain a lot better what this is, also in practice how would one get those 3,2,1, scores for grades?" | - | New frames: the DCG / IDCG / nDCG equations step by step; where grades come from (TREC-style 0-3 rubric by annotators, LLM relevance judges), and how ours were assigned. |
| C9 | 33 | Which one to actually report | the title | "add slide telling aboth other metrics breifeely so that one doesnt think that tehere are just this 3" | - | New frame: other retrieval metrics in one table (precision@k, hit rate, MAP, R-precision, ERR, ...). |
| C10 | 35 | Three questions retrieval cannot answer | "without a reference answer" | "add section for cases where we have reference answers as well" | Q24 | New section: metrics with a reference answer (exact match, token F1, ROUGE, embedding similarity, answer correctness, context recall), measured on the cold-open answer. |
| C11 | 36 | Faithfulness: break the answer into claims | the four claims | "is this done by an llm or what? how to split into claims how to check? whats the exact equation for F" | Q16 | New frame(s): the two LLM steps (split into statements, verify each against the context), the prompts, F = supported / total with symbols defined, and a real run. |
| C12 | 38 | Answer relevance: run the question backwards | the three steps | "is this what is done in practivce as well?" | Q28 | Check current Ragas / other tools (Context7) and say on the slide what they do. |
| C13 | 38 | same | "run the question backwards" | "maybe show an example of all 3 so its a lot easier" | Q28 | Show each step with real generated questions and their cosines (probe data). |
| C14 | 41 | Context precision | "1 if the chunk at position k is relevant" | "and 0 otherwise?" | - | Yes: add "and 0 otherwise". |
| C15 | 41 | Context precision | the formula and table | "a new slide is needed pls. also maybe do more frames for parts that are worth a better explanations" | Q22 | Split into definition + worked example; more frames where an idea is dense (deck-wide). |
| C16 | 43 | And every one of these judges is suspect | "Ragas" | "whats ragas in this context" | Q20 | Say what Ragas is (paper + library) where it is introduced, and what the "Ragas" bar means. |
| C17 | 43 | same | "agreement with humans" | "how is agreement measured?" | Q20 | Explain the WikiEval setup (pairs of answers, humans pick the better, agreement = share of pairs where the metric picks the same); per-metric comparison, judge model and year. |
| C18 | 46 | Which generation number to reach for | the table | "as an overall rule i like row breaks in rables, this is hard to seperate like this" | - | Rules between table rows in deck 10; record in `ml/SLIDE_STYLE.md`. |
| C19 | 59 | Search with the answer you do not have | the title | "not sure what the point of this slide is , pls explain better" | Q18 | Rebuild HyDE: the problem first (questions and passages look different), then the trick, then real generated passages and their measured ranks. |

## Answers, 2026-12-02 (interview tool)

- **Q17:** keep the hand-written cold-open answer, label it as an illustration (the real runs go in the label).
- **Q19:** the two-search question stays, as an illustration.
- **Q26:** change deck 09 to deck 10's revision texts and re-measure deck 09's frame.
- **Q43 (deck 09):** one line on "Our data" saying both question sets were written by an LLM (Claude), the second frozen
  before measuring.
- **Q44 (C6):** explain how a citation is checked; no measured run.
- **Q45 (C18):** row rules in deck 10 and deck 09 now; the rule goes into `ml/SLIDE_STYLE.md`, other decks when next edited.
- **Q46 (C10):** reference-answer section explained with definitions and one example worked by hand; no script.

## What was done (2026-12-02, round 2), deck now 92 pages

| Item | Done |
|---|---|
| C1 | "How much actually fits": one plot (chunks that fit); the token spread is one sentence. |
| C2 | Research in `_knowledge/rag_eval/2026-12-02_lost_in_the_middle_and_high_cosine.md`. New fig `l43_19` (Liu et al. Table 6: 75.8 / 53.8 / 63.2, no documents 56.1), frame "Lost in the middle: what later work found" (Gemini 1.5, NoLiMa, Gabin 2026, Veseli 2025, Jin 2025, causes), and "So, how to order the chunks". |
| C3 + Q27 | One frame, "The prompt is a contract": the real `rag_demo.py` prompt (3 blocks, path fixed, 6-document corpus said), three instructions coloured and named. |
| C4 + Q21 | Appendix (3 frames, figs `l43_17`, `l43_18`): all 190 pairs 0.72-0.95, mean vector length 0.90, mean subtraction spreads them; anisotropy, E5 temperature 0.01 with the model card quote and the Wang & Liu caveat; score floor measured on 17 answerable vs 8 unanswerable questions (0.767 lets 4 of 8 through; 0.80 stops 7 of 8, blocks 2 of 17). Slide 16 watchbox and the dedup frame use these numbers. |
| C5 | Transitions added: Citations, Graded relevance, Who checks the judge?, Searching with a fake answer, Appendix, plus the new reference-answer section. Preference recorded in `ml/SLIDE_STYLE.md`. |
| C6 | "Checking a citation automatically": premise/hypothesis on the slide's example, NLI or LLM judge, ALCE citation recall/precision, kappa 0.70 / 0.53. Explained, not run (Q44). |
| C7 | Copied-questions line removed from `l43_06`. |
| C8 | "Where the grades come from" (TREC DL 0-3 rubric verbatim, NIST assessors, LLM labels: Thomas et al., UMBRELA) and "nDCG, step by step" (formula, worked 4.631 / 4.762 = 0.973, gain and discount variants). |
| C9 | "Other retrieval metrics you will meet": precision@k, hit rate, MAP, R-precision, ERR, and what BEIR / LlamaIndex / Ragas report. |
| C10 + Q24 | New section "When you have a reference answer" (4 frames): where references come from; exact match and word-overlap F1 by hand (the incomplete answer 0.52 beats the right one 0.48); claims against the reference (TP 2, FP 2, FN 1, F1 0.57; Ragas factual / answer correctness 75/25); which metric when. Explained only (Q46). |
| C11 | "Faithfulness: who splits, and who checks": the two Ragas prompts verbatim, S and V defined, HHEM-2.1-Open as the local option. |
| C12 | "Is that what the tools actually compute?": Ragas (strictness 3, noncommittal all-3 -> 0), DeepEval (relevant statements share), TruLens (0-3 judge). |
| C13 + Q28 | "Answer relevance, step by step" with the real GPT-4o mini back-questions and cosines (0.957 vs 0.845); fig `l43_10` uses them. |
| C14 | "v_k = 0 otherwise" added. |
| C15 + Q22 | Context precision over two frames (precision@k table, then the score); the denominator caveat; the Ragas third metric is context relevance everywhere, context precision named as its order-aware relative. |
| C16 | "Ragas, in one slide": paper vs library, judge models then and now. |
| C17 + Q20 | "How agreement with humans was measured" (WikiEval, pairs, two annotators 95 / 90%, agreement = share of pairs); chart caption compares like for like (0.95 vs 0.54, 0.78 vs 0.40), model and year, no coin claim; legend says "random pick (0.5)". |
| C18 | Rules between table rows in decks 10 and 09 (script), rule in `ml/SLIDE_STYLE.md` (Q45). |
| C19 + Q18 | HyDE rebuilt: transition, the problem (no shared word, BM25 0), step by step with both real passages, measured ranks (embeddings 4 -> 3, BM25 tied last -> 5 and 8). |
| Q16 | Slide 3: three of four statements supported. |
| Q17 | Cold open kept as a labelled illustration; the cure frame says so. |
| Q19 | Two-search question kept; the watchbox says it is an illustration and why. |
| Q23 | Cold open scored: answer relevance 0.93 (real), takeaway reworded. |
| Q25 | The two judge frames merged; "LLM-11" replaced. |
| Q26 | Deck 09's revision texts now deck 10's (date as metadata); re-measured: 0.8772 vs 0.8743 (gap 0.003, superseded higher), cross-encoder 3.80 / 3.74 etc., winners 2, 2, 4, 4. |
| Q29 | Defect caption and "Fixing it" give the real generator results (8 of 8 copied; 5 of 8 with the paraphrase instruction). |
| Q30 | Follow-up "And the one for harder cheeses?", query rewriting named as last lecture's. |
| Q31 | Graph RAG points to video 11; recap has the Next box; provenance updated. |
| Q32 | Outline lists "Running it for real" and "Beyond the naive pipeline". |
| Q33, Q34, Q35 | Done (rev.2 wording; ordering advice consistent; layout of figs 10 and 11 fixed, "lands last" -> tied last, "LLM-11" gone). |
| Years | Every new named model, paper and dataset carries its year (`ml/SLIDE_STYLE.md` rule). |

Checks: compiled twice, 0 errors; footer, small-text and clipping detectors clean (the one clipping flag, "When no chunk
can hold the answer", is a false positive checked on the page); all 92 pages looked at on contact sheets.
The commented notes PDF is kept as `10_rag_generation_eval_notes_review1.pdf`; `_notes.pdf` is a fresh copy.

---

# Round 3: Claude's quick review before the instructor's pass, 2026-12-03 ~20:20

One inline pass over all 92 frames of the .tex, no subagents; the deck itself is unchanged (the instructor has
`10_rag_generation_eval_notes.pdf` open in Edge for their own review). Footer and small-text detectors clean; the
clipping detector's one flag (page 83) checked by eye, fine. Main lens: what deck 09's round 3 (MRR frame, 16 questions
asked two ways) changed for this deck, plus arithmetic and wording.

IDs: `F1`-`F7` are findings; `Q53`-`Q55` are the decisions for the instructor (continuing the Q sequence after Q52).

| ID | Sev. | Page / frame | Finding | Suggested fix |
|----|------|--------------|---------|---------------|
| F1 | high | "Comparing words: exact match and word-overlap F1" | The slide says "as in the SQuAD benchmark", but its counts keep "the" and the decimals. SQuAD's official scorer drops articles and punctuation, and then the comparison flips: the right answer scores 0.500, the incomplete one 0.476 (probe below). Anyone who runs the real script gets the opposite of the slide's lesson. | Swap the incomplete answer for a wrong one that wins under both countings: "The Lori press starts at 2.5 bar and is kept there." scores 0.640 (SQuAD) / 0.667 (slide's counting) against the right answer's 0.500 / 0.480. The lesson gets stronger: a *wrong* answer beats the right one. Footnote: SQuAD's scorer lower-cases and drops "a/an/the" and punctuation. (Q53) |
| F2 | medium | "recall@k: did it get into the prompt at all?" keybox | "The generator reads all k chunks, so it does not care whether the answer was 1st or 5th" contradicts the deck's own "Where in the prompt matters" / "So, how to order the chunks" (position does matter). | "...so it cares first of all whether the answer was there at all; where it sits matters less (lost in the middle, section 1)." |
| F3 | medium | "Mean Reciprocal Rank: how high did it land?" and the cold-open table | Deck 09 now defines MRR with a worked example (its slide 25, round 3). Here it is introduced again as new, and the cold-open row "How high did it rank, on average?" reads like an average rank, not the average of 1/rank. | Retitle "MRR, from last lecture"; keep the formula and the new points (only the first hit counts; rank 10 and rank 50 are almost the same). Cold-open row: "Where did it land? (MRR, the answer's 1/rank)". |
| F4 | medium | "recall@k over the whole set", "The defect, measured", "Your eval set was measuring the wrong thing" | Deck 09 now teaches the eval-set lesson with 16 questions asked two ways (embeddings MRR 0.922 -> 0.613, BM25 0.837 -> 0.206). This deck teaches the same lesson with a different 8-question set and recall@1 (BM25 0.00, embeddings 0.38). Two sets for one lesson, a lecture apart, with no link between them. | See Q54. |
| F5 | low | "Your retrieval works now" | "Our 20-chunk corpus" while deck 09 says 18 chunks. It is the same 18 plus the two revisions (`l43_data.CORPUS = CHUNKS + REVISION_CHUNKS`); nothing says so. | "...on our corpus (last lecture's 18 chunks plus the two press-manual revisions)". |
| F6 | low | "Where the grades come from" | "GPT-4o agrees with NIST only moderately (kappa 0.31 to 0.37)". On the scale this deck uses for ALCE (0.53 moderate, 0.70 substantial), 0.31-0.37 is "fair". Numbers are right (UMBRELA paper text, `_knowledge/rag_eval/2026-12-02_rag_eval_metrics_factcheck.md`). | "agrees with NIST only fairly (kappa 0.31 to 0.37 on the four grades, 0.42 to 0.50 for relevant or not)". |
| F7 | nit | page 83, "Which generation number to reach for" | Page 83 says "next lecture" twice ("measures it on our archive", "gets its own lecture next (video 11)"). The "generation number" table starts with recall@k, a retrieval number. | Drop one "next"; retitle "Which number to reach for". |

## F1 probe (`<scratchpad>/f1_squad_probe.py`, no API cost)

Reference: "The Lori press starts at 2.5 bar and is raised to 3.2 bar after twenty minutes."

| Answer | slide's counting | SQuAD normalisation |
|--------|------------------|---------------------|
| "The Lori press runs at 2.5 bar." (slide, incomplete) | 6 of 7 shared, F1 0.522 | 5 of 6, F1 **0.476** |
| "Start at 2.5 bar, then 3.2 after 20 minutes." (slide, right) | 6 of 9, F1 0.480 | 6 of 9, F1 **0.500** |
| "The Lori press starts at 2.5 bar and is kept there." (wrong) | 9 of 11, F1 0.667 | 8 of 10, F1 **0.640** |

The claims check on the next frame ("Comparing facts") would need its example updated too if the answer changes; it uses
the cold-open answer, so it can stay as is.

## Questions for the instructor (not asked yet: the instructor is reviewing and will check later)

- **Q53** (F1) Fix the F1 example? Recommended: the wrong-answer swap above (it makes the point stronger and survives
  the official scorer). Alternative: keep the example and say "counting every word, without SQuAD's normalisation".
- **Q54** (F4) One eval-set lesson or two? Recommended: keep this deck's 8 questions and add one line pointing back to
  deck 09's numbers, moving this section's weight to *who writes the questions* (GPT-4o mini wrote copied questions 8
  of 8; told to paraphrase, 5 of 8 found first). Alternative: re-measure figs 06 and 12 on deck 09's 16-question sets
  (consistent, but changes several quoted numbers). Or leave both as they are.
- **Q55** (F2, F3, F5, F6, F7) Apply the small wording fixes when the instructor's own comments come in, in the same
  pass? Recommended: yes, one compile, so the open notes PDF is not replaced mid-review.

## Round 3: answers and what was done (2026-12-03 ~22:10)

Answers (interview tool, ~22:05): **Q53** swap in the wrong answer; **Q54** link back to deck 09 and shift the focus to
who writes the questions; **Q55** apply the small fixes now.

| ID | Done |
|----|------|
| F1 / Q53 | "Comparing words": the incomplete answer is now the wrong "The Lori press starts at 2.5 bar and is kept there." (8 of 10, P 0.80, R 0.53, F1 0.64) against the right one (6 of 9, 0.67, 0.40, 0.50), counted with SQuAD's normalisation (reference 15 words; footnote says how). The red box now says the *wrong* answer wins. |
| F2 | recall@k keybox: "first the answer has to be among the k chunks the generator reads. Where it sits matters less (section 1)." |
| F3 | MRR frame retitled "Mean Reciprocal Rank, from last lecture", text says last lecture scored every ranking with it; cold-open row "Where did it land? (MRR, last lecture)". |
| F4 / Q54 | "The defect, measured" opens with deck 09's 16-question result (embeddings MRR 0.922 -> 0.613) and puts the weight on who writes the questions; the hand-written provenance of the plotted copied set kept. "recall@k over the whole set" says the eight are like last lecture's own-words set. |
| F5 | Cold open: "last lecture's 18 chunks plus the two press-manual revisions, 20 in all". |
| F6 | UMBRELA: "agrees with NIST only fairly (kappa 0.31 to 0.37)". |
| F7 | Page 83 says "next lecture" once; "Which number to reach for". |

Compiled twice, 0 errors, 92 pages; footer, small-text detectors clean (the clipping detector's page-83 flag checked by
eye). `_notes.pdf` refreshed: it was still byte-identical to the previous clean PDF (no annotations saved).

## Follow-up from deck 11 review round 1 (2026-12-04)

Deck 11's Q56 renamed the product event "recall" to "withdrawal" for display (DECISIONS #131). The last graph slide
here ("When no chunk can hold the answer") asks the same question, so it now says "...that led to a withdrawal?",
"Withdrawal notices name incidents" and "supplier, press, incident, withdrawal". Recompiled, 92 pages, 0 errors,
detectors clean; `_notes.pdf` was still a plain copy and was refreshed.
