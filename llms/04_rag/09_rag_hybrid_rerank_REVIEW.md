# Deck 09 (RAG lecture 2), instructor review round 2: 22 comments

**Source.** `09_rag_hybrid_rerank_notes.pdf`, saved 2026-12-02 00:52, 76 pages. Every comment is a highlight annotation with
text; no ink. Read with pymupdf 2026-12-02 ~00:55. Backup of that PDF (before any change):
`<scratchpad>/09_notes_with_review_comments_backup.pdf`. The comment texts below are verbatim (typos kept), so this file
is the record even after the notes PDF is replaced.

IDs: `C1`-`C22` are the comments, in page order. `Q36`+ are the questions for the instructor (continues the Q sequence
from deck 10's review, which ended at Q35).

## Status

- [x] all 22 read, each checked against the rendered slide
- [x] research for C1 (asked to answer in chat), C7, C8, C14, C15
- [x] quick measurements (`<scratchpad>/probe09_review2.py`, no API calls), numbers below
- [x] decisions Q36-Q42 (answered ~01:05, see the end of this file)
- [x] fixes, 2026-12-02 ~01:50: deck now 87 pages, compiled twice with 0 errors, footer, small-text and clipping
      detectors clean (the clipping detector's two remaining flags are `[fragile]` frames it cannot parse, checked by
      eye). Commented PDF kept as `09_rag_hybrid_rerank_notes_review2.pdf` (untracked); `_notes.pdf` refreshed.

## What was done, per comment

| ID | Done |
|----|------|
| C1 | Answered in chat (research below). Statistical extractors, their motivation and the 7-bar figure moved to the appendix; the main flow measures the two LLMs vs the last sentence (new fig `l42_05b`). |
| C2 | Guard now: skip the call on a short first message, rewrite follow-ups and long messages; LangChain skips it on an empty history. |
| C3 | New frame "Our data" (3 chunks, both phrasings, where the questions came from). "Add the scores" names its question. |
| C4 | Frame removed; its keybox moved to "The same three failures, with numbers". |
| C5 | New frame "The obvious merge: take turns" with a worked mini-example and the measured numbers on both sets. |
| C6 | New frame "RRF on the same two lists": every term written out, k = 60 and k = 0. |
| C7 | New frame "Where 60 comes from" (defaults table) and "In code" (the 3-line RRF, the packages). |
| C8 | Same frame: the paper's own words on k = 60, and k = 0 / 60 / 1000 on both sets. |
| C9 | "Our data" says the questions were LLM-written and 14 of 16 reuse a word of the answer. |
| C10 | Frame removed (Q40). |
| C11 | Frame removed; 16 own-words questions added and everything rerun on both sets (cold-open scatter, hybrid results, k, take turns, reranking). |
| C12 | Real cross-encoder timings (1.3 s / 100 pairs, 3.7 h / million) and the GPU answer (1,800 pairs/s on a V100: 0.06 s / 9 min). |
| C13 | Stage tags in blue / orange / green, matching the cascade figure. |
| C14 | ColBERT to the appendix with an adoption line; "how common" row in the three-shapes table. |
| C15 | Transition "Relevant is not the same as true"; new frames "What the reranker actually reads" (fig 20 + code), "Rerankers you can use", "Can we just tell the reranker the date?" (it cannot: it also prefers rev 4 when "today" is 2023). |
| C16 | New frame "What a vector index is, and what a vector database adds". |
| C17 | Plot left, three bullets right. |
| C18 | Bullet rewritten: "It shares the machine ...". |
| C19 | Exact vs approximate defined on the index frame. |
| C20 | Transition "Past 100,000 chunks"; IVF in 2D (fig 21), then the greedy graph walk in 2D (fig 22), then the HNSW layers with an express-train explanation; "skip list" dropped from the title. |
| C21 | Comes after the 2D IVF picture now, retitled "Look into more clusters, miss fewer neighbours". |
| C22 | Watch box with the shifted-chunks example. |

Also found while fixing: IVF recall numbers drifted with the venv rebuild (scikit-learn 1.9.1): 98.8% / 57.5% became
98.3% / 54.9%; slides now quote whole percents (recorded in the deck's provenance block and in `l42_index_figs.py`).
And a Beamer gotcha: a `{\small ...}` right after a frame title is read as the subtitle
(`_learnings/2026-12-02-0151_beamer-brace-after-frame-title-is-a-subtitle.md`).

## The comments and what to do

| ID | Page | Slide | Highlighted | Comment (verbatim) | Proposed fix | Needs |
|----|------|-------|-------------|--------------------|--------------|-------|
| C1 | 20 | In practice: let an LLM rewrite the question | "In practice: let an LLM rewrite the questio" | pls answer in chat and do search on whether keywrod search is used at all in pracice or not. im starting to feel like the entire keywrod search section should go to the appendix, what do you think? | Research below. Move RAKE/YAKE/KeyBERT and their measurements to the appendix; the main section becomes: the rambling message (8-9) -> LLM rewrite -> expansion -> multi-query -> guards. | Q37 |
| C2 | 22 | Rewriting: what goes wrong, and the guards | "skip the call when the message is already a clean question." | how would one know that its a clean question? | Replace with a rule you can code: "First message and short: search as typed. A follow-up (there is chat history) or a long message: rewrite." LangChain's history-aware retriever skips the rewrite when the chat history is empty. | - |
| C3 | 27 | What normalisation does to the picture | "chunks, best first" | brdy for what? is this a sample question? perhaps in the beggining of this slideset adda frame showing the questions and chunks - just so we can see some examples pls - not much | The figure uses question 1, "What pressure should the press run at for Lori cheese?", and says so nowhere. New frame after slide 2, "Our data": 5 of the 18 chunks, 5 of the 16 questions, and where the questions came from (C9). | - |
| C4 | 27 | same | "What normalisation does to the picture" | the point that the 3 subplots are making is hard to get queickly | The figure cannot show its claim: the query's lowest BM25 score is 0, so panels 1 and 3 have the same shape. Remove it and move its keybox ("keep only the order") to the end of slide 26. | Q40 |
| C5 | 28 | Reciprocal Rank Fusion | "Reciprocal Rank Fusion" | before this i guess we can also just talk about the obvious way of keeping top x from one alg and top x from the other and i guess handling the edge case of when there is aoveralp ,,, | New frame before RRF: "The obvious merge: take turns". Measured on the 16 questions: alternate the two lists and skip duplicates. Embeddings first: MRR 0.919, worst rank 5. BM25 first: 0.856. Who goes first decides it, and being found by both lists counts for nothing. RRF removes that choice. Numbers to be recomputed if the question set changes (Q36). | Q36 |
| C6 | 28 | same | the RRF formula | pls explain the equestion with an example, u can use more slides if needed | New frame right after the formula: three chunks, two short lists, every term written out with k = 60 (and once with k = 0 for contrast). Slides 30-31 stay as the real by-hand case. | - |
| C7 | 29 | What the constant k is for | "...rank 1 gives 0.0164 and rank 2 gives 0.0161." | so whats the default? also what puthong packages we use for all this staff here? | (a) Defaults table: the paper 60, Elasticsearch `rank_constant` 60, Milvus `RRFRanker` 60, Azure AI Search 60, Qdrant `k` 2 (zero-based ranks, so 1/(rank+2) counts from 0), Weaviate's default is not RRF since v1.24 (relative score fusion, alpha 0.75). (b) New frame "In code": what this deck used (BM25 written in numpy, `sentence-transformers` for e5, RRF in 3 lines) and the usual libraries: `rank_bm25` / `bm25s`, `sentence-transformers` (embeddings and cross-encoders), databases with hybrid built in (Elasticsearch, OpenSearch, Weaviate, Qdrant, Milvus). | - |
| C8 | 31 | By hand: the fusion, k = 60 | "k = 60" | isnt it unnatural that this is the choice? | Say where 60 comes from: Cormack et al. (2009) "fixed [it] during a pilot investigation and not altered during subsequent validation". Measured here: any k from 0 to 1000 gives MRR 0.912-0.917; only the cheese-room question moves (rank 6 at k=0, 9 at k=60, 10 at k=1000). | Q36 |
| C9 | 32 | Now run it on all 16 questions | "Our 18-chunk toy corpus:" | maybe its also worth sating near the beggining that questions were llm generated and now very carefully thats why maybe there is alot of word overalp and bm25 doesnt stuggle much | Measured: 14 of 16 questions share a content word with their answer chunk; of the 6 labelled "paraphrase", 4 share 1-3 words. Only 2 share none. State it on the new data frame (C3). | Q36 |
| C10 | 34 | The repairs, measured | the table of repairs | this procedure of truing tons of staff looks like overfitting | Correct: seven repairs tried on the same 16 questions, best one kept. Either reframe ("we tuned on the test questions on purpose; even then the best repair only ties the embeddings alone") or remove the frame. | Q40 |
| C11 | 36 | We tried to make BM25 win | "We tried to make BM25 wi" | maybe reove this slide. also actually maybe change the questions a bit - paraphrase some, and rerun some of the main parts so we have a better storyline which matches the reality better | Remove (Q40). New question set and rerun (Q36). | Q36, Q40 |
| C12 | 43 | Put a number on "cannot afford" | "A better GPU moves every row of this table and does not change its shape." | so how does the point change? | Say it with numbers. The sentence-transformers docs list `ms-marco-MiniLM-L6-v2` at 1,800 pairs per second on a V100 GPU: 100 pairs in 0.06 s, 1,000,000 pairs in about 9 minutes. The GPU makes reranking 100 candidates cheap and still leaves a million pairs far too slow per question. This also needs a real cross-encoder in the table instead of the "12-layer stand-in" (Q38). | Q38 |
| C13 | 45 | Choosing the width of each stage | "Measure recall at stage one and precision at stage two" | maybe add some colors to differenticate stage 1 and 2 | Tag each bullet "stage 1 (retrieve)" / "stage 2 (rerank)" in two colours, the same two as the cascade figure on slide 44. | - |
| C14 | 46 | A middle option: let the tokens meet, but late | the title | how often is this used really? | Research below: a common research baseline, production use lagged; supported natively in Vespa and Qdrant (multivectors), and new commercial models use it (Mixedbread Wholembed v3, March 2026). Most RAG stacks run bi-encoder + cross-encoder. Proposal: ColBERT and MaxSim to the appendix, one line in the three-shapes table. | Q39 |
| C15 | 48 | The case reranking cannot solve | the title | maybe do transaiton slide, otherwise topic change was too quick. also cant we add the date to the crossencoder promt? also show how the criss encoder call is made i wanna teach how is the query actaully constructed and tell what rerankers are there | (a) Transition slide before it ("Relevant is not the same as true"). (b) Measure it: score both revisions with a real cross-encoder, without dates, with dates in the chunk text, and with "today is 2026-12-02" in the question. Expected: dates do not help, since the model was trained only on relevance and has no idea that newer replaces older; an LLM reranker told to prefer the newest can do it (that is option 3 on slide 50). (c) New frame "What the reranker actually reads": the input is `[CLS] question [SEP] chunk [SEP]`, the real tokens of one pair, one forward pass, one number out; then the 3-line `CrossEncoder(...).predict(...)` call. (d) New frame "Rerankers you can use": open models (`ms-marco-MiniLM-L6-v2`, `bge-reranker-v2-m3`, Qwen3-Reranker, mxbai-rerank-v2) and hosted ones (Cohere, Voyage, Jina), plus an LLM as reranker. Versions re-checked on the vendor pages when the frame is built. | Q38 |
| C16 | 52 | Start by not building an index at all | "n index" | maye also explain what an index is? students dont know weaviate and so on and whats its beneifics and why its really needed | New frame at the start of the section, "What a vector index is": a structure that finds the nearest vectors without comparing against all of them. A vector database = that index + the chunk text and metadata + filters + updates + a server. FAISS is a library; Chroma, Qdrant, Weaviate, Milvus, pgvector are databases. Why: speed past ~100k chunks, filtering, persistence, many users at once. | Q41 |
| C17 | 52 | same | the plot | this plot is a bit hard to interpret quickly maybe add some insight bullet points near it | Plot left, three bullets right: a straight line on log-log axes means 10x the vectors costs 10x the time; our 4,000 chunks take 0.34 ms; a million take ~100 ms, fine for one user. | - |
| C18 | 53 | So when does brute force stop being enough? | "competes with" | wdym competes with? | Rewrite: "It shares the machine. One question runs the encoder, the scan, the reranker and often the LLM on the same hardware, one after another, so every 100 ms of scanning comes out of the same latency budget." | - |
| C19 | 53 | same | "exact sca[n]" | wdym by exact scan? whats the not exact one? | Define both where the word first appears (slide 52): exact = exhaustive = compare with every vector, returns the true top k. Approximate (ANN) = compare with a subset that an index picks; much faster, can miss. The next slides are two ways of picking the subset. | Q41 |
| C20 | 54 | HNSW: a skip list in high dimensions | the whole figure | i dont get at all why this slide appeared and what it says add transition slide and a lot betteer explanations | Rebuild the part: a transition ("Past ~100k chunks: compare with fewer vectors. Two ways to choose which"); IVF first, with a 2D k-means picture, since students know k-means from the ML part; then HNSW as a greedy walk on a neighbour graph of real 2D points, then why layers help. Drop "skip list" from the title (not sure students know skip lists). | Q41 |
| C21 | 56 | Approximate means approximate | the plot | like before, not really sure about this, whats the point? | After the 2D IVF picture, the curve's point is one knob: "look into 1 cluster and you miss 4 of the 10 true neighbours; look into 3 and you miss almost none". Retitle accordingly. | Q41 |
| C22 | 61 | The index is a build artifact | "Patching single chunks drifts out of sync." | not sure what the issue with just updating is | Concrete example: insert one sentence near the top of a 10-chunk document, and with fixed-size chunking every later chunk shifts, so there is no single "changed chunk" to update; old text stays searchable next to the new. Delete all of the document's chunks by id and insert the new ones. | - |

## C1 in full: is keyword search used in practice?

Two different things share the name, and the answer differs:

1. **BM25 (keyword search) as one half of hybrid retrieval: yes, widely.** Every major search engine and vector database
   ships it with RRF built in: Elasticsearch (`rank_constant` default 60), Milvus (`RRFRanker`, default 60), Azure AI
   Search (k = 60), Qdrant (RRF, default k = 2), Weaviate (hybrid; default fusion is relative score since v1.24).
   Anthropic's Contextual Retrieval study (2024): embeddings alone cut the top-20 failure rate from 5.7% to 3.7%, adding
   BM25 to 2.9%, and a reranker on top gave a 67% total reduction.
2. **Keyword extraction (RAKE, YAKE, KeyBERT) on the user's question before searching: I found no evidence of it in
   production RAG.** Where the extractors show up is at indexing time: LlamaIndex's `KeywordExtractor` writes an
   `excerpt_keywords` metadata field per chunk (with an LLM), and it still has a `RAKEKeywordTableIndex` index type. On
   the query side, frameworks use an LLM: history-aware rewriting, multi-query, HyDE. No source gave adoption numbers
   either way, so "not used" rests on absence of evidence plus the framework docs.

**My view: yes, move the statistical extractors to the appendix.** The lesson of the experiment was "drop the story",
and the last sentence alone already shows it (rank 1 in both). Keep in the main deck: the rambling message (8), which
words did the scoring (9), the LLM reply with its costs (12), and one measured slide (14), simplified to whole message vs
the two LLMs vs the last sentence, with RAKE/YAKE/KeyBERT bars moving to the appendix. Frames 10, 11, 13, 15, 16 go to
the appendix or merge. BM25 itself stays in the main deck: it is the half of hybrid that production systems actually run.

Sources: Anthropic, "Contextual Retrieval" (anthropic.com/news/contextual-retrieval); Elasticsearch RRF reference;
Milvus RRF Ranker docs; Microsoft Learn "hybrid search ranking"; Qdrant "Hybrid and Multi-Stage Queries"; Weaviate
"Hybrid search" docs; LlamaIndex metadata extraction docs; LIR workshop @ ECIR 2026 call (arXiv 2511.00444) for ColBERT
adoption; sentence-transformers "MS MARCO Cross-Encoders" table for the GPU throughput.

## Measured for this review (`probe09_review2.py`, ~20 s, no API cost)

Word overlap, content words (stopwords removed) of each question found in its answer chunk:

```
keyword    2/5 lori, press            | What pressure should the press run at for Lori cheese?
paraphrase 0/4                        | How warm is the room where the cheese matures?
identifier 1/1 prs-400                | PRS-400
paraphrase 3/5 after, recall, service | Which press was taken out of service after the recall?
keyword    2/4 gauge, hydraulic       | How often should the hydraulic gauge be checked?
paraphrase 1/5 milk                   | At what temperature is the milk heated to kill bacteria?
paraphrase 3/6 curd, into, milk       | How long until the milk turns into curd?
keyword    1/4 knives                 | What protective equipment is needed for the knives?
identifier 1/1 vac-400                | VAC-400
keyword    3/4 cheeses, harder, press | Which press handles harder cheeses?
keyword    3/4 brine, lori, tank      | brine tank temperature Lori
identifier 3/5 parts, prs-410, spare  | Can we still buy spare parts for the PRS-410?
keyword    2/3 gauges, pressure       | Who calibrates the pressure gauges?
keyword    3/4 pressure, residual, wheels | What is the residual pressure when wheels are sealed?
paraphrase 0/5                        | Are incoming deliveries checked for drug residues?
paraphrase 3/5 curd, cut, into        | How small are the pieces the curd is cut into?
-> 14 of 16 share at least one content word with the answer
```

RRF MRR by k (BM25 alone 0.837, embeddings alone 0.922):

```
k = 0, 1, 2   0.917  worst rank 6
k = 5, 10, 20 0.914  worst 8
k = 30, 60    0.913  worst 9
k = 100, 1000 0.912  worst 10
```

Only the cheese-room question changes rank; the other 15 are identical for every k.

The naive merge (alternate the two lists, skip duplicates): embeddings first 0.919 (worst 5), BM25 first 0.856
(worst 5). The top 3 of each list, merged, hold 4-5 chunks and contain the answer for 15 of 16 questions.

Note: the 16 questions were written by Claude while drafting the deck (l42_data.py says "written ONCE, before any
measurement"). They are LLM-written, and that is why they reuse the chunks' words.

## Questions for the instructor

Asked 2026-12-02 ~01:05 with the interview tool; answered the same minute.

- **Q36** (C5, C8, C9, C11) The question set. **Answer: add 16 own-words versions, "but u do it pls"**: Claude writes
  them (not GPT-4o mini), freezes them before any retrieval is measured, and everything is rerun on both sets.
- **Q37** (C1) The keyword-extraction section. **Answer: extractors to the appendix.**
- **Q38** (C12, C15) Which real cross-encoder. **Answer: `cross-encoder/ms-marco-MiniLM-L6-v2`.**
- **Q39** (C14) ColBERT / late interaction. **Answer: move to the appendix.**
- **Q40** (C4, C10, C11) Which frames to remove. **Answer: all three: slides 27, 34 and 36.**
- **Q41** (C16, C19, C20, C21) "Making the search fast". **Answer: rebuild it, "feel free to spend more if needed".**
- **Q42** The notes PDF after the fixes. **Answer: rename the commented one to `09_rag_hybrid_rerank_notes_review2.pdf`
  (untracked), then refresh the notes PDF from the new deck.**

Also 2026-12-02 ~01:10: the instructor started reviewing deck 10 (`10_rag_generation_eval_notes.pdf` opened, still a
plain copy of the clean PDF, Q16-Q35 not yet fixed).

---

## Follow-up from the deck 10 review, 2026-12-02 (not a deck 09 comment round)

- **Q26:** the two revisions now use deck 10's wording (`l42_data.REVISIONS`; rev 2 "held at 2.5 bar for the whole of
  the pressing stage", was "2.0 bar for the whole pressing cycle"), the date kept as metadata. Re-measured: e5 0.8772 vs
  0.8743, gap 0.003, superseded still higher (was 0.008); cross-encoder 3.80 / 3.74, dates in chunks 3.83 / 3.67,
  "today 2026" 2.52 / 4.04, "today 2023" 2.45 / 3.85, winners 2, 2, 4, 4 as before; reranker-input figure re-drawn
  (38 tokens, score 3.74). New gray line on "Measured on the two revisions": with "issued 2019" in the text, as deck 10
  stores it, rev 4 wins by 0.002, so the gap is noise. `l42_data` raises if the decks drift apart again.
- **Q43:** "Our data" says both question sets were written by an LLM (Claude), the second frozen before measuring.
- **Q45:** rules between table rows (60 added by script), layout re-fitted on 8 pages. 87 pages, 0 errors, detectors
  clean. `_notes.pdf` refreshed (it was still a plain copy).

---

# Round 3: the instructor's comments in the notes PDF (10), 2026-12-02 15:24

Source: `09_rag_hybrid_rerank_notes.pdf`, read with `non_essential/deck_pdf_comments.py`. The commented PDF is kept as `09_rag_hybrid_rerank_notes_review3.pdf`. Comment text verbatim (typos kept); "Q" = a matching earlier finding; fill in "Planned fix" before changing the deck.

| C | Page | Slide | Highlighted | Comment (verbatim) | Q | Planned fix |
|---|---|---|---|---|---|---|
| C1 | 25 | The obvious merge: take turns | "Measured on our 16 questions (average of 1/rank; 1.0 means always first): document’s words user’s own words take turns, embeddings first 0.919 0.586 take turns, BM25 first 0.856 0.388 Who goes first decides the result, a" | "its weird that it has soo much effect on it, how many were taken overall?" |  | Both lists are taken in full, so the merged list holds all 18 chunks. The gap is almost all first place: in the own words 6 answers that only the embeddings had first drop to place 2, and 1/rank halves (6 x 0.5 / 16 = 0.19 of the 0.20 gap). Add an 'answer in the top 5' column: 13 of 16 either way (16 of 16 in the document's words). Say it on the slide. |
| C2 | 29 | Where 60 comes from, and whether it matters | "it rescales the scores" | "a few notes on how its rescaled pls" |  | Weaviate row: since v1.24 the default is relativeScoreFusion: each list min-max rescaled to [0, 1] (best 1, worst 0), then alpha x vector + (1 - alpha) x BM25 with alpha = 0.75 (Weaviate docs). Point back to 'Then normalise them first?', which measured how min-max fails. Split the frame if it overflows. |
| C3 | 29 | Where 60 comes from, and whether it matters | "average of 1/rank:" | "1/rank of what? not super clear what was measured" |  | New frame before 'take turns': how a ranking is scored. Each question has one answer chunk; score = 1/rank of that chunk (1, 0.5, 0.33 ... 0 if missing), averaged over the 16 questions = mean reciprocal rank (MRR). Worked example on real ranks. Every later table says 'MRR'. |
| C4 | 34 | So when is hybrid worth it? | "Measured at scale: Anthropic (2024)" | "pls specify better which paper and what it did, do it on a sperate slide" |  | New frame after 'So when is hybrid worth it?': Anthropic, 'Introducing Contextual Retrieval', engineering post 19 Sep 2024 with an appendix, not a paper. 5 datasets, 6 embedders, failure = 1 - recall@20, 'rank fusion' not specified. Its appendix compares embeddings vs embeddings + BM25 with NO context: best embedder (Gemini text-004) 5.7% -> 5.0% (vague code questions 6.9 -> 7.0, worse); weaker Cohere multilingual 11.7% -> 6.8%. New fig l42_23 from the appendix numbers. Fix the summary line on p34 (3.7% is contextual embeddings). |
| C5 | 42 | What the reranker actually reads | "[CLS] what pressure should the manual revision 4 : the lori press run at ? lori press starts [SEP] press at 2 . 5 bar and is raised to 3 . 2 bar after twenty minutes . blue: the question (segment 0) orange: the chunk (se" | "are those relly the tokens or you have showed each word a a token? e.g. did the model use one token for each token really?" |  | Yes, real: the figure comes from the model's own tokenizer (WordPiece, 30,522 entries, lower-cased). Every word in this pair happens to be in the vocabulary; 24 words of our chunks are not and split, e.g. pasteurisation -> paste ##uri ##sation, PRS-400 -> pr ##s - 400. One line on the slide with two examples. |
| C6 | 42 | What the reranker actually reads | "3.74" | "is there a range that the numbers fall into?" |  | No fixed range: a raw logit (the output layer is one linear unit, sentence-transformers applies no activation for this model). On our 576 pairs: -11.5 to +8.5; every one of the 288 own-words pairs is below 0, yet reranking still moved answers up. Sigmoid(3.74) = 0.98, not a calibrated probability. New frame 'The number that comes out' with fig l42_24 (scores of answers vs other chunks, both sets). |
| C7 | 42 | What the reranker actually reads | "one number: higher = mor one number: higher = more relevant higher = relevant" | "maybe add 1-2 slides on how is a reranker trained? e.g. how data gathered, what metric used ... some interesting staff" |  | Two new frames. (1) The data: MS MARCO (Microsoft, 2016): 1,010,916 real Bing questions, ~10 passages each from Bing, editors marked the passages they used (label 1, not exhaustive, so some negatives are really relevant), BM25 hard negatives. (2) Loss and metric: binary cross-entropy (Nogueira and Cho 2019), which is why the output is a logit; MRR@10 on ~7,000 dev questions = our metric cut at 10. BM25 16.7 -> BERT-large 36.5 (Jan 2019) -> MiniLM-L6-v2 39.0 with 23M weights (model card). |
| C8 | 45 | Does it help here? | ": 0.613" | "whats that 0.613? whats measured?" |  | Covered by the C3 frame; this slide says 'MRR 0.613 -> 0.634' and what it is. |
| C9 | 61 | Idea 2: walk a graph | "Per question: start anywhere. Look at the current vector’s neighbours and move to whichever is closest to the question. Stop when no neighbour is closer." | "but for each question we usually want fixed amount of top vectors back, e.g. 10, does this mean that sometiems we can get less vectors?" | Q52 | New frame after 'walk a graph': the real search keeps the ef closest vectors seen so far (a beam), not one, and returns the best k, so you get k results if ef >= k (hnswlib: 'ef cannot be set lower than k'). The catch is real: pgvector returns at most hnsw.ef_search rows (default 40), so LIMIT 100 gives 40, and a filter matching 10% of rows leaves about 4 (pgvector README; fix: iterative scans, 0.8.0). Measured numbers depend on Q52. |
| C10 | 62 | HNSW: add express layers on top | "e sparse top layers," | "what are those layers? how do you get them?" | Q52 | New frame after the HNSW picture: each vector, when inserted, draws its top layer at random, P(layer >= l) = M^-l (Malkov and Yashunin 2016, m_L = 1/ln M); it is linked to its nearest neighbours on every layer up to that one. With M = 16 and 1M vectors: about 62,500 on layer 1, 3,900 on layer 2, 244 on layer 3, 15 on layer 4. Like a skip list; no clustering involved. Measured numbers depend on Q52. |

## Round 3: research and question

Measured for this round (`<scratchpad>/probe09_r3.py`, 9 s, no API cost): the take-turns ranks per question (C1),
the tokenizer on our chunks (C5), the cross-encoder's raw scores on all 16 x 18 pairs of both sets (C6).

Sources read: Weaviate docs (relativeScoreFusion, alpha default 0.75); Anthropic, "Introducing Contextual Retrieval"
(19 Sep 2024) and its Appendix II (per-dataset bars, transcribed; the Gemini text-004 averages reproduce the headline
5.7 / 3.7 / 2.9 / 1.9 exactly); model card of `cross-encoder/ms-marco-MiniLM-L6-v2` (MRR@10 39.01, NDCG@10 74.30,
1,800 docs/s on a V100); Nogueira and Cho 2019 (arXiv 1901.04085: BCE loss, BM25 16.7 vs BERT-large 36.5 MRR@10 dev);
MS MARCO paper (arXiv 1611.09268: 1,010,916 Bing questions, ~10 passages each, is_selected not exhaustive);
pgvector README (results limited to hnsw.ef_search = 40; 10% filter leaves ~4 rows; iterative scans since 0.8.0);
hnswlib ALGO_PARAMS ("ef cannot be set lower than the number of queried nearest neighbors k").

- **Q52** (C9, C10) Real FAISS index, simulation, or explain only? **Answer (~15:50): "illustrative is fine, just
  make your point".** No new package: the HNSW rule, plain arithmetic for the layer sizes, the pgvector and hnswlib
  documentation for the top-k question.

## Round 3: what was done (2026-12-02 ~16:30), deck now 95 pages

Compiled twice, 0 errors; footer and clipping detectors clean (the clipping detector cannot parse the three
`[fragile]` frames; checked by eye); small-text detector flags only page 57 (fig l42_13 at 5.4 pt, unchanged since
before this round). All 95 pages looked at on contact sheets. Commented PDF kept as `09_rag_hybrid_rerank_notes_review3.pdf`
(untracked); `_notes.pdf` refreshed from the new deck.

| ID | Done |
|----|------|
| C1 | "Take turns": both lists merged in full (all 18 chunks); new "answer in top 5" columns (16/16 both ways; 13/16 both ways in the own words); red box explains the gap: 6 answers fall from place 1 to 2, 6 x 0.5 / 16 = 0.19 of 0.20. |
| C2 | "Where 60 comes from": how Weaviate rescales, with the formula (min-max per list, alpha = 0.75, 1 = vector only, 0 = BM25 only) and a pointer to the measured min-max failures. The k table moved to a new frame "Does k matter on our data?". |
| C3 | New frame "Before merging: how we score a ranking": 1/rank of the one answer chunk, averaged = MRR, worked on the embeddings' real own-words ranks (9.81 / 16 = 0.613); "steep at the top" note. Every later table says MRR. |
| C4 | New frame "What Anthropic measured (2024)": what the post is (engineering post with appendices, not peer-reviewed), fig l42_23 (no-context embeddings vs + BM25, per dataset, best and weaker embedder, transcribed from Appendix II), takeaways. "So when is hybrid worth it?" now quotes 5.7% -> 5.0% and 11.7% -> 6.8% (the old 3.7% -> 2.9% compared contextual configurations). |
| C5 | "What the reranker actually reads": these are the real WordPiece tokens; every word of this pair is in the vocabulary; 24 corpus words split (pasteurisation, PRS-400, whey shown). |
| C6 | New frame "The number that comes out" with fig l42_24 (all 576 pairs): no fixed range, -11.5 to +8.5, every own-words pair below 0 yet reranking helps, sigmoid(3.74) = 0.98 is not a probability, a cut at 0 keeps 13/16 vs 0/16. The code moved here. |
| C7 | Two new frames: "How a reranker is trained: the data" (MS MARCO 2016, real Bing questions, editor-marked passages, hard negatives, incomplete labels) and "... the loss and the score" (BCE, Nogueira and Cho 2019; MRR@10: BM25 0.167, BERT-large 0.365, our MiniLM 0.390). |
| C8 | "Does it help here?" says "MRR 0.613 -> 0.634" and what MRR is. |
| C9 | New frame "Asking for the top 10, not the nearest one" (before "Know your recall number"): the ef beam, k results when ef >= k, approximate; pgvector returns at most ef_search = 40 rows and a 10% filter leaves ~4; iterative scans (0.8, 2024); hnswlib refuses ef < k. |
| C10 | New frame "Where the layers come from" (after the HNSW picture): random top layer per vector, P = 1/M per layer, links on every layer below, expected sizes for 1M vectors and M = 16, the formula, skip-list analogy. |
| Q52 | No new package; explained with the rule and arithmetic (C9, C10). DECISIONS #130. |

Also fixed: "Put a number on cannot afford" no longer says "the cross-encoder from two slides back" (frames moved);
`non_essential/deck_pdf_comments.py` now numbers rounds and `_reviewN` copies after hand-made earlier rounds (it had
called this round 1 and saved `_review1.pdf`; renamed to round 3 / `_review3.pdf`).
