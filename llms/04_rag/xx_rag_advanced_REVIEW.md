# Review of deck 11 (`11_rag_advanced`, RAG lecture 4: graph RAG), 2026-12-02

Status: **findings only, nothing changed in the deck yet.** Page numbers refer to the 44-page PDF of 2026-11-27
(`_notes.pdf` is still a plain copy of it).

What was checked: the whole `.tex`; every page on contact sheets; the footer and small-text detectors (both clean);
the measured claims against `results/l44_probe.json` and the corpus (`scratchpad check11.py`: BM25 recomputed with
`l42_data.bm25_scores`); the PageRank graph in `l44_figs.py` / `l44_probe_claims.py`; cross-references to decks 08-10.
The paper numbers were not re-fetched this time: the provenance block says each was read from the source on
2026-11-27, and the ones spot-checked from memory (HippoRAG R@5 68.2 / 89.1, 49.2 / 51.9, 79.3 / 77.7; RAPTOR 82.6 vs
62.3; GraphRAG 26,657 vs 1,014,611 tokens = 97.4% fewer) agree.

Overall: the deck is in good shape. The graph claims already rest on two real LLM extractions, and the hand-written
graph is labelled where it matters most. The findings are one wrong sentence, two cross-deck mismatches created by
the deck 09 and 10 rounds, a few overclaims, and the style rules the instructor set in those rounds.

## Wrong

**F1 - "One incident report shares no word with the question" (p3).** INC-118 shares `the` with the question
(BM25 0.100, rank 37 of 38; only one chunk of 38 scores exactly 0). Same trap as deck 09's filler words
(`_learnings/2026-12-01-2358_one-repeated-word-decided-the-keyword-experiment.md`). *Fix:* "One incident report shares
only the word \"the\" with the question: BM25 ranks it 37 of 38."

## Mismatches with the other decks

**F2 - deck 10 contradicts deck 11's cold open.** Deck 10's "When no chunk can hold the answer" (same question) says
"The answer is spread across forty documents ... five paragraphs cannot contain a pattern over forty." Deck 11 measures
that 6 chunks hold it and dense top-5 already names 3 of the 4 suppliers. *Fix (in deck 10):* "spread across several
documents, linked only by IDs; top-k finds some links and misses others (next lecture measures it)."

**F3 - MaxSim is now appendix material in deck 09 (p40).** The ColPali frame says "matched ... with MaxSim, the late
interaction of ColBERT (2020) from video 09". Since deck 09's round 2, ColBERT and MaxSim are in its appendix; the main
body has one line on late interaction. *Fix:* define MaxSim in place: "each question token takes its best-matching
patch, and those best scores are added up".

## Overclaims and missing labels

**F4 - recap "Top-k cannot see a chain" (p44).** Measured: it sees part of it (2 and 3 of 4 at k = 5). *Fix:* "Top-k
sees only part of a chain".

**F5 - hand-written graph not labelled on two frames.** "Local search" (p13: 4 paths, 6 chunks) and "Communities"
(p16: "Louvain on our 27 nodes") use the hand-written graph without saying so; p10 and p22 do say it. *Fix:* "(on the
hand-written graph)" on both, and on p13 one line pointing to p11 for what the LLM-built graphs need (neighbours ->
chunks, 8 chunks).

**F6 - "a tiny cluster of three nodes that traps the walker" (p22).** True, but for a reason the slide does not give:
the hand-written graph has three separate pieces (16, 8 and 3 nodes), and Dilijan Cultures sits in the 3-node piece,
so a walker that jumps in can only leave by jumping. *Fix:* "it sits in a 3-node piece cut off from the rest; a walker
that lands there can only leave by jumping".

## Style rules from the deck 09 and 10 rounds (`ml/SLIDE_STYLE.md`)

**F7 - rules between table rows.** 15 tables (on pp. 9, 11, 13, 15, 18, 23, 24, 25, 27, 28, 29, 31, 40, 41) have rules
only under the header. Same script as decks 09 and 10, then re-fit the layout.

**F8 - more transitions.** The graph section has 26 frames and one transition. Natural breaks: "Building the graph"
(before "Step 1", p9), "Questions about everything" (before "Global questions", p14), "Ranking by walking" (before
PageRank, p20), "Does it pay off?" (before the predict-first on ordinary questions, p25), "Where it is used" (before
p28). In the chunk section, possibly "Other fixes" before late chunking (p37).

**F9 - years.** "Microsoft's GraphRAG" at its first mention (p9) and "GPT-4" on the RAPTOR frame (p39) have no year
(2024, 2023).

## Explanations the instructor would likely ask for (pattern from deck 10's comments)

**F10 - LightRAG in one vague line (p24).** "matches entities and broader themes, one hop out" says little. LightRAG
pulls two kinds of keywords from the question: specific ones matched to entities, broad ones matched to
relationships, then adds the one-hop neighbours. One sentence more would do.

**F11 - Leiden vs Louvain (p16).** "its refinement Leiden, which also guarantees every group is connected": a student
will not see why Louvain might not. Half a line: "Louvain can leave a group held together by a node it later moved
out".

**F12 - question b of the sorting exercise (p31).** "Which presses has Kotayk Hydraulics supplied parts for...": if the
purchasing system records parts by supplier, the answer on p29's own logic is "query the database". Worth adding "or
a database query, if purchasing records it".

## Fine as is

- Every measured number on pp. 3, 6, 11, 34 matches the probe (evidence ranks BM25 3/1/7/21/4/37, dense 4/1/5/2/14/3;
  contract clauses 4.07 / 4.07, dense 0.814 vs 0.817, with context 5.00 / 3.61 and 0.920 / 0.872).
- The PPR worked example, the modularity table (asserted against networkx in `l44_figs.py`) and the formulas.
- Labelled illustrations: the hand-written graph (p10), the hand-written context sentences (p35), the domain table's
  questions (p28, with "tested so far" sources).
- Layout: no footer collisions, no text under 5.5 pt.

## Not in the deck, but open

- `rag.qmd` has no deck 11 entry yet (also listed in the outline's "still open").

## Answers, 2026-12-02 (interview tool)

- **Q50:** fix everything now, then open the deck for the instructor's review.
- **Q51:** fix deck 10 now too: F2 ("forty documents") and the page 55 slip ("three metrics", Q48).

## What was done (2026-12-02), deck now 50 pages

All of F1-F12. F1 "shares only the word \"the\""; F2 in deck 10 ("No chunk states the answer ... only the IDs between them
connect the two ... next lecture measures it", plus the page 55 "these metrics" fix, Q48); F3 MaxSim defined on the
ColPali frame; F4 recap "sees only part of a chain"; F5 "(hand-written graph)" on local search and communities, with a
pointer to the LLM-built result; F6 Dilijan Cultures sits in a 3-node piece cut off from the rest; F7 47 row rules
(none under the group label); F8 six transitions (Building the graph, Questions about everything, Ranking by walking,
Does it pay off?, Where graphs are used, Other ways to keep the document); F9 GraphRAG (2024), GPT-4 (2023); F10
LightRAG's two kinds of keywords; F11 why Leiden; F12 question b may be a database query. Layout re-fitted on 7 pages
(the library-status note on "Who is who" is now a plain line, not a box).

Checks: compiled twice, 0 errors; footer and small-text detectors clean; the three clipping flags (pp. 16, 36, 50) are
false positives, checked on the pages; all 50 pages looked at on contact sheets. `_notes.pdf` refreshed (it was a plain
copy). Deck 10: 92 pages, 0 errors, footer detector clean, notes refreshed (plain copy).

---

# Round 1: the instructor's comments in the notes PDF (8), 2026-12-03 23:57

Source: `11_rag_advanced_notes.pdf`, read with `non_essential/deck_pdf_comments.py`. The commented PDF is kept as `11_rag_advanced_notes_review1.pdf`. Comment text verbatim (typos kept); "Q" = a matching earlier finding; fill in "Planned fix" before changing the deck.

| C | Page | Slide | Highlighted | Comment (verbatim) | Q | Planned fix |
|---|---|---|---|---|---|---|
| C1 | 2 | The question video 10 left open | "a recall?" | "change this so its not confused with the metric" | Q56 | Rename the product event to 'withdrawal' (WD-2019-02, WD-2023-07) on slides and figure labels only; data and measurements keep 'recall'; one gray line says so. |
| C2 | 2 | The question video 10 left open | "The factory archive now has recall notices, incident reports and supplier records: 38 chunks in all, with the manuals from the earlier videos." | "show a bit samples" |  | New frame 'What the new chunks look like': 5 of the 18 new chunks (notice, two incident reports, a no-withdrawal report, a supplier record); the predict box moves there. |
| C3 | 3 | Measured: top- k gets part of the chain | "graph, LLM-built (8 chunks)" | "its not clear what this is yet" | Q58 | Keep the star; legend 'graph search, 8 chunks (later)' and one line 'How the graph is built and searched: the next section.' |
| C4 | 6 | Where each link of the chain ranks | "Step 1 (the recall notices) sounds like the question: both retrievers rank both notices in their top 4. Step 2 (the incident reports) is hit and miss: BM25 ranks INC-034 21st and INC-118 37th; dense gets three into its t" | "i feel like youre not showing some behind the scenes work on the slides" | Q57 | New frame 'How these ranks were measured': corpus, question, BM25 settings, dense model and prefixes, what was recorded, the green star's pipeline, the scripts. |
| C5 | 7 | What a vector index throws away | "Picture a detective’s evidence board. A vector index keeps the photos, sorted by how much each one looks like your question. Graph RAG also keeps the strings pinned between them." | "maybe add illustation for this analogy" |  | New fig l44_15 evidence board (illustration; left column = the real dense order, INC-112 at rank 14; right = the 2023 chain as strings). |
| C6 | 8 | The idea in one sentence | "Pay an LLM to read everything once and write down who is connected to whom, so that at question time you follow connections instead of hoping similarity finds them." | "llm cant tread eveything together, how is this actuall done? be precise, show examples" | Q59 | Replace the hand-written 'Step 1' with two frames: one call per chunk with the real prompt and GPT-4o mini's real output for INC-112; same name = same node, with the 2023 notice's real output, the joined path. Page 8 says 'one chunk per call'. |
| C7 | 19 | Global search is map-reduce over community summaries | "summary: milk intake milk intake partial answer + score 0-100 + score 0-100 summary: presses ummary presses partial answer + score 0-100 + score 0-100 summary: packaging packaging summary: brine, salt brine, salt partial" | "maybe reuse colors from last slide" |  | Map-reduce figure reuses the community colours of fig 03 (shared constants). |
| C8 | 19 | Global search is map-reduce over community summaries | "MAP" | "whats MAP?" |  | Lower-case map/reduce labels with what each does; one line: the two steps of the MapReduce pattern (Google, 2004), not the MAP metric of video 10. |

## Round 1: answers (interview tool, 2026-12-04 ~00:00)

- **Q56** (C1) How far should the recall -> withdrawal change go? **Answer: "just change recall to withdrawal, dont
  recompute staff, just note it - this is a teaching lecture, not a paper".** Display only; noted on the samples slide,
  in the provenance block and in `l44_figs.py`.
- **Q57** (C4) What should the slide show? **Answer: how it was measured.**
- **Q58** (C3) Where should the green star go? **Answer: keep it, explain in one line.**
- **Q59** (C6) How should the extraction be shown? **Answer: two frames, real outputs.**

## Round 1: what was done (2026-12-04 ~00:30), deck now 53 pages

Compiled twice, 0 errors; footer and small-text detectors clean; the clipping detector's one flag (the recap, page 53)
checked by eye, fine. All 53 pages looked at on contact sheets.
Commented PDF kept as `11_rag_advanced_notes_review1.pdf`; `_notes.pdf` refreshed.

| ID | Done |
|----|------|
| C1 / Q56 | "recall" (the product event) -> "withdrawal" on every slide and figure label: question, notices WD-2019-02 / WD-2023-07, local-search table, PPR, use-case table, entity resolution (the old manual's "2019 recall" kept verbatim, labelled "the old manual's word"). `l44_figs.show()` renames node labels; `l44_data.py`, the probe and both LLM extractions untouched. Gray note on "What the new chunks look like". Deck 10's last graph slide asks the same question with the same word (recompiled, its notes copy was still plain). |
| C2 | New frame "What the new chunks look like" (5 real chunks, display-renamed, IDs and suppliers in bold), predict box moved there. |
| C3 / Q58 | Star legend "graph search, 8 chunks (later)"; watchbox ends "How the graph is built and searched: the next section." |
| C4 / Q57 | New frame "How these ranks were measured" after the chain-ranks frame. |
| C5 | Fig l44_15 on "What a vector index throws away"; text shortened around it. |
| C6 / Q59 | "Step 1: one LLM call per chunk" (real prompt from `l44_extract.py`, real GPT-4o mini output for INC-112, 38 calls, $0.006) and "Step 2: the same name is the same node" (the 2023 notice's real output next to INC-112's, the joined path WD-2023-07 -> INC-112 <- salt lot -> Ararat Salt, arrows as the model wrote them, GraphRAG's description merge and gleaning). The quote on "The idea in one sentence" says "one chunk per call". |
| C7 | Fig l44_07 boxes use fig 03's community colours (`COMM_COLORS`). |
| C8 | Fig l44_07 labels "map: the same step on each summary, separately" / "reduce: combine"; slide line on MapReduce (Google, 2004), not the MAP metric. |

Also: the paragraph on "What two real LLMs extracted" shortened to fit after the longer word; no measured number
changed anywhere.
