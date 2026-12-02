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
