# One repeated word in a hand-written input decided a whole experiment

**Symptom.** Deck 09 (RAG 2) showed "LLM keywords" ranking the answer 3rd under BM25 and spent a frame explaining it as
vocabulary mismatch. The keywords were a labelled hand-written stand-in: `Lori press`, `pressure`, `operating pressure`.

**Cause.** The scorer sums over query terms, so the second `pressure` counted double and lifted the vacuum packer. The
same words once:

```
Lori press pressure operating pressure   BM25 3  embeddings 1
Lori press operating pressure            BM25 1  embeddings 1
```

Real replies looked nothing like it. GPT-4o mini kept the story (`hydraulic gauge, line two, reading strangely, ...`)
and changed nothing; GPT-6.1 Terra dropped enough of it to rank 1 in both.

**Also in the same deck.** "Every score there was 0.000" was true of one chunk, not the list (best 1.924), and three
recommended repairs had been measured in the provenance notes but the slide did not say they failed.

**Consequences.**
- A labelled stand-in is still a fabricated input: the label does not stop the next frame from explaining its result.
  A logged call cost $0.0002.
- Before explaining why a row lost, change one thing in its input and rerun. Dedup took 5 minutes.
- Add the no-method baseline. The last sentence alone (1/1) beat every extractor but one and tied that one.
- A number in the provenance block that contradicts a slide's advice belongs on the slide.
