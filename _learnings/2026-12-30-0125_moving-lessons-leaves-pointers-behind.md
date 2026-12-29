# Moving lessons leaves pointers behind that every automatic check passes

**Symptom.** RAG, tools and voice were moved ahead of the theory lectures in November and December. A month later the theory decks still said "RAG (later in
the course)", LLM-11 still ended on "Next: the RAG chapter", and the explanation of the KV cache was a circle: LLM-2 pointed to LLM-14, LLM-14 to LLM-12,
LLM-12 to LLM-4, and LLM-4 never mentions a cache. LLM-14's PDF also showed the lecture numbers from before the renumbering: only its `.tex` had been changed.

**Cause.** Clipping, footer, small-text and acronym checks look at one deck. Nothing follows a pointer from one deck to the next.

**What finds it.** After a reorder: `grep -n -i "later\|next lecture\|chapter\|LLM-[0-9]" llms/*/LLM*.tex`, and follow every "see LLM-n" to a slide that really
explains it. Stale PDFs: compare the `LLM-n` counts of `pdftotext` with those of the `.tex`.
