# Numbers in demo hints were wrong in every first draft; printed tables can be recomputed

**Symptom.** Lesson 2 of `medical_ai/` said "from about x4 on, the model with the lower AUC is the better one to use". The right value
was x5.5. The AUC in another demo was given as 0.75 and is 0.74. The writers of the other lessons found the same kind of mistake in
their own drafts (1,200 labels instead of 1,500, threefold instead of twofold).

**Cause.** The hint was written from a feeling for the curve, not from the curve.

**What to do.** Every number that a hint, a caption or a quiz answer names gets computed by a small script before the page is done. The
rule is in `medical_ai/src/WRITING_GUIDE.md`.

**The same habit finds things in papers.** With nothing but the printed tables:

- The table of ten CT models times six types of finding gives 46% of the variation to the model and 47% to the type, so "dictated by
  finding type, not encoder" holds only without the two weakest models (13% against 80%).
- 63% of the RealICU windows are "stable", so a program that always says "stable" beats every tested agent on accuracy (0.459).
- 94% broken answers "after up to five rounds" is close to what five independent attempts at 38% give (91%).

Each took minutes, and each became the most useful paragraph on its page.
