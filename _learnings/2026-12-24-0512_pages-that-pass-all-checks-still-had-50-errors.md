# Pages that passed every automatic check still had about 50 errors an expert would notice

**Symptom.** 20 pages of `medical_ai/` had passed the build, the reference check (every DOI exists, title and year fit) and the browser
check. Their writers had been told to open every source. Three independent reviewers, who got the pages and the sources but not our
opinion, then found 73 problems. I checked the serious ones at the source: one was wrong itself (scores that contradicted the paper's
own text), the rest held. Together with small follow-ups that made 110 text corrections.

**What kind of errors.** They repeat, so look for these first:

| Kind | Example |
|:--|:--|
| Right number, wrong group | 97.3% was for lung cancer, we wrote kidney. An AUC of 0.76 was from the UK, we wrote it next to Denmark (0.67). |
| One dataset becomes "all" | A result for MIMIC-CXR was told for "three US datasets". In another of the three it was the opposite for sex. |
| Two results of one abstract merged | 11 times acceleration (whole films, under 10 s) and 23 ms (single images, less acceleration). |
| **Criticism that the paper has already answered** | "The authors don't discuss it", but the appendix does. Seven cases on five paper pages. The most embarrassing kind in a talk with the authors. |
| Own calculation right, conclusion wrong | "It can't be both": it can. "That is about the size of the test set": an ordinary test finds the difference. |
| Definition and example disagree | HD95: the text pooled both directions (1.0 mm), the example took the maximum of two percentiles (3.4 mm). |
| Outdated | A trial quoted from its interim analysis, although the final result was out for eleven months. |

**The reviewers also found something in a paper.** The overall danger rates in Table 2 of RealICU (0.300 and 0.473) can't come from its
own group tables: the five groups hold 82% of the stays at 0.09 to 0.18, so the rest would need more than 1.0. We had built a headline
on these numbers.

**What to do.**

- A statement like "the paper doesn't mention..." needs a search through the whole PDF with the appendix, with several words.
- For every number, copy the words around it too: which dataset, which subgroup, which model.
- Before publishing, one independent reviewer per 6 to 8 pages, report only, with links as evidence. It cost about 500,000 tokens per
  reviewer and was worth more than all scripts together.
- Check the reviewers as well. Don't apply a finding that you haven't seen in the source.

**A checker can be too friendly.** `check_refs.py` accepted an entry as soon as one surname matched, so an invented co-author passed. It
now compares every named author with the registry.

**A number script can share the author's mistake.** On the RL pages (`llms/15_post_training/rl_explained/`) an advantage was given as 0.95.
By the page's own definition (grade minus average grade) it is 0.65. The script that "checks every number" used 0.95 too, because the
same head had written both, so it confirmed the error. A script checks the arithmetic, not whether the right thing is calculated. The
independent reviewer found it in the first reading.
