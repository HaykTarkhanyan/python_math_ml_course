# Our parser's mistakes were scored as Docling's

**Symptom.** Video 13 compares three ways to get a table out of a PDF. Docling's first scores looked poor, and random:

| Table | first score | after the fix |
|---|---|---|
| 2.1 | 45 of 80 cells | 80 of 80 |
| 3.8 | 18 of 36 | 36 of 36 |
| 13.2 | 37 of 45 | 45 of 45 |

In 13.2 the missing cells were one whole column (2023: 942.0, 494.2, 872.9, 437.9), which is not how a table reader fails.

**Cause.** Two silent shortcuts in `docling_route` of `llms/05_vision_docs/py_src/v13_tables.py`:

- It kept only the largest table on the page. Docling splits a long printed table at a rule, so half of the correct
  output was thrown away.
- A cell that did not parse as a number was skipped without a word. The page prints `942.0` with a footnote mark
  (`942.0\uf0b2`), so the cell vanished and the rest of its row moved one place to the left.

**Consequences.** The deck was about to say Docling gets 3 of 7 tables right. It gets 8 of 10, the same as the text layer
sent to a cheap model.

**What to do.**

- Save a tool's raw output first, and parse it in a second step. The rerun cost 12 minutes only because the raw cells had
  not been saved.
- A cell that cannot be read stays as an empty slot. Never skip it.
- Before writing "tool X fails", open two or three of its failures next to the source. If the errors have a pattern (a whole
  column, everything after row 9), suspect the scoring code.
