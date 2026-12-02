---
name: deck-pdf-comments
description: >
  Use when the instructor has reviewed a deck by highlighting and commenting in its `_notes.pdf` and says so:
  "see my comments to deck 10", "check my comments on the 09 pdf", "I left comments in the slides", "pls see comment i
  added for 09". Reads every comment with non_essential/deck_pdf_comments.py, saves them verbatim to the deck's
  REVIEW file, works out a fix per comment, asks the open decisions, fixes the deck, keeps the commented PDF and
  refreshes the notes copy. Not for HTML pages (html-review) or briefing comments (aziz).
---

# Instructor's PDF comments on a deck

The instructor reviews a deck in Edge: opens `NN_topic_notes.pdf`, highlights text, types a comment on each highlight,
saves. Comments are often short ("how is agreement measured?", "then dont include it") and many per deck (19 and 22 in
the first two rounds, 2026-12-02). The instructor liked this loop and will keep using it.

## 1. Read and save every comment (before anything else)

```bash
./ma/.venv/Scripts/python.exe non_essential/deck_pdf_comments.py DECK_DIR/NN_topic_notes.pdf \
    --append DECK_DIR/NN_topic_REVIEW.md --keep-copy --render <scratchpad>/comments_NN
```

- `--append` adds "Round K: the instructor's comments in the notes PDF" with a C1..Cn table: page, slide title, the
  highlighted text, the comment **verbatim**. Never paraphrase a comment in this table.
- `--keep-copy` saves the commented PDF as `NN_topic_notes_reviewK.pdf` (byte-identical, checked). Do this before any
  compile, because the compile refreshes `_notes.pdf`.
- `--render` writes each commented page as PNG with the highlights visible. Look at them: "this slide is too
  overwhelming" only makes sense next to the slide.
- Exit 1 with "byte-identical to the clean PDF" means nothing was saved. Ask the instructor to save in Edge, or check
  which file was open. Do not guess the comments.
- Ink strokes (pen, mostly from class) show as `ink` rows: open the page image and read them by eye.

## 2. Work out each fix, then ask

- Fill the "Planned fix" column for every C, and link a matching earlier finding in "Q" if the deck has a review
  already (`NN_topic_REVIEW.md`, Q-numbered). A question in a comment ("how would that be tested?", "is this done in
  practice?") usually means the slide should answer it, often on a new frame.
- Research what the comments ask for (papers, library docs via Context7) before writing slides. Save long research
  to `_knowledge/<topic>/` and summarise it on the slide with sources. Up to two background research agents are fine;
  more needs asking.
- Collect what only the instructor can decide (which model, measure or explain only, scope) and ask with the
  interview tool, Q-numbered, recommended option first. Record the answers in the REVIEW file.

## 3. Fix, check, record

- Edit frames, figures and scripts. Follow `ml/SLIDE_STYLE.md`, including the rules that came out of these rounds:
  transitions at sub-topic breaks too, rules between table rows, years on every named model or paper, hand-written
  inputs labelled as illustrations.
- `compile-deck` skill: two passes, 0 errors, the three detectors, every page looked at on contact sheets
  (`non_essential/deck_contact_sheet.py`). Expect new frames and row rules to push boxes into the footer.
- Refresh the notes copy: `cp NN_topic.pdf NN_topic_notes.pdf` (safe, because step 1 kept the commented one).
- Add "What was done" to the REVIEW file: one line per C and per Q. Significant choices go in `DECISIONS.md`.
- Commit (the `_notes*.pdf` files stay uncommitted until the lecture), push, and open the new `_notes.pdf` in Edge
  so the next round of comments lands on the fixed deck. Tell the instructor to close any older tab of it without
  saving: saving from an old tab writes the old slides over the new file.
