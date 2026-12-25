# CONVENTIONS

Recurring decisions made across this course. Codify here so future-me and Claude don't reinvent them per file.

This is course-specific only. Tooling conventions (uv, logging, plot colors, etc.) live in `CLAUDE.md`. Recurring deferrals live in `DEFERRED_TODO.md`.

Last updated: 2026-09-28

---

## Naming

### Lecture slides — `NN_topic_name.{tex,pdf}`

- `NN` is a two-digit ordinal matching the YouTube playlist position (e.g. `01`, `02`, `04`).
- Topic name in lowercase with underscores: `01_intro_linear_regression.tex`, `06_overfitting_cross_validation.tex`.
- No `L01`, `L01b`, `L01c` style prefixes — those are legacy and being phased out as decks are reviewed.

### Notes PDFs — `NN_topic_name_notes.pdf`

- Sits next to the slide PDF.
- Before class it is a plain copy of the clean PDF, written by every compile of a not-yet-taught
  deck (instructor, 2026-10-23), so the instructor annotates this file live and the clean one stays
  clean. A compile refreshes it only while it is byte-identical to the clean PDF; once it differs it
  holds annotations and is never overwritten. Steps: the `compile-deck` skill, step 1b.
- After class it is the hand-annotated version: not reproducible, committed once annotated.
- **Review rounds before class** (instructor, 2026-12-02: "i liked this comment on pdf approach ill do this in
  future"). The instructor highlights and comments in the `_notes.pdf`; the `deck-pdf-comments` skill reads them.
  The commented file is kept as `NN_topic_name_notes_reviewK.pdf` (round K), then `_notes.pdf` is refreshed from the
  fixed deck. The comments, the fix for each and what was done live in `NN_topic_name_REVIEW.md` next to the deck.
  Used for RAG decks 09 (rounds 1-2) and 10.

### Homework notebooks — `NN_HWX_solution.ipynb`

- `NN` is the YouTube playlist number for THAT homework video.
- `HWX` is the homework number within the chapter (`HW1`, `HW2`).
- Example: `04_HW1_solution.ipynb` = playlist video #4 = solution to homework 1 of chapter 1.

### Chapter folders — `NN_short_descriptor/`

- Under `ml/`. Number prefix gives global course order.
- Example: `ml/01_regression_intro/`, `ml/02_main_concepts/`.
- **Legacy `chNN_` folders are being phased out.** As of 2026-08-16, `ml/01_*` through `ml/10_*`
  are converted (the classic ML track); the deep-learning chapters still carry `chNN_` prefixes
  and get renumbered as they are delivered.
- **Watch the transitional ambiguity:** `ml/10_dimensionality_reduction/` (converted) and
  `ml/ch10_diffusion/` (legacy) both read as "10". Until the legacy set is converted, refer to a
  chapter by topic in any student-visible text, not by bare number. Same for
  `ml/11_neural_networks/` (converted 2026-09-16) and `ml/ch11_rl/` (legacy), and for
  `ml/12_cnn/` (converted 2026-09-30, DECISIONS #55) and `ml/ch12_vlm/` (legacy).
- **`llms/` folders** follow the topic order, `NN_topic/` (`02_decoding/` = LLM-2, the second topic). Inside, a
  taught deck carries its YouTube playlist number (`02_decoding/03_decoding.tex`: video 03, after the
  tokenization lecture 01 and practical 02); an untaught deck keeps its label `LLMn_topic.tex` until delivery.
  The label LLM-n in slides is the topic order too (DECISIONS #113, 2026-11-09).
- **A practical lives in the folder of the topic it belongs to, not in a new top-level folder.** One file goes in the
  topic folder itself (`02_decoding/04_llm_api.ipynb`); a session with its own project gets a subfolder named by its
  video number (`03_tools_agents/07_kargin_agent/`). Its section goes on that topic's website page. A new top-level
  folder only for a new topic, because it renumbers every folder after it (decided twice: #110, #123).
- **Two-part lectures** use `NN_1_` / `NN_2_` (first seen 2026-09-16: `41_1_neuron_to_network`,
  `41_2_multilayer_nets` in `ml/11_neural_networks/`).

### Chapter QMD — `NN_chapter_topic.qmd`

- Lives inside the chapter folder. Number matches the chapter folder number.
- Example: `01_regression_intro/01_regression_intro.qmd`.

### Random images — `ml/00_random_image/NN_descriptive.jpg`

- One per chapter, used in the QMD's Random section.
- Numbered to match the chapter that references it.

### Page files are lowercase snake_case

- Every file the site renders: `python/01_intro.ipynb`, not `01_Intro.ipynb`. The site builds on
  Linux, where case matters; Windows hides a mismatch until the live site 404s.
- Renaming a page that is already live: `git mv` (via a temporary name for case-only changes) and
  add `aliases: [Old_Name.html]` to its front matter so the old URL redirects (DECISIONS #48).

### Page titles — `"NN Title"`

- Number, space, title. No colon after the number, no em dash (use ` - ` or `: ` inside the title).
- Numbers follow the order in `_quarto.yml` and never repeat in a sidebar part; a sub-chapter gets a
  letter (`14b GANs`). Legacy `chNN_` folders show their sidebar number, not their folder number,
  until they are renamed (DECISIONS #49).

---

## Links on rendered pages

- A link either works or does not exist: no `[..]()` or `[..](ToDo)`. Missing content is plain-text
  `TBD` (DECISIONS #51).
- Textbooks link to their file in the course Drive folder, never to `bibliography/` (untracked;
  DECISIONS #52).
- GitHub / Colab links into this repo use the exact git path, case included.
- Templates (`python/00_template.ipynb`, `python_libs/00_template.ipynb`, `math/xx_template.qmd`)
  mark must-fill targets `NN_topic` / `NN_name` / `VIDEO_ID` / `URL` and keep optional blocks in
  HTML comments. Fill or delete them in the copy.
- Before pushing site changes: `./ma/.venv/Scripts/python.exe non_essential/check_links.py` (~2 s). Every
  few weeks: add `--live` for external link rot. Manual, not a CI gate (DECISIONS #53).

---

## YouTube link text

**Link text MUST match the YouTube video title exactly.**

- No invented `[NN]` prefixes if the actual YouTube title doesn't have one.
- No translation, paraphrasing, or "cleanup" of the title.
- If YouTube says `Գերհարմարեցում, թերհարմարեցում, Cross-Validation`, the QMD link says `Գերհարմարեցում, թերհարմարեցում, Cross-Validation`. Period.
- Reason: students search by title, and a mismatch makes the link harder to verify.

---

## QMD structure

Each chapter's QMD follows this template (see `01_regression_intro/01_regression_intro.qmd` for the canonical example):

```markdown
---
title: "NN Chapter Title"
resources:
  - data/file.csv   # only if the page resources need to be served
---

# 🎲 Random

- [Optional weekly link](https://...)

![image.png](../00_random_image/NN_descriptive.jpg)

# 📚 Նյութը

- [📺 Exact YouTube title](https://youtu.be/...), [🎞️ Սլայդեր](NN_slides.pdf), [📝 Նշումներով](NN_slides_notes.pdf)
- ... one bullet per lecture video / homework video ...

# 🏡 Տնային

... assignment descriptions, one per HW ...

<flag-counter HTML>
```

If a section's content doesn't exist yet, mark it `TBD` rather than omitting — visible TBDs prevent silent gaps. Plain text only: never an empty link like `[📺 Video]()` (see Links on rendered pages).

**Lists, not paragraphs** (instructor, 2026-11-12: "i dont like that pdf video and so on are just as last line
of a long paragraph and overall i dont like long paragraphs use lists pls"). Each lesson gets its own `##`
heading; right under it, its links on their own list lines (📺 video, 🎞️ slides, 📝 notes, the notebook); then
the topics as a list. Model: `llms/02_decoding/decoding.qmd`. The LLM pages and ML chapters 01-13 follow it since
2026-11-12. When a lesson has no intro sentence, put a `Թեմաները․` line between its link list and its topic list:
Pandoc merges two lists separated only by a blank line into one.

**Page title = the topic number** (the folder's), not the video or file number: `llms/02_decoding/decoding.qmd`
is "02 Decoding" although its lecture is video [03] (instructor, 2026-11-12).

---

## Per-chapter folder layout

Inside each `NN_chapter_topic/`:

```
NN_chapter_topic.qmd       # the page
NN_lecture_1.{tex,pdf}     # slide source + render
NN_lecture_1_notes.pdf     # hand-annotated
NN_HW1_solution.ipynb      # homework solution notebook
data/                      # datasets used by this chapter's notebooks
```

- **figures/** subfolder only if `.tex` decks include external images (TikZ-only decks don't need it).
- **No `gform/`, no quiz line**: the Google Form quizzes are dropped (DECISIONS #89).
  `ml/01_regression_intro/gform/` stays as the one form that was made.

---

## Borrowed video material — `_reference_<slug>/` in, `fig/borrowed/<source>/` out

Used twice now (3Blue1Brown in `ml/ch9_attention`, Welch Labs in `ml/ch16_jepa`), so it is a
convention rather than a one-off. Fetch with the `youtube-reference` skill - user-global since
2026-09-28 (`~/.claude/skills/youtube-reference/`, see DECISIONS #45). Its step 0 reads this
section, and **everything here overrides the skill's generic defaults** for this repo.

```
ml/<chapter>/_reference_<slug>/
  transcript.txt      # cleaned + timestamped   (committed)
  README.md           # beat map + re-fetch command, written by hand (committed)
  meta.txt            # one-line metadata       (committed)
  description.txt     # chapters + links        (committed)
  frames/             # fNN_HH-MM-SS.jpg        (committed, small)
  video.mp4, *.vtt    # GIT-IGNORED via the folder's own .gitignore
ml/<chapter>/fig/borrowed/<source>/
  descriptive_name.jpg   # the stills a deck actually uses, renamed
```

- **Check the video isn't already mined** - Grep `ml/` for the video id first. A deck may already
  carry its transcript (`research/`) and frames (`fig/borrowed/`); reuse them and skip the re-download.
- **Fetch straight into `ml/<chapter>/_reference_<slug>/`**, the sibling of the deck it supports -
  not the scratchpad (the skill's default when a repo has no convention). Ask which chapter if unclear.
- **Ground suggestions in the course pedagogy** - predict-first, worked numbers, trees-vs-nets
  honesty - and in a real deck under `ml/`, a chapter `.qmd`, or a `py_src/` figure.
- **Incorporate via the repo skills**: `slide-style` for decks, `make-figures` for redrawn figures,
  `compile-deck` to compile twice and clean the aux files (`clean_latex.py`). Record the change in
  the deck's `% Provenance:` block.
- **Worked README example:** `ml/11_neural_networks/_reference_welchlabs/README.md`.
- **Never commit the video.** `yt_fetch.sh` writes the `.gitignore`; keep it. ch16 carries ~355 MB
  of video locally and ~6 MB in git. The README's re-fetch command is the recovery path.
- **Frames get descriptive names when they enter `fig/borrowed/`** (`jepa_core_arch.jpg`, not
  `f18_00-31-20.jpg`). The reference folder keeps the timestamped originals so a frame can always
  be traced back.
- **The README is written by hand**, after reading the transcript — the script cannot summarise
  content. It carries a timestamped beat map, which becomes the shot list when building the deck.
- **Attribution goes on every borrowed slide**, as a small corner node. Full-bleed mechanism and
  the 16:9 / 4:3 macros are in `ml/SLIDE_STYLE.md`.
- **Check each still is *settled* and actually shows what its slide claims.** Nothing automated
  catches a mid-animation grab or a mismatched illustration — see
  `_learnings/2026-08-08-2300_borrowed-video-stills-need-a-settled-state-check.md`.

---

## Training runs — tag every artifact, never overwrite

Any script that trains a model and can be run more than once with different settings carries a
`TAG` constant, and **every** path it writes is built from it. Canonical example:
`ml/ch10_diffusion/py_src/train_panir_ddpm.py`.

```python
DATA_SIZE = 24
TAG = ""          # "" is the shipped run; "_lvl1", "_res32" etc. for experiments

def paths():
    d, suf = CHAPTER / "data", f"{DATA_SIZE}{TAG}"
    return (d / f"mashtots_panir_{DATA_SIZE}.npz", d / f"panir_ddpm_{suf}.pt",
            d / f"panir_ddpm_{suf}_ckpt.pt", d / f"panir_progression_{suf}.npz")
```

Rules:

- One `paths()` function returns every output path. No path literals scattered through the script — that is how a rerun silently clobbers the good weights.
- Weights, checkpoint, figures and any progression/metrics file all take the same suffix, so a run's artifacts are greppable as a set and comparable side by side.
- The untagged name (`TAG = ""`) is the **shipped** artifact — the one the qmd and notebooks load. Experiments always get a tag.
- Save weights as CPU tensors (`{k: v.cpu() for k, v in state_dict.items()}`). A checkpoint saved on a GPU raises on load for every student who does not have one.
- Store the config *inside* the checkpoint (`ch`, `levels`, `size`, `n_classes`, `letters`) and check for missing keys on load. A stale checkpoint that loads with mismatched keys produces plausible-looking garbage, which reads like a modelling bug and costs hours.

Reason: during ch10 four runs were compared (2-level, 1-level, 24px, 32px). Without tagging, each would have overwritten the last and no comparison would have been possible.

---

## Special top-level files

| File | Purpose |
|---|---|
| `CLAUDE.md` | Project-level instructions for Claude Code (build, LaTeX, Quarto gotchas). |
| `WORKFLOWS.md` | Task playbook for AI assistants: task -> workflow/skill/source-of-truth map, definition of done, hard rules. |
| `CONVENTIONS.md` | This file. Naming, structure, YouTube title rules. |
| `DEFERRED_TODO.md` | Parked topics (bias-variance bits, GLMs, causal inference, etc.). |
| `_learnings/*.md` | Non-obvious lessons, one file per lesson (`YYYY-MM-DD-HHMM_slug.md`). **New lessons go here.** |
| `LEARNINGS.md` | Read-only archive of pre-2026-08-08 lessons. Do not append; see its header. |
| `_work_sessions/*.toml` | Per-session logs (one TOML per session); `PROGRESS.md` is the pre-2026-07-22 archive. |

---

## Other holding areas

- **Orphan / not-yet-delivered decks** — keep in a dedicated staging folder; don't bury them in numbered chapter folders until they're part of a delivered lecture. The former `ml/upcoming_lectures/` held feature engineering + selection and was promoted to `ml/06_feature_engineering/` (2026-07-07).
- **`ml/deferred/`** — pre-built decks parked for "later in the course" (currently: GLMs, causal inference, regression inference). See `DEFERRED_TODO.md`.

---

## Notebooks (instructor interview, 2026-11-18: Q32-Q39)

- **No record/replay layer.** Call the model and the tools directly in the cell. No `recorder.py`-style module that
  saves and plays back calls (DECISIONS #116: "it complicates the codebase"). The tools notebooks
  (`llms/03_tools_agents/05_*`, `06_*`) keep theirs: they stay as taught (Q32).
- **Code is spread out** (Q33): one step per line, numbered step comments (`# 1. city name -> coordinates`), full
  variable names (not `g, p, w`), big dicts and calls one key or argument per line, functions of about 20-30 lines.
- **Prints: every step the first time a pattern appears** (Q34): the first tool call or agent run prints what was
  sent, what came back and what our code did; later runs of the same pattern print one summary line each.
- **Live results change between runs** (Q35): the build-time execution is the saved run students read, and the text
  quotes its results with the date ("in the run of 18 Nov"). A re-run in class gives new results, and that is fine.
- **Builder scripts stay** (Q36): each notebook is written and executed by `py_src/build_*_nb.py` (cells as strings,
  the `ma` kernel, HTML export). Edit the builder, never the generated `.ipynb`.
- **Helpers live in the notebook** (Q37). A `.py` module only when other code must import it too (as `server.py`
  imports `tools_lib.py`).
- **One version, `NN_topic_solution.ipynb`** (Q38): executed, run by the instructor in class, homework at the end. No
  student copy with TODO cells.
- **Size is decided per topic** at the outline stage (Q39); for scale, tools session 1 was 66 cells in 8 parts.

---

## Projects and what to raise with the instructor (2026-12-25)

- **A class project is a showcase:** one well-made codebase that shows how such a thing is put together. Do not plan or ask about student
  copies, accounts, setup, permissions or homework logistics.
- **Never raise length:** not of a session, a deck, a project or a list. Do not offer to trim and do not mention that something is long
  (the same rule as in `ml/SLIDE_STYLE.md`, now for everything).
- **Content is Claude's to verify,** not the instructor's to proofread: questions, answer points, Armenian wording. Check them against the
  decks, the glossary and the lint, fix what is wrong, and only then hand them over. Ask only when a real choice is open.
- **Finished code is reread for readability** before it is called ready: the notebook rules above (one step per line, numbered steps, full
  names, functions of about 20-30 lines) hold for project code too.

---

## When to update this file

- Whenever a decision gets made twice — that's a convention waiting to be written.
- Whenever you catch yourself re-explaining a structural choice to Claude or to a future-you.
- Delete any convention here that's been abandoned. Stale conventions cause more confusion than no convention.
