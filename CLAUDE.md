# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Helper Files - check before starting any task

- **`WORKFLOWS.md`** - maps every recurring task type to its workflow, skill, and source-of-truth file, plus definition-of-done tables and hard rules. **Read the matching row before improvising a workflow.**
- **`_learnings/`** - one Markdown file per lesson (`YYYY-MM-DD-HHMM_slug.md`). **Write new lessons here.** Skim the filenames at session start and read any that look relevant to what you are about to touch.
- `LEARNINGS.md` - **read-only archive** (frozen 2026-08-08; see its header for why it was not split). Dated gotchas and incidents: LaTeX, Quarto, Windows tooling, machine limits. Still worth reading, but do not append.
- `CONVENTIONS.md` - course-specific naming and structure decisions (deck/notebook/folder naming, QMD template, YouTube link-text rule).
- **`_work_sessions/`** - per-session logs (one TOML per session, newest filename last). Skim the last 2-3 at session start for context; write a new one at session end (`wrap-session` skill). Format: `_work_sessions/README.md`. (`PROGRESS.md` is the pre-2026-07-22 archive - read-only.)
- `DEFERRED_TODO.md` - parked topics.

## Build & Deployment

- **GitHub Actions** auto-renders Quarto site on every push to `main` (~5 min). No local rendering needed.
- Workflow: `.github/workflows/publish.yml` — renders `.qmd`/`.ipynb` files, deploys `docs/` to GitHub Pages
- Legacy `Makefile` and `render_only_changed.py` still exist but are superseded by Actions
- `make push render=false msg="message"` — quick commit+push without rendering
- Site: https://hayktarkhanyan.github.io/python_math_ml_course/

## What not to raise with the instructor

A class project is a showcase: don't plan or ask about student copies, accounts or logistics. Never mention that something is long. Verify
content (questions, answers, Armenian wording) yourself instead of asking for a proofread. Details: `CONVENTIONS.md`, "Projects and what to
raise with the instructor". (Instructor, 2026-12-25: "this is as a general rule".)

## LaTeX / Beamer Slides

- **pdflatex** via TeX Live 2025; compile with `pdflatex -interaction=nonstopmode FILE.tex` — run it **twice** so `\tableofcontents` (the Outline frame) and cross-references resolve. A single pass after deleting the `.toc` leaves the Outline blank.
- **After the PDF is ready, clean the build junk:** run `./ma/.venv/Scripts/python.exe clean_latex.py` (repo-wide) or `... clean_latex.py PATH` (one dir/`.tex`). It deletes `.aux/.log/.nav/.toc/.snm/.vrb/...` next to every `.tex` only (never the `.pdf`, never Python `logs/`), plus stray `texput.*`. Run it before committing so aux files never get staged.
- Two slide collections: `math/Lectures/stat/` (16 decks, 541 frames) and `math/Lectures/optim/` (6 decks)
- Also: `misc/claude_code/slides/` (5 decks on Claude Code topics)
- Shared conventions: Beamer `default` theme, `dove` color scheme, 16:9 aspect ratio
- Color palette: `popblue` (theory), `sampred` (data), `paramgreen` (parameters), `warnred` (warnings), `orange1`, `violet1`
- All diagrams are TikZ/pgfplots code — no external images
- Use `/beamer-overflow-check <pdf_path>` skill after compiling to visually detect clipped content
- **Polishing a deck before delivery?** Follow the *Deck polish / review loop* in `WORKFLOWS.md`: fact-check, then a self-driven overflow pass, then an **opt-in Sonnet "student review"** of the rendered slides, then verify and commit. The student-review step is one Sonnet subagent that reads only the rendered PNGs (as a first-time student) and flags factual / overflow / clarity issues; it is a standard part of the flow, but **always ask before launching it** (per the subagent rule) - never run it automatically.

### `ml/` deck authoring conventions (instructor preferences)

> **Full style guide: `ml/SLIDE_STYLE.md` — the single source of truth.** The `slide-style` skill auto-loads it when you build or edit a deck. Read it before creating or editing a deck. Key points below are a summary.

- **New deck workflow:** interview the instructor on content first, then draft an outline for approval, then build.
- **Transition slides:** the instructor likes **section-transition slides** — a `[plain]` frame with a `popblue` bold title + one short motivation line — before each major section. Add them by default.
- **Figures live in a sibling `fig/` folder; the Python that generates them lives in a sibling `py_src/` folder** (e.g. `ml/ch2_classification/py_src/*.py` → `ml/ch2_classification/fig/*.pdf`). Run those scripts with the `ma` venv (see Python Environment). **Every essential figure must be Python-generated, not TikZ** - TikZ only for small throwaway visuals (quick boxes-and-arrows the frame could live without).
- **Two PDFs per delivered lecture — clean vs `_notes`:** the clean `NN_topic.pdf` is compiled from `.tex` and is fully reproducible; `NN_topic_notes.pdf` is the same slides **hand-annotated live during the lecture**, exported afterward, and is **NOT reproducible**. So a recompile must only ever write the un-suffixed `NN_topic.pdf` — **never overwrite or clean a `_notes.pdf`**. After delivering a lecture: recompile the clean PDF, keep the `_notes.pdf`, and link **both** in the chapter qmd (clean PDF · `PDF (նշումներով)` · video). **Before class, every compile of a not-yet-taught deck also writes `NN_topic_notes.pdf` as a plain copy of the clean PDF** (instructor, 2026-10-23), so the annotations land in that file and the clean one stays clean. Refresh the copy only while it is byte-identical to the clean PDF (checked with `cmp -s` BEFORE recompiling); once it differs it holds annotations and is never touched. Steps: `compile-deck` skill, step 1b. Naming + qmd template: `CONVENTIONS.md`.
- **"See my comments to deck NN" means comments in its `_notes.pdf`:** use the `deck-pdf-comments` skill (it starts with `non_essential/deck_pdf_comments.py`), not html-review. (Instructor's chosen review loop since 2026-12-02.)
- **When the instructor asks to open a deck, open its `NN_topic_notes.pdf` if one exists - never the clean PDF.** The notes file is the one they annotate; Edge saves ink into whichever file is open, and the clean PDF is overwritten by the next compile. (2026-10-28: "open tokenization deck" opened the clean LLM-1 PDF; 653 ink strokes landed in it and had to be moved to `_notes.pdf` before the next compile could erase them.)
- **To show the instructor a notebook, open its HTML export, not the `.ipynb`** (instructor, 2026-10-31: "so we dont open vscode every time i wanna check"). `./ma/.venv/Scripts/python.exe non_essential/notebook_to_html.py NOTEBOOK.ipynb` writes `NOTEBOOK.html` next to it in seconds (TOC, collapsible sections, saved outputs, standalone); open that with `Start-Process`. Notebook builders call it after executing.
- **Open a compiled deck in the browser for review** with PowerShell `Start-Process`, one at a time with a short gap (a rapid `cmd /c start msedge` loop drops windows):

```powershell
Start-Process "msedge.exe" -ArgumentList '"C:\...\deck.pdf"'   # repeat per file, ~0.5s apart
```

## Quarto Configuration

- Project type: **book** (`_quarto.yml`)
- `execute: enabled: false` — notebooks are pre-rendered, not executed during build
- `_quarto.yml` paths must be **exact case** — Linux CI is case-sensitive
- Custom callouts defined: Links, Python, Libraries, Math, ML, Misc
- Themes: cosmo (light) / darkly (dark) with toggle
- **Markdown formatting gotcha:** Quarto requires a blank line before lists, blockquotes, and other block elements. Without it the content renders as plain text instead of formatted markup.

```markdown
<!-- BAD — Quarto won't render the list -->
Some text:
- item a
- item b

<!-- GOOD — blank line before the list -->
Some text:

- item a
- item b
```

This also applies to ordered lists, blockquotes (`>`), code fences, and tables. Always leave a blank line before any block-level element.

## Homework .qmd Files

- Located in `math/00_*.qmd` through `math/25_*.qmd`
- Difficulty: `{data-difficulty="1"}` → 🧀, `"2"` → 🧀🧀, `"3"` → 🧀🧀🧀
- Bonus: `.bonus-problem` class → 🎁
- Solutions use Quarto profiles: `{.content-visible when-profile="solution"}`

## Python Environment

- **Use the course environment `ma/`** (at the repo root) for ALL Python in this repo: numpy, pandas, scikit-learn, matplotlib, torch, transformers, the notebook tooling and the rest of what the repo imports. It is a **uv project**: the packages are pinned with `==` in `ma/pyproject.toml` and `ma/uv.lock`, and the venv lives in `ma/.venv/` (rebuilt this way on 2026-11-26 after a disk cleanup deleted the old unpinned venv; DECISIONS #124). Do NOT spin up ephemeral `uv run --with ...` envs; they re-download packages on a cold cache and waste time.
- Run scripts by calling the venv interpreter directly (no activation needed):
  - Git Bash: `./ma/.venv/Scripts/python.exe path/to/script.py`
  - PowerShell: `.\ma\.venv\Scripts\python.exe path\to\script.py`
- **To add a package:** `uv add --project ma --bounds exact <pkg>` (writes the exact version into `ma/pyproject.toml` and the lock, then installs). Never `uv pip install` into it: that skips the pin and the lock, and the package is gone the next time the venv is rebuilt.
- **If `ma/.venv` is lost:** `uv sync --project ma`, then re-register the Jupyter kernel the notebook builders use: `./ma/.venv/Scripts/python.exe -m ipykernel install --user --name ma --display-name "Python (ma)"`.
- conda is installed (`base` + several envs under `~/.conda/envs/`) but is NOT on the Git Bash/PowerShell PATH. `ma` is a uv project, not a conda env.
- Figure-generation scripts (e.g. `ml/**/py_src/*.py`) write PDFs to a sibling `fig/` and logs to `logs/`; run them with the `ma` interpreter.

## Testing

- pytest configured for `python_libs/` directory
- Run: `pytest python_libs/` or individual test files
- Tests are teaching examples (calculator, elections, movies), not CI-enforced

## Architecture

- **python/** — 18 Jupyter notebooks: Python fundamentals → OOP → capstone
- **python_libs/** — 18 Jupyter notebooks: data science stack (NumPy, Pandas, etc.)
- **math/** — 26 `.qmd` homework modules + `Lectures/` (Beamer slide decks)
- **ml/** — active ML course (formerly `ml_new/`): chapter folders `01_regression_intro`, `02_main_concepts`, `03_classification`, `04_trees`, plus clustering, dimensionality-reduction, trees, neural-network, and genai decks. Quarto pages registered in `_quarto.yml`; Beamer decks live under each chapter.
- **llms/** — the LLM part of the course (moved out of `ml/14_llms` on 2026-10-28): one folder per deck, `01_tokenization` to `20_anatomy_2026` (`05_` to `08_` hold the industry sessions, videos 12-15: voice, vision, cloud, shipping; DECISIONS #133, #143), each with its own `fig/`, `py_src/`, `results/`; the course-map figures and borrowed stills used by several decks live in `00_shared/`. Decks load `\input{../../ml/preamble}` and follow `ml/SLIDE_STYLE.md`. Website part "🧠 LLMs" in `_quarto.yml`. Map: `llms/README.md`.
- **medical_ai/** - self-study pages on medical AI research (standalone HTML built from Markdown, not on the course website; public repo, so nothing personal in them). Edit only `medical_ai/src/`, then build and check with `medical_ai/tools/`; rules in `medical_ai/src/WRITING_GUIDE.md`, map in `medical_ai/README.md` (DECISIONS #140)
- **misc/** — supplementary materials: Google Colab guide, dl4nlp lectures, Claude Code slides
- Course is bilingual: Armenian (Հայերեն) + English throughout all materials

## Tasks (kachayt)

Hayk's tasks for this project live in kachayt (his task platform), section **Metric Academy**: open it with
`kt` (starts it if needed, http://127.0.0.1:5180). When Hayk asks to add, move, finish or check tasks
from here, use the global `kachayt` skill and file them under that section, for example
`uv run ~/OneDrive/Desktop/00_notes/kachayt/scripts/kachayt.py add "..." --section "Metric Academy"`.
Project notes: `... kachayt.py note "Metric Academy"`.
