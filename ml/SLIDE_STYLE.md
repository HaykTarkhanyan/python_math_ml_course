# Slide style guide — `ml` Beamer decks

Single source of truth for how the instructor wants slide decks built in this repo.
The `slide-style` skill points here. **Read this before creating or editing a deck.**

Captured from building the classification chapter (L11 logreg, L12 metrics, L13
calibration) and the regression decks (05 regularization, 06 hyperparameter tuning,
07 regression metrics). Update this file when a preference changes.

---

## Workflow

**New deck** (the instructor's preferred order):

1. **Interview first.** Ask about content for *this* deck — scope, what to include vs cut, which examples, how deep. Do not start from assumptions.
2. **Outline next.** Draft the section + frame list (an outline `.md`, e.g. `L03_OUTLINE.md`) and get approval.
3. **Then build.** Write the `.tex`, compile, clean, open the PDF for review.

**Editing an existing deck:** make the change, recompile, verify — no outline step needed.

**Compile loop:**

- `pdflatex -interaction=nonstopmode -halt-on-error FILE.tex` run **twice** (so `\tableofcontents`/Outline and cross-refs resolve).
- Then clean: `./ma/.venv/Scripts/python.exe clean_latex.py` (or `clean_latex.py PATH`).
- Beamer **clips overflow silently** (no overfull-vbox warning). Verify by rendering pages to PNG and eyeballing, or run the `/beamer-overflow-check` skill.
- Open a finished PDF for review with PowerShell `Start-Process "msedge.exe" -ArgumentList '"...pdf"'`, one at a time (~0.5s apart).

---

## Boilerplate

- `\documentclass[aspectratio=169]{beamer}` then `\input{../preamble}` (decks sit one level under `ml/`).
- End each `.tex` with a `% Provenance:` comment block — source material, which figures, key pedagogical decisions, and the forward pointer to the next deck. (Matches every existing deck.)

---

## Palette & callouts

Defined in `ml/preamble.tex`:

| Color | RGB | Use for |
|---|---|---|
| `popblue` | 52,101,164 | theory / definitions |
| `armred` / `sampred` | 200,30,40 / 204,0,0 | data, warnings |
| `paramgreen` | 0,140,70 | parameters, takeaways |
| `armorange` / `orange1` | 230,160,30 | watch-outs, highlights |
| `violet1` | 120,50,160 | accents |

Callout boxes via `fcolorbox{COLOR}{COLOR!8}{\parbox...}`:

- `armblue!8` — key point / definition
- `armred!8` — warning / trap / "this breaks"
- `paramgreen!8` — takeaway / "Next:" forward pointer
- `armorange!12` — watch-out / footgun

---

## Deck skeleton (defaults — include unless told otherwise)

- **Cold-open hook** before the Outline: bridge from the previous lecture or pose the motivating problem.
- **Outline** frame (`\tableofcontents`).
- One `\section` per major topic, each preceded by a **`[plain]` transition slide**: `popblue` bold title + one short motivation line.
  - **More transitions than sections (instructor, 2026-12-02: "i like transition slides pls have more of them").** Also put a transition (same macro, no `\section`) where a long section turns to a new idea that takes several frames, e.g. "Citations", "Graded relevance", "Who checks the judge?" in RAG deck 10.
- **Rules between table rows (instructor, 2026-12-02: "as an overall rule i like row breaks in tables").** Every body table gets a `\midrule` between its rows, not only under the header; drop the `\\[0.3em]` spacing the rule replaces. No rule directly under a group-label row (an italic `\multicolumn`). Decks 09 and 10 were converted; older decks get it when next edited.
- **Recap** frame at the end + a `paramgreen` **"Next:"** box pointing to the next lecture.
- **"Add it at the end" means the end of the main part** - before the Recap and before any `\appendix`, never after the appendix (instructor, 2026-10-02). The appendix stays the very last thing in the deck.
- **No HW frame in the deck.** Homework lives on the chapter `.qmd` page, not in the slides.
- **Long decks are fine — no fixed length, and don't split or trim a deck just because it's long.** One idea per frame; split only a single *dense* frame into two. A single deck may cover several subtopics in one file (e.g. binary + multiclass logistic regression).
  - **Never weigh frame count or session length at all (instructor, 2026-10-04: "stop thinking about minute amount of slide numbers ... I have full flexibility in the lecture, I prefer proper decks, that's the most important thing").** Do not offer "trim to ~N frames" options, do not argue for a session break, do not cite length as a cost. When a reviewer asks for a worked example or a missing step, the default answer is to add it. Cut only what repeats or confuses, never for time.
- **Full-bleed / full-screen frames — an approved default, not an exception (added 2026-07-21).** When a frame's payload is one strong visual — a big architecture diagram, a photo, an animation still, a borrowed video still, a rich generated figure — prefer a `[plain]` **full-screen** frame that lets the image fill the slide over the usual title+body+footer structure. Use it **sometimes**, by judgment: go full-bleed when the picture should do the talking (visualization-rich moments); keep the standard structure when the frame needs surrounding prose. Good practice: set up a full-bleed still with a short *preceding* normal frame, and keep only a small source/caption line (and optionally suppress the footer for the cleanest look).
  - **Mechanism.** 16:9 deck: `\usebackgroundtemplate{\includegraphics[width=\paperwidth,height=\paperheight]{fig/...}}` wrapped around a `[plain]` frame (see the welchlabs full-bleed pattern in `ml/11_neural_networks`). 4:3 deck (e.g. the `dl_*` LMU-embed set): letterbox the image on black so it is not distorted — see the `\bbslide` macro in `ml/12_cnn/dl_cnn_conv_math.tex`. Put the attribution/caption in a small `tikz` overlay node.
  - **Embedding external slides (e.g. LMU IML, CC BY 4.0) — added 2026-07-24.** Taking whole slides from an openly-licensed course is allowed; do **not** re-caveat licensing. Pull the *compiled* slide PDF from `github.com/slds-lmu/lecture_iml` (`slides-pdf/`, find via the GitHub API tree), extract the single page with `pypdf` into the deck's `fig/` (e.g. `lmu_shapley_value.pdf`), then drop it on a `[plain]` frame: `\includegraphics[width=\paperwidth,height=0.9\paperheight,keepaspectratio]{fig/lmu_*.pdf}` with a `{\scriptsize Source: LMU Interpretable Machine Learning (CC BY 4.0)}` line beneath. LMU's slides are 16:9 like ours, so they fill cleanly with just that strip. Pattern used for the SHAP-computation, worked-PFI, and husky slides in `ml/05_interpretability`. Embed when LMU's asset is strictly better (a real figure, a canonical worked table); author natively when the value is narrative fit (running example, controlled numbers).

---

## Content conventions

- **Language:** slide body and labels in **English**. Armenian only where natural (local examples, the `.qmd` page section headers).
- **Tone:** mostly straight delivery, **occasional light touch**. A running example is welcome; don't force humor or Armenian cultural references — use sparingly.
- **Running example:** thread one concrete scenario through a chapter where it helps (e.g. the cheese factory across classification).
- **Predict-first frames:** add them where a result is **counter-intuitive** (instructor's judgment, no need to ask) — e.g. "97% accuracy, 0% recall". Not on every frame.
- **Worked-numbers frame:** include one "by hand" example when the topic has computable mechanics (e.g. logistic `z -> p -> odds`).
- **Demonstrative numbers are the default; measure only when the claim is about a real model (instructor, 2026-10-05: "the idea is to teach the concept; if there is no harm from synthetic or demonstrative values, then it's perfectly enough ... no need for a 350 MB download").** Toy distributions, made-up vectors and worked examples from source decks are fine for showing how a mechanism works. Run a real model only when the slide states a fact about real-model behaviour (e.g. "GPT-2 loops under greedy decoding"), and then prefer what is already local or already in `results/`. No model downloads, no measurement sweeps and no new probes just to decorate a concept slide. (LLM-1 and LLM-2 measured nearly everything; that was more than the decks needed.)
- **Math:** show **full step-by-step derivations**, usually in a boxed/structured frame (e.g. the sigmoid derivation, MLE -> log-loss).
- **Code:** **minimal** — at most one canonical "in `sklearn`" snippet per topic. Teach the concept, not the API.
  - **Code is always highlighted, never plain `verbatim` (instructor, 2026-12-26: "always when putting code make it nice and with syntax
    highlighting").** `\input{../../ml/code_style}` after the preamble, then `\begin{pycode} ... \end{pycode}` in a `[fragile]` frame: a light box,
    coloured syntax, a code font. Break long calls into one argument group per line and say in a comment what each block does. First used in
    deck 12; older decks get it when they are next edited.
- **Misconception pre-empts** where a confusion is common (e.g. "0.5 is the default threshold, not a law"; "score vs calibrated probability").
- **Cite the source (convention).** For each named method/algorithm, cite the originating paper as **author(s) + year** (e.g. "AdaBoost (Freund & Schapire, 1997)", "gradient boosting (Friedman, 2001)"). For a **library/model**, give it a transition **card** (`\modeltransition` in `20_advanced_boosting.tex`) showing **year · company/authors · GitHub repo** (e.g. "LightGBM — 2017 · Ke et al. (Microsoft) · github.com/microsoft/LightGBM"). Verify years by web search before baking them in.
  - **Every named model, technique, dataset or paper carries its year (instructor, 2026-10-28: "when citing technique model paper and so on mention its year, for example slide 55's gpt 3.5 turbo").** Write "GPT-3.5 Turbo (2023)", "RoPE (2021)", "word2vec (2013)", "NaturalQuestions (2019)" - in prose, tables and figure titles alike. Give it at the first mention in each `\section`, and on every slide that cites it as a source or lists it with other models; a slide that already shows the year (an author-year citation, a table column) needs nothing more. A deck's running model (GPT-2 in LLM-2) gets its year once, on the title slide. Course cross-references ("PCA (ch10)", "LLM-1") are not citations and keep their pointer.
- **Abbreviations (convention).** Spell the **full name on first use, then introduce the abbreviation**, e.g. "Gradient-based One-Side Sampling (GOSS)", "Exclusive Feature Bundling (EFB)", "DART (Dropouts meet Multiple Additive Regression Trees)". After that, the abbreviation alone is fine.
  - **Exempt: obvious and already-taught acronyms (added 2026-08-02, instructor).** Do **not** expand terms that every reader of these decks already knows, or that the course itself has taught in an earlier chapter. Expanding them is noise, not rigor. The exempt set:
    - **Universal technical:** `ML`, `AI`, `CPU`, `GPU`, `API`, `PDF`, `HTML`, `CSV`, `SQL`, `IID`, `US`.
    - **Standard metrics and math:** `MSE`, `MAE`, `RMSE`, `MAPE`, `AUC`, `ROC`, `KL`, `MLE`, `MAP`, `ELBO`, `SGD`, `PDF`/`CDF`.
    - **Methods the course has already taught:** `PCA`, `CNN`, `RNN`, `LSTM`, `GRU`, `VAE`, `AE`, `SAE`, `SVM`, `KNN`, `NLP`, `LLM` - once the chapter that introduced them has been delivered. Signpost with the chapter on first cross-chapter use ("the RNN from ch7") instead of re-expanding.
    - **Named entities, venues, licenses, datasets:** `GPT`, `BERT`, `LMU`, `ICLR`, `NeurIPS`, `CC BY`, `MNIST`, `CIFAR`, `IMDB`.
  - The rule exists for terms a reader **cannot** look up from context - method names lifted from a paper (`SAGE`, `LOCO`, `GOSS`, `EFB`), or coined in the deck. Apply it there and nowhere else.
  - **This rule keeps getting broken, so verify it mechanically** - don't trust a read-through. Before a deck is done, run:

    ```bash
    sed 's/%.*//' DECK.tex | grep -oE '\b[A-Z]{2,6}\b' | sort -u
    ```

    Then, for every acronym in that list **that is not in the exempt set above**, confirm the deck expands it *somewhere* (`grep -i "full name" DECK.tex`). Ignore LaTeX markup and code keywords. If the check flags only exempt terms, the deck passes - do not "fix" it.
  - **Where it actually goes wrong** (all observed, 2026-07-28, in the interpretability chapter): the "big" concepts get expanded and the ones added *later* do not. Watch especially for (a) methods introduced mid-deck as a list of names, (b) **frame titles** - a title like "Repair 1 - CFI" defines nothing, (c) **forward references** ("next slides: CFI and LOCO") which use the acronym before its own frame, (d) acronyms borrowed from a cited paper (`SAGE`, `LOCO`), and (e) terms the course never taught at all (`GAM`).
  - A **forward reference must not carry an undefined acronym** - describe the thing in words instead ("two repairs: permuting more carefully, and not permuting at all").
  - **Write the expansion as a plain phrase, then the acronym in parentheses** - `\textbf{Leave-One-Covariate-Out} (\textbf{LOCO})`. Do **not** highlight the initials inside the words (`\textbf{L}eave \textbf{o}ne \textbf{co}variate...`): it looks clever, but the markup splits the words so neither the grep above nor a reader searching the PDF can find the definition.
  - **Cross-deck reuse is fine within a chapter** if the term was expanded in an earlier deck of the same chapter and the slide signposts it ("PFI, deck 2"). The check will still flag it - confirm by eye, don't re-expand on every deck.

Common math macros (from `preamble.tex`): `\xv \yv \thetav \thx \fh \fxh \sumin \argmin \risk \riske`. Reuse them, don't redefine.

---

## Figures

- **Every essential figure is Python-generated (matplotlib), not TikZ** - anything data-driven (curves, distributions, benchmarks, confusion matrices) and any diagram that carries the frame's core message. **TikZ only for small throwaway visuals** - quick boxes-and-arrows, tiny annotations, decoration the frame could live without.
- Generation scripts live in a sibling **`py_src/`**; output PDFs/PNGs to a sibling **`fig/`**. Run them with the **`ma` venv** (`./ma/.venv/Scripts/python.exe py_src/script.py`).
- **Draw each figure at its slot size**: `figsize` width = the width it gets on the slide (16:9 text width is ~5.5 in, so a `0.6\textwidth` column is ~3.3 in), fonts 7-10 pt, and embed it at that width. A figure drawn wider is scaled down with all its labels - ch19 and `ml/12_cnn` both shipped 2-5 pt figure text that passed every other check. Verify with `non_essential/detect_small_figure_text.py DECK.pdf` (0 pages under 5.5 pt).
- **No enforced figure palette** — sensible per-figure defaults. (Global fallback for 3+ color charts: Armenian-flag red `#D90012`, blue `#0033A0`, orange `#F2A800`.)
- **Embedded third-party figures:** keep a source/attribution line on the frame (e.g. "Source: LMU i2ml, CC BY 4.0"). Verify the license first.

---

## Prose style (from the global rules)

- Plain prose: no em-dashes (use `-`), no curly quotes (use `"` and `'`).
- Fail loud in any helper scripts; no silent fallbacks.
