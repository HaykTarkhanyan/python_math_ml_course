# DEFERRED TOPICS — DO NOT FORGET

Things explicitly punted out of the main lecture flow. Park here so they don't get lost. Revisit when course pace allows or when student level is ready.

Last updated: 2026-11-27

---

## Theory block (LLM-3 to LLM-14): what was left (2026-12-30, DECISIONS #149)

- **LLM-9 Post-training** is unchanged apart from one callback. The instructor finds its slides not good; #141 waits for the verdict on the
  reading pages in `llms/15_post_training/rl_explained/` before the deck is rebuilt from them.
- **P2, the QLoRA practical** after LLM-13: its library and base model are the instructor's choice (#75).
- **LLM-7, 8, 10, 11, 12** are still 23 to 35 pages with few figures. LLM-14 was in the same state and is rebuilt.
- **LLM-11's judge frames** partly repeat video 10; they only got a callback. Whether they move is Q5c of `llms/TWO_STREAMS_PROPOSAL.html`.
- **Before LLM-14 is taught:** read the config.json files of its 2026 models again (last read 2026-12-29).
- **The topic pages** `embeddings.qmd`, `attention.qmd`, `transformer_block.qmd`, `transformers.qmd` go into `_quarto.yml` when their lesson is
  taught, with the video link; LLM-3 and LLM-5 have no homework yet.
- **`non_essential/notebook_to_html.py` drops Plotly charts** with only a warning. `llms/05_voice/12_voice_solution.html` is missing its 4 charts
  because of it. `llms/13_pretraining/py_src/build_tiny_gpt_nb.py` has a workaround that could move into the exporter.

## RAG practical (video 11): what was left (2026-12-25)

- **Project kickoff** (teams and topics): taken out of video 11. Since 2026-12-25 the project is an ML interview prep platform built
  together in class (DECISIONS #143); its first session has no date yet.
- **Reranker scores** on the 46 staff questions: `reranking.py` is ready, it needs a GPU for a few minutes. The instructor
  said it is not needed for now.
- **Notebook 2 on Colab**: the setup cell has never been run.
- **7 of 20,546 articles** are cut differently by `chunking.py` than in the embedded data (ids in the log of
  `scripts/build_data.py --check-chunks`); probably edited on the site since, not checked.
- **Homework** at the end of notebook 2: check citations in code, a `count_articles` tool for the agent.

## Graph RAG deck (`xx_rag_advanced`): not taught, and three sections parked (2026-11-27, Q3)

Cut from `llms/04_rag/xx_rag_advanced.tex` when the instructor kept the deck to graph RAG and chunk fixes. Built,
sourced and laid out (13 frames), saved verbatim in `llms/04_rag/parked/xx_rag_advanced_sections_3-5.tex`:

- **Pipelines that check their own work**: Adaptive-RAG (router right 55% of the time), CRAG (figure
  `fig/l44_10_crag.pdf`), Self-RAG, deep research as the agent loop with a budget.
- **Long context, caching or retrieval**: context windows Nov 2026 (~1M), Li et al. 2024 and Self-Route, the token
  arithmetic by hand, cache-augmented generation.
- **Attacking a RAG system**: one injected chunk ranks 1st under BM25 and dense (measured, `results/l44_probe.json`),
  PoisonedRAG, indirect prompt injection, defences, OWASP 2025.

Natural homes: attacks next to the tools practical's injection demo or in "shipping it" (video 15); long context
next to LLM-3's lost-in-the-middle part. Numbers are as of 2026-11-27: recheck context windows and library status
before reuse.

---

## Interview the instructor on notebook conventions (asked 2026-11-18)

**Done the same evening (Q32-Q39):** the answers are in `CONVENTIONS.md`, section "Notebooks". The tools notebooks
05 and 06 stay as taught; session 2's reworked builder (`llms/03_tools_agents/py_src/build_tools_2_nb.py`, never run)
is not needed for now.

---

## LLM part: what comes after B0b?

**Resolved 2026-11-12 (DECISIONS #115):** build now. The next practical topic is tool calls, MCP, skills and
orchestration (two sessions, outline draft in `llms/03_tools_agents/05_06_tools_agents_OUTLINE.md`). Still open from
`llms/NEXT_STRETCH_OPTIONS.html`: Q7 (sessions a week, end date), Q8 (project start and length).

Delivered: LLM-1 -> practical 02 -> LLM-2 Decoding -> B0, the first API session
(`llms/02_decoding/04_llm_api.ipynb`) (DECISIONS #109-#111, labels of #113). Next: B0b, the job-extraction
practical (#114, built). Still open: what follows B0b, LLM-3 Embeddings with B workshops alternating (DECISIONS
#105) or more workshops first. Now Q9 in `llms/TWO_STREAMS_PROPOSAL.html` (updated 2026-11-12), whose Q1, Q2, Q4,
Q5b, Q5c, Q6, Q7 and Q8 are also still open (Q3 and Q5a were decided in #110 and #109). The old deadline,
"before B0 is taught", has passed.

---

## Website: leftovers from the 2026-09-28 link audit

Found by `non_essential/check_links.py --live` and a browser pass; left alone on purpose.

- **8 dead YouTube videos** (instructor: don't touch for now; each needs a replacement upload or
  the line removed): `python_libs/12_sql` shorts/rH7r85UwJSg ("Random link", removed for ToS);
  `python/02_conditions` 0UOa7qtqkIw ("ժողովուրդ"); `python/05_lst_str...` 38A1NZEHpxY (Jah Cure);
  `python/03_str_range...` pKwQlm-wldA (Eric Clapton); `python_libs/13_pydantic` XFUrPRTI2e6
  ("5am (Ուր էլ գնաս)", not even a valid video id); `math/05` f2UE7tJLsns (Տիգրան Մանսուրյան,
  Հին Օրերի Երգը); `math/04` shorts/2sphKXkgzqE and `math/05` shorts/Z_Gnf2PA56w ("Random link").
- **4 dead Profound exercise links** (instructor: dropped). `python/01_intro` "2.1 հեշտ էր չէ",
  "4.1 թվաբանական պրոգրեսիա", "4.3 ուսանողներ և խնձորներ 2"; `python/02_conditions` "8.6"
  (Շախմատային ձի). Only 4.1 still exists: `https://profound.academy/hy/python-introduction/SJfuGUiyqwbgxCZevbci`.
  The other three match none of the 290 exercise titles in Profound's sitemap.
- **Home page status block is stale**: "(Թարմացված ա 10.02.26-ին)", math "almost done", ML "will
  start after math". Needs the instructor's wording.
- **Plain-text ToDo lines still visible** (not links, so not removed): "ToDo" and
  "Google Forms ToDo" in the 🎦 video cells of the python notebooks, the "(ToDo)" in that
  cell's heading, the `> Song reference - ToDo` lines. The "Google Forms ToDo" ones can simply
  go: the quizzes are dropped (see the next section).
- **`ml/11_neural_networks/46_nn_from_scratch.ipynb` is not linked from the chapter page.**
  Fine if it is not delivered yet; add it with the lecture.
- **Unverifiable by automation**: 3 Stack Overflow links and 2 i.stack.imgur images show a
  Cloudflare challenge even to a real browser. Check by hand if ever in doubt.

---

## Google Form quizzes are dropped (instructor, 2026-10-17; DECISIONS #89): leftovers

"we wont be doing google forms anymore". Done the same day: the "Google Form: TBD" line is off all
13 chapter pages that had it, the CONVENTIONS template and the WORKFLOWS row. Left:

- **`ml/01_regression_intro/01_regression_intro.qmd` has the one real form link** (forms.gle) and
  its `gform/` folder. Kept for the students who used it; remove it if it should go too.
- **The `google-forms-builder` skill** (`.claude/skills/google-forms-builder/`) is unused now.
  Archive or delete it if forms are not coming back.

---

## CNN chapter wrap-up (2026-10-17, DECISIONS #88): open items

- **Old links break after the push**: `liver_biopsy_solution.ipynb`, `HW1b_photoshop_solution.ipynb`,
  `project_barcode.ipynb` (GitHub and Colab URLs) and anything under `ml/12_cnn/gesture_snake/`.
  Tell the group the new names (`extra_*`, `52_gesture_snake/`).
- **The student zip on the Desktop (`gesture_snake.zip`) is stale**: made before Part 8b and the
  STUDENT_GUIDE change. Rebuild it as `52_gesture_snake.zip` before handing it out again.
- ~~`52_gesture_snake/gesture_data/` is untracked but not git-ignored~~ - git-ignored 2026-10-17
  (the folder's `.gitignore`). "Ship the instructor's recordings as starter data?" below is still
  open; shipping them now needs `git add -f`.
- **[49] has no `_notes.pdf`** on the chapter page; export it if [49] was annotated live.
- **[52]'s video (https://youtu.be/q8JM6nR03-Q) still has a placeholder title**, "[52] |
  Մեքենայական ուսուցում" (oEmbed, 2026-10-17), and is not in the channel's uploads list yet. The
  page links it with that exact title; when the video is retitled, copy the new title into
  `12_cnn.qmd`.
- **The page's "🎲 Random" section is still TBD.**
- **Traffic light (`extra_traffic_light/`)**: its text still cites HW1c, and its data exists only
  in the instructor's copy. Fix both only if it ever becomes a real practical.
- **One unused borrowed figure**: `ml/12_cnn/fig/borrowed/distill_featviz_sprite.jpg` is not used
  by any deck.

---

## ch6: derive a student/task version of extra_barcode.ipynb (was project_barcode.ipynb) if ever assigned as homework

The barcode project (2026-09-06) shipped as a reference walkthrough only, per instructor
choice. If it is later assigned as graded work, derive a TODO-version by stripping the
solution bodies - the notebook's per-step sections were kept clean specifically to make
that split cheap. Natural task boundaries: check-digit properties measurement, the
decoder, each robustness fix (give the measured failure, ask for the fix), the structure
tensor, the tensor localizer, and running the pipeline on the student's own photos.

---

## dl4nlp slides: mine Karpathy "Deep Dive into LLMs" for stage examples + high-level explanations

Instructor ask (2026-07-25). Source: Andrej Karpathy, "Deep Dive into LLMs like ChatGPT" (3h31m) — https://www.youtube.com/watch?v=7xTGNNLPyMI . This is the general-audience companion to his tokenizer video we already mined for deck 03. Full 24-chapter list is in the 2026-07-25 session log; key timestamps below.

**Goal:** across the dl4nlp decks, add more of Karpathy's concrete examples and his intuition-first "what is actually happening" framing for **every training stage** — pretraining, post-training (SFT), RLHF/RL. Our decks are currently more definitional than illustrative; the user wants the same motivation-first arc we gave deck 03.

Primary home: `07_pretraining_finetuning.tex`; also touch `01`, `06`, `09`, `18` where a stage already has a deck. **Interview the instructor on scope/depth first** (slide-style new-content workflow), then outline, then build. Cross-link deck 03 for the tokenization callbacks instead of duplicating.

Per-stage examples/framings to pull (timestamps into the video):
- **Pretraining data (1:00)** — internet as corpus; FineWeb-scale filtering funnel (dedup, language ID, quality, PII); "the model is a lossy compression of the internet."
- **Neural net I/O + internals + inference (14:27–31:09)** — next-token prediction *is* the whole objective; network as a fixed function with tunable knobs; sampling = one token at a time. Keep high-level, minimal math.
- **Pretraining → post-training (59:23)** — why a base model isn't a usable chatbot; the shift in both data and objective.
- **Post-training = conversations (1:01)** — SFT on human-written ideal assistant replies; the conversation/token format (ties to our `<|im_start|>` chat-tokens frame in deck 03); InstructGPT-style labelers + labeling instructions; "the assistant is a statistical imitation of a helpful human labeler."
- **Hallucinations, tool use, working vs long-term memory (1:20)** — why models make things up; "weights = vague memory, context tokens = working memory"; tool use (search, code) to reduce hallucination.
- **Knowledge of self (1:41)** — "who are you" answers are trained/spoofable, not intrinsic.
- **Models need tokens to think (1:46)** — spread reasoning across tokens; why "explain then answer" beats "answer then explain"; mental-arithmetic example.
- **Tokenization revisited / spelling (2:01)** — count-the-r's, reversing strings. Cross-link deck 03, don't duplicate.
- **SFT → RL, RLHF, DeepSeek-R1, AlphaGo (2:07–3:09)** — RL as "practice problems with verifiable answers"; emergence of reasoning traces; RLHF reward model + its gameability; AlphaGo "move 37" analogy. Home: `18_reinforcement_learning.tex`.

## dl4nlp reminder: show a base model MEMORIZING and NOT being an assistant yet

Explicit instructor ask (2026-07-25). At/just before the pretraining→post-training transition, add frame(s) that make the base-vs-assistant distinction visceral (Karpathy does this ~42:52, "Llama 3.1 base model inference"):
- **Memorization/regurgitation:** prompt a base model (Llama 3.1 base / GPT-2) with the opening of a famous Wikipedia article or poem → it continues *verbatim*. It has memorized chunks of the training set.
- **Not an assistant yet:** ask a *base* model a question → it does NOT answer; it autocompletes more questions or rambles like a web document. The helpful "assistant" only appears after post-training (SFT).
- **It's a document simulator:** base model "dreams internet documents"; few-shot prompting can coax useful behavior, but there's no built-in Q&A persona.
- Delivery: live demo (Hyperbolic/Together base-model endpoint, or a small local base model) vs annotated screenshots — decide in the interview. Raster screenshots are fine (deck 03 already embeds PNGs).
- Home: `07_pretraining_finetuning.tex`, at the base-model / "why post-training" moment.

---

## From bias-variance deck (`ml/upcoming_lectures/L01d2_bias_variance.tex`)

The full deck got cut. Status of the 3 surviving concepts (as of 2026-06-19):

1. **Irreducible error / Bayes risk** — adopted into L03 regularization (see `L03_OUTLINE.md`). Becomes the "noise floor" frame in the "Why regularize?" section. ✅
2. **Approximation vs Estimation error** — adopted into L03 regularization. Replaces the existing "model bias / estimation bias" frames using the canonical names. ✅
3. **Double descent** — **DEFERRED FURTHER.** Originally planned for L03, but user wants it pushed back. Natural home: the neural networks chapter, where over-parameterization is the rule and double descent stops feeling like a wrinkle and starts feeling like the regime. Frames stay drafted in `L01d2_bias_variance.tex` under `\section{Modern wrinkle: double descent}` — lift them when ch5 is built.

**Action:** after L03 lifts concepts 1 and 2, archive the rest of `L01d2_bias_variance.tex` — only the double descent section needs to survive for later.

---

## From `ml/deferred/` folder

Pre-built decks parked because they need more statistics background than the current cohort has. Each is mostly compile-ready.

> **Re-evaluated 2026-08-08 and deliberately kept parked.** All three were test-compiled and
> **all three build cleanly** - "mostly compile-ready" is now "compiles". They are still not
> registered in `_quarto.yml`, by instructor decision: the statistics-background reason above
> still holds, and being finished is not the same as being ready to teach.
>
> Note for the next revisit: **GLMs' stated condition is already met** - logistic regression is
> taught and delivered in the classification chapter. That one is unblocked whenever the cohort
> is ready; the other two still need the placement question answered.

### `deferred_glms.tex` — Generalized Linear Models (29 frames)

Sections: Why GLMs / The GLM Framework / OLS as GLM / Logistic as GLM / Poisson regression / Estimation & inference (IRLS, deviance) / Family tree / Choosing the right GLM / Practical Python.

**When to revisit:** after logistic regression is taught in the classification chapter. GLMs are the natural unification — "logistic and linear are two faces of the same thing." Needs MLE comfort.

### `deferred_causal_inference.tex` — Causal Inference (37 frames)

Sections: Correlation != causation / RCTs / Potential outcomes (ATE) / DAGs (chain, fork, collider) / Observational strategies (regression, matching, propensity score, IVs) / Doing vs seeing / Backdoor criterion / Ladder of causation / Practical checklist.

**When to revisit:** could be a standalone bonus lecture once the prediction chapter is solid. High value, very different mental model from prediction. Pair with a Simpson's-paradox demo.

### `deferred_regression_inference.tex` — Regression Inference / Coefficient Significance (31 frames)

Sections: Linear model assumptions / Sampling distribution of beta-hat / t-test for coefficients / Confidence intervals / F-test / Prediction intervals vs confidence intervals / Diagnostics for assumptions.

**When to revisit:** this is the *statistics* side of regression (p-values, CIs, hypothesis tests) that we're currently skipping. Ties to the broader stat lectures in `math/Lectures/stat/`. Could insert between L01c and L01d as an optional sidebar, OR fold into a dedicated "regression for inference vs regression for prediction" lecture.

---

## Other deferred ideas (collected over sessions)

- **1-SE rule** (Tibshirani): pick simplest model within 1 SE of best CV score. Removed from L01d. Reintroduce when regularization is taught.
- **LOOCV** (leave-one-out CV): removed from L01d. Mention as the k=n boundary case when discussing CV bias-variance.
- **Out-of-bag (OOB) error**: parallel to CV via bootstrap. Natural to introduce alongside random forests.
- **Bootstrap as practical bias/variance measurement.** Closes the loop between theory and lab.
- **Repeated K-fold motivation:** brief frame on "when CV scores are jumpy, repeat the CV."
- **Hyperband / successive halving** (`HalvingGridSearchCV`): visualize the bracket. For L01e.
- **Quantile / pinball loss** for non-mean prediction. For L01f.
- **MASE** for time-series metrics. For L01f.
- **Binning / discretization** as cheap nonlinearity for linear models. For L01g.
- **Mutual information filter** (`mutual_info_regression`). For L01h.
- **mRMR** feature selection. For L01h.
- **Selection vs PCA distinction** — interpretable vs not. For L01h.

---

## Cross-deck recurring idea

A **single worked example threaded across L01d / L01d2 / L01e / L01f / L01h** (rental prices? bike-share counts?). Each deck references back: "remember the bias-variance plot from L01d2 — this is what the validation curve from L01d looks like for that case." Heavy refactor, defer until decks are otherwise stable.

---

## Housekeeping deferred

- **Migrate or delete the auto-memory folder.** As of 2026-06-19 we switched to "all persistence in repo files, never write memory." But ~13 pre-existing memory files still live at `~/.claude/projects/C--Users-hayk--OneDrive-Desktop-01-python-math-ml-course/memory/` (user role, feedback rules, pedagogy notes, course completion status, etc.). Decide per file: copy still-useful content into `CLAUDE.md` / `CONVENTIONS.md` / `LEARNINGS.md`, then delete the memory folder. Until done, future sessions may still load those memories as context.

- **Decide the DL-track file naming, then make `CONVENTIONS.md` true.** (Found 2026-08-04.) The convention file says lecture slides are `NN_topic.tex` matching playlist position, and that "No `L01`, `L01b`, `L01c` style prefixes — those are legacy and being phased out." But **nine chapters** use `LNN_topic.tex` inside `chN_name/` folders: `09_clustering`, `10_dimensionality_reduction`, `11_neural_networks`, `12_cnn`, `ch7_rnn`, `ch8_autoencoders`, `ch8b_gans`, `ch9_attention`, `ch10_diffusion`. (`07_classic_methods/L12b` was on this list until 2026-08-12, when it was renamed to `28_svm_and_classic_methods` — its playlist number became knowable once the feature-engineering lectures were fixed at 26/27.) Their chapter pages are also bare (`09_clustering.qmd`, `gans.qmd`) rather than the documented `NN_chapter_topic.qmd`. Two honest resolutions: (a) update `CONVENTIONS.md` to describe the real two-track scheme — playlist-numbered `NN_` for the delivered classic-ML track, `LNN_` for the not-yet-scheduled DL track — or (b) renumber the DL track once its playlist order is known. **(a) is cheap now; (b) gets more expensive with every deck.** Note the DL lecture numbers currently *collide* with the classic ones (`24_shap_lime` vs `L24_attention`).

- **Resolve the duplicate feature-engineering decks.** (Found 2026-08-04.) `ml/06_feature_engineering/` holds two compiled versions of the same two topics: `26_feature_engineering` + `27_feature_selection` (Jul 2026) and `L01g_feature_engineering` + `L01h_feature_selection` (Jun 2026). Pick the live pair, move the other to an archive folder per the repo-structure tiers. The chapter has no `.qmd`, so neither is on the site yet.

- **One learnings home, not two.** `LEARNINGS.md` (root, legacy) and `_learnings/` (the current per-file convention) both exist. Split the former into dated files and delete it.

---

## Planned: Diagnostic plots section (for `[12]` metrics, or a standalone)

A "what to actually plot when debugging a classifier" section. Some plots already live in L12
(ROC, PR, lift, threshold-metric curves, confusion matrices) and calibration is in `[13]`; this
section would consolidate the visual toolkit and add the missing pieces. Proposed frames (each a
real figure via a `py_src/diagnostics_demo.py` on the cheese model):

1. **Score distribution by class** — histogram/KDE of predicted scores split by true label.
   Shows class separation/overlap and whether any threshold cuts cleanly. *(new figure)*
2. **Confusion-matrix heatmaps** — binary + the `K×K` `cm_multiclass.pdf` (already built). *(reuse)*
3. **Per-class metrics bar chart** — precision/recall/F1 per class with support; surfaces the
   weak class. *(new figure)*
4. **Error analysis** — the most confident *wrong* predictions / hardest examples (small table or
   annotated scatter): "look at what it gets wrong." *(new figure/table)*
5. **Learning curve** — train vs validation score vs training-set size → over/underfitting
   diagnosis (more data vs more model). *(new figure)*
6. Cross-reference the curves already in the deck (ROC / PR / lift / threshold) and reliability in `[13]`.

Scope ~5 frames + a transition. Decide whether it lives at the end of `[12]` or as its own short deck.

---

## Cut from ch12 (vision-language models), 2026-08-07

Both cut by the "figures only, no training" decision (`DECISIONS.md` #9), not because they are
bad ideas. Either would make a strong homework for the chapter, which currently has none.

1. **The AR-vs-diffusion head-to-head on the ՊԱՆԻՐ letters.** Train a VQ-VAE plus a small
   autoregressive transformer on `ml/ch10_diffusion/data/mashtots_panir_24.npz`, generate the
   word one token at a time, and put it next to ch10's diffusion samples. This is the
   Chameleon-vs-Transfusion argument reduced to a dataset students already know, on a machine
   with no GPU - both models are tiny (24x24 inputs, 6x6 token grids, minutes on CPU). L34
   currently *asserts* the tradeoff and cites published work; this would demonstrate it.
2. **A real CLIP zero-shot run on the Armenian letters.** Ask CLIP to name Պ / Ա / Ն / Ի / Ր
   from sentence prompts. Expected to fail - CLIP has barely seen Armenian script - and the
   failure is the teachable part: it shows concretely what "zero-shot" is bounded by.
   Blocked on a dependency choice (`open_clip` vs `transformers`) plus a ~350 MB download,
   which is the instructor's call, not Claude's.

---

## Cut from ch16 (JEPA and world models), 2026-08-08

Both cut by instructor decision at plan time, not because they are weak. Plan:
`ml/ch16_jepa/JEPA_CHAPTER_PLAN.md`, decisions 2 and 3. Research: `_knowledge/jepa/`.

1. **The toy collapse experiment.** "Not yet" - deferred, not cancelled. Two small MLP encoders on
   2-D synthetic data, trained with the JEPA objective **with and without** the EMA teacher,
   plotting **embedding variance against step** with the loss curve alongside. The no-EMA run's
   variance goes to zero while its loss looks excellent, which is the whole point: **the loss does
   not tell you it broke.** Seconds of CPU, no GPU, no large arrays - the machine-load rule is not
   in play here, this was a scope decision.

   Why it is worth doing later: L39 currently *asserts* that a low loss is compatible with a
   worthless representation, and argues it from the frame-13 degenerate solution. That is sound but
   it is arithmetic, not evidence. The chapter's central danger stays abstract without this.

   **It slots in as L39 frame 15b and renumbers nothing** - the plan was written to absorb it.

2. **The LeWorldModel term project.** The one genuinely reproducible artifact in the whole chapter:
   a compact JEPA world model trained end to end from raw pixels, **two loss terms, one
   hyperparameter, a single GPU and a few hours** (arXiv 2603.19312, id from the Welch Labs
   interview - paper not yet read). It exercises everything the chapter teaches in one artifact -
   latent prediction, anti-collapse regularisation, action conditioning, and goal-conditioned CEM
   planning.

   Everything else in ch16 is a model no student can reproduce (1M hours of video, 16 A100s). This
   one is a term project, and that gap is exactly why it is worth revisiting. Note the machine
   constraint: this needs a GPU, so it is a Colab job, not a laptop job.

   Project ideas stay recorded in `_knowledge/jepa/06_teaching_notes.md` as research.

---

## ch6 CNN — trim L16's colour section now that deck 33 exists

**Resolved 2026-09-22** (DECISIONS.md #38): trimmed to one recap frame, "Color, recalled from
[33]". The figures and py_src stayed on disk. Original note below, kept as history.

**Deferred 2026-08-20.** `ml/09_clustering/33_color_spaces.tex` now teaches cones, RGB, HSV and
grayscale roughly three weeks before `L16_cnn_foundations.tex` reaches them. `L16` Section 1 still
carries its own four frames plus its own copies of `eye_cones.py`, `rgb_channels.py` and
`hsv_space.py` — the instructor's call was **copy, not move**, so `L16` still compiles standalone.

The open question is whether `L16`'s Section 1 should shrink to a single recap frame pointing back
at deck 33. Arguments both ways:

- **Trim it:** four duplicated frames is four frames of a three-lecture CNN block spent on material
  already delivered, and the duplicate figure scripts can drift apart.
- **Keep it:** `L16` is currently self-contained and can be lifted into another course; the CNN
  chapter is not scheduled until ~Sep 4, and by then the colour material will be three weeks stale
  for the students.

Decide when the CNN chapter is next touched, not before. If it gets trimmed, the astronaut-based
figures in `12_cnn/fig/` can go with it; deck 33's copies are Saryan-based and independent.

---

## ch5 -> ch6 handoff: skip connections and transfer learning stay in the CNN chapter

**Decided 2026-09-14** (instructor), while auditing ch5 for the L14/L15 retirement. Both topics
came up as candidate ch5 additions and were placed in ch6 instead. **Neither needs building - the
survey found both already written:**

- **Skip / residual connections** - `ch6/L17_cnn_architectures.tex` has "The residual idea" (the
  skip carries `x` for free, with `residual_block.pdf`) and "You have seen residual learning
  before" (a ResNet block = gradient boosting in depth). Also referenced in `ch7/L21`, `ch9/L25`,
  `ch10/L28`.
- **Transfer learning** - `ch6/L18_transfer_learning.tex` is a complete deck (freeze vs fine-tune,
  the BatchNorm gotcha, Grad-CAM / Clever Hans, labelling economics).

So the ch5 rule is: **point forward, do not re-teach.** If ch5 ever gains a "why not just stack
100 layers?" teaser, keep it to one line ending in "-> ch6".

What *is* still outstanding is the reverse direction: **ch6 and ch9 cite the retiring L14/L15 by
name in live slide text** (13 citations in `L16_cnn_foundations.tex` alone, including its cold-open
"In L14 our modest MNIST net had 109,386 weights"; plus `ch9/L25`'s "BatchNorm's idea from L15").
Those must be repointed as part of the retirement. Full list and plan:
`ml/11_neural_networks/RETIRE_L14_L15_PLAN.md`, section 9 item 6.

**Update 2026-09-22:** done for ch6 (L16-L19) and ch7 (L20-L21) - every callback checked against
the delivered [40]-[45] decks and their LMU page text; only provenance comments still say L14/L15.
**Still live:** `ch8_autoencoders/L22_autoencoders.tex:189` ("ch5, L15"),
`ch9_attention/L24_attention.tex:223,766` (L14 x2), `ch9_attention/L25_transformer_block.tex:302,
307,438` (L14, L15 x2). Same mapping applies (MLP -> [41_2], GPUs -> [42], BatchNorm/norms ->
[44], training loop -> [42] + the ch11 homework).

---

## ch6/ch7 pre-delivery pass (2026-09-22): open items for the instructor

Surfaced by the autonomous CNN/RNN review; each needs an instructor call, not more building.

- **The CNN chapter has no homework where students train a CNN.** (Partly answered 2026-10-17:
  the Gesture Snake practical [52] trains an ANN and two CNNs and fine-tunes ResNet-18 on the
  student's own recordings - but it is a practical, not graded homework.) HW1b/HW1c/barcode are all
  classical (hand-designed kernels); "HW1 Part B" (train a small CNN on Fashion-MNIST, show its
  first-layer kernels - `CNN_CHAPTER_PLAN.md`) was never built, and HW2-HW4 are TBD. HW1b/HW1c's
  closing cells used to point at the missing Part B; they now point at L16/L17's learned-kernel
  slides instead. `py_src/cnn_vs_mlp.py` + `feature_maps.py` already contain the training code a
  Part B would need.
- **`11_neural_networks.qmd` homework section still cites L14/L15** ("the experiments from L15",
  "the L15 worked example"), and its backprop bonus ("recover f - y = -0.31") depends on the
  retired L15's 2-2-1 example, which no delivered deck contains. Not edited: the homework may
  already be in students' hands. (The practical section of the same page was fixed.)
- **Name-inventor cell 31's leaderboard printout is still the stale pre-fix output** (duplicated
  base rows); fixing it means re-executing ~2,300 epochs and creating new wandb runs.
- **Student-review cuts not applied** (all were instructor-requested content): L16's dice and
  Fourier asides and morphology frame; L17's people/epilogue frames (reviewer: make them
  reading); L19's GAN/style-transfer and 1D/3D frames; L20's second click-through (Unrolling).
- **Session split for 3 CNN sessions** (4 decks): reviewers independently put the natural break
  in L16 at slide 33 (after "Regularization by architecture") and judged L18 + L19 in one
  90-minute session "not feasible as-is". See `_work_sessions/2026-09-22-*` for the proposal.
  **Decided 2026-10-01:** instructor, asked again after L16 grew to 63 frames: "no split, all
  good". Closed.
- **L21's char-LSTM demo is still ILLUSTRATIVE** (July scope). The new practical trains a real
  char-GRU on the ch11 surnames in ~10 s; its samples could replace the hand-written panels.
- **`\pause` reveals.** The CNN/RNN decks still use predict-first `\pause`s; on 2026-09-16 the
  instructor said "I usually just open the full frame". Not removed - confirm the preference
  applies to these decks too.

---

## Gesture Snake practical (`ml/12_cnn/52_gesture_snake/`, 2026-09-30): open items

Recorded and run on the instructor's data on 2026-10-01 (500 crops, 2 bursts per class); left open:

- **Ship the instructor's recordings as starter data?** `52_gesture_snake/gesture_data/hayk/` (500
  crops, 2.2 MB) is untracked. Lets students without a webcam train, and gives everyone a second
  person for the strangers test. Note the planted sleeve shortcut in burst 1 if they are shared.
- **No left/right in the strangers test.** `web_sample/` is HaGRID up / down / nothing. Zenodo
  record 11077462 has 1,000 thumb-left/right photos (CC BY 4.0, 200 MB, in a car, 3 lighting
  setups; labelled from the signer's side, so "Lewo" shows the thumb to the image's right) - needs
  hand crops before it matches the box framing.
- **Delivery number**: done 2026-10-03 - [53], notebook renamed
  `gesture_snake/53_gesture_snake_solution.ipynb` (the folder keeps its name). (The chapter page part is done: on 2026-10-01
  `12_cnn.qmd` got a "Գործնական - Gesture Snake" section linking `STUDENT_GUIDE.md`, the folder
  and the notebook on GitHub, and the "HW2-HW4 - TBD" list was removed.)

## CNN decks: figure text is drawn 2-4x too wide for its slot (measured 2026-10-01, fix declined for now)

Nearly every `ml/12_cnn/fig/*.pdf` is drawn at 2-4x the width it gets on the slide, so its text
renders at 2-5pt against 10.9pt body text. Measured from the compiled PDFs (rendered span size via
PyMuPDF, matched to the figure's own text): L19 `task_zoo` 2.3pt and `nms_anim_*` 2.6pt (placed at
0.38\linewidth); L16 `dice_conv` 2.4pt, `feature_maps` 2.9pt, `image_numbers` 3.0pt, `sobel_build`
3.3pt, `param_explosion` 3.4pt, `transposed_conv_demo` 3.4pt, `conv_anim_*` 4.5pt; L17
`grouped_conv_demo` 3.4pt, `imagenet_anim_*` axis 4.3pt, ribbons 5.0pt. Only `pooling_demo` (7.5pt)
and `iou_only` (6.8pt) are readable at the back of a room. Fix = draw each figure at its slot
width (figsize = rendered size, fonts 7-9pt), as ch19 did. Offered 2026-10-01 for ~30 scripts;
instructor chose to skip it for now.

**Update 2026-10-01 (round 2):** the instructor then asked that every figure touched gets bigger
text. Done for `conv_anim_*`, `morphology_demo`, `dilated_conv_demo`, `transposed_conv_demo`
and the eight new L16 figures (all drawn at slot size, 7.5-12pt). Still small: L16
`image_numbers`, `dice_conv`, `sobel_build`, `param_explosion`, `feature_maps`,
`conv_arithmetic`, `edge_1d`, the moved Fourier figures; L17 `grouped_conv_demo`,
`imagenet_anim_*`, ribbons, `receptive_field`; L19 `task_zoo`, `nms_anim_*`, `separable_count`.
Measure with the font probe (session 2026-10-01 scratchpad `font_probe.py`; PyMuPDF span sizes).

**Done 2026-10-01 (round 3):** instructor said "sure redraw". Every remaining figure redrawn at
slot size; `non_essential/detect_small_figure_text.py` (the promoted probe) reports **0 pages**
under 5.5 pt in all five `ml/12_cnn` decks, down from 61 pages on the committed PDFs. The two
training figures (`cnn_vs_mlp`, `feature_maps`) now cache their results in `ml/12_cnn/results/`
and redraw with `--plot-only`. Learning: `_learnings/2026-10-01-2317_figures-drawn-wider-than-their-slot.md`.
Nothing left open here.

---

## How to use this file

- Top-level of repo means it appears in every `ls` and every `git status`. Visible by design.
- When a deferred topic gets adopted into a real lecture, DELETE that line (don't strike through — keeps the file short).
- Add new deferred items here the moment they get cut from a deck. The longer you wait, the more you forget the context.
