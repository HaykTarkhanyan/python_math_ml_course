# How to write a page for medical_ai/

Read this file, then read the model lesson completely: `lessons/02_judging_a_model.md`, `.js` and `.bib`. Match its tone, depth and structure.

## Who reads this

One reader: a master's student in statistics who knows machine learning, LLMs and explainability well, and wants to start a PhD in medical AI. Knows a little about CNNs, U-Nets, diffusion, clinical statistics, survival analysis and medicine, "but not much". So:

- Refresh every medical, imaging or clinical idea from zero, shortly. Don't explain what a neural network, a loss, cross-validation or a transformer is.
- The goal is research ability: after a lesson, the reader can follow a talk on the topic, read its papers with a critical eye, and name a real open question.
- The reader is not a native English speaker (about B2). Short sentences. One idea per sentence. Common words. Say "use", not "leverage".
- The repository is public. Nothing personal about the reader, no application advice about real people, no private information. Researchers may be named with their public papers.

## Borders between the lessons

| No. | Lesson | Covers | Leaves to others |
|:--|:--|:--|:--|
| 01 | Medicine for ML people | How a patient moves through a hospital, who decides what, kinds of data and where they live, how diagnoses are made, words you need, from idea to approved product (trials, MDR, EU AI Act, FDA), working with clinicians, where the public datasets are | numbers of a test (02), image physics (03) |
| 02 | Judging a medical model | sensitivity, PPV, AUC, calibration, net benefit, uncertainty, validation | causes of failure (09) |
| 03 | How medical images are made | X-ray, CT, MRI, ultrasound, OCT, pathology slides: what a pixel means, contrast, artefacts, Hounsfield units and windows, spacing, DICOM/NIfTI, preprocessing | recovering an image from raw data (06) |
| 04 | Outlining organs and tumours | segmentation and detection: U-Net and nnU-Net, promptable models, Dice and distance metrics, losses, label disagreement, lesion-level evaluation | general statistics (02) |
| 05 | Aligning bodies | registration: rigid, affine, free-form deformations, similarity measures, regularisation, learned registration, atlases, population imaging, ageing and growth | segmentation (04) |
| 06 | From raw signal to image | inverse problems, k-space, undersampling, compressed sensing, unrolled networks, implicit neural representations, diffusion priors, invented structures, how to evaluate | how scanners work (03) |
| 07 | Learning from few labels | self-supervision, foundation models, image-text and multimodal models, frozen features and probing, what they can't see | LLMs as chatbots and agents (10) |
| 08 | Patients over time | health records, irregular time series, missing values, tabular models, survival analysis (Kaplan-Meier, Cox, C-index, competing risks), in-context tabular models | LLMs reading notes (10), causal effects (09) |
| 09 | Why models fail in the next hospital | domain shift, shortcuts, hidden subgroups, fairness, confounding and causal thinking, treatment effects, monitoring after launch | metrics (02) |
| 10 | Medical language models and agents | what they do today, exam benchmarks and why they mislead, open-ended and agent benchmarks, red-teaming, LLM judges, retrieval, reports, risks | privacy of training data (11) |
| 11 | Privacy | why medical data is special, federated learning, membership inference, reconstruction attacks, differential privacy, memorisation in LLMs, unlearning | fairness in general (09) |
| 12 | Explanations and doubt | attribution maps and how they fail, counterfactuals, concepts, interpretable models, uncertainty (aleatoric, epistemic, conformal), equally good models that disagree | calibration basics (02) |

Papers explained on their own pages (link as "Paper P3"): P1 free-form registration (Rueckert 1999), P2 subspace implicit representations for heart MRI (Huang 2025), P3 frozen CT foundation models (Chevli 2026), P4 RealICU (Shen 2026), P5 dynamic red-teaming (Pan 2026), P6 unequal privacy risk (Knolle 2026), P7 equally valid models (Lockfisch 2025), P8 baselines for attribution (Geiger 2025). Refer to other lessons as "Lesson 9", in plain text without a link.

## Structure of a lesson

4,500 to 6,000 words (the builder's count, without the sources), 2 to 4 demos, at least 2 worked examples, 12 to 20 questions. Sections (`## Title {#id}`), in this order:

1. **Opening case.** A real, cited event or study that shows why the topic matters, then what the lesson gives the reader.
2. **4 to 6 content sections.** Each ends with a `.check` block of 2 or 3 questions.
3. **Where this shows up in Rückert's lab** `{#lab}`: 3 to 6 recent works (2024-2026) of Daniel Rückert's AI in Medicine lab at TUM in a table, each with one plain line. Find them in OpenAlex (author id A5006461848) and check each abstract.
4. **Open research questions** `{#open}`: 3 or 4 `.research` blocks, each with **Unsolved**, **Why it is hard**, **A first small study** (doable by one person in some weeks with public data). Real gaps, not "more data is needed". Check quickly in OpenAlex that the question is not already closed.
5. **Final check** `{#final}`: 4 or 5 questions that combine sections; one asks to explain something to a doctor in two sentences.
6. **Cheat sheet** `{#cheat}`: table of 10 to 15 terms, one line each.
7. **Go further** `{#further}`: 4 to 6 items, the best free resources (one overview, one classic, one tutorial or video, one dataset), each with a line on why. Open every link once to be sure it exists.

"Sources" is added by the builder. `fast` in the header says which sections to read in 25 to 30 minutes.

## Structure of a paper page

Model: `papers/P7_equally_valid_models.md`, `.js`, `.bib` and `papers/facts/P7.md`. 2,800 to 3,800 words, 1 or 2 demos, 8 to 12 questions.

Before writing: read the **whole** paper (extracted text, then every page with a figure as a picture; appendix at least once), check that its numbers agree with each other, and recompute one number yourself. Write each fact with its place (table, figure, section) into `papers/facts/PN.md` while reading. Every number on the page comes from there.

Sections: The paper in one minute `{#tldr}` (question, 3 or 4 answers, `.take` with an honest verdict) - Background you need first `{#background}` - one section per finding (what they did, what they found, a worked example or a table; `.take` where the evidence is weaker than the claim) - What came after `{#after}` (from OpenAlex `list_citations` and a search; state the date; "is it still current?") - My critique `{#critique}` (what is good; code and data; table of problems with evidence and "How sure") - Ideas you can take from here `{#ideas}` - Check yourself `{#quiz}` - Glossary `{#glossary}` - How to read the original `{#reading}` (order, what to skip, free link, version, date).

Keep apart what the paper says and what you think: your view only in `.take` blocks and in the critique and ideas sections. Embed 1 or 2 figures of the paper as crops (`pdftoppm -r 170 -x .. -y .. -W .. -H ..`, then JPEG, at most 820 px wide) in `papers/img/PN_*.jpg`; the caption says what to look at. Be fair: read the methods part before calling something missing.

## Syntax (Pandoc Markdown)

Header fields: `title`, `kicker` ("LESSON 4"), `minutes` (honest: 180 words a minute plus the exercises), `summary` (one or two sentences), `fast`.

```
## Section title {#id}            ### Subsection
::: {.story title="..."}          a real case
::: {.key}                        the one idea to remember
::: {.warn}                       a common mistake
::: {.take}                       your own judgement, not in the sources
::: {.worked title="..."}         a calculation by hand
::: {.research title="..."}       an open question
:::: {.check}                     holds questions; inside it, per question:
::: {.q}
Question in one paragraph?

Answer in one or more paragraphs.
:::
::::
::: {.demo #myid title="..."}     an interactive figure; drawn by demo("myid", ...) in the .js file
:::
```

- Close every block with the same number of colons. Leave a blank line before lists, tables and blocks.
- Maths: `$...$` and `$$...$$` (becomes MathML; simple LaTeX only, no custom macros). Every formula gets its symbols explained, in a table if there are more than two, and a worked example with small numbers.
- In a worked example, a number that is used again keeps one colour everywhere: `[38.3]{.n1}`, `.n2`, `.n3`, `.n4`, `.n5`, `.n6`. Say in one line what the colours mean.
- Tables: pipe tables. The dashes set the column widths (`|:--|:------|` gives 1:3). Centre number columns with `:--:`.
- Parallel items go in a table or a list, not in a paragraph.
- Citations: `[@key]`, entry in `<name>.bib` (`{{...}}` is not needed). The `year` is the first online year (the registry's), which can be earlier than the issue. Every entry needs a `doi` (arXiv: `10.48550/arXiv.<id>`) or, for web pages, a `url`.
- Pictures: `![What to look at](img/file.jpg)`, JPEG or PNG at most 900 px wide and 150 KB each. The caption is required.

**Punctuation is checked by the builder:** no em or en dash and no curly quotes anywhere (use a hyphen, a comma, or two sentences; straight `"` and `'`). Names keep their letters (Rückert, Möller).

## Demos (`<name>.js`)

Everything in `page.js` is available: `demo`, `say`, `legend`, `bars`, `hbars`, `xy`, `cells`, `images`, `heat`, `rng` (seed 509), `fft1`, `fft2`, `fftshift`, `phantom`, `clamp`, `pct`, `mk`, `h`, and colours `C.red`, `C.blue`, `C.orange`, `C.gray`, `C.fg`. The comments in `page.js` give the arguments. Rules:

- Each demo makes **one** idea tangible, starts in an interesting state, and ends with a `say` line that puts the result in words, plus the line `h("p", {class: "illus"}, out, "Illustrative numbers. ...")` with something to try.
- Never pies. Bars carry their values. Series colours in the order red, blue, orange, gray.
- A redraw must take well under 0.2 s (images up to 128 x 128 for FFT work).
- If a hint names a number ("from about x4 on"), compute it first. Two hints in lesson 2 were wrong until checked.
- Don't declare names that `page.js` already uses. Every control must change something. A "clear" button comes last (the checker presses buttons in order and can't undo them).
- Every control must change something from the demo's *starting* settings, or the checker fails it.
- Demo ids and section ids share one namespace: `#leak` can't be both.
- In `xy()`, a wide last tick label ("100,000") needs `right: 34`. Keep inline formulas short: a long one makes the page scroll sideways on a phone.

## Facts

- Never write a number, date, name or finding from memory. Open the source (OpenAlex MCP tools through ToolSearch, arXiv, PubMed, PMC, the paper's PDF) and take it from there. If you can't confirm something, leave it out.
- With every number, take the words around it: which dataset, which subgroup, which model, which comparison. This was the most frequent error in the first review (a lung cancer result told as kidney cancer).
- "The paper doesn't discuss this" is allowed only after a search through the whole PDF **with the appendix**, with several words. Seven of our criticisms were already answered there.
- For trials, look for a newer result of the same trial.
- Quote the number that the source prints. If you compute something from it, show the calculation.
- What is your own judgement goes in a `.take` block.
- Made-up numbers are welcome for teaching. Say that they are illustrative.
- For fast-moving facts (law, approvals, state of the art), search the web and give the year in the text.

## Build and check (from the repository root)

```
./ma/.venv/Scripts/python.exe medical_ai/tools/build_pages.py 04       # builds lessons/04_*.html, says what is wrong
python -I medical_ai/tools/check_refs.py 04                            # every DOI against the registry
python medical_ai/tools/check_pages.py --shots <scratchpad>/shots 04   # headless browser: errors, overlaps, dead controls
```

Give the start of the file name; `01` alone also matches the lab map, so write `01_med`. All three must pass. Then look at every demo picture in the shots folder with the Read tool. A link to `../index.html` that doesn't exist yet is the only acceptable complaint.
