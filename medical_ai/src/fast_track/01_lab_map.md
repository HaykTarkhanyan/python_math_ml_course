---
title: "A map of the lab"
kicker: "FAST TRACK 1"
minutes: 60
summary: "What Daniel Rückert's AI in Medicine lab at TUM works on in 2025 and 2026: the themes, the people, the papers that matter, and how the pieces fit together."
fast: "Read sections 1 to 4 (35 min), then search the paper list for one topic you already know something about."
---

## The lab in one minute {#minute}

The chair is called **AI in Healthcare and Medicine**. The group calls itself the **AI in Medicine lab** (AIM lab). It belongs to the Technical University of Munich and its hospital, TUM Klinikum Rechts der Isar, so the researchers sit next to the doctors and their data.

| Question | Answer |
|:---|:---------|
| Who leads it? | Daniel Rückert (also written Rueckert), Alexander von Humboldt Professor. Before Munich he built up the field at Imperial College London, where he is still active. |
| How big is it? | About 90 people are listed on the lab's page: ten senior researchers, more than 50 doctoral researchers, collaborators and a management team [@aimlabpeople]. |
| How much do they publish? | About 240 papers with his name dated 2025 or 2026, counted in OpenAlex. That is more than two a week. |
| What is he known for? | Making different medical images comparable by bending one onto the other. His 1999 paper on this has almost 6,000 citations [@rueckert1999]. Later: fast MRI with deep learning, heart and brain imaging, privacy. |
| Which honours? | Fellow of the Royal Society since 2025 [@tumroyal], the 2025 Leibniz Prize [@tumleibniz], the most important research prize in Germany, and the MICCAI Enduring Impact Award. |

::: {.key}
This is an **imaging lab that is growing into language models and agents**. The core skill is image analysis. The fastest growth is in testing what medical AI systems really can do. Both sides ask the same question: *can a doctor rely on this?*
:::

The Royal Society is the national academy of sciences of the United Kingdom, founded in 1660. Being elected a Fellow is an honour for life's work, not a prize for one paper.

## How the pieces fit together {#pipeline}

240 papers look like chaos. They become a story when you follow one patient's data from the scanner to a decision. Each step has its own research community inside the lab.

```{=html}
<svg class="schem" viewBox="0 0 820 300" role="img" aria-label="The path from raw signal to decision, with the lessons that cover each step">
<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--muted)"/></marker></defs>
<g style="fill:var(--cell);stroke:var(--border)"><rect x="8" y="30" width="138" height="92" rx="8"/><rect x="176" y="30" width="138" height="92" rx="8"/><rect x="344" y="30" width="138" height="92" rx="8"/><rect x="512" y="30" width="138" height="92" rx="8"/><rect x="680" y="30" width="132" height="92" rx="8"/></g>
<g style="stroke:var(--muted)" stroke-width="1.6"><line x1="148" y1="76" x2="173" y2="76" marker-end="url(#arr)"/><line x1="316" y1="76" x2="341" y2="76" marker-end="url(#arr)"/><line x1="484" y1="76" x2="509" y2="76" marker-end="url(#arr)"/><line x1="652" y1="76" x2="677" y2="76" marker-end="url(#arr)"/></g>
<g text-anchor="middle" font-size="14" font-weight="700"><text x="77" y="58">1. Signal</text><text x="245" y="58">2. Image</text><text x="413" y="58">3. Measurement</text><text x="581" y="58">4. Patient</text><text x="746" y="58">5. Decision</text></g>
<g text-anchor="middle" font-size="12.5"><text x="77" y="80">raw data from</text><text x="77" y="96">the scanner</text><text x="245" y="80">reconstruct, clean,</text><text x="245" y="96">align</text><text x="413" y="80">outline organs,</text><text x="413" y="96">find disease</text><text x="581" y="80">combine with record,</text><text x="581" y="96">lab, ECG, time</text><text x="746" y="80">report, risk,</text><text x="746" y="96">advice, agent</text></g>
<g text-anchor="middle" font-size="12" style="fill:var(--muted)"><text x="77" y="140">Lessons 3, 6</text><text x="245" y="140">Lessons 5, 6</text><text x="413" y="140">Lessons 4, 5</text><text x="581" y="140">Lessons 7, 8</text><text x="746" y="140">Lesson 10</text></g>
<rect x="8" y="166" width="804" height="50" rx="8" style="fill:var(--key-bg);stroke:var(--c2)"/>
<text x="410" y="187" text-anchor="middle" font-size="14" font-weight="700">Under all five steps: can we trust it?</text>
<text x="410" y="205" text-anchor="middle" font-size="12.5">evaluation (Lesson 2), failures elsewhere (9), privacy (11), explanations and doubt (12)</text>
<rect x="8" y="232" width="804" height="50" rx="8" style="fill:var(--take-bg);stroke:var(--c3)"/>
<text x="410" y="253" text-anchor="middle" font-size="14" font-weight="700">Around all of it: the hospital</text>
<text x="410" y="271" text-anchor="middle" font-size="12.5">who the patients are, what a label means, what the law allows (Lesson 1)</text>
</svg>
```

A question that crosses two boxes is usually more interesting than one inside a box. Three examples from the lab:

- Skip box 2. If the heart's volume is what you want, do you need a pretty picture first? One 2026 preprint goes from the raw signal straight to the measurement, with the title "No Image, No Problem" [@zhang2026noimage].
- A change in box 2 can hurt box 5. How a picture is reconstructed may change how fair the diagnosis is [@wohlrapp2026].
- Box 4 can teach box 3. An ECG costs almost nothing, a heart MRI a lot. A model trained on pairs of both can later read more from the cheap ECG alone [@turgut2025].

## The themes, in plain words {#themes}

The lab's website names four themes: image analysis, inverse problems, AI for vision (mainly the eye), and privacy and trust [@aimlabresearch]. The papers of the last two years show more lines than that. The grouping here is mine.

### Seeing: reconstruction and image quality

**The question:** how do we get a good image from less data, so that a scan takes minutes instead of an hour, or works for a moving heart or an unborn child?

- The recent tool was the **implicit neural representation**: a small network that stores one scan as a function from position to brightness. A strong example is real-time imaging of the beating heart [@huang2025], explained in Paper P2.
- In 2026 the mood changed. One paper from the group is titled "Implicit representations are dead. Long live explicit primitives!" [@stoltanso2026]. It argues for building images from many small Gaussian blobs instead: similar or better quality with less time and memory. Watch this line. It is a live disagreement inside one lab.

### Comparing: registration, atlases, whole populations

**The question:** how do we lay one body over another, so that change over time or difference between groups becomes visible?

- This is the origin of the lab's fame (Paper P1). Today's version generates an **atlas** for any subgroup on request, for example people of one age, with a diffusion model that outputs deformations instead of pictures [@starck2025]. Deformations can't invent anatomy the way a picture generator can.
- An honest paper to know: when fashionable network blocks were compared fairly with older design ideas from the field, the older ideas gave the larger gain [@jian2025].
- Large population studies such as UK Biobank and the German NAKO supply the images. One 2026 study used them to measure how fast single organs age [@mueller2026].

### Finding: segmentation and detection

**The question:** where exactly is the organ, the vessel, the tumour?

- Outlining organs in MRI is close to solved for healthy anatomy. A freely available model for whole-body MRI came out of this environment [@graf2025].
- The hard part that remains is **structure**: a vessel tree with one gap is medically wrong, even when 99% of the pixels are right. The lab works on losses and tests that respect connectivity, and took part in the large challenge on the ring of arteries at the base of the brain [@yang2026].

### Combining: foundation models and patient data

**The question:** can one model learn from millions of unlabelled scans and then help with many tasks? And how do we join images with everything else we know about a patient?

- Heart MRI is a favourite, because the big studies contain it together with lab values and lifestyle data [@zhang2025].
- **NOAH** is an ambitious 2026 model: one generator for the entire hospital record of a patient, trained on hundreds of thousands of hospital stays, that can continue a patient's story [@susetzky2026].
- The sceptical voice sits in the same lab: what do CT foundation models really see (Paper P3)? And does a popular training idea, predicting hidden parts of an image from the visible parts, push away exactly the unusual things that are the disease [@drexel2026]?

### Talking and acting: language models and agents

**The question:** can language models read a patient's file, plan a work-up, use tools, and be trusted with it?

- This is where the growth is. By my count, papers in this group went from 4 in 2025 to 22 in 2026.
- **Building:** an agent that answers questions about years of records of patients with a blood cancer. It agreed with the expert answer in 80% of cases, and its error rate was close to the disagreement between experts. But a larger share of its errors was clinically serious: 58% against 19% [@moll2026]. Also: agents that improve their own instructions, but only when a test shows that nothing got worse [@moll2026grasp].
- **Testing:** dynamic attacks on exam-style scores (Paper P5), intensive-care decisions (Paper P4), the path to a diagnosis instead of the final answer [@pan2026ddx], agents that must show their evidence in the image [@shen2026audit], and simulated patients with a personality [@schlager2026].

::: {.take}
The testing half is the most accessible entry for someone from statistics or language models. The papers need careful design, comparison and scepticism more than they need a scanner or years of imaging experience. The risk is that everybody has noticed this, so a new benchmark alone is no longer enough. The good papers explain **why** a score misleads.
:::

### Trusting: privacy, doubt, explanation

**The question:** what can go wrong even when the accuracy is high?

- **Privacy:** a 2026 *Nature* paper shows that an attacker can recognise single patients in the training data almost perfectly, although the average risk looks harmless (Paper P6). A follow-up shows a stranger effect: a model that has seen your old scans is biased towards your old state when you return with a new disease [@knolle2026bias].
- **Doubt:** several equally good models can disagree about the same patient (Paper P7).
- **Explanation** is the smallest line, but there is a good entry: what counts as "nothing" when you explain an image (Paper P8)? And when a generated "what if" picture changes the disease, does it still show the same person [@posada2026]?

:::: {.check}
::: {.q}
Which two steps of the drawing does an implicit neural representation connect, and why does the heart need it?

Raw signal and image. The heart moves while the scanner collects data slowly, so there is never a complete measurement of one moment. A function of position and time can combine what was measured at different moments.
:::

::: {.q}
Why can a generator that outputs deformations be safer than one that outputs pictures?

A smooth deformation moves existing anatomy around. It can't add a tumour or remove an organ. A picture generator can do both.
:::

::: {.q}
Name one place where two papers of the same lab pull in opposite directions.

For example implicit representations against explicit primitives, or building foundation models against showing what such models miss. A healthy lab argues with itself. Knowing where is a good conversation starter.
:::
::::

## How the mix is changing {#trend}

::: {.demo #mix title="papers per theme and year"}
:::

Three movements, from reading the titles and the abstracts of the key papers:

1. **From models to systems.** 2025 asked "can a model answer?". 2026 asks "can an agent work through a whole case, with tools, and prove what it saw?".
2. **From accuracy to audit.** Many recent titles contain a doubt: "Do LLM agents understand...?", "Invisible", "No more half measures", "Misleads".
3. **From implicit to explicit** in reconstruction, as described above.

A curiosity: the group also publishes on general language models, for example on networks that reuse the same layers in a loop [@schwethelm2026]. A medical lab doesn't have to stay inside medicine.

## Search everything they published {#explore}

All works from 2025 and 2026 that carry Daniel Rückert's name in OpenAlex. Preprint and published version are merged. The theme was assigned by keywords and corrected by hand from the titles, so a few will be wrong.

::: {.demo #works title="search the lab's papers"}
:::

**A twenty-minute exercise.** Pick a theme. Read ten titles and three abstracts. Then write down: What do they agree on? What is missing? Who appears twice? You have just done what doctoral students do in their first week.

## Who does what {#people}

Senior researchers and the topics they list on the lab's page [@aimlabpeople]. They usually supervise the daily work of the doctoral researchers.

| Name | Topics as listed |
|:---|:-------|
| Ivan Ezhov | Computational oncology, physics-based machine learning, inverse problems |
| Sevgi Gokce Kafali | MR image reconstruction, super-resolution, segmentation |
| Stefan Kolek | Applied harmonic analysis, interpretability, vision transformers, MRI reconstruction |
| Martin Menten | Medical image analysis, self-supervised and multimodal learning, eye imaging |
| Philip Müller | Multimodal learning, representation learning, vision-language models |
| Jiazhen Pan | LLMs and agents for medicine, benchmarking and auditing, imaging |
| Paula A. Perez-Toro | Multimodal learning, speech and language as disease markers, LLMs in medicine |
| Raphael Rehms | Probabilistic machine learning, uncertainty, Bayesian inference |
| Julian Suk | Blood flow, cortical surfaces, geometric deep learning |
| Alexander Ziller | AI in medicine, privacy-preserving machine learning |

Georgios Kaissis, who built up the privacy line, is now a professor at the Hasso Plattner Institute in Potsdam and still publishes with the group.

::: {.warn}
**Learning this table by heart.** In a conversation nobody asks for the list. What helps is to know two or three papers of the person in front of you, to have understood them, and to have one honest question about each.
:::

## Where to look for news {#news}

| Source | What you get |
|:---|:-------|
| [aim-lab.io](https://aim-lab.io/) | Themes, people, courses, open positions |
| [The lab's page at MCML](https://mcml.ai/research/groups/rueckert/) | Publications by year, joint projects in Munich |
| [arXiv listing for his name](https://arxiv.org/search/?searchtype=author&query=Rueckert%2C+Daniel) | New preprints, often weeks before anyone talks about them |
| The conferences MICCAI, MIDL, IPMI, ISBI | The field's own meetings. Proceedings of MIDL are free. |
| The journals *Medical Image Analysis* and *IEEE Transactions on Medical Imaging* | The long versions |
| *Nature Medicine*, *npj Digital Medicine*, *The Lancet Digital Health*, *NEJM AI* | The medical side: what counts as evidence for doctors |

## Final check {#final}

:::: {.check}
::: {.q}
Describe the lab to a friend in three sentences.

For example: "It is a large group at TUM and its hospital that builds AI for medical images, from the raw scanner signal to the diagnosis. In the last year it has moved strongly into language models and agents for medicine. A thread through everything is checking whether the systems can be trusted: privacy, uncertainty, honest benchmarks."
:::

::: {.q}
You read only one theme before a talk by somebody from the lab. How do you choose it?

By the speaker's last two papers, not by the lab's most famous ones. Search the list above by name.
:::

::: {.q}
Which three papers from this page would you read first, and why?

There is no single answer. A good choice covers different steps of the drawing and includes one paper that questions something. P5, P6 and P3 would be such a set.
:::
::::
