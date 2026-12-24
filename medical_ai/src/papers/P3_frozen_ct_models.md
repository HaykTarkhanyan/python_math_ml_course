---
title: "Big, bright, or invisible"
kicker: "PAPER P3"
minutes: 45
summary: "Chevli, Brandt et al., A Frozen-Feature Benchmark of 3D CT Foundation Models (arXiv, August 2026). Ten large models, three hospitals' worth of chest scans, no fine-tuning. What do they see? Mostly what is large or bright."
chips: ["10 pages", "read with Lesson 7", "fast track"]
---

## The paper in one minute {#tldr}

**The question.** Radiologists look at the whole scan, not only at the reason for the scan. They notice a small nodule in the lung of a patient who came because of the heart. Foundation models for CT promise something similar: one model that has "seen everything". Is it true, if you take the models as they are, without further training?

**The answers** [@chevli2026]:

1. **There is no best model.** The ranking changes with the way you read the features and with the hospital.
2. **What matters more is what you look for.** Pacemakers and fluid in the chest are easy for almost every model. Small, faint spots are close to guessing for all.
3. **The rule behind it is physical:** a finding is easier to detect if it is **bright** against its surroundings, and if it is **large**.
4. **Labels can replace size.** A lightweight model trained with normal labels keeps up with the large self-supervised ones.

::: {.take}
A short, honest paper that asks the question everybody else skipped. The observation is solid. The explanation, that one summary of the whole scan washes out small things, is very plausible, but **the paper doesn't test it**. And its strongest sentence, that the type of finding decides and not the model, is only half supported by its own table. I recalculate it below.
:::

## Background you need first {#background}

**Foundation model, frozen.** A CT scan goes in, a list of 500 to 2,000 numbers comes out: the **embedding**. "Frozen" means that this model isn't changed any more. You only train something tiny on top, or nothing at all.

Why test it like this? Because many hospitals have a few labelled scans and no computing centre. For hundreds of rare findings, nobody will ever fine-tune a large network. A real foundation model should have the answer in its numbers already.

**Three ways to read the numbers:**

| Readout | How it works | Needs labels |
|:---|:-------|:--:|
| k nearest neighbours | Look at the five most similar scans. Did they have the finding? | some |
| Linear probe | Train a logistic regression on the numbers | more |
| Zero-shot | Compare the scan with the sentences "A chest CT scan showing emphysema" and "... showing no emphysema". Only for models that learned from reports. | none |

**Two measures.** The AUC (Lesson 2), and a second one that the authors call **skill**. For rare findings, the AUC looks friendlier than reality. Skill starts from the average precision (AP) and removes the part that you get for free:

$$\text{skill} = \frac{\text{AP}-\pi}{1-\pi}$$

$\pi$ is the prevalence, the share of scans with the finding. A useless model has $\text{AP}=\pi$, so its skill is 0. A perfect one has 1.

::: {.worked title="AP 0.30, good or bad?"}
- The finding occurs in 5% of the scans: $(0.30-0.05)/(1-0.05) = 0.26$. Clearly better than nothing.
- It occurs in 25%: $(0.30-0.25)/(1-0.25)=0.07$. Almost nothing.

The same average precision, two different judgements. In the paper, a solid lung nodule has a skill of 0.26, a ground-glass nodule 0.05, and a part-solid nodule 0.02.
:::

**Two kinds of nodules.** A solid nodule is a small, bright, dense spot in the dark lung. A **ground-glass** nodule is a faint veil through which you can still see the vessels. Faint nodules are easy to miss, and some of them are early cancers.

:::: {.check}
::: {.q}
Why is it a harder and fairer test to freeze the model than to fine-tune it?

With fine-tuning, a model can learn the missing thing now. You then measure the fine-tuning data as well. Frozen, you see only what the model has learned by itself.
:::
::::

## Finding 1: no winner {#f1}

**What they did.** Ten encoders. Six learned from pairs of scans and reports, three from images alone, one with normal labels. Three collections of chest CT scans:

| Collection | Scans | Findings | Note |
|:---|:--:|:--:|:------|
| CT-RATE | 1,564 | 18 | Public, from Istanbul. Five of the ten models saw other scans of this collection in training. |
| RAD-ChestCT | 2,284 | 92 | Public, from Duke in the USA |
| In-house | 3,001 | 87 | From the authors' hospital in Munich. No model can have seen it. |

**What they found.** With nearest neighbours, three models lead everywhere: FlexiCT, COLIPRI and Pillar-0. They have something in common: they cut the scan into the smallest pieces, 8 voxels wide, and they learned from reports. CT-CLIP, with the largest pieces (20 by 20 by 10), is last.

With the linear probe, the order changes. COLIPRI is best by AUC, FlexiCT by skill, and VoxelFM, which has never seen a report, moves to the front. Pillar-0 gains little from additional labelled scans, while others go on improving.

The surprise is CT-SSG. Its embedding is among the smallest, 512 numbers per scan, and it was trained the old way with labels. It keeps up with nearly all others.

::: {.take}
The size of the pieces and the learning from reports occur together in the top three. So we can't say which of the two helps. The authors write "co-occurs", which is the right word.
:::

## Finding 2: the finding matters more than the model {#f2}

**What they did.** They sort all findings into six types: devices, fluid, calcification, texture, bones, focal spots. Then they look at each model for each type.

![Figure 3 of the paper. Left: each row is a model, each column a type of finding, the number is the AUC of the linear probe. Read a row from left to right: it gets darker for nearly every model. Right: the three readouts. Red (linear probe) is always highest. The hardest type, focal spots, is cut off here: it is the lowest for all.](img/P3_fig3.jpg)

**What they found.** The order from easy to hard is nearly the same for all models: devices, fluid, calcification and texture, bones, focal spots. The agreement is measured with **Kendall's W**, which is 1 if all judges give the same order and 0 if there is no agreement. Here it is 0.89.

::: {.worked title="does the finding decide, and not the model?"}
The figure's title says: "Classification difficulty is dictated by finding type, not encoder." The table has 60 numbers, so we can check. I split their variation into three parts: how much comes from the differences between models, how much from the types, how much is left.

| | Models | Types | Rest |
|:--|:--:|:--:|:--:|
| All ten models | [46%]{.n1} | [47%]{.n2} | 8% |
| Without the two weakest (CT-FM, CT-CLIP) | [13%]{.n1} | [80%]{.n2} | 6% |

With all ten, both matter **equally**. The best model has an average of 0.75, the weakest 0.56. That is a larger gap than between devices (0.76) and focal spots (0.60).

Among the eight good models, the claim is right: there, the type explains six times as much as the model. So the precise sentence is: *once you have a decent model, what you look for matters more than which model you take.*
:::

This is a two-way analysis of variance on a printed table. It takes ten minutes, and it is a good habit. To be fair: the types are averages over many findings, and averaging makes the differences between findings look smaller than they are.

:::: {.check}
::: {.q}
Kendall's W is high. Does this prove that the model doesn't matter?

No. W only compares the **order** within each model. Even if one model were far worse everywhere, W could be 1, as long as it finds the same things hard.
:::
::::

## Finding 3: contrast and size {#f3}

**What they did.** This is the clever part. "Focal spots are hard" could have many reasons: they are rare, or they sit in a difficult organ. So the authors compare **pairs of similar findings** that differ in one property. The paper calls all of them "within-organ".

![Figure 4 of the paper. Left: pairs in the same organ that differ in contrast. Right: pairs that differ in size, but two of the three are not in the same place. Orange: the inconspicuous partner. Blue: the conspicuous one. Blue is always to the right of orange. Note how different the lengths of the lines are.](img/P3_fig4.jpg)

**What they found.** More contrast brings 0.18 AUC on average, more size 0.16. All seven pairs point in the same direction, and in 68 of 70 combinations of pair and model as well.

::: {.demo #physics title="why a small faint spot disappears"}
:::

**The explanation of the authors.** The embedding is one list of numbers for the whole scan. It is made by pooling (often averaging) over many small pieces, and that weakens small signals. My illustration: a large pleural effusion fills hundreds of them. A nodule of 8 mm fills less than one. In the average, its contribution is lost.

::: {.take}
Look at the lengths of the lines on the left. The two pairs from the pleura (effusion against thickening) are long, about 0.3. The pairs from the pericardium and the nodules are short, about 0.04 to 0.08 (read from the figure). The average of 0.18 comes mostly from **one comparison in two hospitals**. And an effusion is not only different in contrast from a thickened pleura. It is also much larger. For contrast alone, the evidence is thinner than the average suggests.
:::

:::: {.check}
::: {.q}
Name two reasons why ground-glass nodules could look hard in this study that have nothing to do with the models.

The labels come from reports, and a faint nodule may be missing in the report although it is in the scan. And they are rare, so the linear probe has few examples. The authors discuss both and consider them unlikely as the main reason.
:::

::: {.q}
A company offers "one embedding per scan" for the search of lung cancer. What do you ask?

How well it finds **small** nodules, separately by size and type. An average over all findings can be good while the important one is missed.
:::
::::

## What came after {#after}

The paper is from August 2026, so the story is still short. On 24 December 2026, OpenAlex lists 11 citations.

| Paper | What it adds |
|:-----|:--------|
| Chevli and colleagues, "No More Half Measures" [@chevli2026b] | **The sequel**, four months later, on written reports. Do models state **where** a finding is and **how large**? They compare with the report of a **wrong patient**. About half of the published models don't beat it. No model states sizes reliably. |
| SALT, lesion detection with frozen features [@salt2026] | Appeared the same week, by another group. It looks at the **single pieces** instead of the average. There, a linear probe separates lesion from background in every model tested, with an AUC of at least 0.99. But in general models the signal is not concentrated: normal tissue reacts almost as strongly. |
| VoxelFM [@voxelfm2026] | One of the ten models, with its own benchmark, in which it wins. An example of why independent tests like this one are needed. |

::: {.take}
The second row is the missing piece. If the single pieces contain the lesion and the average doesn't, then the averaging is the problem and not the training. That supports the explanation of the authors better than their own experiments do. A caution: SALT tests other models, and this check uses one scan from each of its collections.
:::

## My critique {#critique}

**What is good.** Independent: the authors tested the models of others and not their own. A hospital collection that nobody can have trained on. Patients are kept together in all splits. Pairs within an organ are a beautiful design, cheap and convincing.

**Code and data.** Code for the two public collections is on GitHub. The hospital's data are not public, as usual.

| No. | Problem | Evidence | How sure |
|:-:|:------------|:-------|:--:|
| 1 | The central explanation is not tested. There is no experiment with local features, for example with the piece that contains the nodule, or with another way of pooling. | Only global embeddings in the methods | High |
| 2 | "Dictated by finding type, not encoder" is too strong for all ten models. | My calculation from Figure 3 | High |
| 3 | The contrast effect rests mainly on one pair, and this pair differs in size as well. | Figure 4 | Medium |
| 4 | The linear probe has a fixed penalty (C = 1) on raw numbers. The models have different lengths and scales, so the penalty hits them differently. A small part of the ranking could change with standardised inputs and a tuned penalty. | Methods | High for the fact, medium for the effect |
| 5 | The size pairs are not "within-organ". The calcification pair compares spots in the lung with the coronary arteries, and the vessel pair two different arteries. So place changes together with size. | Figure 4, right | High |
| 6 | Kendall's W of 0.89 is given twice, for the ten models and for the three hospitals. Both can be true, but the second calculation isn't shown. From the rounded table I get about 0.87 for the models, which is compatible with 0.89. | Results, discussion | Low |
| 7 | Intervals are left out of Figure 2 "as they are negligibly small". For averages this may be right. For rare findings, it isn't. | Caption of Figure 2 | Medium |

## Ideas you can take from here {#ideas}

- **Test the explanation.** Take the public models, the public scans and a dataset with marked nodules. Compare three embeddings: the global average, the maximum over the pieces, and the piece at the nodule. If the last one works and the first doesn't, the case is closed. Two weeks of work with public data.
- **Design your own pairs.** "Same organ, one property different" works for many questions: same finding with and without a tube, same finding in the left and right lung, same nodule with thick and thin slices.
- **For other fields:** documents are averaged in the same way for search. A single important sentence in a long doctor's letter could disappear like a nodule. Is "big, bright, or invisible" also true for text?
- **For benchmarks:** report results by the size of the finding, not only by its name.

## Check yourself {#quiz}

:::: {.check}
::: {.q}
Explain the result to a radiologist in two sentences.

For example: "These large models are good at telling you that there is a pacemaker or an effusion, which you would see anyway. The small faint nodule, for which you would like help, is almost invisible to them, because they squeeze the whole scan into one short summary."
:::

::: {.q}
A new model has an average AUC of 0.80 over 87 findings, 0.03 more than the best so far. Does this mean progress for lung cancer screening?

Not necessarily. The gain may come from devices and fluid. You need the values for small nodules by type.
:::

::: {.q}
Why is the comparison within one organ better than comparing "all focal findings" with "all fluid"?

Focal findings and fluid differ in many things: organ, prevalence, quality of the labels. Within one organ, most of this stays the same, so the difference can be linked more safely to contrast or size.
:::

::: {.q}
You have one afternoon and the printed table of a paper. What can you check without any data?

Whether the averages fit, how the variation splits between rows and columns, whether the reported agreement can be reproduced, and whether the conclusion depends on single rows.
:::
::::

## Glossary {#glossary}

| Term | Meaning |
|:----|:----------|
| Embedding | A list of numbers that summarises the scan |
| Frozen features | The model isn't trained further, only read |
| Linear probe | A logistic regression on the embedding |
| Pooling | Turning many pieces into one summary, often by averaging |
| Patch, token | One small piece of the scan |
| Skill | Average precision without the part that prevalence gives for free |
| Incidental finding | Something found by chance that wasn't the reason for the scan |
| Ground-glass, solid | Faint veil, dense spot |
| Kendall's W | Agreement of several rankings, from 0 to 1 |

## How to read the original {#reading}

1. Abstract, then directly Figure 3 (10 minutes). Take the table seriously and play with it.
2. Figure 4 and the paragraph below it. Ask for each pair: is really only one thing different?
3. The section "Datasets" in the methods, for the question who saw which data.
4. Figure 2 for the comparison of models, if you need to choose one.
5. Figure 5 is a wall of numbers. Use it as a reference, for example for the finding you care about.

Free on [arXiv](https://arxiv.org/abs/2608.05960), code on [GitHub](https://github.com/maulikchevli/frozen-lexpert). This page was written from version 1 (10 pages), read in full, on 24 December 2026. All numbers with their place: `src/papers/facts/P3.md`.
