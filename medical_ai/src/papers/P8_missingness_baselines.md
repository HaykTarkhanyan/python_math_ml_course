---
title: "What does 'nothing' look like in a medical image?"
kicker: "PAPER P8"
minutes: 45
summary: "Geiger et al., On the notion of missingness for path attribution explainability methods in medical settings (arXiv 2025, version 4 of November 2026). A heat map compares the patient with a baseline image. The authors use the same patient, made healthy by a generator."
chips: ["29 pages", "read with Lesson 12"]
---

## The paper in one minute {#tldr}

**The question.** Integrated Gradients (IG) explains a score by comparing the image with a **baseline**, an image that stands for "nothing". Most people take a black image. In medicine, black can be the disease. What should "nothing" be?

**The answers** [@geiger2025]:

1. **"Nothing" should mean: the same patient without the disease.** Such a baseline has no signs of the disease, looks like a real image, and stays close to the patient. A generator has to make it.
2. **With such healthy twins, the maps are cleaner.** On three datasets, more of the attribution falls into the region that doctors outlined. On chest X-rays, the gain over simple baselines is small.
3. **The twin is more useful as a baseline than as an explanation.** The plain difference between patient and twin lights up everywhere.
4. **Deletion tests are not used as proof.** Their result changes with the filling, and even a map restricted to the doctor's outline does badly in them.

::: {.take}
The main idea is right and easy to use: a baseline is a clinical decision, not a technical default. The proof is weaker than the text says. "More faithful" is measured as "more inside the doctor's outline", and a healthy twin gets a good mark there almost by construction, even if the model looks at something else. The paper contains a hint, for all three datasets, that the models may do this.
:::

## Background you need first {#background}

**Integrated Gradients** walks in a straight line from the baseline $b$ to the patient $x$, collects the gradients of the score $f$ on the way, and multiplies them by the difference:

$$\text{IG}_i = (x_i-b_i)\int_0^1 \frac{\partial f\big(b+\alpha(x-b)\big)}{\partial x_i}\,d\alpha$$

| Symbol | Meaning |
|:--|:--------|
| $x_i,\ b_i$ | pixel $i$ of the patient and of the baseline |
| $f$ | the score of the network for the disease |
| $\alpha$ | the position on the way: 0 is the baseline, 1 the patient |

The attributions add up to $f(x)-f(b)$ [@sundararajan2017]. So a map never explains "the score". It explains the **difference** between two scores.

**Expected Gradients (EG)** averages over many baselines, usually random training images. If you know SHAP: the baselines are the background data.

**Manometry** is the first dataset. A thin tube with pressure sensors goes through the nose into the food pipe. When a healthy person swallows, a wave of pressure runs down. In the map (time across, position down) it is a bright diagonal line. In many patients the wave is weak or missing. **The disease is an absence.** The pressure there is close to zero, exactly like a black baseline.

**The mask** is the region that experts outlined as diseased. The paper measures how well a map fits it:

| Score | Question | Better |
|:--|:------|:--:|
| FPAR | Which share of all attribution lies *outside* the mask? | low |
| PR-AUC | If I mark the strongest pixels first, do I hit the mask? | high |

:::: {.check}
::: {.q}
The score of a patient is 0.9 and the score of the baseline is 0.8. What do all attributions add up to, and what does this say about the map?

0.1. The map explains only why the patient has 0.1 more than the baseline. A bad baseline can hide most of the story.
:::

::: {.q}
Why is manometry a good test for baselines?

Because the sign of the disease is a low value. A baseline of zero can't be told from it, and IG multiplies by the difference.
:::
::::

## Finding 1: "nothing" is a healthy twin {#f1}

**What they did.** The usual condition for a baseline is only that the network sees no disease in it. The authors call this **basic missingness**. A black image or pure noise passes. They ask for more and call it **semantic missingness**:

1. The network sees no disease in it.
2. It looks like a real medical image.
3. It is close to the image of this patient.

In plain words: a healthy twin of this patient, a **counterfactual**.

A made-up example with two spots instead of 262,144 pixels shows why this matters.

::: {.worked title="Integrated Gradients by hand, with two baselines"}
Two pressure values describe a swallow. $x_1$ is the wave, $x_2$ the start of the swallow. The network says "weak swallow" when the start is there and the wave is not: $f=x_2(1-x_1)$.

The patient has almost no wave: $x=(0.1,\ 0.8)$, so $f(x)=0.8\cdot0.9=$ [0.72]{.n1}.

**Black baseline** $b=(0,0)$, with $f(b)=0$. On the way, the values are $0.1\alpha$ and $0.8\alpha$.

- Wave: the gradient is $-x_2=-0.8\alpha$, on average $-0.4$. Times $(0.1-0)$: $-0.04$.
- Start: the gradient is $1-x_1=1-0.1\alpha$, on average $0.95$. Times $(0.8-0)$: $0.76$.
- Sum: $-0.04+0.76=$ [0.72]{.n1}. Correct.

**Healthy twin** $b=(0.9,\ 0.8)$, with $f(b)=0.8\cdot0.1=$ [0.08]{.n2}.

- Wave: the gradient is $-x_2=-0.8$ all the way. Times $(0.1-0.9)$: $0.64$.
- Start: $(0.8-0.8)=0$, so $0$.
- Sum: $0.64=$ [0.72]{.n1} $-$ [0.08]{.n2}. Correct.

Same network, same patient. The black baseline says: "The *healthy* start of the swallow is the reason, and the missing wave speaks slightly against the disease." The twin says: "The missing wave is the reason." Colours: red is the patient's score, blue the score of the twin.
:::

**The theory.** Two statements. First, if the twin is perfect, so that it differs from the patient *only* in the diseased pixels, then all attribution lies on these pixels (Proposition 1). Second, the error of a map is at most a constant times the distance between the baseline and the perfect twin (Proposition 2).

::: {.take}
The proof of the first statement uses only that $x_i-b_i=0$ outside the disease. Nothing about the network enters. So the statement is true for **every** network, also for one with random weights. A perfectly clean map is then a property of the baseline, not evidence about the model. The second statement is an upper limit. It doesn't guarantee that a closer twin gives a better map, although the supplement says so.
:::

**The two generators.** One is a variational autoencoder (**VAE**). It is steered by the network that is being explained: change the image until the network says "healthy" with 99% confidence. The other is a **diffusion model**. It adds noise to the image and removes it again in the direction "healthy", without asking the network.

:::: {.check}
::: {.q}
In the example, which answer is the right one, black or twin?

Both are correct answers, to different questions. "Why 0.72 and not 0?" and "why 0.72 and not 0.08, like this patient when healthy?" A doctor asks the second one.
:::

::: {.q}
A random healthy person from the training data also passes conditions 1 and 2. Why isn't that enough?

The two people differ everywhere: size, position, organs. All these differences get attribution. Condition 3 keeps the comparison on the disease.
:::
::::

## Finding 2: cleaner maps on three datasets {#f2}

**What they did.** One network per dataset, five standard baselines, four versions of the twin. Then they measure how the maps fit the masks: on 80 pressure maps, 263 chest X-rays with a collapsed lung, and 277 brain images with a tumour.

| Dataset | Black | Best other standard | Best healthy twin |
|:---|:--:|:--:|:--:|
| Manometry, FPAR | 0.85 | 0.83 | **0.72** |
| Chest X-ray, FPAR | 0.92 | 0.87 | **0.85** |
| Brain MRI, FPAR | 0.65 | 0.75 | **0.60** |
| Manometry, PR-AUC | 0.19 | 0.22 | **0.32** |
| Chest X-ray, PR-AUC | 0.12 | **0.15** | **0.15** |
| Brain MRI, PR-AUC | 0.39 | 0.35 | **0.46** |

*From Table 2. FPAR: lower is better. PR-AUC: higher is better.*

**What they found.** A twin is best or equal to the best in every row. The authors write "a reduction of up to 15%" for manometry and "up to 8%" for the other two. This is relative to the black baseline: $(0.85-0.72)/0.85=15\%$. In points it is 13, 7 and 5.

![Figure 3 of the paper. Left: one image from each dataset (pressure map, chest X-ray, brain MRI). Then the maps for five standard baselines and four twins. Compare Zeros with the columns named CF. In the first row, the missing diagonal wave appears only with the twins and, less clearly, with EG. In the last row the tumour is bright, and most baselines find it.](img/P8_fig3.jpg)

The pattern fits the idea. Where the disease is dark or missing, black fails. In the brain images the tumour is bright, and black is already the best standard baseline.

::: {.take}
Two things to keep in mind. First, compared with the *best* simple baseline, the gain on chest X-rays is 0.87 to 0.85. A simple blur is almost as good and costs nothing. Second, even the best maps have 60% to 85% of their attribution outside the mask. "Cleaner" is true. "Clean" is not.
:::

**A test with a known truth.** They put tumour-like objects into healthy brain images. Now the perfect twin exists: it is the original image. With it, FPAR is 0. With the generated twins it is about 0.5, with black about 0.7 (read from Figure 2).

::: {.take}
The largest loss happens between the perfect and the generated twin, so the generator is the weak link. And the paper says quality "degrades gradually" with distance, but one curve doesn't: the error (MSE) has a peak at the diffusion twin and falls again when you mix in some black.
:::

:::: {.check}
::: {.q}
"FPAR falls by 15%." What do you ask?

15% of what? Here it is relative to the black baseline: from 0.85 to 0.72. Compared with the best standard baseline it is 0.83 to 0.72, about 13%. For X-rays the same calculation gives about 2%.
:::
::::

## Finding 3: better than the twin alone {#f3}

If you have a healthy twin, why not show the plain difference between patient and twin? Many papers do this.

| Dataset (VAE twin) | FPAR, plain difference | FPAR, IG with the twin | PR-AUC, difference | PR-AUC, IG |
|:---|:--:|:--:|:--:|:--:|
| Manometry | 0.87 | 0.72 | 0.33 | 0.32 |
| Chest X-ray | 0.97 | 0.88 | 0.03 | 0.13 |
| Brain MRI | 0.89 | 0.61 | 0.16 | 0.45 |

*From Table 3.*

A generator changes a little bit everywhere. The difference shows all of it. IG multiplies each change by the gradient, so changes that don't matter for the network fade away. This is the most convincing result of the paper: only one thing differs.

They also try average and random healthy people as baselines, and four related methods. None is good on all datasets.

## Does the test already choose a baseline? {#f4}

How do you show that one map is better than another? There are two families of tests.

**Deletion tests.** Remove the most important pixels first and watch the score fall. A fast fall means a good map. But "remove" means: replace by something. **This is the choice of the baseline again, now inside the judge.** A 2025 study shows it for ordinary photos: the filling favours some methods over others, and even for a simple linear model, two common fillings name different winners [@picard2025]. A study on text classifiers found the circle that you would expect: a test favours the method that uses the *same* replacement [@pham2022].

The authors know this problem and test it. They use three fillings: the mean of the image, the middle between darkest and brightest, and the average healthy image.

![Figure 8 of the paper. Rows: datasets. Columns: three ways to fill the deleted pixels. Lower is better. In the first two columns of the manometry row, black (light orange) wins clearly. In the third column, filled with the average healthy image, it loses that place. Now look at the chest X-ray row: the twins (dark purple) are among the worst in all three columns, and the blue dashed line stays high.](img/P8_fig8.jpg)

They conclude that the result depends on the filling, and that these tests don't measure medical meaning. So they don't use them as evidence.

::: {.take}
Is that fair? **To leave out a test with a hidden baseline is right, and showing the results anyway is honest.** Many papers would have shown only the third column. But something gets lost on the way. The deletion test asks: "Does the *network* need these pixels?" The mask test asks: "Would a *doctor* look here?" After dropping the first, no measured evidence on real data is left for the word "faithful".
:::

**Mask tests.** FPAR and PR-AUC need no filling, so they contain no baseline of this kind. They contain a different assumption: that the network looks where the doctor looks.

Look at the blue dashed line for the chest X-rays. It is the black-baseline map, kept only inside the outlined region. When its pixels are deleted, the network keeps about 80% to 88% of its confidence (read from the figure). The authors name two possible reasons: the network uses information outside the region, or the holes confuse it. If the first is true, a faithful map *must* show something outside, and FPAR punishes it for that.

This is not far-fetched. For a collapsed lung, the known trap is the chest drain, the tube that treats it (Lesson 9).

::: {.worked title="the cleanest map can hide the fault"}
Add a third spot to the example: a mark in the corner of the image, $x_3=1$. The network uses it: $f=x_2(1-x_1)+0.5\,x_3=0.72+0.50=1.22$. So the mark gives $0.50/1.22=41\%$ of the score. The "mask" is the wave.

| Baseline | Wave | Start | Mark | Share outside the mask |
|:---|:--:|:--:|:--:|:--:|
| Black | -0.04 | 0.76 | 0.50 | $1.26/1.30=97\%$ |
| Twin that keeps the mark | 0.64 | 0 | **0** | $0\%$ |
| Twin that loses the mark | 0.64 | 0 | 0.50 | $0.50/1.14=44\%$ |

The second map gets the best possible score, and it is the only one that hides the fault completely.
:::

::: {.demo #twin title="the best FPAR and the hidden mark"}
:::

The third row of the table is interesting. A generator that is *steered by the network* may change whatever the network uses, also the mark. The authors see the independence of the diffusion model as an advantage, because it avoids circular reasoning. For finding shortcuts it can be the opposite.

:::: {.check}
::: {.q}
Does FPAR contain a choice of baseline?

Not directly: no pixel is replaced. But the healthy twin is built to equal the patient outside the disease, and FPAR counts attribution outside the disease. So the score rewards the way the twin is built, whatever the network does.
:::

::: {.q}
Which simple experiment would separate "clean map" from "faithful map"?

Randomise the weights of the network, keep the twins, and compute FPAR again. If the maps stay as clean as before, the cleanness comes from the twins. Or plant a mark in the training images and see which map finds it.
:::
::::

## What came after {#after}

On 24 December 2026, neither OpenAlex nor Semantic Scholar lists a paper that cites this one. Version 4 is one month old. The questions around it are active:

| Paper | Year | What it adds |
|:-----|:--:|:------|
| Duell and colleagues, CF-IG [@duell2023] | 2023 | The same combination for tables of medical records. The authors compare with it. |
| Jain and colleagues [@jain2022] | 2022 | "Missingness bias": blacking out pixels misleads debugging. Transformers can really leave out patches, without any filling. |
| Picard and colleagues [@picard2025] | 2025 | The baseline inside the deletion test. No common filling both removes information and looks realistic. |
| Weighted Integrated Gradients [@tran2025] | 2025 | Many baselines for each image, weighted by how suitable they are, without a generator |
| Posada and colleagues [@posada2026] | 2026 | Edited retinal scans can turn into another person. A twin must be tested for identity. |

::: {.take}
Is it still current? Yes. The open part is no longer "which baseline gives the nicest map" but "how do we know that the map is true". The next good paper on this topic will need networks whose reasons are known.
:::

## My critique {#critique}

**What is good.** The question matters and most papers skip it. The definition is short and usable. Three very different datasets, two very different generators, nine baselines and four related methods are a serious comparison. The authors show the test in which their method doesn't win.

**Code and data.** Two datasets are public (Kaggle), the pressure maps are private. The paper gives many settings but no link to code.

| No. | Problem | Evidence | How sure |
|:-:|:------------|:-------|:--:|
| 1 | "More faithful" rests on agreement with the doctor's outline. A perfect twin gives a clean map for any network. No test with random weights, no planted shortcut. (Section 4.1 itself calls overlap a measure of "plausibility"; the abstract says "more faithful".) | Abstract, Section 7.1, Section 4.1 | High |
| 2 | The X-ray network may use information outside the outlines. Then a clean map would be a wrong one. | Figure 8, Section 4.1 | Medium |
| 3 | The twins on chest X-rays are weak. Measured by the distance to healthy images (FID), the VAE twins close only 7% of the gap between sick and healthy, the diffusion twins 17%. For the brain it is 78% and 35%. The authors name this limit themselves (Section 13). | Table 4, my calculation | High |
| 4 | This distance is measured in the features of the same network that steers the VAE. A twin that only fools the network would also look healthy there. | Sections 14 and 15.1 | High |
| 5 | "Better twins give better maps": only three of the six correlations are clearly above zero, and one is negative. A second test with added noise (Figure 13) supports the authors, but noise is not the same as a bad twin. | Figures 12 and 13 | Medium |
| 6 | The definition is ambiguous: "near neutral" for a logit, near 0 for a probability. Going on until 99% "healthy", as the VAE does, fits only the second reading. | Definition 2.1, Table 6 | Low |
| 7 | One network per dataset, so the error bars show only the variation between images. Another random start might give other maps (Paper P7). | Section 18.1 | High |
| 8 | The numbers for the VAE twin on manometry don't agree: FPAR 0.72 and PR-AUC 0.32 in the table, about 0.77 and 0.23 in the figure at zero noise. | Table 2, Figure 13 | High |

::: {.take}
My first question to the authors: "What is the FPAR of your method for a network with random weights?" If it gets much worse, the main claim becomes stronger than it is now.
:::

## Ideas you can take from here {#ideas}

- **For every heat map you make:** write the baseline into the caption. "Compared with a black image" changes how people read it.
- **For debugging:** use *two* baselines. The twin shows how the network sees the disease. Black or blur shows what else it reads. What only the second map shows is a list of suspects.
- **For benchmarks of explanations:** never let the judge use the same filling as the method. Report the ranking for several fillings, as the authors do.
- **For language models and tables:** the same question exists. What is the "absent" version of a sentence in a doctor's note, or of a lab value that was not measured?
- **A small study:** take a public X-ray set, plant a mark that goes with the disease, and train networks that use it to different degrees. Which baseline shows the mark? Does a steered twin show it earlier than an independent one?

## Check yourself {#quiz}

:::: {.check}
::: {.q}
Explain the idea of the paper to a doctor in two sentences.

For example: "The program's coloured map always compares your patient with some other image, and usually that is a black one. We compare with an artificial healthy version of the same patient, so the colours show what is ill and not what is merely bright."
:::

::: {.q}
A colleague says: "We use the healthy twin, so our maps are faithful." What do you answer?

The twin decides *where* the map can light up. Whether these pixels are the reason for the network is a separate question. Show me the map for a network with random weights, or for one with a known shortcut.
:::

::: {.q}
When is a black baseline a reasonable choice?

When the disease is bright on a dark background and black really means "no signal", as for the tumours in the brain images. There it was the best standard baseline.
:::

::: {.q}
In the example with the mark, why does the twin that keeps the mark give it exactly zero?

Because patient and twin have the same value there, and IG multiplies by the difference. The gradient of 0.5 is there, but it is multiplied by 0.
:::
::::

## Glossary {#glossary}

| Term | Meaning |
|:----|:----------|
| Baseline | The image that stands for "nothing" in a path method |
| Missingness | What it means that a feature is absent |
| Semantic missingness | No sign of the disease, realistic, and close to this patient |
| Counterfactual, healthy twin | A generated image of the same patient without the disease |
| Integrated Gradients (IG) | Gradients collected on the way from baseline to image, times the difference |
| Expected Gradients (EG) | IG averaged over many baselines |
| FPAR | Share of the attribution outside the outlined region |
| Deletion (ablation) test | Remove important pixels first, watch how fast the score falls |
| Manometry | Pressure measurement in the food pipe during a swallow |

## How to read the original {#reading}

1. Figure 1 and Section 2. The three paragraphs at the end of Section 2 are the best part of the text.
2. Definition 3.1 and Proposition 1. Ask yourself where the network appears in the proof.
3. Table 2, then the upper half of Table 3. Compare with the *best* standard baseline in each column, not with Zeros.
4. Section 4.1, last paragraph, together with Figures 7 and 8 in the supplement. This is where you learn most.
5. Skip Sections 15 to 18 on the first reading.

The free version is on [arXiv](https://arxiv.org/abs/2508.14482). This page was written from version 4 (29 pages with supplement), read in full, on 24 December 2026. Every number is listed with its place in `src/papers/facts/P8.md`.
