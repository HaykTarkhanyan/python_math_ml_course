---
title: "Equally good models, different answers for the same patient"
kicker: "PAPER P7"
minutes: 45
summary: "Lockfisch et al., On Arbitrary Predictions from Equally Valid Models (arXiv 2025, version 2 of March 2026). 1,500 networks that differ only in their random start show how often one patient's result depends on the dice."
chips: ["25 pages", "read with Lessons 2 and 12"]
---

## The paper in one minute {#tldr}

**The question.** You train the same network 50 times and change nothing except the random numbers at the start. All 50 are about equally good. Do they give the same patient the same answer?

**The answers** [@lockfisch2025]:

1. **You can't pick a best model.** Among 50 versions, almost none can be told apart from the best one by the authors' main test. The one that does best on the validation data is often not the best on the test data.
2. **Some patients get an arbitrary result.** For between 1.2% and 50% of the images, depending on dataset and network, at least two of the 50 models disagree.
3. **Better models disagree less.** A larger network reduces the disagreement when it is also more accurate. Size alone changes little.
4. **Ask several models and stay silent when they disagree.** The remaining answers are more stable and more often right. The price: fewer patients get an answer. And patients about whom all models are wrong together are not found.

::: {.take}
A clear, useful paper about a problem that most clinical papers don't mention. The experiment is large and simple. Two things are weaker than the text suggests: "can't be told apart" depends a lot on the statistical test that is used, and the ensemble is never compared with the obvious cheap alternative, a single model that stays silent when it is unsure.
:::

## Background you need first {#background}

**Model multiplicity:** many different models fit the same data equally well. **Predictive multiplicity** is the consequence that hurts: these models give different answers for the same person. The set of equally good models is called the **Rashomon set**, after a film in which four witnesses tell four believable stories about one event.

This is not the same as an error. A model can be wrong and stable (all 50 say the same wrong thing), or right by luck.

| | All models agree | Models disagree |
|:--|:-----|:-----|
| **Mostly right** | The easy, good case | Right today, wrong with another random seed |
| **Mostly wrong** | A shared blind spot. Agreement looks like certainty. | At least you can notice it |

**Why random starts matter.** The authors take a network that was pretrained on normal photos, replace its last layer by a new one with random weights, and train everything. Only the random weights of that last layer differ between the 50 versions. Data, order of training and settings are fixed.

::: {.take}
This makes the reported disagreement a **lower limit**. In real life the order of the data, the split, the settings and the person who trains the model vary as well.
:::

**A confidence interval for accuracy.** A test set is a sample, so the measured accuracy moves by chance. The **Clopper-Pearson interval** gives the range of true error rates that fit the observed number of errors. The fewer patients, the wider it is.

:::: {.check}
::: {.q}
A model is wrong about a patient, and so are the 49 others. Is this predictive multiplicity?

No. Multiplicity is about disagreement. This is a systematic error, and looking at several models doesn't reveal it.
:::

::: {.q}
Why does it matter for the patient that the models differ "only" in their random start?

Because the random start has nothing to do with the patient. If the answer depends on it, the answer is arbitrary for this person, even if the model is good on average.
:::
::::

## Finding 1: no model can be called the best {#f1}

**What they did.** Five public image datasets and four network types, 50 models for each of the 20 combinations. That makes 1,000 models. Another 500 were trained for finding 3.

| Dataset | Task | Test images | Best mean accuracy |
|:---|:-----|:--:|:--:|
| Blood Cell | 8 cell types | 3,421 | 99.2% |
| Abdominal CT | 11 organs | 8,825 | 95.2% |
| OCT Scan (eye) | 4 classes | 1,000 | 91.4% |
| X-ray (CheXpert) | 5 findings | 500 | see note |
| Breast Ultrasound | benign or malignant | 156 | 88.5% |

*From Tables 2 and 3: the mean over 50 models, for the best network type. For X-ray the table quotes a benchmark in ROC-AUC, so its numbers are not comparable with the other rows.*

**What they found.** They take the best of the 50 models and ask how much worse another model must be before it is clearly worse. "Clearly" means: the two Clopper-Pearson intervals no longer touch. By this rule, **only two of the 1,000 models** can be told apart from the best one. For one combination, breast ultrasound with ResNet50, the accuracy differs by up to 16 percentage points, and still no model is clearly worse.

![Figure 2 of the paper. Every dot is one model: accuracy on the validation data (across) and on the test data (up). In the green area, models can't be told apart. Look at the last row: the dots are spread widely, and good validation results often come with weak test results. The dashed lines mark the model whose settings were tuned. It is nothing special.](img/P7_fig2.jpg)

::: {.worked title="why the green area is so large"}
Breast ultrasound has 156 test images. The best EfficientNet model makes 11 errors, which is 7.1%.

- The upper end of its 95% interval is an error rate of 12.3%.
- Another model is clearly worse only if the **lower** end of *its* interval is above 12.3%.
- That happens from 28 errors on: $28/156 = 17.9\%$.

So a model with 11 errors and a model with 27 errors count as equally good. I recalculated this. It agrees with Table 4 of the paper (7.1% and 17.9%).
:::

::: {.warn}
**Reading "not distinguishable" as "equal".** By this rule, 93% and 83% on 156 images count as equal. An ordinary test does find this difference (Fisher p = 0.009; McNemar at most 0.014, my calculation). So it is a statement about a cautious rule and a small test set, not about the models. With 10,000 images, many of these models would separate.
:::

:::: {.check}
::: {.q}
The tuned model is not better than its 49 siblings. What does this say about hyperparameter search?

Not that the search is useless: all 50 models use the learning rate that it found. But the tuned *run* is an ordinary draw. Reporting only this one run hides how much of the result is luck.
:::
::::

## Finding 2: some patients get a coin toss {#f2}

**What they did.** For each image, they count how the 50 models vote, and turn the votes into one number between 0 and 1: the **adjusted pairwise prediction agreement (APPA)**. It starts from a simple question: if I draw two of the models at random, how likely do they agree?

$$\text{PPA}(x)=\frac{\sum_{c} n_c\,(n_c-1)}{M(M-1)} \qquad\qquad \text{APPA}(x)=\frac{\text{PPA}(x)-\text{PPA}_{\min}}{1-\text{PPA}_{\min}}$$

| Symbol | Meaning |
|:--|:--------|
| $x$ | one image |
| $M$ | the number of models |
| $n_c$ | how many models vote for class $c$ |
| $\text{PPA}_{\min}$ | the lowest agreement possible, when the votes are spread as evenly as they can be |

::: {.worked title="five models, two classes"}
Four models say "benign", one says "malignant": $n = (4, 1)$, $M=5$.

- Pairs that agree: $4\cdot3 + 1\cdot0 =$ [12]{.n1}, out of $5\cdot4 =$ [20]{.n2} ordered pairs. PPA $=$ [12]{.n1}$/$[20]{.n2} $= 0.6$.
- Most even split of five votes: 3 and 2. Then $3\cdot2+2\cdot1 = 8$, so $\text{PPA}_{\min} = 8/$[20]{.n2} $= 0.4$.
- APPA $= (0.6-0.4)/(1-0.4) = 0.33$.

One dissenting voice in five brings the score from 1 down to 0.33. With 50 models and one dissenter it is 0.92. The same colour marks the same number.
:::

**What they found.** In every dataset there are images with APPA below 1, so at least one model dissents. The share goes from **1.2%** (Blood Cell, ConvNeXt) to **50%** (Breast Ultrasound, EfficientNetB2). The disagreement is not spread evenly. It sits on certain images. Images that most models get right are also stable.

And there is the dangerous corner: images with high agreement and low accuracy. All models share the same wrong idea.

::: {.take}
"50% of the samples are affected" sounds terrible. But one dissenter among 50 is enough to count an image as unstable. The better number for daily life is how often **two random models** disagree. Table 6 allows the calculation: for the same case, two models give the same answer for 89.4% of the images. So with another random seed, about one in ten images would have received a different answer. That is bad enough, and easier to defend than 50%.
:::

:::: {.check}
::: {.q}
All 50 models agree on an image. What do you know, and what don't you know?

You know that the answer doesn't depend on the random start. You don't know that it is right.
:::

::: {.q}
Ten models, two classes, votes 5 and 5. What is the APPA?

0. This is the most even split possible, so the agreement equals its minimum.
:::
::::

## Finding 3: accuracy helps, size alone doesn't {#f3}

**What they did.** They compare a small network (EfficientNetB0, 5.3 million weights) with a larger one (B4, 19.5 million), 50 models each.

| Dataset | Accuracy small | Accuracy large | Change in fully stable images |
|:---|:--:|:--:|:--:|
| Blood Cell | 99.0% | 99.1% | -0.6 |
| Abdominal CT | 95.2% | 95.9% | -0.6 |
| OCT Scan | 86.7% | 91.1% | +9.9 |
| X-ray | 83.0% | 82.8% | +0.1 |
| Breast Ultrasound | 84.7% | 89.1% | +12.8 |

*From Table 1. The last column is the change in percentage points of images on which all 50 models agree.*

**What they found.** Where the larger network is clearly more accurate, more images become stable. Where it isn't, little changes in total. But underneath, **different people are affected**: for OCT, 14.3% of the images change between "all agree" and "not all agree". A new version of a model that is better on average can make a formerly reliable answer unreliable for somebody.

::: {.key}
There is a simple reason. Errors are the room in which models can disagree. If everybody is right, everybody agrees. So the first way to reduce arbitrary answers is a better model or better data.
:::

## Finding 4: several models, and the right to stay silent {#f4}

**What they did.** They group models into ensembles of 2, 5 or 10. The ensemble answers only if **all** members agree. Otherwise the case goes to a human.

**What they found.** Among the answered cases, two ensembles agree with each other more often than two single models do. The answered cases are also more often correct. On the X-ray data, many wrong answers remain, because the members share them.

| Dataset (ConvNeXt) | Two single models agree | Two ensembles of 10 agree, where both answer |
|:----|:--:|:--:|
| Blood Cell | 99.63% | 99.70% |
| Abdominal CT | 96.35% | 97.65% |
| OCT Scan | 95.93% | 97.42% |
| X-ray | 97.05% | 98.25% |
| Breast Ultrasound | 92.86% | 93.73% |

*From Table 6. For two of the four network types, agreement on Breast Ultrasound got lower with ensembles: 89.99% to 87.85% and 89.40% to 86.97%.*

Now play with it. In the demo, each square is a patient. Some are easy, some are hard, and some look like the opposite of what they are.

::: {.demo #vote title="an ensemble that may stay silent"}
:::

:::: {.check}
::: {.q}
Which kind of error can an ensemble of this type never find?

Errors that all members make together. The ensemble is silent only when the members disagree.
:::

::: {.q}
You use ten models instead of two. What happens to the number of answered cases, and why?

It falls. All ten must agree, and with more voices a dissenter becomes more likely.
:::
::::

## What came after {#after}

The paper is a preprint. On 24 December 2026, OpenAlex lists two papers that cite it, so there is no real follow-up yet. The topic itself is moving quickly:

| Paper | Year | What it adds |
|:-----|:--:|:------|
| Hsu and colleagues, RashomonGB [@hsu2024] | 2024 | The same question for gradient boosting, the standard for tables, so close to clinical records |
| Behzad and colleagues [@behzad2025] | 2025 | Tests methods that bring disagreeing models to one answer instead of staying silent |
| Haghighat, Anahideh and Rudin [@haghighat2026] | 2026 | Three ways to reduce the disagreement inside a Rashomon set, for example by correcting outliers |
| Adu Bonsu [@bonsu2026] | 2026 | A statistical test of whether certain patient groups suffer more from disagreement, on intensive care data |

An important parallel line comes from medical statistics: Riley and colleagues call the same effect "the multiverse of madness" and use bootstrap samples to show how unstable individual risks are [@riley2023].

::: {.take}
Is it still current? Yes. The missing piece in all of these is the bedside: nobody has shown how a doctor should be told "another equally good model says the opposite", and what they do then.
:::

## My critique {#critique}

**What is good.** One factor is varied and everything else is fixed, so the cause is clear. 1,500 models are a serious effort. The authors show the exceptions in their tables. The question matters and is explained well.

**Code and data.** Four datasets are free through MedMNIST, the fifth (CheXpert) after registration. The code is promised "upon acceptance", so it wasn't available in this version.

| No. | Problem | Evidence | How sure |
|:-:|:------------|:-------|:--:|
| 1 | "Can't be told apart" rests on a cautious rule. The authors say so themselves and add a paired test (McNemar), the natural choice, because both models see the same images. There, between 12% and 98% of the models are indistinguishable from the best one on the test set, depending on dataset and network (median 48%). The abstract doesn't mention this. | Section 5.3, Table 5 | High |
| 2 | The other direction is not fair either. The comparison uses the *best of 50* on the same data, which is partly the luckiest, and there is no correction for 49 comparisons. The truth lies between the two tests. | Section 5.3 | High |
| 3 | No simple baseline for finding 4. One model that stays silent below a confidence threshold also trades coverage for accuracy. At equal coverage, is the ensemble better? The paper doesn't say. | Section 2.4 | High |
| 4 | The gain in stability is measured only on cases that both ensembles answer. These are the easy ones, so some gain comes from the selection. As a share of **all** images, the stable part shrinks with the size of the ensemble. | Figure 5 (dark purple bars), Table 6 | High |
| 5 | Two datasets are small for this question: 156 test images for breast ultrasound, where the most dramatic numbers come from. | Table 2 | High |
| 6 | A small slip: the text says high accuracy comes with high agreement, the caption of Figure 3 says "lower APPA". | Figure 3 | High |

::: {.take}
Problem 3 would be my first question to the authors. It is also a small study: the data are free, the models are standard, and "same coverage, which method is more accurate and more stable?" has a clear answer either way.
:::

## Ideas you can take from here {#ideas}

- **For benchmarks:** if 50 copies of one network differ by up to 16 points on a small test set, then a ranking of different methods with one run each is mostly noise. Any comparison on small medical data should report the spread over seeds.
- **For explanations:** if two equally good models disagree, their explanations will too. And even when they agree on the answer, the reasons may differ. An explanation of *one* model is then an explanation of one draw.
- **For language models:** the seed corresponds to the wording of the question, the order of the options, or the version of the model. The APPA score works there without changes.
- **For fairness:** who are the patients with low agreement? If they come more often from one group, that group gets more arbitrary medicine. The paper doesn't look at this.

## Check yourself {#quiz}

:::: {.check}
::: {.q}
Explain the main finding to a doctor in two sentences.

For example: "If we had pressed the start button again, we would have got an equally good program that gives some of your patients a different result. We can find most of these patients by asking several programs, and those cases should go to you."
:::

::: {.q}
A company says: "We solved it. We always use the model with the best validation score." What do you answer?

The validation score is itself partly luck, and it predicts the test result badly within such a set. The choice is still arbitrary for the patients on whom the models disagree. It is only hidden now.
:::

::: {.q}
Why do the two statistical tests in the paper lead to such different pictures?

The interval rule compares two totals and ignores that both models saw the same images. It is cautious. McNemar's test looks only at the images on which the two models differ, so it finds smaller differences.
:::

::: {.q}
Design the missing baseline for finding 4 in three sentences.

Take one model and sort the test images by its confidence. Let it answer only the most confident ones, with exactly the same share of answers as the ensemble. Compare accuracy among the answered cases, and agreement between two such single models, over many random pairs.
:::
::::

## Glossary {#glossary}

| Term | Meaning |
|:----|:----------|
| Rashomon set | All models that explain the data about equally well |
| Predictive multiplicity | Equally good models give different answers for one person |
| APPA | Agreement of the models on one image, from 0 (as split as possible) to 1 (all agree) |
| Clopper-Pearson interval | Exact confidence interval for a proportion, a little wider than needed |
| McNemar's test | Paired test that uses only the cases on which two classifiers differ |
| Coverage | Share of cases that get an automatic answer |
| Abstention | The system passes a case on instead of answering |
| Generalization disagreement equality | For well-calibrated ensembles, the disagreement of two models is about equal to their error rate |

## How to read the original {#reading}

1. Read the abstract and look at Figure 1 (5 minutes).
2. Section 2.1 with Figure 2. Then go directly to Table 5 on page 17 and compare. This is where you learn most.
3. Section 2.2 with Figure 3. Ignore the caption's "lower APPA".
4. Section 2.4 with Figure 5. Look at the dark bars and at what happens to them from left to right.
5. The discussion raises the legal question: can a patient consent to a decision that depends on a random number?
6. Skip Section 5.2 and the appendix on the first reading.

The free version is on [arXiv](https://arxiv.org/abs/2507.19408). This page was written from version 2 (25 pages), read in full, on 24 December 2026. Every number is listed with its place in `src/papers/facts/P7.md`.
