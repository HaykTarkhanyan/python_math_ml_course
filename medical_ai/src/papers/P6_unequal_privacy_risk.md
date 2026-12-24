---
title: "Safe on average, exposed as a person"
kicker: "PAPER P6"
minutes: 50
summary: "Knolle et al., Disparate privacy risks from medical AI (Nature, June 2026). A trained model can betray who was in its training data. On average the attack looks harmless. For some patients it is almost always right."
chips: ["6 pages plus methods", "open access", "read with Lesson 11", "fast track"]
---

## The paper in one minute {#tldr}

**The question.** A hospital trains a model on its patients and puts it online. Can a stranger find out from the model's answers whether *you* were in the training data? Earlier studies asked how often this works on average. This paper asks how often it works **for each single patient**.

**The answers** [@knolle2026]:

1. **The average hides the victims.** On average the attack is often hardly better than guessing. For a few patients in some of the datasets, it is close to certain.
2. **Larger models betray more people.** In one dataset of skin images, the share of highly exposed images rose from none with the smallest model to one in ten with the largest one, which was also pretrained on photos and saw larger images.
3. **Small groups carry more of the risk.** Patients who are rare in the data, by disease, origin, insurance or type of image, appear more often among the most exposed.
4. **Protection exists.** Training with differential privacy lowers the risk for everybody. It costs some accuracy.

::: {.take}
The best example I know of a simple statistical idea that changes a field: *don't report the mean of a risk, look at the tail.* The paper has no new attack and no new network. It asks an old question at the right level. Two limits: the exposure is measured for an attacker who already owns your scan, and "near-perfect" is true for some of the datasets, not for all.
:::

## Background you need first {#background}

**Membership inference attack (MIA).** The attacker has a record, for example your chest X-ray, and access to a model. They want to know: *was this record used for training?* They send the record to the model and look at how confident the answer is. Models are often a little more confident about examples they have seen in training.

**Why is membership a secret at all?** If the model was trained on the general population, it hardly is. But think of a model that predicts whether a cancer therapy will work. Everybody in its training data has cancer. Knowing that you were in there means knowing your diagnosis.

**How the attacker decides.** One confidence value alone says little: some images are easy for every model. So a good attacker compares two situations: how confident are models that *have* seen this image, and how confident are models that *haven't*? For this, they train or download **reference models**. It is a classical hypothesis test with two bell curves.

**How the success is measured.** By an AUC, as in Lesson 2. Here the question is: how often is a model that knows you more confident about you than a model that doesn't? 0.5 means guessing, 1.0 means always right.

:::: {.check}
::: {.q}
The attacker doesn't get your scan out of the model. They must have it already. So what do they learn?

That you belong to the group on which the model was trained. If this group is defined by a disease, they learn your diagnosis. They link a scan they have with a fact they didn't have.
:::

::: {.q}
Names are removed before training. Does this stop the attack?

No. The attack doesn't use the name. It uses how the model reacts to the image itself.
:::
::::

## The trick: 200 models and one question per patient {#method}

**What they did.** For each dataset, they trained 200 models. Each one saw a random half of the patients. So for every single image there are about 100 models that know it and 100 that don't. Now you can draw the two bell curves **for this one image** and see how far apart they are.

$$\text{AUC}(x) = \Phi\!\left(\frac{\mu_{\text{in}}-\mu_{\text{out}}}{\sqrt{\sigma_{\text{in}}^2+\sigma_{\text{out}}^2}}\right)$$

| Symbol | Meaning |
|:--|:--------|
| $\mu_{\text{in}},\sigma_{\text{in}}$ | average and spread of the confidence of models that were trained **with** image $x$ |
| $\mu_{\text{out}},\sigma_{\text{out}}$ | the same for models trained **without** it |
| $\Phi$ | the normal distribution function, turns a distance into a probability |

::: {.worked title="two patients"}
The confidence is on the logit scale. The numbers are invented.

- **A typical patient.** With: average 2.1, without: 2.0, spread 0.5 both times. Distance $0.1/\sqrt{0.25+0.25} = 0.14$, AUC $=\Phi(0.14)=$ [0.56]{.n1}. The model doesn't care whether it knew this person. Others look similar, so it can predict them anyway.
- **An unusual patient.** With: average 3.0 and spread 0.8, without: 0.5 and 0.9. Distance $2.5/\sqrt{0.64+0.81}=2.08$, AUC $=$ [0.98]{.n2}. Nobody else looks like this. The only way to get this case right is to have seen it. The model has learned it by heart.

Now mix 99% of the first kind with 1% of the second. The average is $0.99\cdot$[0.56]{.n1}$+0.01\cdot$[0.98]{.n2}$=0.56$. **One patient in a hundred is completely exposed, and the average doesn't move.**
:::

A patient often has several images. If one of them gives them away, the person is given away. So the paper takes the **maximum** over all images of a person.

::: {.demo #tail title="what the average doesn't show"}
:::

:::: {.check}
::: {.q}
Why did they put all images of one patient together either into the training half or outside?

Otherwise a model "without" your image could still know another image of you, taken a week later. It would recognise you anyway, and the difference between the two curves would shrink. The authors tried it and saw that the risk is then underestimated.
:::

::: {.q}
Why is an unusual patient more exposed?

For a common case, the model can learn the rule from the others. For a rare case there is no rule to learn from others, so the only way to get it right is to memorise it. Memorising leaves a trace.
:::
::::

## Finding 1: the average hides the victims {#f1}

**What they found.** Measured the usual way, over all records together, the attack has an AUC between 0.51 and 0.68, depending on the dataset. For most datasets that is close to guessing. Per patient, the picture is different.

![Panels b and c of Figure 2. Right: the usual view. The curves lie near the dashed line of pure guessing. Left: the new view of the same attacks. Each curve shows which share of the patients has at least this AUC. The scale is logarithmic: 10 to the power of -3 means one in a thousand. The curves that reach far to the right belong to datasets in which some patients are almost completely exposed.](img/P6_fig2bc.jpg)

The dataset with the highest exposure is PTB-XL, a collection of ECGs: about 6 in 100 patients are above 0.9 (read from the figure). For mammograms (EMBED, orange) it is about 2 in 1,000. In chest X-rays (CheXpert, dark blue), almost nobody reaches 0.8 with the small model.

They also show a **realistic attack** on two public chest X-ray models that anybody can download. With only one freely available reference model, and no graphics card, the attack reaches an AUC of 0.61 and 0.65.

::: {.take}
"Near-perfect success for individual patients" in the abstract is right, but with the small models it applies to two of the seven datasets, the ECGs and the mammograms. In the other five, the highest values lie between about 0.75 and 0.94 (read from the figure). When you quote this paper, name the dataset.
:::

## Finding 2: larger models remember more people {#f2}

**What they did.** Two datasets, models from 1.5 to 303 million weights.

| Model on skin images (Fitzpatrick 17k) | Weights | Share of images with AUC of at least 0.95 |
|:-----|:--:|:--:|
| WRN-28-2 | 1.5 million | 0 |
| WRN-40-4 | 9 million | 1 in 10,000 |
| ViT-B/16, image size 64 | 86 million | 1 in 1,000 |
| ViT-B/16, image size 128 | 86 million | **1 in 10** |

Read the last two rows with care. Both models have the *same* number of weights, only the images got larger, and the last one was pretrained on more than 14 million photos. So size isn't the only thing that changes.

The last model is also the best one at the task. That is the uncomfortable part. A theory by Feldman explains it: medical data have a **long tail** of rare cases. To get rare cases right, a model has to remember single examples. So for rare diseases, accuracy and privacy pull in opposite directions.

:::: {.check}
::: {.q}
Two models have the same accuracy. One has 1.5, the other 86 million weights. Which one do you put online, and why?

The small one. The additional capacity brings no benefit here and can expose more people. The authors recommend asking whether an improvement is worth it.
:::
::::

## Finding 3: small groups are more exposed {#f3}

**What they did.** They take the 1% most exposed records and compare: which groups are more frequent there than in the whole dataset?

| Dataset | Group | More frequent among the most exposed by |
|:---|:-----|:--:|
| Emergency department records | Black patients | 31% |
| Emergency department records | Patients with Medicaid, the insurance for people with low income | 126% |
| Emergency department records | Patients with cancer (not significant, p = 0.61) | 18% |
| Mammograms | Benign finding (BI-RADS 2) | 60% |
| Mammograms | Suspicious finding (BI-RADS 4) | 1,179% |
| Mammograms | Extremely dense breasts | 755% |

The mammogram row is remarkable. The model was trained only to estimate the **density** of the breast. Nobody told it about tumours. Still, women with a suspicious finding are almost thirteen times as frequent among the exposed. Their images are unusual, and that is enough.

Where does it come from? Mostly from the size of the group. Groups with less than a fifth of the data have the large positive deviations. Majority groups are often *less* exposed than expected.

::: {.key}
The same people who are rare in the data often get the worse diagnosis (Lesson 9) **and** carry the larger privacy risk. And they are asked to donate their data so that the model gets better for them.
:::

## Finding 4: what protection costs {#f4}

**Differential privacy (DP)** adds noise during the training, so that no single person can influence the model much. The budget $\varepsilon$ says how much influence is left. Small means strict. Lesson 11 explains it.

Approximate values, read from Figure 2d and 2e by eye:

| Budget | ECG: diagnostic AUC | Mammograms: diagnostic AUC |
|:--|:--:|:--:|
| No protection | about 0.91 | about 0.94 |
| $\varepsilon=100$ | about 0.90 | about 0.935 |
| $\varepsilon=10$ | about 0.87 | about 0.93 |
| $\varepsilon=1$ | about 0.80 | about 0.925 |

With protection, the long tail of exposed patients disappears step by step. For mammograms, a large dataset, the price is small. For ECGs it is high when the budget is strict. The settings were tuned only for $\varepsilon=100$, so the authors expect that the real price can be lower.

One detail matters in practice. The usual guarantee protects **one record**. A patient with twenty images is protected less than promised. With the strictest budget, some patients were above the guaranteed limit. This is no contradiction: the promise was made for images, not for people. It has to be made for the person.

:::: {.check}
::: {.q}
A company says: "Our model is differentially private with $\varepsilon=1$." Which question do you ask first?

"Per record or per patient?" With many images per person, that is a large difference.
:::
::::

## What came after {#after}

On 24 December 2026, OpenAlex lists 24 works that cite the paper, six months after publication. The most relevant for you:

| Paper | What it adds |
|:-----|:--------|
| Knolle and colleagues, Memorisation bias in medical AI [@knolle2026bias] | **The sequel.** What if a patient comes back whose old scans were in the training data? The model is biased towards the old state. If the patient has a *new* disease, it is found less often than by a model that doesn't know them. |
| Zhang and Ghassemi, commentary in *Nature* [@zhang2026] | Puts the result into context, by two leading researchers on fairness |
| Askari and Golnari [@askari2026] | On chest X-ray foundation models: knowing a patient's demographics and exposing the patient are **not** the same problem. A small classifier on frozen features leaks less (0.69) than a longer trained larger one (0.91), with similar performance. |
| Maricato [@maricato2026] | Carries the idea over to language models: per document instead of on average. The average is close to guessing, single documents come out word for word. |

::: {.take}
The sequel may be the more important paper for medicine. Privacy attacks need an attacker. Memorisation bias needs only a patient who returns, and that is everyday life in a hospital.
:::

## My critique {#critique}

**What is good.** A clean question, seven datasets of four kinds (images of several types, ECG, tables), 200 models each, well-regularised so that overfitting is not an easy excuse. The sampling is done by patient. The limits of the attack are named.

**Code and data.** All datasets are available, some after registration. The code is public on GitHub (moritzknolle/leakoscope) and archived on Zenodo. I haven't run it. The whole study needs about 900 hours on one A100 graphics card.

| No. | Problem | Evidence | How sure |
|:-:|:------------|:-------|:--:|
| 1 | The attacker in the per-patient analysis knows a lot: the exact image, and the behaviour of 200 models of the same type trained on the same data. This is close to the worst case. With only part of the record the success falls, as the authors show. | Methods; Extended Data Fig. 3 | High |
| 2 | The maximum over many images grows by itself. With 100 against 100 models, a harmless image has a random scatter of about 0.04. The largest of 18 such values is about 0.57. This doesn't explain values near 1, but it lifts the middle of the curves for people with many images. The authors show the curves without the maximum in Extended Data Fig. 1. | My calculation. 18.5 mammograms per woman in the data. | High |
| 3 | The subgroup tests count records, and records of one person belong together. A few people with many images can fill the top 1%. The p-values are then too small. The direction may still be right. | Section on subgroups, Figure 3 | Medium |
| 4 | In the comparison of model sizes, all models used the settings that were tuned for the smallest one. Some of the additional memorising may come from bad settings and not from the size. The authors mention this as a limit of computing time. | Methods | Medium |
| 5 | The strongest number, one in ten, comes from Fitzpatrick 17k: skin images from two web atlases, without patient numbers. Each image counts as a patient. That is not a hospital. | Methods | High |
| 6 | The realistic attack compares X-rays from two hospitals. Part of the success may come from recognising the hospital and not the person. The authors say that the values are not comparable with the standard test. | Text on Figure 2a | High |

## Ideas you can take from here {#ideas}

- **Look at the tail everywhere.** Average calibration, average Dice, average agreement of models (Paper P7): for each of them you can ask, "who are the 1% for whom it is worst, and are they always the same people?"
- **One person, three risks.** Are the patients with the highest privacy risk also those with unstable predictions and with the worst diagnosis? All three can be computed from the same 200 models. I found no paper that does it.
- **Cheaper than 200 models.** Can you predict the exposure of a patient from one model, for example from how unusual the image is? This would make such audits possible for large models. The authors name it as an open problem.
- **How to say it to patients.** "The risk is 0.51 on average" is true and useless. What would an honest consent form look like?

## Check yourself {#quiz}

:::: {.check}
::: {.q}
Explain the main result to a patient in two sentences.

For example: "For most people, nobody can tell from the finished program whether their data was used. But if your case is very unusual, the program may have learned it by heart, and somebody who already has your scan could find out that you were in the study."
:::

::: {.q}
An audit reports: "Membership inference has an AUC of 0.52, so our model is safe." What do you answer?

The average says nothing about individuals. Ask for the distribution per patient: how many people have an AUC above 0.9? And who are they?
:::

::: {.q}
Would federated learning have helped, where the data stay in the hospitals?

No. The attack uses only the finished model. It doesn't matter where the training data were stored. Federated learning protects the data on their way, not the result.
:::

::: {.q}
Why does the paper use the maximum over a patient's images, and what is the statistical price?

One exposed image is enough to expose the person, so the maximum is the right quantity. The price: the maximum of many noisy values is too high on average, more so for people with many images.
:::
::::

## Glossary {#glossary}

| Term | Meaning |
|:----|:----------|
| Membership inference attack | Finding out whether a record was used for training |
| Target model, reference model | The attacked model; models of the attacker for comparison |
| LiRA, RMIA | Two current attacks based on likelihood ratios. RMIA needs only one or two reference models. |
| Empirical survival function | For each value, the share of patients who have at least this value |
| Long tail | The many rare cases that together make up a large part of the data |
| Differential privacy | Guarantee that a single person hardly changes the result |
| Privacy budget, epsilon | How much influence remains. Small is strict. |
| Pearson residual | How far a count is from what was expected, in units of its random scatter |

## How to read the original {#reading}

1. The abstract, then Figure 1. It explains the change of view in one picture (10 minutes).
2. Figure 2, b and c side by side. Same attacks, two views.
3. Section "Attack success varies by subgroup" with the mammogram example.
4. Discussion, the paragraph on the vicious circle of trust.
5. In the methods: "Quantifying record-level MIA vulnerability". One formula, and it is the one above.
6. Skip the training details of the seven datasets on the first reading.

Free to read at [Nature](https://doi.org/10.1038/s41586-026-10688-0). This page was written from the published PDF (18 pages with methods and extended data), on 24 December 2026. The supplement was not read. All numbers with their place: `src/papers/facts/P6.md`.
