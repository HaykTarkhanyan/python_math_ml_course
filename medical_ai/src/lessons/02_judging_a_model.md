---
title: "Judging a medical model"
kicker: "LESSON 2"
minutes: 90
summary: "Sensitivity, PPV, AUC, calibration, net benefit and honest uncertainty: how to tell a model that helps patients from one that only has a nice number."
fast: "Read sections 1, 2, 5 and 6, then the cheat sheet (30 min). Section 5 is the part most ML people have never seen."
---

## The alarm that missed two thirds {#case}

::: {.story title="a sepsis alarm in hundreds of hospitals"}
Sepsis is a dangerous reaction to an infection. Every hour without treatment matters, so an early warning is worth a lot. A software company sold a sepsis model that was running in hundreds of US hospitals. In 2021 a team in Michigan checked it on 38,455 hospital stays [@wong2021].

It raised an alarm for 18% of all patients, and still missed 67% of the patients who had sepsis. Of the alarms, 12% were right. The AUC was 0.63.
:::

The company had tested its model before, on its own data from three health systems, and reported AUCs between 0.76 and 0.83. No independent check existed while the alarm was already ringing in hundreds of hospitals. And even a correct AUC would not have answered the question a doctor has: *if this alarm rings, what should I do?*

This lesson gives you the tools to ask that question of any paper. You know most of the formulas already. What is probably new is **which number answers which question**, and that is what reviewers, clinicians and interviewers check.

A medical model can fail at five separate levels. The rest of the lesson takes them one by one.

| Level | The question | Typical number | Section |
|:-----|:-----------|:---------|:--:|
| Classification | At this threshold, who is called sick? | sensitivity, specificity, PPV | 2 |
| Discrimination | Do sick patients get higher scores? | AUC (ROC) | 3 |
| Calibration | Does "20% risk" mean 20 of 100? | calibration plot, slope | 4 |
| Clinical usefulness | Do decisions get better? | net benefit | 5 |
| Trust in the number | Would it hold on other patients? | confidence interval, external validation | 6 |

## Four numbers from one table {#four-numbers}

A test has two outcomes and a patient has two states, so there are four cells: true positives (TP), false positives (FP), false negatives (FN), true negatives (TN). Everything in this section is a ratio of these cells. The only thing to watch is **what you divide by**.

| Name | Formula | In words | Divides by |
|:-----|:----|:--------|:-----|
| Sensitivity (recall) | $TP/(TP+FN)$ | Of the sick, how many do we catch? | the sick |
| Specificity | $TN/(TN+FP)$ | Of the healthy, how many do we leave alone? | the healthy |
| PPV (precision) | $TP/(TP+FP)$ | If the alarm rings, how likely is disease? | the alarms |
| NPV | $TN/(TN+FN)$ | If it stays silent, how safe is that? | the silent cases |

For the same kind of patients, sensitivity and specificity are fixed by the model and its threshold. PPV and NPV also depend on **prevalence**: how common the disease is among the people you test.

::: {.worked title="rebuild the sepsis paper's table"}
The paper reports 38,455 stays, 2,552 with sepsis, 1,709 of them missed, and 6,971 alarms. That is enough to fill the whole table.

- Caught: $TP = 2552 - 1709 =$ [843]{.n1}
- False alarms: $FP = 6971 - 843 =$ [6128]{.n2}
- Healthy: $38455 - 2552 = 35903$, so $TN = 35903 - 6128 =$ [29775]{.n3}

Now the four numbers:

- Sensitivity $=$ [843]{.n1} $/\,2552 = 33\%$
- Specificity $=$ [29775]{.n3} $/\,35903 = 83\%$
- PPV $=$ [843]{.n1} $/\,($[843]{.n1} $+$ [6128]{.n2}$) = 12\%$
- NPV $=$ [29775]{.n3} $/\,($[29775]{.n3} $+\,1709) = 95\%$

These match what the authors print. Colours: red is the caught patients, blue the false alarms, orange the correctly silent cases. **Do this check with every paper you read.** It takes two minutes and finds real errors.
:::

NPV of 95% sounds good. But 93% of the stays had no sepsis, so a model that never rings would have an NPV of 93%. A number is only good or bad compared with what you get for free.

### Why a good test gives bad alarms

Take a screening test with 90% sensitivity and 91% specificity, for a disease that 1% of people have. A person tests positive. How likely is the disease?

Think in people, not in percentages. This trick is called **natural frequencies**.

::: {.worked title="1,000 people"}
- 10 are sick. The test finds 9 of them.
- 990 are healthy. The test wrongly flags 9% of them, about 89.
- So 98 people get an alarm, and 9 of them are sick: $9/98 \approx 9\%$.
:::

In 2007, Gerd Gigerenzer gave exactly these numbers to 160 gynaecologists, with four answers to choose from. 60% of them chose 81% or 90%. Only 21% chose the right answer, about one in ten [@gigerenzer2007]. The confusion is between "90% of the sick test positive" and "90% of the positives are sick". You will meet the same confusion in ML papers that report only sensitivity and specificity from a test set where half the patients are sick.

::: {.demo #ppv title="1,000 people take the test"}
:::

::: {.key}
A benchmark with 50% sick patients tells you nothing about PPV in a clinic where 2% are sick. Always ask: **what was the prevalence in the test set, and what is it where the model will be used?**
:::

There is a formula that carries this over in one step. Write odds instead of probabilities. A positive result multiplies the odds of disease by the **positive likelihood ratio**:

$$\text{odds after} = \text{odds before} \times \frac{\text{sensitivity}}{1-\text{specificity}}$$

In the example, the ratio is $0.90/0.09 = 10$. Odds before are $1{:}99$, so after the test they are $10{:}99$, which is a probability of $10/109 \approx 9\%$. Clinicians use this ratio in daily work: above 10 is a strong test, near 1 is a useless one.

:::: {.check}
::: {.q}
A model has 95% sensitivity and 95% specificity. In the test set, half of the patients are sick. What is the PPV there, and roughly what is it in a clinic where 1 in 100 is sick?

In the test set: 95% (out of 100 sick and 100 healthy, 95 true and 5 false alarms). In the clinic: out of 10,000 people, 100 are sick (95 caught) and 9,900 are healthy (495 false alarms), so $95/590 \approx 16\%$. Same model, same threshold.
:::

::: {.q}
A paper reports 98% accuracy for a disease with 2% prevalence. What is your first thought?

"Nobody is sick" also gives 98%. Accuracy is close to useless when classes are unbalanced. Ask for sensitivity, specificity and PPV at a stated threshold.
:::

::: {.q}
Why can't you compute PPV from sensitivity and specificity alone?

PPV mixes sick and healthy people in the denominator, so it needs the ratio between the two groups, which is the prevalence.
:::
::::

## Ranking patients: ROC and AUC {#auc}

A model gives a score, not a yes or no. Moving the threshold trades sensitivity against specificity. The **ROC curve** shows all these trades at once: sensitivity on the vertical axis, false positive rate (1 - specificity) on the horizontal.

The area under it, the **AUC**, has a meaning you can say in one sentence [@hanley1982]:

::: {.key}
AUC is the probability that a randomly chosen sick patient gets a higher score than a randomly chosen healthy one.
:::

::: {.worked title="AUC by counting pairs"}
Three sick patients have scores 0.9, 0.7 and 0.4. Four healthy ones have 0.8, 0.5, 0.3 and 0.2. There are $3 \times 4 = 12$ pairs.

- 0.9 beats all 4 healthy scores.
- 0.7 beats 0.5, 0.3 and 0.2: 3 wins.
- 0.4 beats 0.3 and 0.2: 2 wins.

AUC $= (4+3+2)/12 = 0.75$. A tie would count as half a win.
:::

Only the **order** of the scores enters. Divide all scores by 10 and the AUC stays the same. So AUC says nothing about whether "0.8" means 80% risk. That is the topic of section 4.

::: {.demo #roc title="move the threshold and watch three plots"}
:::

### What AUC hides

1. **It averages over thresholds nobody would use.** In screening, a false positive rate above 10% may be unacceptable. A model can win on AUC and lose in the only region that matters.
2. **It does not change with prevalence.** That is useful when you compare across hospitals, and misleading when you want to know how many false alarms there will be.
3. **It depends on who is in the test set.** If the healthy group is made of young volunteers and the sick group of very ill patients, the task is easy and the AUC is high. This is called **spectrum bias**. The hard cases, a mild disease against a similar-looking other disease, were left out.
4. **The unit matters.** In the sepsis paper the AUC per hospital stay was 0.63. Calculated for "sepsis within the next 4 hours" it was 0.76, while the PPV for that question fell below 1% [@wong2021]. Same model, same patients.

### ROC or precision-recall?

You may have learned: "for rare diseases use the precision-recall curve, because ROC looks too good" [@saito2015]. The first half of the reason is right: precision shows the false alarms that ROC hides. But the general rule "AUPRC is better under imbalance" was examined in 2024 and does not hold [@mcdermott2024]. AUPRC changes with prevalence, so you can't compare it between hospitals, and it rewards improvements for the groups where the disease is more common. A model can raise its AUPRC by getting better for one group and worse for another.

The practical answer: report AUC for ranking, then PPV and sensitivity **at the threshold you would use**. If you show a precision-recall curve, write the prevalence next to it, because that is the height of a useless model.

:::: {.check}
::: {.q}
Two models have AUC 0.90 and 0.88. Name two situations where you would choose the second one.

Any two of these: it is better at the low false positive rates you need; it is well calibrated and the first isn't; the difference is inside the uncertainty; it was validated in other hospitals; it works for a group where the first one fails.
:::

::: {.q}
You add 10,000 clearly healthy people to the test set. What happens to the AUC?

It rises, because the new pairs are easy to order. Nothing about the model has improved. This is spectrum bias produced on purpose.
:::
::::

## Honest probabilities: calibration {#calibration}

A doctor reads "risk of a heart attack within ten years: 20%" and decides about a drug. For that, 20% must mean 20%: among 100 patients with this prediction, about 20 should have the event. A model with this property is **calibrated**.

Calibration has been called the Achilles heel of predictive models [@vancalster2019], because it is reported so rarely and breaks so easily. A model trained in a specialised centre, where many patients are ill, will predict risks that are too high in a small-town practice. The ranking can stay perfect while every single number is wrong.

You check it with a **calibration plot**: group patients by predicted risk, and draw the observed frequency against the prediction. The diagonal is perfect.

::: {.demo #calib title="break the calibration without touching the AUC"}
:::

Two numbers summarise the usual ways to fail. Both come from a logistic regression of the true outcome on the model's log-odds. For the intercept, the slope is fixed at 1. The slope comes from a second fit, where it is free:

- **Intercept** (calibration-in-the-large): are predictions too high or too low on average? The target is 0.
- **Slope**: are they too extreme or too timid? The target is 1. A slope below 1 means the high risks are too high and the low risks too low. That is what overfitting looks like, and what modern neural networks tend to do.

::: {.worked title="four risk groups"}
A model splits 400 patients into four groups of 100.

| Predicted risk | Expected cases | Observed cases | Gap |
|:--:|:--:|:--:|:--:|
| 5% | 5 | 2 | 3 |
| 15% | 15 | 7 | 8 |
| 30% | 30 | 16 | 14 |
| 60% | 60 | 41 | 19 |
| Sum | [110]{.n1} | [66]{.n2} | 44 |

- Observed over expected: [66]{.n2} $/$ [110]{.n1} $= 0.60$. The model promises almost twice as much disease as there is.
- Expected calibration error (ECE), the average gap: $44/400 = 11$ percentage points.

Notice that the observed rates 2, 7, 16, 41 still rise. The **ranking** between groups is perfect. The probabilities are useless as they are.
:::

The good news: calibration is cheap to repair. A small sample from the new hospital is enough to shift the intercept, and sometimes the slope. This is called **recalibration** or model updating. The bad news: you have to know that it is needed, so you need local data with known outcomes.

::: {.warn}
ECE depends on how you cut the bins, and a model that gives everyone the average risk has an ECE of zero while being useless. Report the plot, not only the number. The **Brier score** (mean squared error of the probabilities) looks at ranking and calibration together, which makes it a fair overall score but hard to interpret alone.
:::

:::: {.check}
::: {.q}
A hospital wants to rank patients so that the ten sickest are seen first. Does calibration matter?

Hardly. Only the order is used, so AUC-type measures are what count. Calibration matters as soon as someone reads the number itself or compares it with a fixed threshold.
:::

::: {.q}
The calibration slope of your model is 0.6 on new patients. What went wrong, most likely?

Overfitting. The predictions are too extreme: patients at "90%" are really less at risk, patients at "2%" more. Multiplying the log-odds by 0.6 repairs it.
:::
::::

## Would using it help? Net benefit {#net-benefit}

Suppose a model decides who gets a biopsy, a small operation to take a tissue sample. Two errors are possible: a missed cancer, or a needless biopsy. They are not equally bad. No measure so far knows that.

**Decision curve analysis** puts it in with one number [@vickers2006]. Ask the doctor: *from which risk on would you do the biopsy?* If the answer is 10%, then this doctor accepts 9 needless biopsies to find one cancer. The **threshold probability** $p_t$ contains the exchange rate between the two errors: $p_t/(1-p_t)$, here $1/9$.

Now count true positives as gains and false positives as losses at that exchange rate:

$$\text{net benefit} = \frac{TP}{n} - \frac{FP}{n}\cdot\frac{p_t}{1-p_t}$$

| Symbol | Meaning |
|:--|:--------|
| $TP, FP$ | true and false positives when everyone with predicted risk of at least $p_t$ is treated |
| $n$ | all patients, sick or not |
| $p_t$ | the risk from which you would act; also sets the weight of a false positive |

The comparison is never "model against nothing" alone. There are always two free strategies: **treat everyone** and **treat no one** (net benefit 0). A model is useful only where it beats both.

::: {.worked title="is the biopsy model worth it?"}
1,000 patients, 100 with cancer, and the doctor acts from 10% risk. The exchange rate is $0.1/0.9 = 1/9$.

- **Model:** 80 true and 200 false positives. $0.080 - 0.200/9 = 0.058$.
- **Biopsy everyone:** 100 true and 900 false positives. $0.100 - 0.900/9 = 0$.
- **Biopsy no one:** $0$.

The model wins. Its $0.058$ means: per 1,000 patients, it is as good as finding 58 cancers with **no** needless biopsy.

Now take a more careful doctor who acts from 2% on, so the rate is $1/49$. The model at this threshold gives 97 true and 600 false positives: $0.097 - 0.600/49 = 0.085$. Biopsy everyone: $0.100 - 0.900/49 = 0.082$. The model still wins, but by almost nothing. If every missed cancer is a disaster, you barely need a model. You test everybody.
:::

::: {.demo #dca title="decision curves of two models"}
:::

Play with the calibration slider in the demo. It shows why the previous section matters: **a miscalibrated model can be worse than having no model**, even with an excellent AUC. The doctor acts on "10%", but the patients at "10%" really have 3%.

::: {.key}
AUC asks "can it rank?". Calibration asks "are the numbers true?". Net benefit asks "do decisions improve?", and it needs both of the others. A 2025 expert review of 32 measures recommends reporting AUC, a calibration plot, net benefit with a decision curve, and the distribution of the predicted risks. It advises against the F1 score [@vancalster2025].
:::

:::: {.check}
::: {.q}
At which threshold is the net benefit of "treat everyone" exactly zero?

At a threshold equal to the prevalence. With prevalence $\pi$ it is $\pi - (1-\pi)\,p_t/(1-p_t)$, which is zero for $p_t=\pi$. In the worked example both were 10%.
:::

::: {.q}
A decision curve shows that the model is best only for thresholds between 30% and 50%. Doctors in this field act at 5%. Is the model useful?

No. In the range where decisions are made, a free strategy (probably treating everyone) is at least as good. The AUC doesn't change that.
:::

::: {.q}
Why not just use the F1 score?

F1 ignores the true negatives and fixes the exchange rate between the two errors for you, without telling you what it is. A doctor's exchange rate depends on the disease and the treatment.
:::
::::

## How sure are we? {#uncertainty}

### The number of sick patients is your sample size

A test set of 50,000 images sounds large. If 20 of the patients are sick, everything you say about sensitivity rests on 20 people.

::: {.worked title="18 of 20"}
A model finds 18 of 20 cancers: sensitivity 90%. The 95% confidence interval (Wilson method) goes from **70% to 97%**. With 180 of 200, the same 90%, it goes from **85% to 93%**.

So "90% sensitivity" from 20 patients doesn't rule out that the model misses three of ten.
:::

Papers rarely tell you. Of all 221 segmentation papers at MICCAI 2023, the main conference of the field, more than half did not report any variability, and **one** gave a confidence interval. When the authors reconstructed the intervals, the typical width was three times the gap between the best and the second-best method [@christodoulou2024]. Most claims of "we beat the state of the art by 1%" are not supported by the data shown.

::: {.demo #ci title="the better model loses"}
:::

This is the same problem as in leaderboards. An analysis of biomedical image analysis challenges showed that the ranking changes with the test cases, the way scores are combined, and the experts who made the reference labels [@maierhein2018]. If you like research on benchmarks, medicine is full of it.

For the interval itself, the **bootstrap** works for almost any metric: draw patients with replacement, recompute, repeat 1,000 times, take the middle 95%. Two rules:

- **Resample patients, not images.** Five scans of one patient are not five independent observations.
- **To compare two models, bootstrap the difference on the same patients.** Both models find the same patients hard, so the difference is much more certain than two separate intervals suggest. For AUC there is a classical formula for this, the DeLong test [@delong1988].

### Splitting without cheating

::: {.warn}
**Splitting by image instead of by patient.** One patient has 30 slices. If 20 go to training and 10 to the test set, the network recognises the patient, not the disease. The same happens with several visits, both eyes, or neighbouring patches of one tissue slide.
:::

Other ways the answer leaks into the input: a drug that is given *because of* the diagnosis, a scanner used only for severe cases, a report text that contains the result, normalising with statistics of the whole dataset. In the COVID year 2020, more than 2,200 studies on chest images were found by a review. After quality checks 62 remained, and **none** was fit for clinical use [@roberts2021]. A frequent problem was where the images came from: if all COVID images come from one source and all healthy ones from another, the model learns the source. Lesson 9 returns to this.

### The ladder of validation

| Step | What is tested | What it can still hide |
|:---|:-------|:-------|
| 1. Internal split | Works on patients like the training patients | Leaks, a lucky split |
| 2. Temporal | Works on later patients in the same hospital | Everything special about this hospital |
| 3. External | Works in other hospitals, on other scanners | Whether anyone would act on it |
| 4. Silent mode | Runs live, nobody sees the output | How people react to it |
| 5. Randomised trial | Patients or workload are better off | Long-term effects, other countries |

Most papers stop at step 1. Step 5 exists: in the Swedish MASAI trial, 105,934 women were randomly assigned to AI-supported or standard reading of their mammograms. The main question was how many cancers appear *between* two screenings, because those were missed. With AI it was 1.55 per 1,000 women, without 1.76 (ratio 0.88, 95% interval 0.65 to 1.18) [@gommers2026]. That shows "not worse", not "better". An earlier analysis found 44% less reading work [@lang2023]. This is the kind of evidence that changes practice. An earlier study with a strong retrospective result [@mckinney2020] could only suggest it.

:::: {.check}
::: {.q}
A test set has 3,000 chest X-rays from 900 patients. 45 patients have the disease. What is the effective sample size for the sensitivity?

About 45, the number of sick patients. Several images of one patient add little.
:::

::: {.q}
Two models are tested on the same 200 patients. Their 95% intervals for the AUC overlap a lot. Can you conclude that there is no difference?

No. The intervals ignore that both were tested on the same patients. Bootstrap the difference on shared patients, or use the DeLong test.
:::

::: {.q}
A model was trained in Munich in 2015-2020 and tested in Munich in 2021-2022. What kind of validation is this, and what does it not show?

Temporal validation. It shows that the model survives the passing of time in one place. It does not show that it works with other scanners, other staff or other patients.
:::
::::

## Reading a results section in ten minutes {#reading}

Use this list on the next paper you open. It is a short version of what the reporting guidelines ask for. The guidelines have names you should know: **TRIPOD+AI** for prediction models [@collins2024] and **STARD** for diagnostic accuracy [@bossuyt2015].

1. **Who are the patients?** Where, when, how were they chosen, who was left out? How many are sick?
2. **What is the truth?** Who set the labels, with what information? A biopsy is stronger than one radiologist's opinion.
3. **What was split, and how?** Look for the words "patient-level".
4. **Rebuild the 2x2 table** from the reported numbers. Does it add up?
5. **Which threshold,** and was it chosen on the test set? (It should not be.)
6. **Is there an interval** on the main number? Is the gain larger than its width?
7. **Is there a calibration plot?** If risks are shown to doctors, there must be one.
8. **What is the comparison?** A weak baseline makes any method look good. Would a simple logistic regression on age and two lab values do as well?
9. **External data?** Real other hospitals, or another split of the same data?
10. **What would change for a patient?** If the paper can't say it, neither can you.

::: {.take}
Items 1, 2 and 8 find more problems than all the statistics. In my reading of this literature, a weak baseline and an unclear origin of the labels are the most common reasons why a good-looking result doesn't survive.
:::

## Where this shows up in Rückert's lab {#lab}

Evaluation is a research topic of its own in the group, not only a chapter at the end of papers. Four examples from 2025 and 2026, each asking whether a reported number means what it seems to mean:

| Work | What it asks | Connects to |
|:------|:--------|:----|
| Chevli and colleagues, "Big, Bright, or Invisible" [@chevli2026] | Which findings do 3D CT foundation models really see, when their features stay frozen? | Paper P3 |
| Wohlrapp and colleagues [@wohlrapp2026] | Does the way an image is reconstructed change the accuracy and fairness of the model that reads it later? | Lessons 6, 9 |
| Lux and colleagues [@lux2026] | How do you calibrate a network that outlines organs, where every pixel has a probability? | Lessons 4, 12 |
| Lockfisch and colleagues [@lockfisch2025] | What if several models are equally good and disagree about the same patient? | Paper P7 |

## Open research questions {#open}

::: {.research title="calibration when the output is an image"}
**Unsolved:** For one risk score, calibration is well understood. For a segmentation, neighbouring pixels are not independent, and most pixels are easy background. An average over pixels can look perfect while the border of the tumour, the only part that matters, is wrong.

**Why it is hard:** there is no agreement on the unit: pixel, border, lesion or patient.

**A first small study:** take one public segmentation dataset and three calibration measures. Show on which cases they disagree, and ask which measure predicts the error in the tumour volume, the number a doctor uses.
:::

::: {.research title="do rankings of medical models survive harmless changes?"}
**Unsolved:** Challenge rankings are known to be fragile. For newer benchmarks of medical language models and agents, much less is known about which design choice moves the ranking most: the case mix, the prompt, the scoring rule, or plain chance.

**Why it is hard:** you have to separate "the ranking changed because of the design" from "the ranking changed because the sample is small".

**A first small study:** take published per-question results of several models, vary one design choice at a time, and report how often the top model changes, with bootstrap intervals for the ranks.
:::

::: {.research title="net benefit for models that don't give a yes or no"}
**Unsolved:** Decision curves need one threshold and one action. A report generator, a segmentation model or an agent leads to many different actions with different costs.

**Why it is hard:** somebody has to say what each kind of error costs, and clinicians disagree.

**A first small study:** collect the error types of a report generator from published error analyses, ask a few clinicians to rank their harm, and test whether the order of the models changes compared with the usual text-overlap scores.
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain to a doctor, in two sentences and without the word "AUC", why the sepsis alarm was a problem.

For example: "It rang for almost one in five patients, and seven out of eight alarms were false. At the same time it stayed silent for two of three patients who really had sepsis."
:::

::: {.q}
A start-up shows you: AUC 0.94, sensitivity 92%, specificity 90%, test set of 2,000 images, half of them with disease. List the three questions you would ask first.

Good choices: How many *patients*, and were they split by patient? What is the prevalence where it will be used, and what is the PPV there (with 2% it is about 16%)? Was it tested in another hospital? Also valid: who made the labels, was the threshold chosen on the test data, is it calibrated?
:::

::: {.q}
Sort these from weakest to strongest evidence: external validation in five hospitals; AUC on a random split; randomised trial; silent run for three months.

Random split, external validation, silent run, randomised trial. The silent run tests the real data stream, which retrospective data never fully shows.
:::

::: {.q}
A model is perfectly calibrated and has an AUC of 0.5. What does it do?

It gives everyone the same number, the average risk. True on average, no help for any decision. Calibration alone is not enough.
:::
::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| Sensitivity / specificity | Share of the sick caught / share of the healthy left alone. Not changed by prevalence alone, but by the mix of patients. |
| PPV / NPV | How far to trust an alarm / a silence. Depends on prevalence. |
| Prevalence | Share of sick people among those tested. Test sets often fake it. |
| Likelihood ratio | Sensitivity / (1 - specificity). Multiplies the odds of disease. |
| AUC | Chance that a sick patient scores above a healthy one. Only ranking. |
| Spectrum bias | Test set too easy, because the doubtful cases are missing. |
| Calibration | 20% means 20 of 100. Intercept 0, slope 1. |
| Net benefit | True positives minus false positives at the doctor's own exchange rate. Compare with treat-all and treat-none. |
| Patient-level split | All data of one patient on one side of the split. Always. |
| External validation | Other hospital, other scanner, other patients. |
| TRIPOD+AI, STARD | Reporting checklists for prediction models and for diagnostic tests. |

## Go further {#further}

- **One book chapter:** Varoquaux and Colliot, *Evaluating machine learning models and their diagnostic value* [@varoquaux2023]. Free, written for ML people, covers this whole lesson with more care. Start here.
- **One warning paper:** Varoquaux and Cheplygina on the methodological failures of the field [@varoquaux2022]. Read it before you design your first study.
- **One reference:** the overview of 32 performance measures [@vancalster2025], for the day a reviewer asks why you chose yours.
- **For sample sizes:** Riley and colleagues explain how many patients you need to build a prediction model [@riley2020].
- **Practice without data:** take any 2026 paper of the lab from the overview page and go through the ten points of section 7. Write one paragraph. That is a real reviewing exercise, and good preparation for an interview.
