---
title: "Patients over time"
kicker: "LESSON 8"
minutes: 95
summary: "Health records, leaks in time, missing values that mean something, models for tables, and survival analysis from zero: how to predict what happens to a patient, and when."
fast: "Read sections 1, 3 and 6, then the cheat sheet (30 min). If survival analysis is new to you, do the Kaplan-Meier example with pen and paper."
---

## A normal result at four in the morning {#case}

::: {.story title="the clock knows more than the test"}
White blood cells rise when the body fights an infection. In 2018, a team looked at 669,452 patients of two hospitals in Boston [@agniel2018]. They asked how well a blood test predicts who is still alive three years later.

Patients with a **normal** white cell count at 4 o'clock in the morning: 85.4% were alive. Patients with an **abnormally high** count at 4 o'clock in the afternoon: 91.4%. With an abnormally low count in the afternoon: 93.0%.

This was no exception. For 118 of 174 lab tests, the timing of the test predicted survival better than its result.
:::

Nobody gets a blood test at 4 a.m. for fun. Doctors usually see only sick patients at that hour. The time of the test contains their worry, and the worry says more than the number.

This is the central fact about health records. **They don't describe the patient. They describe what the hospital did with the patient.** A model that learns from them learns both, and you can't always tell which.

You will learn how to turn such records into a prediction task without cheating (sections 2 to 4), which models are worth trying (section 5), and how to answer "how long until?" (sections 6 and 7).

## What a health record looks like as data {#record}

Forget the clean table with one row per patient. An electronic health record (EHR) is a long list of events, each with a time:

| Patient | Time | Event | Value |
|:--|:----|:------|:---|
| 17 | 3 May, 22:10 | admitted to emergency room | |
| 17 | 3 May, 22:41 | heart rate | 118 |
| 17 | 3 May, 23:05 | lactate (blood test) | 3.9 |
| 17 | 4 May, 00:20 | antibiotic given | 1 g |
| 17 | 9 May, 11:00 | discharge, code for sepsis | |

Some patients have ten events, some have many thousands. Every kind of entry has its own trap:

| Entry | Written for | The trap |
|:----|:------|:--------|
| Diagnosis codes | billing | In MIMIC-IV they are assigned **at discharge**, by trained staff who read the notes [@mimicdocs]. They are not known during the stay |
| Lab values | a doctor's question | exist only if somebody asked. Sample time and result time differ |
| Vital signs | monitoring | very often in intensive care, rarely on a normal ward |
| Drugs | treatment | "ordered" is not "taken". A drug also tells you what the doctor suspects |
| Notes | colleagues, law, memory | copied from day to day |

The last point is bigger than most people think. In one US health system with 104 million notes, **50.1% of all words** were exact copies of older text about the same patient. The share grew from 33% in 2015 to 54% in 2020 [@steinkamp2022]. A sentence like "no fever" may be five days old.

### Two datasets you will meet everywhere

| | MIMIC-IV | eICU |
|:---|:-----|:-----|
| Where | one hospital in Boston | 208 hospitals in the USA |
| When | 2008 to 2022 (version 3) | 2014 and 2015 |
| How many | 364,627 patients, 94,458 intensive care stays | 139,367 patients, 200,859 intensive care stays |
| Strength | rich and well documented, with notes and links to X-rays | many hospitals, so you can test a model in a new one |

Both are free after a short course on research ethics and a signed agreement [@johnson2023; @mimic31; @pollard2018]. The dates in MIMIC-IV are shifted by a random amount for each patient, so you can't see the year directly.

::: {.take}
A large part of the literature on intensive care models rests on one hospital in Boston. When a paper says "externally validated on eICU", read it as "in other American intensive care units". That is good, but it is not Munich.
:::

:::: {.check}
::: {.q}
A model predicts sepsis from "all data of the stay", including diagnosis codes. It reaches an AUC of 0.98. What happened?

The codes were written at discharge, after the sepsis was known. One of them says "sepsis". The model reads the answer.
:::

::: {.q}
Why is "number of lab tests in the last 24 hours" often a strong feature? Is it safe to use?

It measures how worried the staff is. It is no leak if the tests happened before the prediction time. But it depends on habits. In a hospital that tests everybody every morning, the same number means nothing.
:::
::::

## The prediction time, and the leaks it prevents {#time}

A prediction task on records is defined by a line in time. Everything left of the line may be used. Everything right of it is the future.

| Term | Meaning | Example |
|:----|:-------|:-------|
| Prediction time | the moment when the model speaks | 24 hours after admission to intensive care |
| Observation window | the past that it may use | these 24 hours |
| Prediction window | the future it is asked about | death before leaving the hospital |

It sounds trivial, but many good results die here.

The sepsis alarm of Lesson 2 is an example. A later study at the same university asked what this model knows **before** the doctors know it [@kamran2024]. In 77,582 hospital stays its AUC was 0.62 when all predictions before the formal sepsis time counted. Then the authors removed the predictions made after doctors had already acted, for example with antibiotics or a blood culture. The AUC fell to **0.47**, no better than a coin.

::: {.demo #leak title="move the prediction time across a leak"}
:::

### Six ways to look into the future

1. **Codes of the same stay.** See above.
2. **Actions that follow from the diagnosis.** Antibiotics, a transfer to intensive care, a call to the heart specialist.
3. **Sample time instead of result time.** Blood taken at 6:00 has a result at 7:30. At 6:30 nobody knows it.
4. **Filling gaps from the right.** A straight line between the values at 8:00 and 16:00 uses the 16:00 value at noon. Carry the last value forward instead.
5. **Choosing patients by their future.** "Stays of at least 48 hours" sounds harmless. But at hour 2 nobody knows who will stay that long, and the patients who died on day one are gone.
6. **A clock that starts at the event.** Many papers predict "six hours before the event" for the sick and at a random time for the others. In real life nobody can say when "six hours before" is. In a careful comparison on intensive care data, models trained with such a clock had an AUC of 0.83 for death under realistic testing, against 0.88 for models trained with a fixed clock [@sherman2018].

::: {.key}
For every input, ask: **at the prediction time, in a real hospital, was this already in the computer?** And for every patient: would I have known then that this patient belongs in my study?
:::

:::: {.check}
::: {.q}
You predict kidney failure "at any time in the stay", with one prediction per stay at the moment of discharge. What is wrong?

At discharge the kidney failure has already happened or not, and it has been treated. The prediction comes too late to help, and the inputs contain the consequences. Predict at fixed times, for example every morning, for the next 48 hours.
:::

::: {.q}
A team fills missing blood pressure values with the patient's average over the whole stay. Is this a leak?

Yes. The average contains values from after the prediction time. If the patient gets worse later, the early gaps are filled with bad values. Use only the past, or an average over the training patients.
:::
::::

## Missing values that mean something {#missing}

In a health record most values are missing. The question is always **why**. Statistics has three names for it [@rubin1976]. The names are bad, the idea is simple.

| Name | In plain words | Example | Average of what you see |
|:---|:-------|:-------|:----|
| MCAR, missing completely at random | pure bad luck | the tube fell on the floor | correct |
| MAR, missing at random | depends on things you **have** recorded | older patients are tested more, and you know the age | wrong, but can be corrected with these things |
| MNAR, missing not at random | depends on the missing value itself, or on something you didn't record | tested because the patient looked bad | wrong, and the data alone can't tell you by how much |

Health records are mostly of the third kind. That is what the case at the start showed.

::: {.worked title="100 patients and one blood test"}
20 patients are ill and have a lactate of 4. The other 80 are fine and have 1. The true average is $(20\cdot4 + 80\cdot1)/100 =$ [1.60]{.n1}.

Doctors test 15 of the ill and 10 of the healthy ones.

- Average of the 25 results: $(15\cdot4 + 10\cdot1)/25 =$ [2.80]{.n2}, far too high.
- Fill the 75 gaps with this average: still [2.80]{.n2}. Filling changed nothing, it only hides the gaps.
- Fill the gaps with a normal value of 1: $(60 + 10 + 75)/100 =$ [1.45]{.n3}. Closer to [1.60]{.n1}, because here a missing test really means "nobody was worried".

Now look at the gaps themselves. Of the tested patients, $15/25 = 60\%$ are ill. Of the untested, $5/75 = 7\%$. **"Was tested" is a strong predictor on its own.** Colours: red is the truth, blue the average of what you see, orange the repair.
:::

::: {.demo #worry title="a test that is done only when somebody is worried"}
:::

### What to do about it

The right answer depends on what you want [@sperrin2020]:

| Your goal | A reasonable way | Why |
|:-----|:--------|:-------|
| Predict | Fill with a simple value **and** add a yes/no column "was measured", or use a model that accepts gaps | The gap is information. Boosted trees like XGBoost learn at every split where the gaps should go [@chen2016] |
| Estimate an effect or an average | Multiple imputation: fill the gaps several times with plausible values, and carry the uncertainty along [@sterne2009] | A single filled value pretends to be a real measurement. The method needs MAR, so argue why it holds |

There is a price for using the gaps. The column "was measured" works because of the habits of this hospital. If the model tells doctors that a certain test matters, they will order it for everybody, and the column loses its meaning. This has been called "the curse of knowing" [@groenwold2020].

::: {.warn}
**Filling before splitting.** If you compute the averages for the gaps on all patients, the test patients leak into the training. Compute everything on the training patients. And the way you fill gaps in the study must be possible in the hospital, for one patient, at the prediction time.
:::

:::: {.check}
::: {.q}
Blood pressure is missing more often for patients in a coma, because the staff uses another device there. The record contains the level of consciousness. Which type of missingness is it?

MAR, if the gaps depend only on the recorded level of consciousness. A model that uses this level can correct for it. If they also depend on how bad the pressure is, it is MNAR.
:::

::: {.q}
A model with "was measured" columns wins in your hospital by 0.03 AUC and loses in another one. Explain it to a colleague.

It learned who gets tested here. The other hospital tests by different rules, so the columns mean something else there. Check how often each test is ordered in both places.
:::
::::

## Models for records: the simple ones are hard to beat {#models}

There are two basic ways to feed a list of events to a model.

- **Summarise, then use a table model.** For every patient and variable take the last value, the minimum, the maximum, the trend and the number of measurements. Then use logistic regression or gradient-boosted trees.
- **Read the sequence.** Recurrent networks or transformers read the events in order. The irregular times go in as extra inputs. The classic example, GRU-D, gives the network two more numbers for every variable: is it measured now, and how long ago was it measured [@che2018].

The second way sounds much better. Here are the results of two large and careful benchmarks (AUC in %):

| Task, data | Logistic regression | Boosted trees | Best network |
|:-------|:--:|:--:|:--:|
| Death, predicted once after 24 h, MIMIC-IV [@vandewater2023] | 86.1 | 87.7 | 87.6 |
| Death, predicted once after 24 h, HiRID [@yeche2021] | 89.0 | 90.5 | 90.8 |
| Circulation failure, every 5 min, HiRID [@yeche2021] | 87.6 | 91.2 | 90.7 |
| Kidney injury, every hour, MIMIC-IV [@vandewater2023] | 77.1 | 83.8 | 90.7 |
| Sepsis, every hour, MIMIC-IV [@vandewater2023] | 77.1 | 77.5 | 83.6 |

(HiRID is an intensive care dataset from Bern in Switzerland.) Two things are true at once. For one prediction per patient, trees are as good as any network. For some hourly tasks the networks win clearly. The authors of the first benchmark add a warning: the choice of dataset, patients and preprocessing often changed the result more than the kind of model.

Outside intensive care the picture is similar. A review compared machine learning with logistic regression in 71 clinical studies. In the comparisons with a low risk of bias, the average difference was **zero**. In those with a high risk of bias, machine learning won clearly [@christodoulou2019]. In a 2024 study of three diseases in eleven databases, simple methods were generally better than deep learning, above all in new databases [@john2024].

### In-context learning for tables

Since 2025 there is a new serious candidate. **TabPFN** is a transformer that takes a whole training table as its input, together with the new patient, and returns a prediction. Nothing is trained on your data. It is like giving examples to a language model in the prompt.

How can this work? The network was trained once, on millions of **artificial** tables from a random generator. For each one it had to predict hidden labels from the other rows. So it learned to learn from tables. In statistical words, it approximates the Bayesian prediction for you, and the generator is the prior. This family is called **prior-fitted networks**.

On tables with up to 10,000 rows, the Nature paper reports better results in 2.8 seconds than strong methods that were tuned for 4 hours [@hollmann2025]. The report on version 3, from May 2026, claims good results with up to a million rows [@grinsztajn2026].

The first careful tests for clinical use exist. In a simulation where the true risk of every patient was known, three such models were **not** generally better calibrated than a carefully corrected logistic regression. On real data, no model stayed calibrated when the disease rate changed between two groups of patients. A recalibration with 500 local patients repaired most of it [@ebrahim2026]. You know this from Lesson 2.

The same idea exists for whole records. A model pretrained on 2.6 million patients of one US hospital system beat simple count features when only a few labelled patients were available, up to 64 per class. With all labels, the trees on count features were better at predicting new diagnoses [@wornow2023]. It is the label-efficiency curve of Lesson 7 again.

### Models that write the future

If a language model can continue a text, can it continue a patient? **Delphi-2M** learned the order of diseases in 400,000 people from the UK Biobank and was tested on 1.9 million people in Denmark. It predicts more than 1,000 diseases at once, and it can write possible futures. In the UK data, its average AUC was 0.76 for the next event and 0.70 ten years ahead. In Denmark, without retraining, it was 0.67. But for diabetes, one blood value, the HbA1c, was better than the whole model [@shmatko2025].

Reading futures from such models is tricky. A 2026 study counted how many generated patient histories were invalid, for example cut off or impossible to read. It was between 19% and 62%, depending on task and model. What you do with the invalid ones changed the AUC by up to 0.26, and dropping them can silently remove the patients at high risk [@ellershaw2026].

::: {.key}
Before you believe a complex model on health records, look for three baselines in the paper: logistic regression with a few well-chosen variables, boosted trees on simple summaries, and a single strong lab value.
:::

:::: {.check}
::: {.q}
A paper shows that its transformer beats boosted trees by 0.02 AUC. The trees received only the last value of each variable. What do you ask?

The trees should also get the minimum, maximum, trend, counts and "was measured". Otherwise the comparison is between inputs, not between models. Also ask for an interval for the difference.
:::

::: {.q}
TabPFN was never trained on medical data. Why can it still be good for a table with 300 patients?

With 300 rows, the main problem is to avoid overfitting. The network learned from millions of artificial tables which patterns are plausible for small data. It brings a strong general prior, not medical knowledge.
:::
::::

## How long until? Survival analysis from zero {#survival}

Many medical questions ask not only "will it happen?" but "when?": death, a relapse of cancer, a new heart attack. The name **survival analysis** is used for all of them.

Here is the problem. A study runs for five years. Some patients die. Some are still alive at the end. Some move to another city after two years. For the last two groups you know only: "at least this long". Such a time is called **censored**.

You can't treat this as normal classification with the label "dead within 5 years". For the patient who moved away after 2 years, nobody knows this label. Two quick repairs are popular, and both are wrong:

- **Drop the censored patients.** Everybody who lived long enough to leave is removed. Survival looks too bad.
- **Count them as alive.** But some of them died later, unseen. Survival looks too good.

### Kaplan-Meier by hand

The solution is from 1958 [@kaplan1958]. **Use every patient for exactly as long as you see them.** At each death, ask: of those still being watched, which share survived this moment? Then multiply the shares.

::: {.worked title="six patients"}
| Patient | A | B | C | D | E | F |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Month | 2 | 4 | 6 | 8 | 10 | 12 |
| What happened | died | moved away | died | died | moved away | alive at the end |

- **Month 2:** 6 are watched, 1 dies. Share: $5/6$. Survival so far: [83%]{.n1}.
- **Month 4:** B leaves. Nobody died, so the curve doesn't move. But from now on only 4 are watched.
- **Month 6:** 4 are watched, 1 dies. [83%]{.n1} $\times\, 3/4 =$ [62.5%]{.n2}.
- **Month 8:** 3 are watched, 1 dies. [62.5%]{.n2} $\times\, 2/3 =$ [42%]{.n3}.
- Months 10 and 12: no death. The curve stays at [42%]{.n3}.

And the wrong ways? Drop B, E and F, and all remaining patients are dead at month 8: survival **0%**. Count them as alive for ever: $3/6 =$ **50%**. Kaplan-Meier lies between the two. Each colour marks one value of the curve.
:::

::: {.demo #km title="build a Kaplan-Meier curve"}
:::

One assumption is hidden in this trick. The patients who leave must have the same future as those who stay. This is called **non-informative censoring**. If patients stop coming because they feel too ill, the curve is too optimistic, and nothing in the data warns you. It is the MNAR problem of section 4 in new clothes.

A real example of censoring: in MIMIC-IV, deaths are known only up to one year after the last discharge [@johnson2023]. Whoever has no date of death there was alive for at least that year. You may not say more.

### Hazard: the risk of the next moment

The **hazard** $h(t)$ is the risk of dying in the next short moment, for somebody who is still alive at time $t$. Think of it as a speed.

::: {.worked title="from 2% per month to survival after a year"}
The hazard is constant, 0.02 per month. Then survival after $t$ months is $S(t) = e^{-0.02\,t}$.

- After 12 months: $e^{-0.24} =$ [79%]{.n1}.
- A second group has **twice** the hazard: $e^{-0.48} =$ [62%]{.n2}.
- Check: [0.79]{.n1}$^2 =$ [0.62]{.n2}. Doubling the hazard squares the survival. Red is the first group, blue the second.

The **hazard ratio** (HR) is 2. Note what it does *not* mean: the share of deaths went from 21% to 38%, which is not double. And it doesn't mean "dies in half the time" in general.
:::

Is the difference between two Kaplan-Meier curves more than chance? The **log-rank test** answers it with a simple count. At each death, it asks how many deaths group 1 should have had if both groups had the same risk: the deaths at that moment, times the share of watched patients who are in group 1. Then it compares the sum with the real number.

### The Cox model

Now with patient variables. David Cox proposed in 1972 [@cox1972]:

$$h(t \mid x) = h_0(t)\cdot e^{\beta_1 x_1 + \dots + \beta_k x_k}$$

| Symbol | Meaning |
|:--|:--------|
| $h(t \mid x)$ | hazard at time $t$ for a patient with the values $x$ |
| $h_0(t)$ | baseline hazard: any shape, the same for all patients |
| $x_1, \dots, x_k$ | age, blood values, treatment, ... |
| $e^{\beta_1}$ | the hazard ratio for one unit more of $x_1$ |

The clever part is that you never need $h_0$ to find the $\beta$. At every death, Cox asks: *given that one of the patients still watched dies now, how likely was it this one?* The answer is a softmax of the risk scores over all patients who are still watched. You have seen this form before. It is the contrastive loss of Lesson 7, with the dead patient as the partner and the others at risk as negatives. Censored patients help too: they stand in the sum until they leave.

The price is an assumption: **proportional hazards**. The ratio between two patients stays the same at all times. An operation is a typical break of this rule. It is dangerous in the first weeks and helps afterwards, so the curves cross. One hazard ratio can't describe that.

:::: {.check}
::: {.q}
Seven patients: deaths at months 1, 3 and 5, censored at months 2, 4, 6 and 7. What is the Kaplan-Meier estimate after month 5?

Month 1: $6/7$. Month 3: 5 are watched, $4/5$. Month 5: 3 are watched, $2/3$. Together $6/7 \times 4/5 \times 2/3 = 0.457$, about 46%.
:::

::: {.q}
A drug has a hazard ratio of 0.5. A newspaper writes: "halves the number of deaths". When is this about right, and when is it wrong?

About right when few people die in the period. If 4% die without the drug, about 2% die with it. If 80% die without it, survival rises from 20% to $\sqrt{0.20} = 45\%$, so 55% die, not 40%.
:::

::::

## Judging survival models, and the other ways to leave {#survival-eval}

### The C-index: AUC with a clock

For survival, the usual measure of ranking is the **concordance index** or C-index [@harrell1982]. Take two patients. Did the one with the higher predicted risk die first? The C-index is the share of pairs where this is true. 0.5 is guessing. But some pairs can't be used.

::: {.worked title="five patients, ten pairs"}
| Patient | P | Q | R | S | T |
|:---|:--:|:--:|:--:|:--:|:--:|
| Month | 3 | 5 | 7 | 9 | 12 |
| What happened | died | moved away | died | died | alive |
| Predicted risk | 0.9 | 0.4 | 0.3 | 0.6 | 0.2 |

A pair is usable if the **earlier** of the two times is a death.

- P died first. Pairs with Q, R, S, T: P has the highest risk, so 4 of 4 are right.
- Q left at month 5. We don't know whether Q outlived R, S or T. 3 pairs are lost.
- R died before S and T. Against S: 0.3 is lower than 0.6, wrong. Against T: right.
- S died before T: right.

C-index $= (4+1+1)/7 = 0.86$.
:::

Like the AUC, the C-index sees only the order. It has more weak points of its own:

1. **It depends on who was censored.** Two studies with the same patients but different follow-up get different values. A corrected version exists [@uno2011].
2. **It doesn't answer "what is the risk in 5 years?".** For a question with a fixed time, a wrong model can even get a higher C-index than the correct one [@blanche2018].
3. **It says nothing about calibration.**

So for a question with a fixed time, use tools with a fixed time. A 2023 guide describes them with code [@mclernon2023]:

- **Time-dependent AUC** at 5 years: do patients who die before year 5 have higher scores than those who live longer?
- **Calibration at 5 years:** group patients by predicted risk. In each group compare the average prediction with one minus the Kaplan-Meier value at year 5. You need Kaplan-Meier, because some patients in every group are censored.
- **Brier score** at 5 years, or averaged over time ("integrated"): ranking and calibration together.

### Competing risks

An 85-year-old patient gets a new hip joint. Will it have to be replaced one day? Many patients in this age die before that. Death is then a **competing risk**: it makes the event impossible.

The tempting trick is to treat the dead as "left the study" and use Kaplan-Meier. But Kaplan-Meier assumes that those who left could still have the event later. The dead can't. The result is **always too high** [@austin2016].

::: {.demo #compete title="how many patients will need a new hip?"}
:::

The right quantity is the **cumulative incidence**: the share of all patients who really have the event before time $t$. For models there are two choices, and they answer different questions:

| Model | Question | Use it for |
|:----|:-------|:-----|
| Cause-specific hazard (a Cox model per cause) | What changes the rate of the event among those still alive? | understanding causes |
| Fine-Gray [@fine1999] | What changes the share of patients who will have the event? | predicting for one patient |

### Beyond Cox

| Model | Idea |
|:----|:----------|
| Random survival forest [@ishwaran2008] | trees whose leaves contain survival curves, no proportional hazards needed |
| DeepSurv [@katzman2016] | the Cox model with a neural network instead of $\beta x$ |
| DeepHit [@lee2018] | cuts time into steps and predicts a probability for each step and each cause, so it handles competing risks |
| Survival In-Context [@seletkov2026] | the TabPFN idea for censored data, trained only on artificial patients. From Rückert's lab |

The last paper contains one of the best comparisons at the moment: 58 public datasets, six established methods with careful tuning, and four other methods built on pretrained networks. Survival In-Context came first in both main measures. A second result is just as interesting. **A tuned Cox model with regularisation, an idea from 1972, came third in both, ahead of DeepSurv and DeepHit.** Without regularisation, the Cox model failed on 41 of the 58 datasets. The uncertainty intervals of the first three overlap. The new model was strongest on small and medium datasets, and fell behind on large ones.

:::: {.check}
::: {.q}
Two studies test the same model. The one with 2 years of follow-up reports a C-index of 0.80, the one with 10 years 0.72. Did the model fail in the second study?

Not necessarily. Early deaths are often easier to predict, and longer follow-up adds difficult pairs. Compare both at the same fixed time, for example with the time-dependent AUC at 2 years.
:::

::: {.q}
Why does an ordinary Brier score at 5 years need a correction when patients are censored before year 5?

For them the outcome at 5 years is unknown. If you drop them, you remove mostly people who lived at least for a while, so the rest looks sicker. The usual correction gives more weight to patients with a known outcome who had a high chance of being censored.
:::
::::

## Where this shows up in Rückert's lab {#lab}

| Work | What it does | Connects to |
|:------|:----------|:----|
| Seletkov and colleagues 2026, "Survival In-Context" [@seletkov2026] | Survival prediction in one forward pass, trained on artificial data only. Code is open | Sections 5 and 7 |
| Susetzky and colleagues 2026, "NOAH" [@susetzky2026] | A generative model of the full patient history: images, signals, lab values and text of 299,000 MIMIC patients | Section 5 |
| Shen and colleagues 2026, "RealICU" [@shen2026] | Tests whether language model agents understand long intensive care records. Doctors judged with hindsight, because what was done is not always what was right | Paper P4, Lesson 10 |
| Seletkov and colleagues 2025 [@seletkov2025] | Predicts several diseases from whole-body MRI, with competing risks | Section 7, Lesson 7 |
| Hager and colleagues 2026, "RisQ" [@hager2026] | One model for the risk of many diseases and time spans in 488,170 people, tested without retraining in a second country's cohort | Sections 5 and 7 |

## Open research questions {#open}

::: {.research title="what do in-context survival models do when patients leave for a reason?"}
**Unsolved:** Three such models appeared in 2026 [@seletkov2026; @qi2026; @bohm2026]. All were trained on artificial patients whose censoring carries no hidden information. In hospitals it often does. The Survival In-Context paper has a first small test (Appendix L.4): with hidden information in the censoring, the predicted curves move away from the truth, and training on the true times doesn't repair it. It tests one strength of the link only. I found no study that varies the strength, or that checks whether the model's own uncertainty grows when it should.

**Why it is hard:** from the data alone you can't see that censoring is informative.

**A first small study:** take public datasets in which nearly every patient was followed to the end. Remove patients artificially, first at random, then more and more depending on a variable that you hide from the model. Compare an in-context model, Cox and a forest by calibration at a fixed time. Plot the error against the strength of the hidden link.
:::

::: {.research title="does 'was it measured?' survive in another hospital?"}
**Unsolved:** Columns for missing values help inside one hospital. It is known from artificial data that they can break when habits change [@groenwold2020]. For real hospitals I know no simple rule for when to drop them.

**Why it is hard:** hospitals differ in many things at once: patients, devices, habits.

**A first small study:** eICU has 208 hospitals with different habits. Train trees with and without these columns in one half of the hospitals and test in the other half. For each test hospital, compute how much its ordering rates differ from the training hospitals. Does this distance predict the loss?
:::

::: {.research title="how should we score generated futures?"}
**Unsolved:** Models that write patient histories are judged by the AUC of counted futures. Invalid futures, censoring and competing risks are treated differently in every paper, and this can change the ranking.

**Why it is hard:** each real patient has only one future, and often it is cut off.

**A first small study:** use one open model on MIMIC-IV. Generate many futures per patient and turn them into a cumulative incidence curve. Compare three ways to handle invalid futures, and measure calibration at fixed times against a boosted-tree model.
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain to a doctor, in two sentences, why you don't simply remove patients who left the study early.

For example: "They were alive while we saw them, and if I throw them out, only the short and unhappy stories remain and the treatment looks worse than it is. So I count every patient for exactly the time we watched them, and no longer."
:::

::: {.q}
A start-up predicts "sepsis six hours before onset" with an AUC of 0.92. Ask four questions.

How was the time chosen for patients without sepsis? Were antibiotics and blood cultures among the inputs? How good is it before any doctor has acted? What do boosted trees on simple summaries reach? Also good: how many false alarms per day, and was it tested in another hospital?
:::

::: {.q}
A paper on 400 cancer patients compares a deep survival network with a Cox model. The C-index is 0.71 against 0.69. What is your judgement?

With 400 patients, and fewer deaths, 0.02 is almost surely within the noise. Ask for an interval for the difference, calibration at a fixed time, and whether the Cox model was tuned. Large comparisons show tuned Cox models ahead of several deep ones.
:::

::: {.q}
Find the common idea in these three: a lab value that is missing because nobody was worried, a patient who stops coming because of side effects, an X-ray that exists only for the sickest.

In all three, the reason for the gap is linked to what you want to know. The visible data are a selected part. No method can repair this from the visible data alone. You need knowledge about how the data came to be.
:::
::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| EHR | A list of events with times. It records what the hospital did, not only how the patient was. |
| Prediction time | The line between allowed past and forbidden future. |
| Leak in time | An input that was not in the computer at the prediction time. |
| MCAR, MAR, MNAR | Gaps by luck / explained by recorded data / linked to the hidden value itself. |
| "Was measured" column | Turns a gap into information. Depends on local habits. |
| Prior-fitted network | Trained on artificial tables, takes your training table as input. TabPFN is the best known. |
| Censored | We know only "at least this long". |
| Kaplan-Meier | Multiply the shares of survivors at each death. Uses everybody as long as they are watched. |
| Hazard | Risk of the next moment, for those still alive. |
| Hazard ratio | How many times higher that risk is. Not the ratio of deaths. |
| Cox model | Baseline hazard times $e^{\beta x}$. Assumes a constant ratio over time. |
| C-index | Share of usable pairs in the right order. Only ranking. |
| Competing risk | An event that makes the other one impossible. Use the cumulative incidence. |

## Go further {#further}

- **Overview:** Clark and colleagues, *Survival analysis part I* [@clark2003]. Free, short, written for doctors, with worked examples. Three more parts follow.
- **Video:** [What is censoring?](https://www.youtube.com/watch?v=vX3l36ptrTU) by MarinStatsLectures, the first of a clear series on survival analysis.
- **Tutorial:** the [introduction of the Python package lifelines](https://lifelines.readthedocs.io/en/latest/Survival%20Analysis%20intro.html). You can repeat the six patients of section 6 in five lines.
- **How to evaluate:** the guide by McLernon and colleagues [@mclernon2023], for the day you publish a survival model.
- **Data without waiting:** the [MIMIC-IV demo](https://physionet.org/content/mimic-iv-demo/2.2/) has 100 patients and is open to everybody. Look at one patient from admission to discharge before you train anything.
