---
title: "Why models fail in the next hospital"
kicker: "LESSON 9"
minutes: 95
summary: "Domain shift, shortcuts, hidden subgroups, fairness and causal traps: why a model that was excellent in the paper is wrong for the next patients, and what you can do about it."
fast: "Read sections 1, 3 and 5, then the cheat sheet (30 min). Section 5, on causes, is the part most ML people have never seen."
---

## The network that recognised the hospital {#case}

::: {.story title="pneumonia on 158,323 chest X-rays"}
In 2018, a US team trained networks to find pneumonia, an infection of the lung, on chest X-rays from three hospital systems [@zech2018]. A network trained on two of them together reached an AUC of 0.93 on new patients **from the same two**. On patients from the third hospital it fell to 0.82.

Then the authors asked the network a different question: which hospital does this image come from? It was right in more than 99.9% of the cases. In one hospital, 34% of the images showed pneumonia. In the other, 1%. So "which hospital?" was almost the same question as "is there pneumonia?".
:::

How far do you get if you ignore the lungs and only know the hospital? You can compute it from the abstract.

::: {.worked title="an AUC of 0.86 without looking at the lungs"}
Hospital M has 42,396 images, 34.2% with pneumonia. Hospital N has 112,120 images, 1.2% with pneumonia. Our "model" says *sick* for every image from M and *healthy* for every image from N.

- Sick: $0.342 \times 42396 =$ [14499]{.n1} in M, and $0.012 \times 112120 =$ [1345]{.n2} in N.
- Sensitivity: [14499]{.n1} $/\,($[14499]{.n1} $+$ [1345]{.n2}$) = 0.915$.
- Healthy: $42396 - 14499 =$ [27897]{.n3} in M, and $112120 - 1345 =$ [110775]{.n4} in N.
- False positive rate: [27897]{.n3} $/\,($[27897]{.n3} $+$ [110775]{.n4}$) = 0.201$.

For a yes/no score, AUC $= (1 + 0.915 - 0.201)/2 = 0.857$. The authors report 0.861 on their test images. Red and blue are the sick, orange and gray the healthy.
:::

Most of the good result could come from knowing the address. How did the network know? The small metal markers for "left" and "right" looked different in each hospital. But even without them, almost every part of an image gave its origin away. Inside hospital M, the wards and the emergency room used machines from different makers, and one of them stored its images with black and white swapped. The authors saw this only when they looked at the images by eye.

This lesson is about the ways in which a model that is right in the paper becomes wrong for the next patients. Lesson 2 told you **how to measure** this. Here you learn **why it happens**, so that you can predict it before it does.

## What changes from one hospital to the next {#shift}

You train on one distribution and use the model on another. ML calls this **dataset shift**. For medicine it helps to ask *which part* changed, because each part breaks something else and needs another repair. The names below come from Castro, Walker and Glocker [@castro2020].

| Kind of shift | What changes | Example | Typical damage | Repair |
|:----|:-----|:------|:-----|:------|
| **Acquisition** | How the image is made | New scanner, other settings, new software | Scores move, the threshold is wrong; sometimes the ranking too | Harmonise, augment, recalibrate |
| **Population** | Who the patients are | Older, other body size, children | Poor results for types of patients that were rare in training | More varied training data |
| **Prevalence** | How common the disease is | Specialist clinic to family doctor | PPV and calibration; AUC often stays | Shift the intercept with local data |
| **Annotation** | What the label means | Other guideline, other experts | You measure the wrong thing, in both directions | Agree on definitions, label again |
| **Manifestation** | How the disease looks | Earlier stage, new virus variant | The learned sign is missing | New training data; no cheap repair |

The table has a hidden message. For a prevalence shift you need ten minutes of statistics. For a manifestation shift you need new patients. If you only report "the AUC fell by 0.08", nobody knows which of the two to do.

::: {.warn}
**In real life, several shifts come together.** The new hospital has another scanner *and* older patients *and* fewer sick ones. A repair for one shift can make another worse. For example, a method that forces the scores of the new hospital to look like the old ones removes a scanner effect. But if the new hospital really has fewer sick patients, it also "corrects" a true difference.
:::

### Time is a hospital too

The same hospital in five years is a different hospital. Guidelines change, drugs change, a new lab machine arrives, a pandemic comes.

A US team trained seven models for acute kidney injury on admissions from 2003 and then watched them for nine years [@davis2017]. The AUC stayed. The calibration did not: all models predicted too much risk. For the regression models this error grew over the years. For the random forest and the neural network it stayed small. If you had monitored only the AUC, you would have seen nothing.

Dataset shift is therefore also a job for clinicians, not only for engineers [@finlayson2021]. The nurse who says "since Monday the alarm rings all the time" may be your first sensor.

::: {.key}
There is no such thing as a validated model [@vancalster2023]. There is only a model that was checked **in certain places, at a certain time**. The honest question is not "does it generalise?" but "to which patients, and how do we know?"
:::

:::: {.check}
::: {.q}
A skin cancer model comes from a specialist clinic and moves to family doctors. The AUC stays at 0.90, but the doctors complain about false alarms. Which shift is likely, and what do you do first?

Prevalence shift. Fewer patients are sick, so the PPV falls and the risks are too high. Collect a local sample with known outcomes, move the intercept, and choose the threshold again. Also look for spectrum effects: the healthy patients may now look different.
:::

::: {.q}
After a software update of the scanner, sensitivity rises from 80% to 92% and specificity falls from 90% to 75%. The AUC is the same. What happened?

The scores moved up for everybody, an acquisition shift. The ranking is intact, only the threshold no longer fits. Setting it again repairs the problem.
:::
::::

## Right for the wrong reason: shortcuts {#shortcuts}

A **shortcut** is a rule that works on the usual test data and fails when the situation changes [@geirhos2020]. The network does nothing wrong. We asked it to minimise a loss, and the shortcut does that.

Medicine is full of shortcuts, because the hospital reacts to the disease **before** the image is taken. Sick people are X-rayed in bed, get tubes, get marks on the skin, go to the better scanner.

| Study | The network should find | It also used | What happened |
|:----|:----|:-----|:------|
| Chest X-ray, COVID-19 [@degrave2021] | COVID in the lung | Text markers, arrows, image borders, position of the shoulders | About half of the predictive performance was gone on data from other hospitals |
| Skin photos [@winkler2019] | Melanoma, a dangerous skin cancer | Blue ink that surgeons draw around suspicious spots | On harmless spots with ink, specificity fell from 84% to 46% |
| Chest X-ray, collapsed lung [@oakdenrayner2020hidden] | Air next to the lung | The **chest drain**, the tube that treats it | AUC 0.94 with a drain, 0.77 without |

Look at the last row again. A patient with a drain is already treated. A patient without a drain is the one who needs the alarm. The model is best where it is useless, and worst where it could save a life.

::: {.demo #shortcut title="a marker that means something in only one hospital"}
:::

The demo shows three things that you will meet again and again:

1. **The internal test set rewards the shortcut.** The model with the marker looks better in the paper. If you choose models by internal AUC, you choose shortcuts.
2. **A shortcut can be worse than useless.** If the marker points the other way in the new hospital, the model can rank patients below chance.
3. **More data from the same hospital doesn't help.** The marker is just as good a predictor in a million images.

### How to look for one

- **Ask the model for the shortcut.** Train a small classifier on the features to predict hospital, scanner, or department. If it succeeds, the information is there. That doesn't prove that the model uses it.
- **Take the disease away.** Cover the lungs, or crop to the corners. If the AUC stays far above 0.5, something else gives the answer.
- **Change only the suspect.** Paste the marker, remove the ink, swap the corner text. Does the score move? This is the strongest test, because you act instead of watch.
- **Split the results** by scanner, department and treatment. The chest drain was found by a radiologist who read the errors one by one.

Saliency maps can give a hint, but they don't prove that a region was needed. Lesson 12 explains why.

::: {.take}
My first test for any new image dataset costs ten minutes: train a tiny model on the four corners of the image, or on the file size and the image dimensions alone. If this "model" gets an AUC of 0.7, stop and look at the data.
:::

:::: {.check}
::: {.q}
A model for lung embolism uses CT scans and age, sex and "scan ordered at night". Is the night a shortcut?

It depends on the use. Scans at night are often done for very ill patients, so it predicts well in this hospital. But it describes the organisation, not the lung. In a hospital with another routine, or when the model itself changes who is scanned at night, it breaks.
:::

::: {.q}
You remove the text markers from all X-rays, and the AUC on the external test set is still low. What do you conclude?

Only that the markers were not the whole story. There may be other traces (contrast, borders, position), or a different shift, such as other patients or other labels. Removing one shortcut often leads to the next.
:::
::::

## Who is hidden in the average {#fairness}

### Subgroups you didn't label

The case of the chest drain has a name: **hidden stratification**. A class like "collapsed lung" contains groups that differ in what matters, and nobody wrote the groups into the data. One number for the whole class hides them [@oakdenrayner2020hidden]. A cancer detector can have 95% sensitivity and miss almost every case of one rare, aggressive type.

::: {.demo #subgroup title="the good average"}
:::

The demo also shows why this survives peer review: the hidden group is small, so its number is uncertain, and nobody can be sure. You find such groups by reading the errors, by asking a clinician "which kinds of this disease would worry you?", and with **slice discovery**, methods that search the feature space for clusters with many errors [@olesen2024].

### Fairness: when the hidden group is a group of people

If the group is defined by sex, age, origin or income, we call the gap a question of **fairness**. The best-known medical study tested chest X-ray models on three large US datasets [@seyyed2021]. It counted **underdiagnosis**: the patient is sick, and the model says "no finding". In MIMIC-CXR, the only one of the three with data on race and insurance, this happened more often for women, for patients under 20, for Black and Hispanic patients, and for patients with Medicaid, the US insurance for people with low income. The pattern was not the same everywhere: in ChestX-ray14, men were missed more often. It was worse for people in two of these groups, such as Hispanic women. These are often the same people who already get less care.

Why do such gaps appear? Usually a mix:

| Cause | Example |
|:----|:---------|
| Few examples | Little training data from one group |
| Other prevalence or stage | One group comes to hospital later, with a more severe disease |
| Other images | More X-rays taken in bed, other machine, other body size |
| Worse labels | The disease was already missed by doctors in this group |
| **The wrong target** | See the next story |
| Shortcuts that differ | Chest drains are not equally common in women and men; this seems to explain part of a gap between the sexes [@olesen2024] |

::: {.story title="the label was money"}
A US programme gave extra help to very ill patients. An algorithm chose them by predicted **cost of care**. Costs are easy to measure, and sick people cost more. But at the same risk score, Black patients were clearly sicker than White patients, because less money had been spent on them for the same illness. If the score had measured illness, the share of Black patients who got help would have risen from 18% to 47% [@obermeyer2019].
:::

No fairness trick on the model repairs this. The question was wrong. In Lesson 1 you asked "what does the label really say?". Here you see what happens if nobody asks.

### Why deleting the variable doesn't help

"We don't use race or sex, so the model is fair." This is the most common wrong answer. Networks can read a patient's self-reported race from X-rays and CT scans with high accuracy, in several datasets, although doctors see no such sign in the image [@gichoya2022]. So the information is there, whether you give it or not. Deleting the column only makes you blind: you can no longer measure the gap.

Does the network *use* what it can read? That is a harder question, and the answer needs more than a classifier on the features [@glocker2023]. Part of the measured gaps comes from differences in the test set, such as age and prevalence, and disappears when you compare like with like. Part of it stays.

And a repair in one hospital may not travel. In a large study on X-ray, skin and eye images, methods that remove the demographic shortcut made models fair at home. In new hospitals, this fairness was often gone. Models that carried less demographic information did better there [@yang2024].

### Several kinds of "fair", and you can't have all

| Criterion | It asks for | In words |
|:----|:-------|:---------|
| Equal error rates | Same sensitivity and specificity in each group | The sick are found equally often |
| Equal predictive values | Same PPV in each group | An alarm means the same for everybody |
| Calibration within groups | "20%" is true in each group | The number can be trusted by everybody |

::: {.worked title="two groups, one model"}
1,000 people in each group. In group A, 20% are sick, in group B 5%. The model has the **same** sensitivity (80%) and specificity (90%) in both. So the error rates are fair.

- Group A: $200 \times 0.8 =$ [160]{.n1} true alarms, $800 \times 0.1 =$ [80]{.n2} false ones. PPV $=$ [160]{.n1} $/\,240 = 67\%$.
- Group B: $50 \times 0.8 =$ [40]{.n3} true alarms, $950 \times 0.1 =$ [95]{.n4} false ones. PPV $=$ [40]{.n3} $/\,135 = 30\%$.

In group B, seven of ten alarms are false. That can mean seven needless biopsies. To give group B a PPV of 67% at the same sensitivity, only 20 false alarms are allowed, a false positive rate of 2% instead of 10%. Then the error rates are no longer equal.
:::

This is not bad luck. It is arithmetic. If the disease is not equally common in two groups, a model that gives some false alarms can't have the same PPV **and** the same two error rates in both [@chouldechova2017; @kleinberg2016]. Somebody has to choose, and the choice depends on what an error costs the patient. For a cheap follow-up scan, equal sensitivity is often the right goal. For a risky operation, look at the PPV.

::: {.key}
"Is the model fair?" has no answer. "Which error hurts which group, and by how much?" has one. Report results **per group, with intervals**, and say which criterion you chose and why.
:::

:::: {.check}
::: {.q}
A team makes the sensitivity equal between two groups by lowering the AUC in the better group. Is that progress?

Hardly. Nobody is helped, and some patients are now harmed. This is called levelling down. Better: find out why the other group does worse (images, labels, few data) and improve it there.
:::

::: {.q}
Your test set has 3,000 patients, but only 12 sick patients in the group you worry about. The model finds 11 of them. Can you say the model is fair?

No. 11 of 12 is 92%, but the 95% interval goes from about 65% to 99%. You don't know. Say that, and collect more patients from this group.
:::

::: {.q}
Why does the cost-of-care algorithm look fine if you check only its AUC for cost?

It predicts cost well, for both groups. The error is in the target: cost is not illness, and the gap between the two is different for the two groups. No test on the chosen label can show this.
:::
::::

## Predicting is not knowing what helps {#causal}

::: {.story title="asthma protects you from dying?"}
In the 1990s, researchers trained models to predict who will die of pneumonia, to decide who can be treated at home. A rule-based model learned something strange: patients with **asthma** have a *lower* risk of dying [@caruana2015].

The pattern was real. Patients with asthma and pneumonia were sent straight to intensive care, and the good care saved them. As a prediction it was correct. As a reason to send them home it would have been deadly. The team had also trained neural networks, which were more accurate. They decided not to use them, because nobody could see which other rules of this kind were inside.
:::

The model answered the question "what happens to patients like this, **given how we treat them today**?" The doctors wanted to know "what would happen **if we treated them differently**?" These are different questions, and no amount of data turns one into the other [@hernan2019].

| Task | Question | Enough to answer it |
|:---|:-------|:-------|
| Description | How many patients get an infection? | Good data |
| Prediction | Who will get one, under today's care? | Good data and a model |
| Causal question | Who will be helped by an antibiotic? | Data, a model, **and knowledge about why patients were treated** |

### Confounding by indication

Doctors don't give drugs at random. They give the strong drug to the very ill. So the patients with the drug die more often, even if the drug helps. The **indication**, the reason for the treatment, mixes with the effect of the treatment.

::: {.worked title="a good drug that looks deadly"}
1,000 invented patients, half severe, half mild. The drug prevents one third of the deaths in both groups. Doctors give it to 80% of the severe and 20% of the mild cases.

| | With drug | Died | Without drug | Died |
|:----|:--:|:--:|:--:|:--:|
| Severe | 400 | [80]{.n1} (20%) | 100 | [30]{.n2} (30%) |
| Mild | 100 | [4]{.n3} (4%) | 400 | [24]{.n4} (6%) |
| All | 500 | $80 + 4 = 84$ (**16.8%**) | 500 | $30 + 24 = 54$ (**10.8%**) |

All together, the drug seems to raise the deaths by more than half: $16.8/10.8 = 1.56$. In each row, it lowers them by a third: $20/30 = 4/6 = 0.67$.

**Repair:** weigh the rows as in the whole population, half and half. With drug: $0.5 \times 20 + 0.5 \times 4 = 12\%$. Without: $0.5 \times 30 + 0.5 \times 6 = 18\%$. Ratio $12/18 = 0.67$, the truth.
:::

::: {.demo #indication title="who gets the drug decides what the data say"}
:::

The repair worked because severity was **in the table**. In real records, a part of it is only in the doctor's eyes: "she looked bad". The heart drug **digoxin** shows how large this problem is. A review collected all studies up to 2014 [@ziff2015]. Compare the risk of death with and without the drug:

| Kind of analysis | Risk ratio for death |
|:------|:--:|
| Raw comparison | 1.76 |
| Adjusted by statistics | 1.61 |
| Matched patients (propensity score) | 1.18 |
| **Randomised trials** | **0.99** |

The drug that "kills" in the raw data shows no effect on deaths in trials (0.99, 95% interval 0.93 to 1.05). Each better method came closer to the truth, and none arrived. The authors conclude that such prescription bias limits what observational data can show, whatever the statistics.

### Colliders: how a hospital invents a connection

A confounder must be controlled. But some variables must **not** be controlled, and one of them is so natural that you don't see it: *being in the hospital*.

Take two problems that have nothing to do with each other, a broken leg and a lung infection. In a town of 1,000 people, 100 have a broken leg, 100 have the infection, and 10 have both by chance. Everybody with one of them comes to the hospital: 190 people.

- Among the 100 patients with a broken leg, 10 have the infection: 10%.
- Among the 90 patients **without** a broken leg, all 90 have it: 100%. That is why they are there.

In the hospital data, a broken leg "protects" from the infection. In the town it does nothing. A variable that is caused by two others is a **collider**. If you select on it, you create a link between its causes. Every hospital dataset is selected in this way. During the pandemic, many studies looked only at people who had been tested or admitted, and this can create false risk factors, or hide true ones [@griffith2020].

### High risk is not the same as high benefit

A common plan for a paper: predict who will do badly, then treat them first. But look at two invented patients:

| Patient | Risk without treatment | Risk with treatment | Benefit |
|:---|:--:|:--:|:--:|
| Mr. A, very ill | 60% | 58% | 2 points |
| Ms. B, less ill | 20% | 8% | **12 points** |

Sorting by risk puts Mr. A first. Treating Ms. B prevents six times more harm. To sort by **benefit**, you need the difference between two outcomes for the same person, and you never see both. That is the central difficulty of causal inference. You can only estimate the difference for groups, from comparable patients with and without the treatment.

### Emulating a trial

The clean way is a randomised trial: a coin decides, so the groups are alike, also in what nobody measured. When a trial is impossible, there is a disciplined second best. **Write down the trial you would like to run. Then imitate each part with your data** [@hernan2016]. This is called **target trial emulation**.

| Part | Question | Common error in records |
|:---|:------|:-------|
| Who can join | Same rules as in a trial, known at the start | Using later information to select patients |
| Treatments | Exactly which options are compared? | "Drug" against "no drug", without saying from when |
| Assignment | Which variables explain the doctor's choice? | A variable is missing, and nobody says so |
| **Time zero** | When does the clock start? | It starts at different moments in the two groups |
| Outcome | What, until when, for everybody? | Patients who left are counted as healthy |

"Time zero" is the error to look for. If the treated group starts at the first pill, and you select patients who took it for a year, then nobody in this group *could* die in the first year. The drug looks wonderful.

Does it work? One project imitated 32 trials (30 finished, 2 still running) with US insurance data. Over all of them, the correlation with the real results was 0.82. In a split made afterwards, it was 0.93 for the 16 trials that could be copied closely and 0.53 for the other 16 [@wang2023]. There is now a checklist for such papers, **TARGET** [@cashin2025].

::: {.key}
Before you write "this could guide treatment", ask: *would my model change if doctors had treated these patients differently?* If yes, it describes today's care. It doesn't tell you what to do.
:::

:::: {.check}
::: {.q}
In ICU data, patients who get a certain drug die twice as often. A colleague wants to publish a warning. What do you say?

Ask who gets the drug. If it is given to the sickest, this is confounding by indication. Compare within groups of equal severity, write down the target trial, and look for randomised trials first.
:::

::: {.q}
In a study of hospital patients, smokers with COVID do better than non-smokers. Name an explanation that has nothing to do with smoke.

A collider. Smokers may be in hospital for other reasons and happen to have a mild infection, while non-smokers are there because the infection is severe. Selecting people in the hospital creates the link.
:::

::: {.q}
A model predicts death within a year with AUC 0.90. Can it be used to decide who gets a new, scarce drug?

Not by itself. It ranks by risk under today's care. Some patients at very high risk can't be helped any more, others at medium risk could gain a lot. You need an estimate of the treatment effect, best from a trial.
:::
::::

## Defending yourself, and watching after launch {#defend}

### Before launch

| Defence | What it gives you | What it can't do |
|:----|:-------|:-------|
| **External data**, reported per hospital | The spread between hospitals. One average over five hospitals hides the bad one. | Say anything about the sixth |
| **Stress tests** | One change at a time: noise, other scanner, marker removed, each subgroup | Find problems you didn't think of |
| **Data documentation** | Who is in the data, how it was collected, what is missing. Templates: Datasheets [@gebru2018] and the STANDING Together advice for health data [@alderman2025] | Repair the data |
| **Varied training and augmentation** | Often the best simple medicine against scanner effects | Cover a new kind of patient |
| **Harmonisation**, for example ComBat [@fortin2018] | Removes scanner differences from measured values | Work when one hospital has all the sick patients: then it removes the disease too |
| **Local recalibration** | Repairs threshold and probabilities with a small sample | Repair the ranking |

What about the many algorithms for "domain generalisation"? A careful comparison found that plain training, done well, was as good as any of them [@gulrajani2020]. And in a benchmark with real shifts, one of them between hospitals, the gap between home and away stayed with every method that was tried [@koh2020]. Use this as your default baseline: good data, strong augmentation, ordinary training.

A last line of defence is a check **at the moment of use**. You can compare the scores of the new hospital with the old ones and align them, without any labels. For a new scanner this restored the expected sensitivity and specificity in breast screening [@roschewitz2023]. But remember the warning from section 2: if the prevalence has changed, the alignment is wrong. So first find out *which* shift you have. Methods for this step exist, and are young [@roschewitz2024].

### After launch

In Europe, the maker of a medical device must collect and study data on its performance during its whole life [@mdr2017]. There are three things to watch, from easy to hard:

| Watch | How fast | Example |
|:---|:---|:--------|
| Inputs | at once | New scanner name, darker images, other age |
| Outputs | at once | Alarms rise from 12% to 20% of patients |
| Outcomes | weeks to years | Was the alarm right? Needs labels |

Statistical tests on inputs work, but they need numbers. In a simulation with 130,486 retina photos, a drop in image quality was detected reliably with 1,000 images. A change in the share of women and men needed more than 30,000 [@koch2024].

### The model that makes itself look bad

Now the strangest effect. Suppose your model warns of a dangerous event, doctors act, and the event does not happen. In the data this looks like a **false alarm**.

::: {.demo #feedback title="save patients, lose your AUC"}
:::

The better the treatment, the worse the model looks [@lenert2019]. If somebody now "repairs" the model with the new data, it learns that these patients are safe, and stops warning. In a simulation with 130,000 ICU stays, a mortality model lost 9% to 39% of specificity after **one** round of retraining on such data [@vaid2023].

The opposite loop exists too, and it is more dangerous because it looks good. A model says "this patient has no chance". The team gives less treatment. The patient dies. The model was "right". Such a **self-fulfilling prophecy** can harm patients while its AUC stays high after launch [@vanamsterdam2025].

What you can do today:

- Record **who saw the alarm and what was done**. Without this, nobody can untangle it later.
- Before launch, let the model run silently, and keep these numbers as a reference.
- Judge the *system*, not the score: do fewer patients have the event? The best tool for this is a trial.
- Discuss whether a small random share of alarms can stay silent. This gives clean data, but it means that you knowingly say nothing about some patients at risk. An ethics committee must decide.

There is no accepted solution yet. A 2025 review of the options found that each has ethical or practical limits [@ansari2025].

:::: {.check}
::: {.q}
Six months after launch, the PPV of a sepsis alarm falls from 30% to 18%. Give one good and one bad explanation.

Good: doctors treat early, and many patients never develop sepsis. Bad: something shifted (new lab machine, other patients) and the alarm is now often wrong. To tell them apart, you need to know what was done after each alarm, and whether the total number of sepsis cases fell.
:::

::: {.q}
All healthy people in your study were scanned in hospital 1 and all patients in hospital 2. Can harmonisation save the study?

No. Scanner and disease are the same variable here. Any method that removes the scanner effect removes the disease as well, and any method that keeps the disease keeps the scanner. You need patients and healthy people from both places.
:::

::: {.q}
Why is "retrain every month on the newest data" not a safe plan?

The newest data were changed by the model itself. Patients who were saved by an alarm look like people who were never in danger. The model can unlearn exactly the cases where it helps.
:::
::::

## Where this shows up in Rückert's lab {#lab}

Some of these works were led by the lab, others by partners with Rückert as a co-author.

| Work | What it shows | Connects to |
|:-----|:--------|:----|
| Vetter and colleagues, led from LMU and the Max Planck Institute of Psychiatry in Munich [@vetter2026] | A brain MRI model that predicts psychosis had an AUC of 0.74 at home and 0.56 in four other cohorts with 685 people. Scanner and patient differences did not explain the loss. | Sections 2 and 6 |
| Wohlrapp and colleagues [@wohlrapp2026] | AI that cleans up noisy images can sometimes increase the gaps between patient groups, above all between the sexes. The effect is small compared with the gaps that the diagnosis models already have. | Section 4, Lesson 6 |
| Meissen and colleagues [@meissen2024] | For models that learn only from healthy X-rays, performance in a group grows in a straight line with its share of the training data. But equal shares did not make the results equal. | Section 4 |
| Knolle and colleagues [@knolle2026memo] | A model that saw a patient's old data in training is biased towards that old state when the same person comes back with a new disease. | Section 6, Lesson 11 |
| Knolle and colleagues [@knolle2026privacy] | Attacks on privacy work better on groups that are rare in the data. Being in a minority costs twice. | Paper P6 |
| Molinier and colleagues [@molinier2026] | Trained on one kind of scan, tested on seven other datasets: well-chosen augmentation alone transfers spine segmentation between CT and MRI. | Section 6 |

The first work is a small masterpiece of the method in this lesson. It doesn't only report that the AUC fell. It tests one explanation after the other.

## Open research questions {#open}

::: {.research title="how to monitor a model that is allowed to help"}
**Unsolved:** After launch, a correct alarm that leads to good treatment looks like an error [@lenert2019]. The proposed ways out (silent alarms, other outcomes, models that include the treatment) all have limits [@ansari2025].

**Why it is hard:** you need the outcome that a treated patient *would have had*, and doctors don't follow every alarm.

**A first small study:** simulate a warning system on MIMIC-IV with a known treatment effect. Leave 1%, 5% or 10% of the alarms silent at random. How many months does each choice need to notice that the model has really become worse? The result is a table that an ethics committee could use.
:::

::: {.research title="is this slice real?"}
**Unsolved:** Slice discovery finds clusters where a model fails. It always finds some, because with enough clusters a few look bad by chance. We lack a good rule for which slices would be there again in new data.

**Why it is hard:** the slices were chosen because they look bad, so ordinary intervals are too optimistic. You know this problem from multiple testing.

**A first small study:** public chest drain labels for ChestX-ray14 [@cheplygina2025] give you one true hidden group. Run three slice discovery methods on the features of public X-ray models, on many random halves of the data. How often does the drain group come back in the other half, and how often do slices come back that mean nothing?
:::

::: {.research title="what may a model know about the patient?"}
**Unsolved:** Age and sex are sometimes medically useful and sometimes a shortcut. Removing all demographic information can hurt patients, keeping it can hurt others. How do we decide this per task?

**Why it is hard:** the same correlation can come from biology, from access to care, or from the label. The data alone can't tell which [@castro2020].

**A first small study:** pick three findings on chest X-rays. Write down with a clinician whether sex or age should matter for each, *before* training. Then compare models with and without this information in two hospitals. Does the prediction made on paper match where the models fail?
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain to a doctor, in two sentences, why a model with excellent results in Boston may fail in Munich.

For example: "The model learned from patients, machines and habits in Boston, and some of what it learned is about Boston and not about the disease. Before we trust it here, we have to try it silently on our own patients and compare."
:::

::: {.q}
You get chest X-rays from two hospitals. In one, 40% have pneumonia, in the other 2%. How do you build a test that shows whether the model reads the lung?

Test inside each hospital separately, so that the hospital can't give the answer away. Add a third hospital that was never used in training. Also try the model on images with the lungs covered.
:::

::: {.q}
A paper: "Our model finds high-risk diabetes patients. They should get drug X." List the missing steps.

It predicts risk under today's care. Missing: does X help these patients at all, and more than others? Was X already given to some of them in the training data? Did the high-risk patients differ in ways that matter? The clean step is a trial, the second best a target trial emulation.
:::

::: {.q}
Which of these can you repair with 200 labelled local patients: a prevalence shift, a new scanner that moves all scores up, a virus variant that looks different on CT?

The first two: move the intercept, set the threshold again. The third not. The model doesn't know the new sign, and 200 cases are usually too few to teach it.
:::

::: {.q}
A hospital says: "Your model was good in the study, but its AUC has fallen since we use it. Switch it off?" What do you check first?

Whether patients do better. Then: what was done after the alarms, did the inputs change, is the calibration for untreated patients still right? A fall in AUC can be a sign of success or of failure. The number alone doesn't say which.
:::
::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| Acquisition shift | The machine changed. Scores move; often repairable. |
| Population / prevalence shift | Other people / a different share of sick people. |
| Annotation / manifestation shift | The label means something else / the disease looks different. |
| Shortcut | A rule that works in the training hospital and is not about the disease. |
| Hidden stratification | One label, several groups, and the model fails in the important one. |
| Underdiagnosis | Sick, but the model says "no finding". Count it per group. |
| Equal error rates and equal PPV | Can't both hold if prevalence differs and there are false alarms. |
| Confounding by indication | The sickest get the drug, so the drug looks harmful. |
| Collider | Caused by two things. Selecting on it (for example "in hospital") links them. |
| Treatment effect | The difference between two outcomes of one person. Never seen directly. |
| Target trial emulation | Write down the ideal trial, imitate every part, watch time zero. |
| ComBat | Removes scanner effects from measurements. Fails if site and disease are the same. |
| Feedback loop | A model changes the treatment, the treatment changes the data. |
| Self-fulfilling prophecy | "No chance", less care, death. The AUC stays high. |

## Go further {#further}

- **One overview:** Castro, Walker and Glocker, *Causality matters in medical imaging* [@castro2020]. Free. It sorts all the shifts of this lesson with small causal diagrams. Start here.
- **One classic:** Zech and colleagues [@zech2018]. Read the methods and ask at each step what you would have missed.
- **One free course:** MIT's [Machine Learning for Healthcare](https://ocw.mit.edu/courses/6-s897-machine-learning-for-healthcare-spring-2019/): lectures 14 and 15 on causal inference, 23 on fairness, 24 on dataset shift.
- **One book:** Hernán and Robins, [Causal Inference: What If](https://miguelhernan.org/whatifbook), free as PDF. Start with the first three chapters.
- **One dataset to practise:** Camelyon17 in [WILDS](https://wilds.stanford.edu), tissue images from five hospitals, with a ready split between them [@koh2020]. A good place to see a hospital gap with your own eyes.
