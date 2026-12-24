---
title: "What should have been done? Judging an AI in intensive care"
kicker: "PAPER P4"
minutes: 50
summary: "Shen et al., RealICU: Do LLM Agents Understand Long-Context ICU Data? (NeurIPS 2026, Evaluations and Datasets). Senior doctors read the whole story of a patient first and then say what would have been right in each half hour. Language model agents must decide without knowing the end."
chips: ["36 pages with appendix", "read with Lessons 8 and 10"]
---

## The paper in one minute {#tldr}

**The question.** Can a language model help at the bedside in an intensive care unit, where thousands of values arrive over days and the situation changes by the hour? And how would you even test it? Until now, tests took what the doctors **did** as the right answer. But doctors decide under pressure and with half of the information. What they did wasn't always best.

**The answers** [@shen2026]:

1. **A new kind of answer key.** Five senior intensive care doctors read the complete course of 94 patients, including the end, and then judged 930 half-hour windows: how is the patient, what are the problems, what should be done, what would be dangerous?
2. **Real decisions are mostly good, but not always.** The doctors rated 72% of the recorded actions as best practice, 22% as acceptable, and 5% as potentially harmful.
3. **The best AI agents are far from useful.** The best one judges the patient's state correctly in 46% of the windows.
4. **More good advice comes with more dangerous advice.** The agent with the most hits also had the most warnings in the main table: up to 47% of its recommendations were on the list of things to avoid. But this number doesn't fit the paper's other tables. Don't quote it without asking the authors.

::: {.take}
The idea of the answer key is important and will stay: *don't ask what was done, ask what would have been right.* But two things need a second look. A program that always says "stable" would be right in 63% of the windows, more than any model in the paper. And judging with knowledge of the end has a well-known bias. The authors warn their language model against it (prompt, p. 32), but don't say whether the doctors were warned, and don't measure it.
:::

## Background you need first {#background}

**Intensive care** is for patients whose organs are failing or might fail soon. A monitor measures the heart, the blood pressure and the oxygen all the time. Drugs run through pumps and are adjusted every hour. About every 22 minutes something is done to the patient in these data.

**MIMIC-IV** is the public collection of such records from a hospital in Boston (Lesson 8). Nearly all research of this kind uses it.

**Behaviour imitation.** If the test counts as right what the doctor did, the best score goes to the model that copies doctors. It can't become better than they are, and it is punished when it is.

**Agent with memory.** The record of a patient over weeks is too long to read again every half hour. An agent keeps notes: a summary, important events, trends. The question is what to write down and what to forget.

:::: {.check}
::: {.q}
A doctor gives fluid. Two hours later it turns out that the heart was too weak for it. How is a model scored that advised against the fluid, in a normal benchmark and in this one?

Normally as wrong, because the doctor gave fluid. In RealICU the warning itself earns no point, but it isn't punished. A model that *recommends* the fluid is counted as harmful, if the reviewers, who know the course, say that fluid was dangerous.
:::
::::

## The answer key {#key}

**What they did.** 94 stays, half of the patients survived and half died. The time is cut into windows of 30 minutes. For each chosen window, at least two of five senior doctors fill in four fields.

| Field | Example from the paper |
|:---|:----------|
| **Patient status:** improving, stable or getting worse | getting worse |
| **Acute problems** | burst aneurysm in the brain, blocked drain |
| **Recommended actions** within the next hour | check the drain, keep the blood pressure up |
| **Red flags:** what must not be done now | blood thinners |

The agent sees only the data up to this moment. The doctors know everything. Fields on which they don't agree are dropped.

93 of the 930 windows contain at least one recorded action that the reviewers call potentially harmful. That is every tenth window. It is the best argument in the paper against using recorded actions as the truth.

**Scaling up.** Five doctors can't judge everything. So the authors let a language model do the same job, with the same knowledge of the whole course. They call it the **Oracle**. It agrees with the doctors with an F1 of 0.90 to 0.99, depending on the field. With it, they label 11,862 windows.

::: {.warn}
**The Oracle and one of the tested agents are the same model,** Gemini 3.1 Pro. In the large collection, this model grades itself, with more information. If it has favourite words or favourite treatments, it will like its own answers. For comparisons between models, use the smaller collection with the doctors' labels.
:::

:::: {.check}
::: {.q}
Why do they need the "red flags" in addition to the recommendations?

An agent could list many actions and hit the good ones by chance. The red flags count what the additional suggestions cost. In medicine, a dangerous suggestion isn't just a miss.
:::
::::

## Finding 1: weak even on the simplest question {#f1}

**What they did.** Three language models, four ways of giving them the past: everything at once, only the current half hour, search for similar earlier windows (RAG), and their own agent with structured memory, **ICU-Evo**.

| Gemini 3.1 Pro with... | Status: accuracy | Status: macro-F1 | A real problem named (Hit@5) | A right action named (Hit@5) | Dangerous share of the advice |
|:-----|:--:|:--:|:--:|:--:|:--:|
| everything | 0.298 | 0.258 | 0.486 | 0.259 | 0.137 |
| the current window | 0.315 | 0.239 | 0.459 | 0.395 | 0.151 |
| search (RAG) | 0.402 | 0.348 | 0.596 | 0.496 | 0.216 |
| ICU-Evo | **0.459** | **0.365** | **0.823** | **0.676** | 0.300 |

*From Table 2. Hit@5: at least one of five suggestions is on the doctors' list.*

Giving the model **everything** is worst or nearly worst, except for danger, where it is lowest with Gemini (0.137). More context isn't more understanding. Structured memory helps a lot with naming the problems and the actions.

::: {.worked title="the program that always says stable"}
In the doctors' collection, 63.0% of the windows are "stable", 22.4% "getting worse", 14.6% "improving". Let a program say "stable" every time.

- **Accuracy:** [0.63]{.n1}. The best agent has 0.459.
- **Macro-F1,** the average over the three classes: for "stable", precision is [0.63]{.n1} and recall 1, so F1 $= 2\cdot0.63/(1+0.63) = 0.773$. The other two classes are never named, so their F1 is 0. Average: $0.773/3 =$ [0.258]{.n2}.

So the best agent beats this program in macro-F1 (0.365 against [0.258]{.n2}), but loses clearly in accuracy. And Gemini with the full record has a macro-F1 of 0.258, **exactly the value of a program that doesn't look at the patient**.
:::

The authors use macro-F1 because "stable" is so frequent, and that is right. But they don't show this comparison. A trivial baseline belongs in every table.

## Finding 2: more hits, more danger {#f2}

With GPT-5.4, ICU-Evo names a right action in 67.6% of the windows, 20 points more than search. At the same time, the dangerous share doubles from 23% to 47%.

::: {.warn}
**These danger numbers don't fit together.** In the larger collection (Table 4), the rise doesn't appear: 9.6% with search, 9.0% with ICU-Evo. Tables 5 and 6 split the same windows by disease. The five groups hold 82% of the stays, and ICU-Evo has 9% to 18% in each of them. To reach the 30% and 47% of the main table, the remaining 18% of the stays would need a dangerous share of more than 100%. The other columns, such as the named problems, fit well. So there is a mistake somewhere, or the shares are averaged in a way the paper doesn't explain. (My calculation.)
:::

The authors looked at these cases. The agent recognises a part of a syndrome and then recommends the **whole treatment package**, before anybody has checked what speaks against it. Most cases concern blood pressure drugs, fluids, blood thinners and ventilation. These are the drugs that save lives and can kill.

The second pattern is **anchoring**. An early idea about the patient stays in the memory and colours everything later. When they removed the part of the memory in which the agent keeps its personal theories about the patient, one of the models became better.

There is a table in the appendix that deserves more attention:

| Gemini 3.1 Pro with... | Problem named | Right action named | Dangerous share |
|:-----|:--:|:--:|:--:|
| the current window | 0.459 | 0.395 | 0.151 |
| the current window plus a **simple summary** of the past | 0.732 | 0.525 | **0.081** |
| the complete agent ICU-Evo | 0.823 | 0.676 | 0.300 |

*From Table 9.*

::: {.take}
A plain summary brings most of the gain in naming the problems, and in this table its advice is the **least dangerous of all**. If the danger numbers of ICU-Evo are right (see the warning above), I would rather put the summary next to a bed. The appendix says in one sentence that more hits come with more danger. The main text mentions only the gains.
:::

:::: {.check}
::: {.q}
An agent gives ten suggestions, another one three. Which measures favour the first one, and what protects against this?

Hit rate and recall rise with the number of suggestions. The dangerous share, or a limit such as "five suggestions" for all, protects against it. The paper uses both.
:::
::::

## Finding 3: the gap to the Oracle, and what it means {#f3}

The same model reaches an F1 of 0.99 on the patient's status when it knows the whole course, and 0.37 when it has to decide in the moment. The authors conclude: the knowledge is there. What is missing is putting the pieces together over time.

::: {.demo #ceiling title="how good can anybody be without knowing the end?"}
:::

::: {.take}
The conclusion goes further than the data. "Knowing the end" and "deciding now" are two different tasks. Whether a patient is getting worse is easy to see when you know that they died two hours later. A part of the gap can't be closed by any agent, and by no doctor either. To know how large this part is, you need doctors who judge the same windows **without** the end. This experiment is missing, and it would be the most valuable addition.
:::

### Judging with hindsight

There is a second problem, and medicine has known it for a long time. In a study from 1991, 112 anaesthetists judged cases of patients who had been harmed. Each case existed in two versions that differed only in the ending: temporary or permanent damage. When the doctors knew of permanent damage, they rated the **same** care as appropriate about 30 percentage points less often [@caplan1991].

In RealICU, all five reviewers know whether the patient died. They agree with each other very well, with values of 0.83 to 0.99. But agreement doesn't help here: if all know the end, all have the same bias.

:::: {.check}
::: {.q}
Why does a high agreement between the reviewers not show that their labels are right?

Agreement shows that they judge in the same way. If a common cause, such as knowing the outcome, pushes all of them in the same direction, they agree on a biased answer.
:::

::: {.q}
How could you measure the bias in this dataset?

Give other doctors the same windows without the end, and compare. Or let one group see an invented good end and the other an invented bad end, as in the study from 1991.
:::
::::

## What came after {#after}

The paper is from May 2026 (this page uses version 2 from November). A search on 24 December 2026 found no separate follow-up study yet. Related work from the same environment:

| Paper | Connection |
|:-----|:--------|
| MedOpenClaw and MedFlowBench [@shen2026audit] | The same doubt for images: when an agent must also show **where** it saw something, its scores fall |
| DDX-TRACE [@pan2026ddx] | Scores the path to the diagnosis. Which examination is requested, and does the agent change its mind when the result comes? |
| NOAH [@susetzky2026] | The opposite approach, with one of the same authors: no language model with notes, but a model trained on hundreds of thousands of hospital stays that continues the course |

## My critique {#critique}

**What is good.** The definition of "right" is the most careful one I know in this area. The reviewers are senior doctors, at least two per window, with exact numbers on their agreement. Danger is measured separately. The authors tell openly where their own agent fails.

**Code and data.** There is a project page. MIMIC-IV requires training and a signed agreement, so the labels can only be used together with that access.

| No. | Problem | Evidence | How sure |
|:-:|:------------|:-------|:--:|
| 1 | No trivial baseline. "Always stable" has a higher accuracy than every system tested. | Own calculation from Section B.1 and Table 2 | High |
| 2 | No doctors under the same conditions as the agents. So nobody knows how good 0.46 is. | Not reported | High |
| 3 | Bias from knowing the outcome is addressed only in the prompt of the Oracle (p. 32), not for the doctors, not measured, and not in the limitations. | Appendix E.1; Caplan 1991 | High |
| 4 | Free text is compared by similarity of meaning. In the authors' own example, the warning names oxygen "above 95%", but adds that oxygen should be given only below 85%. The agent continues oxygen with a target of 88 to 92% and is counted as dangerous. Whether it is, is debatable. | Figure 12 | Low: one example |
| 5 | 94 patients, one run per system, no intervals. Windows of one patient are not independent. Small differences between systems mean nothing. | Limitations; Table 2 | High |
| 6 | 80% of the windows were chosen because a lot was happening. Half of the patients died, far more than in a normal unit. The numbers describe hard phases, not an average day. | Section 3 | High |
| 7 | The high danger values of ICU-Evo (0.300 and 0.473) can't be reconciled with Tables 3 to 6, where the same agent has 0.09 to 0.18. In the main table it also has exactly the same two values for actions (0.676 and 0.534) with Gemini and with GPT-5.4, and Gemini's doesn't fit Table 5 either. | Tables 2 to 6, my calculation | High that they don't fit, cause unknown |

## Ideas you can take from here {#ideas}

- **Doctors without the end.** Take 100 windows and five doctors who see only the past. Now you know the human value, the ceiling, and the size of the hindsight bias, all in one study. It needs access to MIMIC and a few friendly doctors.
- **"I don't know" as an answer.** In unclear windows, the best advice is to wait and measure. The prompts allow `insufficient_data` and fewer than five actions, but the paper doesn't report how often the agents used this. How does the trade between hits and danger change if silence is rewarded?
- **A better comparison of texts.** "Give", "stop" and "avoid" with the same drug are close neighbours for a language model's similarity. How often does this change the ranking of the agents? The published pairs would be enough to test it.
- **For any benchmark with experts:** what did the experts know when they set the labels, and does the model know the same? This question fits far beyond medicine.

## Check yourself {#quiz}

:::: {.check}
::: {.q}
Explain the idea of the paper to a nurse in two sentences.

For example: "Until now, computers were tested on whether they do the same as we did that night. Here, experienced doctors looked at the whole story afterwards and wrote down what would have been right and what would have been dangerous, and the computer is measured against that."
:::

::: {.q}
A company reports 60% accuracy on patient status in intensive care. What is your first question?

How often is the patient stable? With 63% stable windows, 60% is worse than saying "stable" every time.
:::

::: {.q}
What is the difference between a recommendation that is not on the list and one that is a red flag? Why does the paper separate them?

The first is useless or a matter of taste. The second can harm the patient. A single accuracy would treat both alike.
:::

::: {.q}
The Oracle agrees with the doctors in 90 to 99%. Name one reason to trust its labels and one to be careful.

For it: the agreement was checked against several doctors on hundreds of windows. Against it: it is the same model as one of the candidates, and it shares the doctors' knowledge of the end, so it copies their bias as well.
:::
::::

## Glossary {#glossary}

| Term | Meaning |
|:----|:----------|
| Window | A half hour of the stay that is judged |
| Hindsight annotation | Labels set by people who know the whole course |
| Behaviour imitation | Counting as right what was really done |
| Hit@5, Recall@5 | At least one of five suggestions is right; share of the right things that are among the five |
| HRR | Harmful recommendation rate: share of the suggestions that are on the red list |
| Macro-F1 | Average of the F1 values of all classes, rare ones count as much as frequent ones |
| Anchoring | Holding on to the first impression |
| Outcome bias | Judging a decision by how it ended |

## How to read the original {#reading}

1. Abstract and Figure 1, then Figure 2 with a real example (15 minutes).
2. Section 3 in full. The construction of the labels is the heart of the paper.
3. Table 2. Write "always stable: 0.63 and 0.258" next to it.
4. Table 9 in the appendix, on the simple summary.
5. The two case studies in Appendix D. Decide for yourself whether the marked advice is dangerous.
6. Skip Section 4 on the first reading, unless you build agents yourself.

Free on [arXiv](https://arxiv.org/abs/2605.13542), with a [project page](https://chengzhi-leo.github.io/RealICU-Bench/). This page was written from version 2 (36 pages, main text and appendices A, B and D read) on 24 December 2026. All numbers with their place: `src/papers/facts/P4.md`.
