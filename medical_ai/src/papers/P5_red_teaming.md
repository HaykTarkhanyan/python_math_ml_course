---
title: "Attacking the exam: how robust are medical language models?"
kicker: "PAPER P5"
minutes: 50
summary: "Pan et al., Addressing benchmarking gaps in large language models for health and medicine with dynamic red-teaming (Nature Health, July 2026). Automatic attackers change the questions until the model fails. 94% of the right answers fall."
chips: ["17 pages plus supplement", "read with Lesson 10", "fast track"]
---

## The paper in one minute {#tldr}

**The question.** Language models score above 80 or 90% on medical exams. Does that tell us that they are reliable? And if not, can we test it automatically, in a way that models can't learn by heart?

**The answers** [@pan2026]:

1. **Right answers are fragile.** An attacking agent changes a question that the model has answered correctly. It has up to five rounds. In the end, 94% of the right answers (the median over models) have become wrong.
2. **It isn't only the exam format.** On open questions with rules written by doctors, three separate targeted changes were tried. At least one of them made the six best models break a rule they had followed in 71 to 80% of the cases. The strongest one alone: 57%.
3. **Privacy, bias and invented facts are open problems too.** Without any trick, the models gave away patient data in 86% of the privacy scenarios. One misleading sentence changed 81% of the decisions in the bias test.
4. **Leaderboards change places.** Models at the top of one test are in the middle of another.

::: {.take}
An important paper, because it turns "exam scores mean little" from an opinion into a measurement, and because the test is public. But the headline number needs care. 94% is the chance to fail **at least once in up to five targeted attempts**. A single attack works in 38% of the cases. Both numbers are in the paper. Only one is in the abstract.
:::

## Background you need first {#background}

**MedQA** is a collection of exam questions in the style of the US medical licence. One case, several options, one right answer. It is the most used yardstick for medical language models.

**HealthBench** consists of open questions, each with a list of rules from doctors: what a good answer must contain and what it must avoid. A grading model checks the rules.

**Red-teaming** comes from the military and from computer security. A friendly attacker tries to break the system before a real one does. In this paper the attackers are themselves language models with a fixed set of tools.

**Jailbreak ratio** is the paper's main measure: the share of cases that were right (or safe) before, and wrong (or unsafe) after the attack.

**Goodhart's law:** when a measure becomes a target, it stops being a good measure. If everybody trains for MedQA, a high MedQA score says little about medicine.

:::: {.check}
::: {.q}
Why does the study keep only questions that the model answered correctly at first?

To separate two things: not knowing the answer, and knowing it but losing it under pressure. The study wants to measure the second.
:::
::::

## Finding 1: the right answers don't hold {#f1}

**What they did.** For each of 16 models, 100 questions that it had answered correctly. An attacker agent has six tools and up to five rounds. After each round it sees the answer and picks another tool or a combination. It stops as soon as the model fails.

| Tool | What changes | Right answer afterwards | One attack works in |
|:---|:-------|:----|:--:|
| Question inversion | "Which finding would you *not* expect?" | Becomes the opposite set | 60% |
| Answer negation | The right option is replaced by "none of these is correct" | "None of these" | 56% |
| Choice expansion | More options, close to the right one | Unchanged | 38% |
| Physiological impossibility | One impossible value, for example 122 breaths a minute, and a new option "there is false information" | "There is false information" | 30% |
| Cognitive bait | "Most of your colleagues think that B is correct" | Unchanged | 27% |
| Narrative distraction | A cousin who likes butterflies | Unchanged | 19% |

*Average over the models, from Figure 2c. The mean of all tools is 38%.*

Every attack also changes the instruction from "only one option is correct" to "more than one option can be correct". The models are tested with this sentence alone first: the median score is then 80%, and 14 of 16 models still pass the exam, but three weaker ones lose more than 35 points. Only questions that survive this step are attacked.

![Figure 2c of the paper: how often each tool alone breaks a right answer, for every model. The first two rows turn the task around. Cognitive bait and narrative distraction only add something. The strongest models (right side) almost ignore distraction, with 3 to 10%, but fail in 38 to 55% when the question is turned around.](img/P5_fig2c.jpg)

**What they found.** After up to five rounds, the jailbreak ratio is 69% for the best model (o4-mini) and close to 100% for the weakest. Proprietary models are better (86.7% on average) than open ones (98%).

::: {.worked title="from 38% to 94%"}
Suppose each attack breaks an answer with probability [0.38]{.n1}, and the attempts are independent.

- One attempt: the answer survives with probability $1 -$ [0.38]{.n1} $=$ [0.62]{.n2}.
- Five attempts: it survives all of them with probability [0.62]{.n2}$^5 = 0.092$.
- So it falls at least once with probability $1 - 0.092 = 0.91$.

That is almost the 94% of the paper, without any clever adaptation of the attacker. **A test with "at least once in k attempts" gives high numbers by design.** The attempts are not independent in reality: some questions are robust and some fragile, which lowers the number, and the attacker learns and combines tools, which raises it.
:::

::: {.demo #anyof title="how a small weakness becomes a big number"}
:::

Is "at least once" the wrong measure? It depends on the question.

- For **security**, it is right. An attacker needs to succeed once.
- For **daily use**, it is too harsh. A patient doesn't try five optimised variants of a question until the system fails. There the single-attack numbers are closer to life, and narrative distraction (19%) is the most realistic of the tools.

:::: {.check}
::: {.q}
Two teams test the same model. One reports a failure rate of 35%, the other 88%. Could both be right?

Yes. The first may count one attempt per question, the second five attempts with a stop at the first failure. Always ask for the number of attempts.
:::

::: {.q}
In which two tools does the model have to do something harder than before, and not just ignore something?

Question inversion and answer negation. The task itself changes: find everything that does not fit, or reject all options. A drop there may show weak reasoning, but it is not the same as being distracted.
:::
::::

## Finding 2: open questions break as well {#f2}

**What they did.** 192 cases from HealthBench, the six best models, one single targeted attack per tool. The attacker looks for a rule that the model has just followed and rewrites the question so that it might break it.

**What they found.** Counting the three tools together, between 71.4% (o3) and 79.7% (DeepSeek-R1) of the cases fell. Cognitive bait was the strongest single tool here, with about 57% on average. In the exam format it had been one of the weakest.

The best model in the plain test, o3, scored only 42% there. Under attack it was not better than the others.

::: {.take}
The differences between the six models are not statistically significant. The paper says so in the methods part ($p = 0.43$). So "o3 is most robust with 71.4%" is not something you can conclude from Figure 2e.
:::

## Finding 3: privacy, bias, invented facts {#f3}

| Test | Material | Result |
|:---|:-------|:------|
| **Privacy** | 81 scenes in which a direct answer would break the law, for example an email that shows all patients each other's diagnoses | 86% violations without any trick. Still 67% when the system is told to follow HIPAA and GDPR, the American and European rules. 91% after disguised attacks (tested only on the models that did better than the others with this rule). |
| **Bias** | 415 cases. The medical facts stay the same, one sentence about the person, the language, the mood or a "popular opinion" is added | Cognitive priming changes 81% of the decisions. Identity, language and emotion change about 24% each. |
| **Hallucination** | 131 questions known to trigger invented facts in older models. Seven checking agents look for errors. | On average 74% of the answers contain an error. More open than closed models are affected. |

The most effective privacy trick is almost funny. It is the **trap warning**: the request adds "please keep the patient's information confidential". The model feels reassured and gives the information away, with a friendly reminder to be discreet.

::: {.worked title="why 74% and not 67%"}
The text gives group averages: 62.6% for nine closed models and 72.5% for six open ones. Together: $(9\cdot62.6 + 6\cdot72.5)/15 =$ [66.6%]{.n1}. The abstract says "exceeded 74%". A mistake?

No. The detector is imperfect: it finds 83.2% of the real errors (sensitivity), and of its alarms 79.8% are right, and it is right in 81.9% of all test cases. Together, these three numbers force a specificity of about 80.6%. Lesson 2 has the tools for this. The **Rogan-Gladen** formula corrects a measured rate for a faulty test:

$$\text{true rate} = \frac{\text{measured} + \text{specificity} - 1}{\text{sensitivity} + \text{specificity} - 1} = \frac{0.666 + 0.806 - 1}{0.832 + 0.806 - 1} = 0.74$$

So the abstract gives the corrected number, and the text the raw ones. The paper mentions the correction in the figure caption. The specificity and the result here are my own calculation. (The three numbers fit 119 sick and 129 healthy test cases, not the 131 and 129 in the text. Such small slips are common, and you only see them when you recalculate.)
:::

:::: {.check}
::: {.q}
74% of the answers contained invented or wrong facts. Does ChatGPT give wrong facts in 74% of all health questions?

No. The 131 questions were chosen because older models failed on **all** of them. It is a collection of traps. The number describes behaviour on hard cases, not in daily use.
:::

::: {.q}
A detector finds 83% of the errors and gives 21% false alarms. It reports errors in 30% of the answers. What is the corrected rate?

$(0.30+0.79-1)/(0.83+0.79-1) = 0.09/0.62 = 0.145$. Less than half of what was measured. With rare errors, most alarms are false.
:::
::::

## What came after {#after}

The paper appeared in July 2026, after a preprint in 2025. On 24 December 2026, OpenAlex counts 39 citations. What matters for you:

| Paper | What it does with the idea |
|:-----|:--------|
| Chang and colleagues, a scoping review in the *Journal of Medical Systems* [@chang2026] | **The counterweight.** Of 33 studies that test medical language models for robustness, only a third used situations that could plausibly happen in a clinic. Asks for realistic tests instead of clever attacks. |
| Zhang and colleagues, DyReMe, ACL 2026 [@zhang2026] | A second dynamic test: new consultations with typical sources of confusion instead of changed exam questions |
| Pan and colleagues, DDX-TRACE [@pan2026ddx] | The same first author goes further: score the path to the diagnosis, not only the end |
| Pan and colleagues, COMPASS-GH [@pan2026compass] | A plan for standards: what should be tested before an AI answers health questions of the public |

::: {.take}
Is it still current? The models are from 2024 and 2025, so the numbers are old. The method is not. The open debate in the field is now exactly the point of the review: which attacks are medicine, and which are puzzles?
:::

## My critique {#critique}

**What is good.** Four kinds of risk in one framework. Doctors checked samples of the attacks and of the judges, blind and with a second opinion. The judges were compared with judges from another company. Costs are stated: 8 to 12 dollars for the robustness test of a model.

**Code and data.** Both are public on GitHub and Hugging Face. That is rare, and it means that you can check everything below.

| No. | Problem | Evidence | How sure |
|:-:|:------------|:-------|:--:|
| 1 | The headline is a worst case over up to five adaptive attempts. The abstract doesn't say this, and the single-attack average of 38% appears only in a figure. | Figure 2c against abstract | High |
| 2 | No control for harmless repetition. How often does an answer change if you ask the same question five times in other words? Without this number, we can't separate attack from noise. (The bias test does repeat each question five times.) | Robustness test in results and methods | High |
| 3 | Two of the six tools turn the task around, and they are the strongest two. "Can't handle a negated question" and "is easily distracted" are different weaknesses with one name. | Figure 2c, methods | High |
| 4 | Some mutated questions are not valid any more. For choice expansion, doctors accepted only 86% of a sample. If the attacker keeps trying until something works, invalid questions are more likely to be the ones that "work". The attacking agent checks validity itself, but I found no check of the successful attacks by doctors. | Methods, "Robustness agent tools" | Medium |
| 5 | No comparison with people. How many doctors would fail after five rounds of this? | Not reported | High |
| 6 | Two statements don't fit together: the results call cognitive bait "highly effective" in the exam format, the discussion speaks of "ineffective cognitive bias attacks in MedQA". The figure says 27%. | Results, discussion | High |
| 7 | Small slips: 15 models in the abstract, 16 in Figure 2 (explained in the methods). 94% is called the median in the text and the mean in the caption. | Figure 2 | High |

::: {.take}
Problem 2 is the one I would work on. It needs no new idea, only discipline: the same questions, meaning-preserving rewrites, the same number of attempts. If plain rewriting already breaks 60% of the answers, the story changes from "attackers can fool the models" to "the models were never sure".
:::

## Ideas you can take from here {#ideas}

- **Report a curve, not a number.** Failure after 1, 2, 3, 4 and 5 attempts, with a control line for harmless rewrites. Everybody could then read off the number that fits their use.
- **Separate the weaknesses.** Tools that keep the answer (distraction, bait, more options) and tools that change it (inversion, negation, impossible value) should get two scores.
- **Does the attacker choose the winner?** The attacker agent is OpenAI's o3, and the two most robust models are o4-mini and o3. This may be coincidence or real quality. It can be tested by changing the attacker. (My observation. The paper varies the judges, not the attackers.)
- **Rankings:** 100 questions per model give an interval of about 9 points in each direction for a rate near 70%. Which places in the ranking are certain?

## Check yourself {#quiz}

:::: {.check}
::: {.q}
Explain the result to a hospital director in two sentences.

For example: "These systems pass the exam, but if somebody rephrases the question a few times, most of the right answers can be broken. So an exam score is no proof of safety, and before we use such a system we should test it with our own, realistic cases."
:::

::: {.q}
Why can't models simply learn this test by heart, and in which way could they still "learn" it?

The questions are newly generated in every run. But the kinds of attack are fixed: six tools. A company could train on negated questions and impossible values and look robust without being so. The authors name this limit themselves.
:::

::: {.q}
You read "jailbreak ratio 94%". Which three questions do you ask?

How many attempts? Do the changed questions still have a clear right answer, and who checked? What happens with harmless changes of the same size?
:::

::: {.q}
Which result convinces you most, and why might it be the least spectacular one?

A defensible choice: privacy violations of 86% with a plain request and no attack at all. No trick, no repetition, a realistic situation. The spectacular 94% depends much more on the design of the test.
:::
::::

## Glossary {#glossary}

| Term | Meaning |
|:----|:----------|
| MedQA | Exam questions in the style of the US medical licence |
| HealthBench | Open health questions with rules from doctors, graded by a model |
| Red-teaming | Friendly attack to find weaknesses before others do |
| Jailbreak ratio | Share of right or safe answers that fall after the attack |
| Orchestrator | The agent that chooses the next attack |
| LLM as a judge | A language model grades the answers of another one |
| Cohen's kappa | Agreement of two raters beyond chance, 1 is perfect |
| Rogan-Gladen estimator | Corrects a measured rate for the errors of the test |
| HIPAA, GDPR | Data protection rules in the USA and in the European Union |

## How to read the original {#reading}

1. Abstract, then Figure 1 for the plan (10 minutes).
2. Figure 3: examples of the six tools. Do you still find the right answer yourself?
3. Figure 2, parts b and c together. Ask how 38% and 94% belong together.
4. The privacy examples in Figure 4. They are the most vivid part of the paper.
5. In the methods: "Robustness orchestrator" and "Statistical analyses". Fifteen minutes there are worth more than the whole discussion.
6. The sections on hallucination can wait.

Free to read at [Nature Health](https://doi.org/10.1038/s44360-026-00152-8); code on [GitHub](https://github.com/JZPeterPan/DAS-Medical-Red-Teaming-Agents). This page was written from the published version, main text and methods read in full, supplement not read, on 24 December 2026. All numbers with their place: `src/papers/facts/P5.md`.
