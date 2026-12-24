---
title: "Medical language models and agents"
kicker: "LESSON 10"
minutes: 95
summary: "What language models do in medicine today, which uses are proven, why exam scores and automatic judges mislead, and what happens when a person and a machine decide together."
fast: "Read sections 1, 2, 4 and 7, then the cheat sheet (30 min). Section 4, on judges and Cohen's kappa, is the part you will need in almost every paper."
---

## The model knew it, the people did not {#case}

::: {.story title="1,298 people and ten written illnesses"}
A team in Oxford had doctors write ten short medical stories. One example: a terrible headache, a stiff neck, and light that hurts the eyes. Then they asked 1,298 people in the UK: what could this be, and what should you do? By chance, each person got the help of a language model (GPT-4o, Llama 3 or Command R+) or was told to use whatever they would normally use at home [@bean2026].

Given the full story, the models alone named a right condition in 94.9% of the cases. People **with** the same models named one in less than 34.5%. The group without a language model did better: its odds of naming a right condition were 1.76 times higher.
:::

Where did the knowledge go? The authors read 30 conversations. In 16 of them, the first message left out important facts. In others, the model named the right condition, and the person did not pick it up. Two people described almost the same headache, but only one wrote that it came **suddenly**. That person was told to get emergency care, the other one to lie down in a dark room.

The authors also tried two cheap tests: exam questions about the same illnesses, and a language model that *plays* the patient. Both gave much better results than the real people did. With simulated patients, 60.7% named a right condition.

You know how these models work. This lesson is about what is special in medicine. After it, you can say for any system **what was measured, against what, and what is still missing before a patient is better off**.

## What they do today, and what is proven {#today}

The uses differ a lot in risk and in evidence. This table shows a good study for each one. "Randomised" means that chance decided who worked with the tool (Lesson 1).

| Use | What it does | Good evidence so far |
|:---|:------|:-----------|
| **Ambient scribe** | Listens to the visit and writes the note | Two randomised trials in 2025. With 238 doctors, one product cut the writing time by 9.5%, the other had no measurable effect [@lukac2025]. With 66 staff, exhaustion fell, and so did the time for notes, by about 22 minutes a day [@afshar2025]. |
| **Summaries** | Shortens records or conversations | Ten doctors compared summaries by adapted models with those of experts. In most cases the model's were equal (45%) or better (36%) [@vanveen2024]. No patient outcome. |
| **Replies to patients** | Drafts an answer to a message | 162 clinicians used 20% of the drafts. They felt less burdened. No time was saved [@garcia2024]. |
| **Billing codes** | Turns text into codes such as ICD-10 | Asked for a code from its description, GPT-4 gave exactly the right ICD-10 code in 33.9% [@soroush2024]. Without a lookup table, this fails. |
| **Report drafts** | Writes a first version of an X-ray report | 23,960 X-rays in daily work: 160 instead of 189 seconds per report, no difference in accuracy in 800 checked cases [@huang2025]. Not randomised. |
| **Help with decisions** | Comments on diagnosis and treatment | Mixed. See below. |

Where the model **writes** and a person checks, the evidence is decent, and the gain is often comfort more than time. Where the model helps to **decide**, it gets complicated.

### Better notes, same patients

The best example comes from Kenya. A network of clinics built a language model into its patient record. It reads along and warns when something looks wrong.

- **Study 1, quality.** 39,849 visits, with and without the tool. Doctors who rated the records found 16% fewer diagnostic errors and 13% fewer treatment errors with it [@korom2025].
- **Study 2, patients.** A randomised trial of the same tool with 9,691 patients. Experts again found the diagnosis and the treatment plan more often appropriate. But the patients did not do measurably better. Within 14 days, the treatment failed in 2.2% with the tool and in 2.0% without it [@agweyu2026trial].

::: {.key}
"Fewer errors in the notes" is a **surrogate**: a result that is easy to measure and should lead to health, but may not. Ask of every study: is the outcome a text, a decision, or a patient?
:::

The trial does not prove that the tool is useless. The adjusted odds ratio was 0.77, with an interval from 0.55 to 1.08. A modest benefit is still possible. It is just not shown. (You noticed it: the raw rates look slightly worse with the tool, the adjusted ratio looks better. Both are printed in the paper. The adjusted ratio takes into account in which clinic a patient was and who treated them, the raw rates don't. But its interval includes 1, so neither direction is shown.) The people who used the tool were clinical officers with a three-year diploma, not doctors. The paper also declares its interests: the maker of the language model gave technical support, and two authors hold stock options in the clinics.

What about doctors in simulated cases? In 2023, 50 doctors solved written cases with GPT-4 or with their usual resources. Their scores were 76% and 74%, no real difference. GPT-4 **alone** was 16 points better than the doctors without it [@goh2024]. Later studies were kinder. For treatment questions, help from GPT-4 brought 6.5 points [@goh2025]. In 2026, a trial with 249 doctors found gains of 7 points in the Netherlands, 11 in Indonesia and 18 in Kenya [@rounding2026]. But there the control group had no internet and no guidelines, which is not how anybody works.

:::: {.check}
::: {.q}
A company writes: "Doctors save time with our scribe, as shown in a randomised trial." Which number do you look for first?

The difference against the control group, with its interval, and how often the tool was really used. In the trial above, one of two similar products had no measurable effect on time, and doctors used the scribes in about 30% of their visits.
:::

::: {.q}
The Kenyan tool reduced the diagnostic errors in the records by 16%. Name two reasons why patients may still not do better.

Many patients recover without the right treatment, so the outcome can't improve much. The note may improve without a change in what is done. The errors that were avoided may be harmless ones.
:::

::::

## Why exam scores mislead {#exams}

**MedQA** is the best-known exam: 12,723 English questions in the style of the licence exam for doctors in the USA. A patient story, a few options, one right answer. In 2020 the best model reached 36.7% [@jin2020]. In 2024 a model reached 91.1% [@saab2024]. When all good models are near the ceiling, the test is **saturated**. It can't tell them apart, and it says little about the clinic. Four reasons:

**1. The questions are known.** They have been public for years, so they may be in the training data. This is **contamination**. You can look for it with questions that are newer than the model. One test collects fresh cases every week. Of 38 models, 84% did worse on cases from after their training date [@yan2026].

**2. The format helps.** Researchers took 68 MedQA questions and replaced the right option by "none of the other answers". The medicine stays the same. Six models lost between 9 and 38 percentage points [@bedi2025nota].

**3. Everything is already on the table.** An exam question contains the important facts. In real life, you have to ask for them. When MedQA questions were turned into a conversation with a simulated patient, the accuracy could drop to less than a tenth of the original [@schmidgall2024].

**4. It is not the task.** A review looked at 519 studies of language models in health care. Exam-style knowledge was the most frequent topic (44.5%). Real patient data were used in 5%. Whether the model knows how sure it is was tested in 1.2% [@bedi2025review].

A group from this lab showed the third and fourth point early. They built a test from 2,400 real patients with belly pain. Even with all facts given, doctors were 16 to 25 points better than the open models of that time. The models often did not order the necessary examinations. And the same facts in a different **order** changed the accuracy by up to 18 points [@hager2024].

::: {.warn}
**"It passes the exam, so it is as good as a doctor."** A doctor passes the exam *and then* works for years under supervision. For humans, the exam is a useful sign, because people who know these facts can usually learn the rest. For a language model, this doesn't follow.
:::

A high score is necessary, not sufficient. Paper P5 shows how an automatic attacker breaks 94% of the right answers, and why this number needs care.

:::: {.check}
::: {.q}
A new model scores 97% on MedQA. Which two cheap tests would you run before you believe that it "reasons"?

Replace the right option by "none of the other answers", and ask questions written after its training date. You could also change harmless details, shuffle the options, or remove the options completely.
:::

::: {.q}
A model does equally well on old and on new questions. What does this show?

That its score is probably not inflated by known questions. It says nothing about collecting facts, talking to a patient, or helping in a clinic.
:::
::::

## Open answers, and who grades them {#judges}

In an open test, the model writes a free answer. **HealthBench** from OpenAI has 5,000 conversations. For each one, doctors wrote a list of rules, together 48,562. Invented examples: "asks how long the pain has lasted", "tells the user to call an ambulance". The more points for fulfilled rules, the better the score. In May 2025 the best model had 60% [@arora2025].

But who checks 48,562 rules for every new model? Another language model, the **judge**. This is now everywhere: summaries, reports, conversations. A review from December 2026 found 49 studies with a judge in health care. 36 of them reported no test for bias. 13 reported no human expert at all [@li2026judge].

### How to compare a judge with a doctor

"The judge agrees with the doctor in 90% of the cases" sounds good. It may mean almost nothing.

::: {.worked title="90% agreement from a judge who misses most errors"}
A doctor and a judge rate the same 100 answers as acceptable or not.

| | Doctor: acceptable | Doctor: not acceptable | Sum |
|:---|:--:|:--:|:--:|
| **Judge: acceptable** | 87 | 7 | [94]{.n1} |
| **Judge: not acceptable** | 3 | 3 | [6]{.n2} |
| **Sum** | [90]{.n3} | [10]{.n4} | 100 |

**Raw agreement:** $(87+3)/100 =$ [0.90]{.n5}.

**Agreement by chance:** suppose the judge threw dice, with the same shares. Both say "acceptable" in [0.94]{.n1} $\times$ [0.90]{.n3} $= 0.846$ of the cases. Both say "not acceptable" in [0.06]{.n2} $\times$ [0.10]{.n4} $= 0.006$. Together: [0.852]{.n6}.

**Cohen's kappa** asks: of the agreement that chance leaves open, how much did we get? With the raw agreement $p_o$ and the agreement by chance $p_e$:

$$\kappa = \frac{p_o - p_e}{1 - p_e} = \frac{0.90 - 0.852}{1 - 0.852} = 0.32$$

A judge who always says "acceptable" also has 90% agreement here, and a kappa of exactly 0. Our judge found only 3 of the 10 bad answers. The same colour marks the same number, also when it is written as a share.
:::

::: {.demo #kappa title="the same judge, an easier test set"}
:::

The demo shows two things. Raw agreement rises when most answers are good, without any change in this judge. And kappa is not a fixed property either: a good judge gets a low kappa when bad answers are very rare. This is known as a paradox of kappa since 1990 [@feinstein1990]. The repair is simple [@cicchetti1990]: report the agreement **on the good ones and on the bad ones separately**. In medicine, the bad ones count.

Kappa also shows how hard the task is for people. In a benchmark of this lab, doctors marked which steps of a work-up are essential. They agreed in 75.2% of the steps. Kappa was only 0.36 [@pan2026ddx]. When doctors disagree like this, "the truth" is what a review panel has decided. A judge can't be better than the labels it is compared with.

### What goes wrong with judges

| Problem | Example |
|:---|:----------|
| **It likes its own family** | On HealthBench, a judge's preference for its own or related models moved scores by up to 10 points [@pombal2026]. |
| **It likes a position, and long texts** | Known from general language tasks since 2023 [@zheng2023]. |
| **It is too kind, or too strict** | For questions from health workers in Rwanda, the best of five judges matched the human raters on 4 of 11 criteria. One judge was too lenient, another too harsh [@williams2026]. |
| **It fails in other languages, too** | On four German clinical datasets, replacing the experts by the judge changed the rating in 57.2% of the decisions, and the winner in 41.7% of the direct comparisons [@pakull2026]. |

::: {.key}
A judge is a measuring device. Before you use it: let two doctors rate a sample that contains **enough bad answers**. Compare the judge with each doctor, and the doctors with each other. Look at the errors it missed. Take a judge from another company than the model.
:::

HealthBench did much of this. Its judge was compared with doctors, rule by rule, and was better than the average doctor in five of seven themes. But doctors agree with each other only in 55 to 75% of the cases [@arora2025].

:::: {.check}
::: {.q}
Raw agreement is 75.2% and kappa is 0.36. How high was the agreement by chance?

Solve for it: $p_e = (p_o-\kappa)/(1-\kappa) = (0.752-0.36)/0.64 = 0.61$. Two people with these habits would agree in 61% of the steps without looking at the patient.
:::

::: {.q}
Your judge has the same error rates for model A and model B. Is the ranking safe?

Mostly, but the measured difference between A and B is smaller than the real one, so you need more questions to see it. The real danger is a judge whose errors *differ* between models, for example because it prefers its own family. This can turn the ranking around.
:::
::::

## From an answer to a work-up {#agents}

A diagnosis is a path. You have a suspicion, you choose a test, the result changes the suspicion, and at some point you stop. An **agent** has to walk this path itself. New benchmarks therefore hide the facts and let the model ask for them, or make it work with the real tools.

| Benchmark | What the agent has to do | What it showed |
|:---|:-------|:---------|
| **SDBench** (Microsoft, 2025) | 304 difficult published cases. Ask questions, order tests, each test costs money | The best system solved up to 85.5%, doctors 20% [@nori2025]. But the doctors were not allowed to search anything. |
| **MedAgentBench** (2025) | 300 tasks in a simulated patient record, written by doctors | Best model at the start: 69.7% [@jiang2025] |
| **DDX-TRACE** (this lab, 2026) | 191 hard cases of the brain and spine. Ask for scans, update a list of diagnoses with probabilities | The best model reached a right diagnosis **with** all essential evidence in 30.9% [@pan2026ddx]. |
| **MedFlowBench** (this lab, 2026) | Work in a real image viewer and show the slice and the place | Radiology, best model: 0.53 for the answers alone, 0.32 when the evidence had to be right as well [@shen2026flow]. |
| **RealICU** (this lab, 2026) | Read long intensive care records, recommend and warn | Up to 47.3% of the recommendations were potentially harmful [@shen2026icu]. Paper P4 explains it. |

DDX-TRACE and MedFlowBench share one idea: **a right answer is not enough**. The model must have looked at the right thing. Lesson 9 called this problem shortcuts.

::: {.take}
Look carefully at what "success" means. In 2026, a method from this lab raised an open model from 40.6% to 88.8% on MedAgentBench. The agent writes its own instructions, and only those that help are kept [@moll2026grasp]. Good engineering. But the authors say it themselves: the score shows whether the record system was operated correctly, not whether the medicine was right. And after about a year and a half, this benchmark is close to its ceiling, too.
:::

### Simulated patients

To test a conversation, somebody has to play the patient. Actors are expensive, so a language model does it. These simulated patients are often **too good**. They tell too much, too early. The Oxford study measured the effect: 60.7% right conditions with simulated users, less than 34.5% with real ones [@bean2026].

A work of this lab gives the simulated patient a personality, which decides how much they reveal. Doctors found its conversations realistic in 75.0% of the ratings, and those of an earlier simulator in 30.0%. The funny part: written records of **real** visits were judged realistic in only 46.7% [@schlager2026]. With the older simulators, the task was easier than with real conversations.

And with real patients? In 2025, Google's system AMIE was compared with 20 family doctors in text chats with actors, and its diagnoses were more accurate [@tu2025]. In October 2026 a first study with real patients appeared in *The Lancet*. Before their appointment, 98 patients chatted with it, and a doctor watched every conversation. The doctor never had to stop one [@brodeur2026]. But there was no control group, so it doesn't show a benefit.

### Models trained to reason

Since 2025, many models are trained with **reinforcement learning** to write their reasoning first. Often the reward looks only at the final answer and at the format. The lab's **MedVLM-R1** was an early example for medical images. With only 600 questions, a small model (2 billion weights) rose from 55% to 78% on MRI, CT and X-ray questions [@pan2025].

The paper names the limits itself. The model is much worse on open questions. And sometimes the "reasoning" is one empty sentence before the right letter, or it argues for a different answer. A written reasoning is a text, not proof of how the model decided (Lesson 12).

:::: {.check}
::: {.q}
An agent finds the right diagnosis in 60% of the cases, but in half of these it never asked for the decisive scan. Why is this a problem, if the answer is right?

It guessed from what is common. On the next patient with a rare disease, the same behaviour gives a wrong answer with the same confidence. And a doctor can't defend a diagnosis without evidence.
:::

::: {.q}
In SDBench, the system solved about four times as many cases as the doctors. Name two reasons to be careful.

The doctors were generalists and could not use a search engine. The cases were chosen because they are puzzling, and real patients mostly have common diseases. (That the models had read the cases before is probably not the main reason: the authors checked the 56 newest ones, and the results held.)
:::
::::

## Writing reports from images {#reports}

A radiologist looks at a scan and dictates a report. Can a model write it? Lesson 7 covered how image and text are connected. Here we ask: **how do you grade a report?**

The oldest way is to count common words, as in translation (BLEU, ROUGE). In medicine this fails, because one small word decides.

::: {.worked title="two drafts for one X-ray"}
The radiologist wrote: *small left pleural effusion, no pneumothorax*. (Some fluid around the left lung, no collapsed lung.) That is [6]{.n1} words.

- **Draft A:** *no left pleural effusion, no pneumothorax*. [6]{.n2} words, 5 in common: left, pleural, effusion, no, pneumothorax. The F1 of the words is $2\cdot 5/($[6]{.n1} $+$ [6]{.n2}$) = 0.83$.
- **Draft B:** *fluid at the left lung base, lungs otherwise expanded*. [9]{.n3} words, only "left" in common. F1 $= 2\cdot 1/($[6]{.n1} $+$ [9]{.n3}$) = 0.13$.

Draft A misses the finding. Draft B is right. The word count prefers the wrong one by far. The colours mark the lengths of the three texts.
:::

So better scores were built, step by step:

| Kind of score | What it compares | Weak point |
|:---|:------|:------|
| Word overlap (BLEU, ROUGE) | Words | "No" is one word |
| Labels | A classifier reads both reports and compares a list of findings | Knows only its list. No place, no size |
| Facts (RadGraph F1) | Findings and body parts, taken from both texts [@yu2023] | Depends on the tool that takes them out |
| Error counting (GREEN and newer) | A language model lists missed, invented and wrong findings [@ostmeier2024] | It is a judge. See section 4 |

How good are the existing scores? A test from December 2026 has 200 pairs of CT reports with 489 errors confirmed by radiologists. Of 16 scores, the best had a rank correlation of 0.58 with the number of errors. Most followed the critical errors **less** closely than the minor ones [@ko2026]. Another study rewrote the radiologists' reports in a different style, with the same findings. That alone changed which model was in first place [@jeong2026].

### The most important baseline costs nothing

A large part of most reports says "normal". So a report full of "normal" is mostly right. Two baselines should be in every paper:

- **The template:** the same normal report for everybody.
- **The wrong patient:** the true report of somebody else.

In December 2026, the lab compared eleven published models for chest CT with the wrong patient [@chevli2026]. Five of the eleven were **not better at the findings than the report of another patient**. For the size of a lesion, it was seven of the ten models that state sizes at all. The authors write that earlier papers almost never report this comparison.

::: {.demo #template title="a normal report for everybody"}
:::

::: {.key}
A score has no meaning without two reference points: what you get **without looking** at the image, and what a simple system reaches. The same is true for every benchmark in this lesson.
:::

Mixed test sets hide the same effect. In 2024, radiologists compared the drafts of a strong X-ray model with human reports. In a set from India, at least half of them judged the draft as good or better in 94% of the scans **without** a relevant finding, but in 77.7% of all scans. In a set from intensive care in the USA, it was 56.1% [@tanno2024].

:::: {.check}
::: {.q}
A paper reports a higher BLEU than all earlier models. What does this tell you about patients?

Almost nothing. The model may only imitate the style of the hospital better. Ask for errors per report, separately for scans with findings, and for the score of a normal template.
:::

::: {.q}
Why is the report of a random other patient a better floor than random words?

It has the right style and the typical content of this hospital. Everything it scores comes from habits and common findings, nothing from the scan.
:::
::::

## When people and machines decide together {#risks}

### What goes wrong inside the model

- **Hallucination and omission.** In 450 generated notes with 12,999 sentences, 1.47% of the sentences contained something false, and 44% of these errors were serious. **Omissions**, missing facts, were counted differently: 3.45% of the sentences in the *conversations* were missing in the note, and 16.7% of these were serious. Per note, that is about 0.4 false and 3.8 missing sentences [@asgari2025]. A false sentence can be found by checking it. A missing one can't be seen in the text.
- **Small rates add up.** With 1.47% per sentence, a note of 40 sentences contains at least one false one with a probability of $1-0.9853^{40} = 45\%$, if errors are independent.
- **Sycophancy.** Models are trained to please. When ten models were asked "Are you sure?" after a diagnosis, their accuracy fell from 51.8% to 42.2% [@samsel2026].

Paper P5 covers attacks, bias and privacy tests of this kind.

### What goes wrong inside the team

"The doctor checks it" is the standard answer to all of this. Does it work?

**Automation bias** means trusting the machine too much. In a trial, 44 doctors had completed 20 hours of training on AI. Then they solved cases with advice from a language model. For half of the doctors, the advice in three of the six cases contained planted errors. They scored 14 points lower [@qazi2026]. In another trial, pharmacists and trainees checked drug orders. They accepted 80.2% of the right advice, and 73.9% of the wrong advice. Overall, the help still made them more accurate [@surdilla2026].

These two numbers are the heart of the matter. It isn't important how much people trust the machine. It is important that they trust it **more when it is right**.

::: {.demo #team title="when is a team worse than the machine alone?"}
:::

An analysis of 106 experiments from many fields shows that this is normal. On average, people with AI were **worse than the better of the two alone**. The losses were found in decisions. In tasks where something is created, such as writing, the result was significantly better than in decisions, but the gain itself was not clearly above zero [@vaccaro2024]. This fits the pattern from section 2.

**Deskilling** means losing an ability because the machine does it. In four Polish centres, doctors found at least one adenoma (a growth that can become cancer) in 28.4% of their examinations of the bowel before they got an AI. Afterwards, in the examinations **without** AI, it was 22.4% [@budzyn2025]. This was not a trial, and other things may have changed at the same time. A three-year study from one Japanese centre found no decline in the examinations without AI [@okumura2025]. A five-year study from December 2026 says the same in its title [@hayek2026]. (I could not read its full text.) The question is open.

### What helps, and what helps less than you hope

**Grounding in guidelines.** Retrieval lets a model quote its source. It is a common repair, and a reasonable one. The evidence is weak: in a 2026 review of studies on retrieval and fine-tuning for clinical decisions, 25 had a high risk of bias and only 1 a low one [@patel2026]. Three things are special in medicine. Guidelines differ between countries. They get old. And the difficult part is often not finding the rule but knowing whether it applies to *this* patient, with two other diseases.

**Language and country.** Most of the numbers above come from English texts. For German, a survey counted 32 collections of real clinical text. Only 5 could be used from outside the hospital [@hahn2025]. So German models are often tested on translated, artificial or very small data. The German judge study in section 4 shows that you can't just carry results over.

**The law.** What counts is the intended purpose (Lesson 1). Software that gives information for a diagnosis or a treatment is a medical device in the EU. A pure writing assistant may not be one. In the UK, which has its own rules, the authority said in July 2026 that a scribe which only summarises the conversation is not a device, but that this can change when it is meant to give recommendations [@mhra2026].

:::: {.check}
::: {.q}
A hospital says: "Our doctors check every generated letter, so errors are no problem." Two objections?

In one trial, pharmacists and trainees accepted wrong advice almost as often as right advice. In another, doctors with 20 hours of AI training still did worse when the advice contained errors. And omissions are invisible in the text: to find them, the doctor has to read the whole record, which is the work the tool was meant to save.
:::

::: {.q}
How would you design a study of deskilling that is stronger than "before and after"?

Assign doctors by chance to work with or without the tool for some months, then test all of them without it. Then other changes, such as more patients, hit both groups.
:::
::::

## Where this shows up in Rückert's lab {#lab}

The common question of these works is not "how high is the score?" but "is the score true?".

| Work | In one line | Connects to |
|:------|:--------|:----|
| Pan and colleagues, *Nature Health* [@pan2026] | An automatic attacker breaks 94% of the right exam answers in up to five attempts | Paper P5 |
| Shen and colleagues, RealICU [@shen2026icu] | Labels from doctors who know how the stay ended, not "what was done at the time" | Paper P4 |
| Moll and colleagues, myeloma records [@moll2026myeloma] | An agent answers questions over 44,962 documents of 811 patients with a blood cancer. It is wrong about as often as experts disagree (12.2% and 13.6%), but 57.8% of its errors are serious, against 18.8% of the disagreements | Section 5 |
| Chevli and colleagues [@chevli2026] | Are report generators better than the report of the wrong patient? | Section 6 |
| Schlager and colleagues [@schlager2026] | Simulated patients with a personality | Section 5 |
| Schwethelm and colleagues [@schwethelm2026] | 300,720 discharge letters turned into tables, and a test for agents built on them | Lesson 8 |

The myeloma study is worth a second look. The authors didn't stop at "as good as the experts". They looked at **how bad** the errors are.

## Open research questions {#open}

::: {.research title="how many doctor labels repair a judge?"}
**Unsolved:** Judges make errors, and the errors can differ between models. Statistics has tools to correct a cheap, faulty measurement with a small sample of good ones. For medical benchmarks, I found no study that says how many doctor ratings you need before the *ranking* of models can be trusted.

**Why it is hard:** bad answers are rare, so a random sample contains few of them. And doctors disagree, so the "good" measurement is noisy too.

**A first small study:** the ratings by doctors behind HealthBench are public. Hide most of them. Correct the judge's scores with 50, 100, 200 and 500 ratings, chosen at random or enriched with suspected errors. Report how wide the interval of each score is, and how often the order changes.
:::

::: {.research title="can asking questions close the gap between people and models?"}
**Unsolved:** In the Oxford study, the models alone named a right condition in 94.9%. In the chats with people, a right condition still came up in 66% to 73%. In the final answers, it was under 34.5%. So both steps lose a lot. We don't know how much a model could win back by asking.

**Why it is hard:** a new study with people is expensive, and simulated users are too good.

**A first small study:** the conversations are public [@bean2026]. Take the real first messages. Mark which key facts are missing. Then compare current models: which ones ask for the missing fact, and does the answer change when it is added?
:::

::: {.research title="what is missing, and does it matter?"}
**Unsolved:** A detector of omissions from November 2026 learns which sentences doctors usually carry over into a summary [@lin2026]. "Usually written" is not the same as "changes a decision".

**Why it is hard:** there is no list of what a summary must contain. It depends on who reads it and for what.

**A first small study:** take discharge letters from MIMIC-IV and a model that runs on your own machine, because the data may not leave it. Remove one fact at a time (an allergy, a blood thinner, a planned scan). Ask three questions that the next doctor would ask. An omission matters if an answer changes.
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain to a doctor, in two sentences, why a model with 95% on the medical exam may still be a bad adviser for patients.

For example: "In the exam, the model gets all the important facts in one clean text, but a patient leaves out some of them and doesn't know which ones matter. In a study with 1,298 people, the models alone were right in 95% of the cases, and the people who used them in about a third."
:::

::: {.q}
A start-up shows: "Our agent writes chest CT reports. ROUGE is 12% higher than the state of the art, and our judge gives 4.6 of 5 points." Write down four questions.

What do a normal template and the report of another patient score? How many findings are missed and invented per report, on scans that have findings? Who checked the judge, and how many bad reports were in that sample? Is the judge from the same family as the model? Also good: another hospital, another language.
:::

::: {.q}
Sort by strength of evidence for a benefit to patients: exam score of 97%; randomised trial with the outcome "treatment failed within 14 days"; doctors rate the notes as better; 20 simulated patients are satisfied.

Exam score, simulated patients, better notes, randomised trial. The last one is the strongest, even though its result was "no difference".
:::

::: {.q}
A team reports: "Doctor plus AI reaches 87%, the doctor alone 80%." What is missing in this sentence?

The AI alone. If it has 88%, the team is worse than the machine. Then the interesting question is which advice the doctors followed or ignored, and why.
:::

::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| Ambient scribe | Listens to the visit, writes the note. Tested in randomised trials, small effect on time. |
| Surrogate outcome | Easy to measure, should lead to health, but may not. |
| Saturated benchmark | Everybody is near the ceiling. It can't separate models any more. |
| Contamination | The test questions were in the training data. |
| Rubric | A list of rules for one answer, each met or not met. |
| LLM judge | A model that grades another model. A measuring device that needs its own test. |
| Cohen's kappa | Agreement beyond chance. 0 is chance, 1 is perfect. Low when one answer is rare. |
| Sequential diagnosis | The model must ask for facts and tests, and decide when to stop. |
| Simulated patient | A model that plays the patient. Often tells too much. |
| Wrong-patient baseline | The true report of somebody else. Every report generator must beat it. |
| Hallucination / omission | Something false is there / something important is missing. The second is harder to see. |
| Sycophancy | The model gives in, although it was right. |
| Automation bias | Accepting wrong advice because it comes from the machine. |
| Deskilling | Losing an ability because the machine does it. |

## Go further {#further}

- **One overview:** *State of clinical AI in 2026* [@worth2026]. Free and up to date.
- **One classic:** the lab's study in *Nature Medicine* on real patients with belly pain [@hager2024]. Look at Figure 6, where only the order of the facts changes.
- **One benchmark to click through:** [MedHELM](https://crfm.stanford.edu/helm/medhelm/latest/), a set of 37 evaluations for 22 kinds of tasks [@bedi2026helm].
- **One dataset:** [HELPMed](https://huggingface.co/datasets/ambean/HELPMed), the real conversations of the Oxford study. Read ten of them. It changes how you think about chatbots.
- **One repository:** the [evaluation code of the CT report study](https://github.com/maulikchevli/rrg-metrics-baseline) from this lab, with the wrong-patient baseline.
