---
title: "Ready to talk about research"
kicker: "FAST TRACK 2"
minutes: 90
summary: "How to prepare for a PhD interview or a first meeting with a medical AI group: a ten-hour plan, your work in two minutes, how to discuss a paper, 26 questions with possible answers, and a drill."
fast: "Section 3 today (write your two minutes), sections 4 and 5 the day before, the drill on the morning itself."
---

## What they want to find out {#what}

Most of this page is my own judgement, not research. The facts about papers are cited.

A professor who hires a doctoral student decides about three or four years of working together. Your grades are already on the table. The conversation has to answer five other questions:

| What they ask themselves | How it shows |
|:----|:--------|
| Did you really do your own work, and do you understand it? | Follow-up questions, always one level deeper |
| Can you think about something new? | "What would you do if...?" |
| Do you see why medicine is different? | Whether you ask about patients, labels and use, before you talk about models |
| Can you be wrong without falling apart? | Their reaction when they disagree with you, and yours |
| Do you want *this*, or just any position? | Whether you know two or three of their papers and have a real question |

::: {.key}
Nobody expects you to know medicine or their whole field. They expect clear thinking about what you do know, and honesty about the rest. **"I don't know, but I would find out like this" is a good answer.**
:::

## The ten-hour plan {#plan}

Every lesson has a "fast track" line at the top that says which parts to read. With these, the whole field fits into about ten hours. Two hours a day for a working week is enough.

| Block | What | Minutes |
|:--:|:----------|:--:|
| 1 | Lab map, sections 1 to 4, then search one topic | 50 |
| 2 | Lesson 2, fast version (judging a model) | 30 |
| 3 | Lesson 1, fast version (medicine) | 30 |
| 4 | Paper P6 (unequal privacy risk) | 45 |
| 5 | Lesson 10, fast version (language models and agents) | 30 |
| 6 | Paper P5 (red-teaming) | 45 |
| 7 | Lessons 3 and 6, fast versions (images) | 60 |
| 8 | Lessons 4 and 5, fast versions (outlining, aligning) | 60 |
| 9 | Lessons 7 and 8, fast versions (foundation models, records) | 60 |
| 10 | Lessons 9, 11 and 12, fast versions (failure, privacy, doubt) | 75 |
| 11 | Paper P3 (what CT foundation models see) | 45 |
| 12 | This page, with the drill, speaking aloud | 90 |

If you only have three hours: blocks 1, 2, 6 and 12, and one paper by the person you will meet.

## Your work in two minutes {#pitch}

"Tell us about your thesis" comes in every interview. Most people start with the method and lose the room. Use this order instead:

1. **The problem, for someone outside.** One or two sentences, no technical word.
2. **Why it is hard, or why the obvious solution fails.**
3. **What you did.** One sentence for the idea, one for the data.
4. **One result, with a number.** The one that surprised you.
5. **What you still don't know.** This is the sentence that starts a good conversation.
6. **The bridge:** why this question also matters in medicine.

::: {.worked title="an invented student"}
1. "Hospitals want to know which patients will be back within a month, so that a nurse can call them."
2. "Models for this look accurate, but in a new hospital they often don't work, and nobody knows in advance when."
3. "I tested whether simple statistics of the new hospital's data can predict the drop. I used records from 12 hospitals and left one out each time."
4. "The surprise: the difference in *how often* a test is ordered predicted the drop better than the difference in the results."
5. "I don't know yet if this also holds for images, where there is no such thing as 'how often'."
6. "For a clinic this would mean a warning before the launch and not after."

Under 120 words, about one minute when spoken. You have a minute left for the first question. The numbers and the result are invented.
:::

Write yours down now. Then say it aloud three times. Cut every word that you wouldn't say to a friend.

### The bridge from what you know

You don't need medical experience to have something to offer. You need to show the connection yourself.

| If your background is... | then medicine has this question for you |
|:----|:--------|
| Benchmarks and evaluation | Medical leaderboards decide what gets built. Do their rankings survive harmless changes of the design? |
| Explainable AI | When is an explanation of a diagnosis true, and how would we notice if it isn't? There is rarely a ground truth. |
| Statistics | Few patients, many measurements, missing values with meaning, several hospitals. This is your home. |
| Language models | Notes, reports and guidelines are text. What happens when the note is wrong, copied or in German? |
| Computer vision | Images in 3D, tiny findings, five scanner brands, and labels that experts disagree on |
| Software engineering | Many models never leave the paper, because nobody builds the path into the clinic |

## Discussing a paper {#paper}

Sooner or later: "Have you read anything from our group?" Prepare two papers with this frame. Six sentences each, from memory.

1. **Question:** What did they want to know?
2. **Idea:** What did they do, in one sentence?
3. **Number:** What is the main result?
4. **What convinced me:** the strongest part of the evidence.
5. **What I doubt:** the weakest link, said politely and precisely.
6. **Next:** what I would try if it were my paper.

::: {.worked title="an agent that reads cancer records"}
The paper: an agent answers questions about long records of patients with multiple myeloma, a blood cancer [@moll2026].

1. "Can a language model answer questions about years of patient records as reliably as a doctor?"
2. "They gave an agent a library of written skills and let it search the record step by step, instead of reading everything at once."
3. "It agreed with the experts in 80.1% of 469 questions. The two standard ways of using a language model stopped at about 76%."
4. "They compared the errors with the disagreement between experts: 12.2% against 13.6%. That is the right comparison, because the experts are not perfect either."
5. "But when the system was wrong, the error was clinically serious in 58% of cases. For the experts it was 19%. So 'expert level' is true for how often it errs, not for how badly. And when a simpler method got the same skills, it came close, with 79.0%. The agent was clearly better only on the longest records. So is it worth its cost for the others?"
6. "I would try to predict *which* answers contain a serious error, so that a doctor checks those first."
:::

Look at sentence 5. Everything in it is printed in the paper's own abstract. You don't need to find a hidden mistake. You need to read to the end and think about what it means.

::: {.warn}
**The clever attack.** "I found a problem in your paper" as an opening makes everybody defend. Say what you liked, then ask: "I wondered about..., did you look at that?" It is the same content, and it starts a conversation.
:::

## Questions to expect {#questions}

Answer aloud before you open one. The answers are examples for the length and the level, not texts to learn. The drill at the end of this section picks at random.

### Medicine and machine learning

::: {.q}
What makes medical AI different from other machine learning?

Four things. Labels are opinions of experts or by-products of billing, so the truth is uncertain. There are few patients, even when there are many images. The data come from decisions: a test exists because somebody was worried. And errors have unequal costs, so accuracy is not enough. After that comes everything around the model: privacy, law, and whether anybody uses it.
:::

::: {.q}
A model has an AUC of 0.95. Would you use it in a clinic?

I can't say from that number. I would ask how common the disease is where it will be used, and what the PPV is at the chosen threshold. Then whether it was tested in other hospitals, whether the risks are calibrated, and what a doctor does differently because of it. A widely used sepsis model lost much of its reported performance when others checked it [@wong2021].
:::

::: {.q}
Your model works in Munich and fails in Berlin. What do you do?

First find out what changed: the scanner, the patients, how common the disease is, or how the label is defined. I would compare the inputs, then the errors in each subgroup, then the calibration. If only the calibration is off, a small local sample repairs it. If the model learned something about the hospital instead of the disease, repair is not enough and I need other training data.
:::

::: {.q}
What is shortcut learning? Give a medical example.

The model uses a feature that goes together with the label in the training data but has nothing to do with the disease. Networks for COVID-19 on chest X-rays learned from text markers and from the source of the image, so they failed on data from other places [@degrave2021]. You find it by testing on data where the link is broken.
:::

::: {.q}
How do you split the data if each patient has several scans?

By patient, so that nobody appears on both sides. If I want to know whether it works elsewhere, I split by hospital. If I want to know whether it works tomorrow, by time.
:::

::: {.q}
Only 300 labelled patients. What now?

Start with a simple baseline, to know what the data can give. Then a pretrained model with frozen features and a small classifier. Strong but realistic augmentation. Cross-validation with all patients and honest intervals. And I would ask the clinicians for weak labels, such as reports, and whether the question can be made easier.
:::

::: {.q}
When would you prefer logistic regression to deep learning?

With tables and a few hundred patients, nearly always as a first step, and often as the final one. It is easy to check, to recalibrate and to explain. Deep learning has to show that it adds something. For raw images, signals and text the situation is reversed.
:::

::: {.q}
What does calibration mean, and when does it not matter?

Among patients with a predicted risk of 20%, about 20 in 100 have the event. It matters whenever somebody reads the number or compares it with a threshold. It doesn't matter when only the order counts, for example to sort a reading list.
:::

::: {.q}
How do you know if a segmentation is good enough?

By what it is used for. If the tumour volume guides the treatment, I look at the error of the volume compared with the disagreement between two experts. For radiotherapy, the border matters. The Dice score alone hides both, and it punishes small lesions.
:::

::: {.q}
What is a foundation model good for in medicine, and what is it not?

It helps when labels are few and the task is similar to what it has seen. Frozen features can miss small, faint findings, because they are averaged away. So I would test it per finding, and against a simple model trained for the task.
:::

### Trust: privacy, explanation, language models

::: {.q}
Names are removed from the data. Is privacy solved?

No. A face can be reconstructed from a head scan, rare combinations identify people, and the trained model itself can leak who was in the data. In 2026 a study showed that, for some patients in some datasets, somebody who already has the scan can tell almost with certainty that it was in the training data, although the average attack is close to guessing [@knolle2026]. Protection needs rules for access, and for models methods such as differential privacy.
:::

::: {.q}
Explain differential privacy to a doctor.

"We add a controlled amount of noise while the computer learns, so that the result would be almost the same with or without you. So nobody can be much surer than before that you were in the data. The price is some accuracy, and rare patients often pay most of it."
:::

::: {.q}
A heat map shows that the model looks at the tumour. Are you convinced?

Not yet. The map may show the tumour because its edges are strong, whatever the model uses. I would check whether the map changes when the model's weights are randomised, whether the prediction changes when the tumour is removed, and whether the map also looks good in the cases where the model is wrong.
:::

::: {.q}
A language model passes the medical exam with 95%. What does that tell you?

That it handles exam questions: complete information, one right answer, possibly seen in training. A real patient gives incomplete and contradictory information, and somebody has to decide what to ask next. When test questions were changed step by step by an attacker, most of the answers that had been right before failed [@pan2026].
:::

::: {.q}
Would you use a language model as the judge of another one?

With care. It is cheap, so I can score everything, but it has preferences: for long answers, for its own style. I would first compare it with several clinicians on a sample, report the agreement next to the agreement between the clinicians, and check whether the ranking of the models depends on the judge.
:::

::: {.q}
Two models are equally good on average but disagree about one patient. What do you tell the doctor?

That our training data and this kind of model don't settle this case. The disagreement is information: it should be shown as uncertainty, not hidden by picking one model. How often this happens depends on the data and the model, and papers rarely report it.
:::

### Research judgement

::: {.q}
How would you start in a topic that you know nothing about?

One review, then the two papers it depends on, then the newest three. I rebuild one result, even a small one, because that shows me what the papers leave out. After two weeks I write one page: what is known, what is claimed, what I would test. Then I show it to someone who knows more.
:::

::: {.q}
Your result is negative after six months. What now?

First I make sure that it is really negative and not a bug or too few data: I test on a case where the method must work. If it stays negative, I ask what we learned. If many people believe in the method, a careful negative result is worth publishing. And I would have talked to my supervisor long before month six.
:::

::: {.q}
How do you choose a baseline?

The strongest simple method, tuned with the same effort as mine. And the trivial one: always the same answer, or age and sex only. If my method doesn't beat that clearly, there is nothing to report.
:::

::: {.q}
A doctor wants a model that predicts death in intensive care. What do you ask?

What would you do differently if you had the number? If the answer is "nothing", we shouldn't build it. If it is "start a treatment earlier", we need the effect of the treatment as well, not only the risk. There is also a danger: if a high risk leads to less care, the prediction makes itself true.
:::

::: {.q}
How do you use AI tools in your own research?

For code, for first searches and for criticism of my drafts. I check every reference and every number at the source, and I can explain every line that I hand in. I say it openly where a journal or supervisor asks for it.
:::

### About you

::: {.q}
Why a PhD and not a job in industry?

A good answer names something you can do only here: follow one question for years, publish it, work with patients' data and clinicians. A weak answer is only the title, or only that industry is boring.
:::

::: {.q}
Why medicine?

Be concrete and true. One experience, one project, one question that doesn't let you go. "To help people" is fine as the second sentence, not as the only one.
:::

::: {.q}
What was the hardest problem in your work, and what did you do?

They want to see how you work when it doesn't go well. Choose a real one. Say what you tried first, why it failed, what you changed, and what you would do earlier next time.
:::

::: {.q}
What can you not do well yet?

Name a real gap that matters for the position, and what you are doing about it. For example: "I have never worked with raw MRI data. I have started with the basics of reconstruction, and I would want to sit next to someone who does this daily."
:::

::: {.q}
Where do you want to be when you finish?

They don't expect a plan. They want to hear that you have thought about it. "I would like to have one question for which people come to me" is better than a job title.
:::

### The drill

::: {.demo #drill title="a random question, ninety seconds"}
:::

## Questions to ask them {#ask}

You are choosing too. Good questions show that you know how research works, and the answers matter for your life. Pick four.

- What would the first six months look like? Is there already a dataset?
- Who would I talk to every week?
- How do the clinicians take part: as co-authors at the end, or from the question on?
- How long does it take until a new person can access patient data?
- What did a former student struggle with most?
- How are the projects chosen? How much could I shape mine?
- What was a project that didn't work, and what happened to it?
- How is authorship decided?
- How long is the first contract, and what does an extension depend on? How much teaching is there?
- What would make you say after three years that hiring me was right?

::: {.take}
Ask to speak with one or two doctoral students alone. Ask them: "How often do you see your supervisor?" and "What would you change?" The pause before the answer tells you as much as the answer.
:::

## Mistakes that are easy to avoid {#mistakes}

| Mistake | Better |
|:---|:----|
| Calling a plan "a project I have started" | Say its real state: "I have the question and the literature, the experiments start in March." The next sentence is always "Show me". |
| Listing methods | Say what question each method answered |
| Praising the lab in general | Name one paper and what you learned from it |
| Guessing when you don't know | "I don't know. My first guess would be..., and I would check it by..." |
| Answering for five minutes | Ninety seconds, then stop. Let them ask. |
| Defending every weakness of your thesis | Name the main weakness yourself, before they do |
| No question at the end | Have four ready, because two will be answered on the way |

## One week before {#week}

1. Read the last two papers of every person who will be there. Fill in the six sentences of section 4 for one of each.
2. Record your two minutes on your phone. Listen once. It hurts, and it helps.
3. Do the drill three times with ten questions, aloud and standing.
4. Ask a friend from another field to stop you at every word they don't understand.
5. Prepare one page or three slides on your work, even if nobody asked for it.
6. Write down the one thing they should remember about you. Say it once at the beginning and once at the end.
