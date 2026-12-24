---
title: "Starting in medical AI"
kicker: "OVERVIEW"
minutes: 5
summary: "A self-study path for someone who knows machine learning and wants to do research in medical AI, built around the work of Daniel Rückert's AI in Medicine lab at TUM."
---

## Start here {#start}

These pages take you from "I know machine learning" to "I can read the papers of this field, see what is missing, and talk about it". They follow the work of one large lab, because a real group shows better than any textbook how the parts belong together.

There are three kinds of pages:

- **Fast track:** a map of the lab, preparation for talking about research, and all medical words in one searchable list.
- **12 lessons:** the whole field at the same depth, from the hospital to the language model. Each has figures you can play with, small calculations by hand, questions with hidden answers, and open research questions.
- **8 papers:** one important paper for each part of the lab's work, explained and criticised.

```{=html}
<div id="progress-box"><p id="progress-text"></p><div class="progress"><i id="progress-bar" style="width:0"></i></div></div>
```

## Two ways through {#ways}

| | Fast track | Full path |
|:--|:-----|:-----|
| **When** | You meet people from the field in the next weeks | You want to do research |
| **Time** | About 10 hours, two hours a day for one week | About 30 hours, for example three hours a week for ten weeks |
| **How** | The "Fast track" line at the top of every lesson, plus papers P3, P5 and P6 | Everything, in the order below, with all exercises |
| **Result** | You can follow a conversation in every area and ask good questions | You can read new papers alone and have a first idea of your own |

The hour-by-hour plan for the fast track is in "Ready to talk about research", section 2.

**For the full path,** read a paper right after the lesson it belongs to:

| Week | Lessons | Paper |
|:-:|:-------------|:------------|
| 1 | 1 Medicine for ML people, 2 Judging a model | |
| 2 | 3 How images are made, 4 Segmentation | |
| 3 | 5 Registration | P1 Free-form registration |
| 4 | 6 From signal to image | P2 Implicit representations for heart MRI |
| 5 | 7 Learning from few labels | P3 What CT foundation models see |
| 6 | 8 Patients over time | P4 RealICU |
| 7 | 9 Why models fail | |
| 8 | 10 Language models and agents | P5 Dynamic red-teaming |
| 9 | 11 Privacy | P6 Unequal privacy risk |
| 10 | 12 Explanations and doubt | P7 Equally valid models, P8 Baselines for attribution |

## Fast track pages {#fasttrack}

[[PAGES fast_track]]

## Lessons {#lessons}

[[PAGES lessons]]

## Papers {#papers}

[[PAGES papers]]

## How to use a lesson {#how}

1. **Read with a pen.** Do the worked examples yourself before you read the solution. This is slower and it is the point.
2. **Answer before you open.** If you couldn't say it aloud, read the section again.
3. **Play with the figures until something surprises you.** Then explain the surprise in one sentence.
4. **Write three lines after each lesson:** what I learned, what I doubt, what I would test. After twelve lessons you have the raw material for a research idea.
5. **Don't finish everything.** If one lesson pulls you in, follow it into the papers. That is what the path is for.

## From reading to research {#research}

Reading alone doesn't make a researcher. These five steps do, and each is small enough to finish.

| Step | What you do | Time | What you have then |
|:-:|:-----------|:---:|:-------|
| 1 | **Criticise.** One page on one paper, with the ten points from Lesson 2, section 7 | an evening | Practice in reviewing |
| 2 | **Rebuild.** One figure or table of a paper with public code and data | a weekend | You know what papers leave out |
| 3 | **Disturb.** Change one thing: another dataset, a simpler baseline, another random seed | a week | Often a first real finding |
| 4 | **Ask.** Show the result to someone from the field, with one question | an email | Contact on the basis of work |
| 5 | **Write.** Four pages for a workshop | a month | Your first medical AI paper |

Every lesson ends with open questions that fit steps 3 to 5.

**Two things take weeks of waiting, so start them early:**

- **Access to patient data.** Datasets such as MIMIC-IV are free, but you need an approved account and a training certificate. Lesson 1 explains how.
- **A clinician to talk to.** Half an hour with a doctor who reads scans every day will change your ideas more than ten papers.

## About these pages {#about}

The pages were written with an AI assistant in December 2026. References were checked against the publishers' registry, and quoted numbers against the papers. Then four other AI reviewers read all lessons, the papers and the interview page against the sources, and about 140 passages were corrected. No human expert has checked them yet. Demos use made-up numbers and say so. What is a judgement and not a fact is marked "My take".

Errors are still possible. When something matters, for your research or for a patient, open the source. Law, approvals and the state of the art change quickly, so look at the year next to such statements.

Nothing here is medical advice.
