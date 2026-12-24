---
title: "RL for language models, explained"
kicker: "OVERVIEW"
minutes: 3
summary: "PPO and GRPO from zero, in three pages. One small example all the way through, every number calculated by hand, no earlier knowledge of reinforcement learning needed."
---

## What this is {#what}

Three pages that build on each other. Together they take about an hour and a half. You need to know what a language model is, what a gradient is, and what a softmax does. Nothing about reinforcement learning.

All three pages use the same question, "What is 17 + 25?", and a model that knows only four answers. So you can follow every step with a pocket calculator.

::: {.key}
**The whole story in five sentences.** Let the model answer, and look at the grade. Make good answers more likely and bad ones less likely, where "good" means *better than expected*. PPO asks a second model what was to be expected, and has a rule for how long old answers may be used. GRPO lets the model answer the same question eight times, and takes the average as the expectation. Everything else is repair work.
:::

## The pages {#pages}

[[PAGES pages]]

## How to read it {#how}

1. **In order.** Each page starts with the problem that the page before has left open.
2. **Calculate along.** The worked examples are short, and they are the point.
3. **At the end, explain the last table of page 3 aloud.** If that works, you have it. If not, you know which row to read again.

If you have only ten minutes: page 1, "The obstacle, and the way around it", then page 3, "The idea" and "The whole story on one page".

## About {#about}

Written in December 2026 with an AI assistant. The numbers of the running example are made up, and a script (`src/check_numbers.py`) recalculates all of them. The results of studies were checked in the papers. The settings of the library TRL are those of version 1.20 and will change.
