---
title: "Learning from a score"
kicker: "PART 1"
minutes: 30
summary: "The one idea behind all of RL for language models: let the model answer, look at the score, and make good answers more likely. Everything else repairs a problem that this idea creates."
---

## A teacher who only gives grades {#grades}

There are two ways to learn to write good answers.

**With an example.** The teacher shows you a perfect answer. You compare it with yours, word by word, and correct yourself. This is supervised fine-tuning. For every word, the model is told what the right word would have been.

**With a grade.** You write an answer yourself. The teacher reads it and says "7 out of 10". Nothing else. Not which sentence was good, not what you should have written.

Learning from grades sounds much worse. Why would anybody do it? For three reasons:

- **Often nobody can write the perfect answer, but anybody can judge one.** You can't write a great poem, but you know which of two you prefer. A long proof is hard to find and easy to check.
- **You learn from your own mistakes.** An example shows what somebody else would do. A grade tells you something about what *you* do.
- **You can become better than your teacher.** Copying ends at the level of the copy. A grade has no ceiling.

Reinforcement learning is learning from grades. That is the whole definition you need.

::: {.key}
**Supervised learning** says: "Here is the right answer, become more like it." **Reinforcement learning** says: "That one was good, do more of it. That one was bad, do less of it."
:::

## The words, translated {#words}

RL has its own vocabulary, made for robots and games. For language models, each word means something simple.

| RL word | For a language model |
|:---|:--------|
| Policy | The model itself. Given a text, it assigns a probability to each next token. |
| State | The text so far: the question and what has been written |
| Action | The next token |
| Episode, trajectory, rollout | One complete answer |
| Reward | The grade, normally one number at the very end |
| Environment | Almost nothing. The text just gets longer. |

So "sample a trajectory from the policy" means: *let the model write an answer*.

We will use one example on all three pages. The question is **"What is 17 + 25?"**. To keep it small, the model knows only four answers:

| Answer | Probability | Grade | |
|:---|:--:|:--:|:---|
| "42" | 0.30 | 1 | right |
| "32" | 0.50 | 0 | forgot to carry the one |
| "41" | 0.15 | 0 | slipped |
| "I don't know" | 0.05 | 0 | |

The model's favourite answer is wrong. On average it scores 0.30, because only "42" gives a point. **We want this average to rise.** That is the goal of all methods on these pages.

## The obstacle, and the way around it {#obstacle}

In normal training, you calculate a loss and follow the gradient back through the network. Try this here. The model produces probabilities. Then *a die is rolled*, and one answer comes out. Then somebody grades it.

The gradient can't get through the die. "32" was drawn or it wasn't. There is no "32, but slightly more like 42". And the grader may be a person, or a program that runs unit tests. You can't differentiate a person.

The way around is surprisingly simple. **Don't change the answer. Change how likely the answer is.** The probabilities are in front of the die, and they are perfectly differentiable.

So:

1. Let the model answer. Say it writes "42".
2. Get the grade: 1.
3. Ask: which way do I have to turn the weights so that "42" becomes more likely? This is a normal gradient. It is the same one as in supervised training with "42" as the target.
4. Take a step in that direction, **with a size given by the grade**.

As a formula, for an answer $a$ with grade $R$:

$$\text{step} \;=\; R \cdot \nabla \log \pi(a)$$

| Symbol | Meaning |
|:--|:--------|
| $\pi(a)$ | the probability that the model gives to answer $a$. "Policy" starts with p, hence the Greek p. |
| $\nabla \log \pi(a)$ | the direction in weight space that makes $a$ more likely |
| $R$ | the grade |

This method is called **REINFORCE**. It is from 1992, and it is the heart of PPO and GRPO.

::: {.key}
RL for language models is supervised fine-tuning **on the model's own answers**, where every answer counts as much as its grade says. A good answer pulls strongly. A bad one pulls little, or pushes away.
:::

If you remember one sentence from these pages, take this one. Nearly every trick that follows only changes *the number in front*.

:::: {.check}
::: {.q}
In supervised fine-tuning, where do the target answers come from, and which weight do they have? And in REINFORCE?

Supervised: from people or a better model, all with weight 1. REINFORCE: from the model itself, with the grade as the weight.
:::

::: {.q}
Why does the gradient go through $\log\pi(a)$ and not through the grade?

The grade is a number that comes from outside, after a random draw. It has no slope with respect to the weights. The probability of the drawn answer does.
:::
::::

## One step by hand {#byhand}

The four probabilities come from four scores (logits) through a softmax. For a softmax there is a neat rule: to make answer $a$ more likely, add to its logit $1-\pi(a)$, and subtract from every other logit its own probability.

::: {.worked title="the model says 42 and gets a point"}
The direction for "42" is:

| | "42" | "32" | "41" | "don't know" |
|:--|:--:|:--:|:--:|:--:|
| Direction | $1-0.30=$ [+0.70]{.n1} | -0.50 | -0.15 | -0.05 |

Grade 1, step size 1. Add these numbers to the logits, apply the softmax again:

| | "42" | "32" | "41" | "don't know" |
|:--|:--:|:--:|:--:|:--:|
| Before | 0.30 | 0.50 | 0.15 | 0.05 |
| After | **0.56** | 0.28 | 0.12 | 0.04 |

To check it with a calculator: multiply each probability by $e^{\text{direction}}$ and rescale. $0.30\cdot e^{0.7}=0.604$, and the others give 0.303, 0.129 and 0.048. The sum is 1.084, and $0.604/1.084=0.56$.

One lucky draw and one point, and "42" is now the favourite. Nobody has shown the model the right answer. It found the answer itself, by chance, and the grade told it to keep it.
:::

And if the model had said "32"? Grade 0, so the step is zero. **Nothing happens.** The model learns only from the draws that earn something. With this grading, a wrong answer isn't punished. It is just ignored.

This has a serious consequence. If the model never finds a right answer by itself, there is never a point, and it never learns. RL can only strengthen what the model already does *sometimes*. That is why one starts from a well-trained model, and why questions must not be too hard.

::: {.warn}
**"RL teaches the model new knowledge."** Mostly it doesn't. It moves probability between things that the model can already produce. It turns "sometimes right" into "usually right". That is a lot, but it is not the same as learning new facts.
:::

## Why this is the right direction {#why}

So far this is a plausible recipe. Is it also the true gradient of the average grade? Yes, and the proof is short.

The average grade is $J = \sum_a \pi(a)\,R(a)$: each answer's grade times its probability. We want the slope of this sum. The grades are constants, so:

$$\nabla J = \sum_a \nabla\pi(a)\,R(a)$$

There is a problem: this is a sum over **all** answers. A language model has more possible answers than there are atoms in the universe. We need an *average over drawn answers*, because this is something we can estimate by drawing a few. For that, $\pi(a)$ has to stand in front. So put it there, and divide by it again:

$$\nabla J = \sum_a \pi(a)\,\frac{\nabla\pi(a)}{\pi(a)}\,R(a) \;=\; \sum_a \pi(a)\,\big[\,R(a)\,\nabla\log\pi(a)\,\big]$$

The last step uses that the slope of $\log x$ is $1/x$ times the slope of $x$. Now it reads: *draw an answer, calculate the bracket, take the average.* The bracket is our recipe.

What does the division do? Without it, frequent answers would get an unfair advantage: they are drawn more often, so they are pushed more often. With the division, equal grades change nothing on average, however often an answer is drawn. Only *differences* in the grades move the model.

::: {.take}
If you have ever wondered where the log comes from: it isn't information theory. It is bookkeeping. The log is there because we learn from draws, and draws favour what is already likely.
:::

## Problem 1: everything gets praise {#baseline}

Now a small change with large consequences. A friendly teacher gives **11 points for a right answer and 10 for a wrong one**. The difference is the same as before: one point. The best policy is the same. But look at a single step.

The model says "32", which is wrong, and gets 10 points. The recipe makes "32" more likely, ten times as strongly as a right answer before. With a step size of 0.1, "32" rises from 0.50 to 0.67, and "42" falls from 0.30 to 0.18. **The model has learned the wrong thing.**

*On average* it still comes out right. "42" gets 11 and "32" gets 10, so over many draws "42" wins by a little. But the little difference drowns in the large common part. You need thousands of draws until it shows.

You know this from life. If everybody is told "great job!", nobody learns anything. The information is not in the grade. It is in the **difference to what was expected**.

The repair: subtract the average. If answers normally get 10.3 points, then 11 is a gain of 0.7, and 10 is a loss of 0.3.

$$\text{step} = (R - b)\cdot\nabla\log\pi(a) \qquad\text{with } b = \text{the average grade}$$

In practice nobody knows this average. It has to be estimated, and **PPO and GRPO differ mainly in how they do it.**

$b$ is called the **baseline**. And $R-b$, "how much better than expected", is called the **advantage**. This is the most important number in PPO and in GRPO.

::: {.worked title="with the baseline"}
Grades 1 and 0, average $b = 0.30$.

- The model says "42": advantage $1-0.30 =$ [+0.7]{.n1}. After the step (size 1): "42" rises from 0.30 to **0.48**.
- The model says "32": advantage $0-0.30 =$ [-0.3]{.n2}. After the step, "32" falls from 0.50 to **0.44**, and "42" rises to 0.34.

The wrong answer now teaches something as well. And with the friendly teacher (11 and 10, average 10.3), you get exactly the same two advantages, [+0.7]{.n1} and [-0.3]{.n2}. The inflation of the grades has disappeared.
:::

How much does it help? I calculated how strongly the push on "42" varies from draw to draw. The true average push is 0.21 in all four cases.

```{=html}
<div id="fig-spread"></div>
```

*How much a single draw scatters around the true direction (standard deviation). With the friendly teacher and no baseline, the noise is more than 20 times as large as the signal of 0.21.*

Is it allowed to subtract something, just like that? Yes. If you push *all* answers up by the same amount, weighted by how often they are drawn, the probabilities don't change, because they must add up to 1. A constant praise for everything has no effect on average. It only makes noise. So you can remove it for free.

:::: {.check}
::: {.q}
All answers in a batch get the grade 0.8. What does the model learn, with the baseline?

Nothing. All advantages are zero. That is right: there was no information about which answer is better.
:::

::: {.q}
An answer gets the grade 0.6. Is it made more or less likely?

It depends on the average. If 0.4 is normal for this question, the answer is praised. If 0.9 is normal, it is pushed down. The advantage is about "compared with what?".
:::
::::

## Problem 2: which token deserved it? {#credit}

A real answer isn't one action. It is hundreds of tokens, and there is one grade at the end. Suppose the model writes:

> 7 + 5 = 12. Write 2, carry 1. 1 + 2 + 1 = 4. The answer is 42.

Grade 1. Which part earned it? With the simple recipe, every token gets the same praise, "The answer is" as much as "carry 1". But the decisive moment was *carry 1*. This is the **credit assignment problem**.

Now imagine a chess broadcast with the bar at the side that shows who is winning. You don't have to wait for the end of the game. After each move the bar jumps or it doesn't. **The good move is the one where the bar jumps up.**

This bar is called the **value function** $V$. For every point in the text, it estimates: *how will this end, on average, if the model goes on writing from here?* It is a second model that is trained on the side: it sees thousands of half-finished answers together with their final grades, and learns to predict the grade. It is also called the **critic**.

::: {.worked title="the bar for our answer"}
At the beginning the critic says 0.30, the average for this question.

| After writing... | Critic says | Surprise |
|:-----|:--:|:--:|
| (nothing yet) | 0.30 | |
| "7 + 5 = 12." | 0.35 | +0.05 |
| "Write 2, carry 1." | 0.85 | [**+0.50**]{.n1} |
| "1 + 2 + 1 = 4." | 0.95 | +0.10 |
| "The answer is 42." Grade: 1 | 1.00 | +0.05 |
| Sum | | [+0.70]{.n2} |

Two things to notice. The praise goes where it belongs: "carry 1" gets [0.50]{.n1}. And the surprises add up to [0.70]{.n2}, exactly the advantage of the whole answer from before ($1-0.30$). The critic doesn't invent praise. It **distributes** it.

The wrong answer, "7 + 5 = 12. Write 2. 1 + 2 = 3. The answer is 32.", gives the surprises +0.05, **-0.30**, -0.03, -0.02. The sum is -0.30. The blame lands on the moment where the carry was forgotten. The correct first line isn't blamed.
:::

The surprise at one step is called the **TD error** (temporal difference), written $\delta_t$:

$$\delta_t = \underbrace{V(\text{after})}_{\text{or the grade, at the end}} -\; V(\text{before})$$

(If a token has a reward or a cost of its own, it is added here. We need this once, on page 2.)

### How far to look ahead {#gae}

Should "7 + 5 = 12" get only its own small surprise of 0.05? Or also a share of the good end that it made possible? Both have a point.

- **Only the own surprise.** Precise, but you have to trust the critic completely. In the beginning the critic is badly trained and often wrong.
- **Everything that comes after.** You don't need to trust the critic. But then each token is also praised and blamed for the luck of all later tokens.

**Generalized advantage estimation (GAE)** is a dial between the two [@schulman2016]. Each token gets its own surprise, plus the next one times $\lambda$, plus the one after that times $\lambda^2$, and so on.

| | "7+5=12" | "carry 1" | "1+2+1=4" | "is 42" |
|:----|:--:|:--:|:--:|:--:|
| $\lambda=0$: only own surprise | 0.05 | 0.50 | 0.10 | 0.05 |
| $\lambda=0.5$: something in between | 0.33 | 0.56 | 0.13 | 0.05 |
| $\lambda=1$: everything that follows | 0.70 | 0.65 | 0.15 | 0.05 |

Read the row for $\lambda=0.5$ from right to left. The last token has 0.05. The one before: $0.10 + 0.5\cdot0.05 = 0.125$. Then $0.50+0.5\cdot0.125=0.56$. Then $0.05+0.5\cdot0.56=0.33$. That is all of GAE.

::: {.take}
For language models the dial matters less than for robots. A study on this question found that $\lambda=1$ worked best [@ahmadian2024]. Then the critic is used only as the average to subtract, and not to divide the praise by its jumps. Keep this in mind. On page 3 it turns into the question: do we need the critic at all?
:::

:::: {.check}
::: {.q}
The critic says 0.9, and the model finishes the answer correctly (grade 1). Who gets praise?

Only a little, 0.1, is left for the end. The large praise went to the earlier step that lifted the critic to 0.9. A good outcome that everybody expected is no news.
:::

::: {.q}
What happens if the critic is untrained and always says 0?

Then the surprise is zero everywhere and equals the full grade at the last token. With $\lambda=1$, every token gets the full grade: we are back at simple REINFORCE without a baseline.
:::
::::

## What we have now {#summary}

1. Let the model answer and get a grade.
2. **Advantage:** how much better was it than expected? The expectation comes from an average or from a critic.
3. Make tokens with a positive advantage more likely, and tokens with a negative one less likely.

$$\text{step} = \text{advantage} \cdot \nabla\log\pi(\text{token})$$

One small thing before we go on. We started with the probability of a whole *answer*, and now we push *tokens*. That is the same. The probability of an answer is the product of the probabilities of its tokens, and the log turns a product into a sum. So pushing an answer means pushing each of its tokens. With a critic, each token can get its own number.

This works. But it has a weakness that is expensive for language models. After one single step, all the answers you have paid for are thrown away. Why, and what one can do about it, is the story of PPO.
