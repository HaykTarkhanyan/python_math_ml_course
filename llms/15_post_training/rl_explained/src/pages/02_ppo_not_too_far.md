---
title: "PPO: don't go too far"
kicker: "PART 2"
minutes: 35
summary: "Answers are expensive, so we want to learn from each one several times. But after the first step they come from a model that no longer exists. PPO is a simple rule for how long old answers may be trusted."
---

## The waste {#waste}

At the end of page 1 we had a working method: write answers, calculate how much better than expected they were, take one step. Then all answers are thrown away and the model writes new ones.

Why throw them away? Because the recipe rests on one condition: **the answers must be drawn from the model that we are changing.** After the step, the model is a different one. The old answers show what the *old* model would write.

And why does it hurt? Because writing is slow. An answer of 500 tokens needs 500 passes through the network, one after the other. Learning from it needs a single pass forward and one back. It is like flying to another city for one photo.

We want to take several steps with the same answers. For that we need two things:

1. a correction, because the answers come from an older version of the model, and
2. a warning light that tells us when they are too old to be useful.

PPO is exactly these two things.

## The correction: the ratio {#ratio}

Think of a survey. You ask 100 people, but in your group there are twice as many students as in the city. You don't have to start again. You let every student count half. **You weight each voice by how common it *should* be, divided by how common it was in your sample.**

The same works for answers. The old model wrote "42" with a probability of 0.30. The new one would write it with 0.45. So each old "42" should count 1.5 times.

$$r = \frac{\pi_{\text{new}}(a)}{\pi_{\text{old}}(a)}$$

This number is called the **ratio**. It answers one question: *how much more likely is this answer now than at the moment when it was written?*

| Ratio | Meaning |
|:--:|:--------|
| 1 | nothing has changed |
| 1.5 | now 50% more likely than when it was written |
| 0.6 | now 40% less likely |

::: {.worked title="judging the new model with old answers"}
The old model has written 100 answers. The new model has other probabilities. How good is the new one, without writing anything new?

| | "42" | "32" | "41" | "don't know" |
|:--|:--:|:--:|:--:|:--:|
| Drawn by the old model | 30 | 50 | 15 | 5 |
| Old probability | 0.30 | 0.50 | 0.15 | 0.05 |
| New probability | 0.45 | 0.38 | 0.13 | 0.04 |
| Ratio | [1.5]{.n1} | 0.76 | 0.87 | 0.80 |
| Grade | 1 | 0 | 0 | 0 |

Add up ratio times grade: $30 \times$ [1.5]{.n1} $\times 1 = 45$. Divide by 100: **0.45**. That is exactly the average grade of the new model. We found it without a single new answer.
:::

So we replace $\log\pi(a)$ from page 1 by the ratio, and try to make this number large. (This is allowed because at the start, when old and new are the same, the slope of $r$ is exactly the slope of $\log\pi$.)

$$r \cdot A \qquad (A = \text{advantage})$$

At the first step, old and new are the same, the ratio is 1, and the push is exactly the same as on page 1. The difference only shows from the second step on.

::: {.warn}
**"PPO keeps an old copy of the model in memory."** It doesn't need to. When the model writes an answer, you store the probability of each token, one number per token. That list of numbers is $\pi_{\text{old}}$.
:::

## The danger: one lucky answer {#danger}

The correction is honest *on average, over many answers*. We only have a few. Look at what happens with a single unlucky case.

The model writes "I don't know", which it does in only 5% of the cases. The automatic grader has a bug and gives it a 1. With this wrong point, the average grade is 0.35, so the advantage is $1-0.35=0.65$. Now we reuse this one answer again and again.

```{=html}
<div id="fig-reuse"></div>
```

*Probability of "I don't know" while the same single answer is used again and again. Calculated with our four-answer model, step size 0.1.*

Red: without a warning light, the model runs away. After 20 repetitions it says "I don't know" in 87% of the cases when you ask for 17 + 25. **One wrong grade has destroyed it.** Nothing in the recipe stops it, because the recipe only sees the old answers. It would have to write a new one to notice.

It even gets worse by itself. The more likely the answer becomes, the larger the ratio, and the harder the next push. This is a feedback loop.

The lesson: old answers tell you something about the *neighbourhood* of the old model. They are like a map of your street. You can take a few steps with it. You can't find your way in another city.

## The warning light: the clip {#clip}

The idea of PPO [@schulman2017] fits in one sentence:

::: {.key}
**Once an answer has become 20% more likely than when it was written, stop praising it. Once it has become 20% less likely, stop blaming it.** Write new answers and look again.
:::

The blue line in the figure is this rule. After three repetitions, "I don't know" is above the limit, and the push is switched off. The damage of the wrong grade stays small. In the next round the model writes new answers, the grader sees them, and the error can be repaired.

The formula looks worse than it is:

$$\text{objective} = \min\big(\; r\cdot A,\;\; \text{clip}(r,\,0.8,\,1.2)\cdot A \;\big)$$

"Clip" means: if $r$ is above 1.2, write 1.2. If it is below 0.8, write 0.8. A clipped number is a constant, and a constant has no slope. **No slope, no push.** The 0.2 is called $\varepsilon$. In a real model, the rule is applied to each token separately: every token has its own ratio and its own clip.

### Why is there a "min"? {#min}

Here most people get lost, so take it slowly. The clip alone would switch off the push whenever the ratio is outside of 0.8 to 1.2. But there are two ways to be outside.

- **You went too far in the right direction.** A good answer is already 50% more likely. Enough. Switch off.
- **You went in the wrong direction.** A bad answer has become 40% *more* likely, by accident, because another answer pulled the weights that way. Here you don't want to switch off. You want to bring it back!

The minimum separates the two cases. Let us check all of them.

::: {.worked title="five cases, epsilon 0.2"}
| Answer | Probability | Ratio | $r\cdot A$ | clipped | min | Push? |
|:---|:--:|:--:|:--:|:--:|:--:|:---|
| Good, $A=+0.7$ | 0.30 to 0.33 | 1.10 | 0.77 | 0.77 | 0.77 | yes, further up |
| Good, $A=+0.7$ | 0.30 to 0.45 | 1.50 | 1.05 | [0.84]{.n1} | [0.84]{.n1} | **no**, far enough |
| Good, $A=+0.7$ | 0.30 to 0.20 | 0.67 | [0.47]{.n2} | 0.56 | [0.47]{.n2} | yes, **bring it back** |
| Bad, $A=-0.3$ | 0.50 to 0.30 | 0.60 | -0.18 | [-0.24]{.n1} | [-0.24]{.n1} | **no**, far enough |
| Bad, $A=-0.3$ | 0.50 to 0.70 | 1.40 | [-0.42]{.n2} | -0.36 | [-0.42]{.n2} | yes, **bring it back** |

Red: the clipped number wins, it is a constant, and the push is off. Blue: the unclipped number wins, and the push stays on. The two "bring it back" rows are the reason for the minimum. With the clip alone, the error would be frozen.
:::

The same as a picture. Where the line is flat, there is no push.

```{=html}
<div id="fig-clip"></div>
```

*The objective for a good answer (blue) and a bad one (red), depending on the ratio. Training always wants to go up. The blue line is flat to the right of 1.2: a good answer earns nothing more there. The red line is flat to the left of 0.8. In the other direction, both lines keep their slope.*

::: {.take}
Forget the formula if you like, and keep the picture of a coach. She says "good, more of this" until you have clearly changed. Then she says nothing more about it and wants to see you play again. But if you do the wrong thing more often than before, she speaks up at once, no matter how far it has gone.
:::

### What the clip is not {#notwall}

It isn't a wall. It only takes the foot off the gas. In our example the answer didn't stop at 1.20 but at 1.30, because the last step had already been taken. And an answer can be carried further by the pushes of *other* answers, since all share the same weights. That is why people also use small step sizes and few repetitions, typically between 1 and 10, and watch how far the model has moved.

Does it help? In the original paper, on simulated robots, the average score was 0.82 with the clip at 0.2, and **-0.39** without any limit [@schulman2017]. (A policy that acts at random has 0. The negative number comes from one of the seven tasks, in which training collapsed.)

For language models the effect is smaller. A study found that the clip was active for less than 5% of the data, and that training went just as well without it [@ahmadian2024]. The steps there are so small that the model rarely gets far. The clip is a seat belt. You notice it only in an accident.

:::: {.check}
::: {.q}
The ratio of a token is exactly 1. What does that tell you?

Its probability hasn't changed since the answer was written. This is so for all tokens at the first step of every round. The clip can't be active there.
:::

::: {.q}
A bad answer ($A=-0.3$) has fallen from 0.50 to 0.35. What does PPO do with it in the next step?

Nothing. The ratio is 0.70, below 0.8. It was blamed enough for this round. If it is still bad, the new answers of the next round will show it.
:::

::: {.q}
Why not simply use the answers once and never have this problem?

You can, and some people do. It costs more writing. PPO is a trade: more learning from each expensive answer, for the price of a safety rule.
:::
::::

## Where the grade comes from {#reward}

For 17 + 25, a program can give the grade. For "write a friendly email to my landlord", it can't. There, people have to judge. But people are slow, and they are bad at giving points. One person's 7 is another person's 5.

People are good at **comparing**. "I prefer the second email" is easy. So one collects thousands of such pairs and trains a model that gives points in a way that fits the comparisons. This is the **reward model**.

The rule behind it is old and simple. It is the same as for chess ratings: only the *difference* of the points counts.

$$P(\text{A is preferred to B}) = \sigma(\text{points}_A - \text{points}_B)$$

| Difference | A is preferred in |
|:--:|:--:|
| 0 | 50% |
| 1.1 | 75% |
| 3 | 95% |

If three of four people prefer email A, the reward model should learn a difference of about 1.1. After training, it can grade any text, in a fraction of a second, at three in the morning.

This whole construction, people compare, a reward model learns their taste, PPO trains the language model with it, is called **RLHF**: reinforcement learning from human feedback. It is how ChatGPT's ancestor was made. In that study, people preferred the answers of a model with 1.3 billion weights to those of the 175 billion original [@ouyang2022]. A model 100 times smaller, but trained on what people want.

### The student who learns the examiner {#hacking}

The reward model is a copy of human taste, and not a perfect one. Perhaps it gives a little too much for long answers, or for "Great question!". PPO finds this out. Not out of malice: it simply goes where the points are.

At first the answers really get better. Then they only get more points. This is called **reward hacking**, and it was measured: with more and more optimisation, the points of the reward model keep rising, while the true quality rises, reaches a peak, and *falls* [@gao2023]. (In this experiment, a larger reward model played the role of the people.)

::: {.key}
**Goodhart's law:** when a measure becomes a target, it stops being a good measure. Every RL project on language models is a fight against this sentence.
:::

### The second leash {#kl}

The usual defence: **the model has to pay for moving away from where it started.** You keep a frozen copy of the model from before RL, the *reference*. When an answer has become much more likely than in the reference, points are taken away.

$$R_{\text{total}} = R - \beta\cdot\log\frac{\pi(a)}{\pi_{\text{ref}}(a)}$$

::: {.worked title="what does it cost? (beta = 0.1)"}
- **A sensible change.** "42" goes from 0.30 in the reference to 0.90. That is a factor of 3, and $\log 3 = 1.1$. Cost: 0.11. The right answer earns 1, so it is clearly worth it.
- **A trick.** The reward model loves an answer full of compliments. In the reference, it was as good as impossible: 0.0001. Now it is at 0.50. That is a factor of 5,000, and $\log 5000 = 8.5$. Cost: 0.85. The trick has to bring a lot to be worth it.

The price is the *logarithm of the factor*. Making something common more common is cheap. Making something strange common is expensive. And tricks are usually strange.
:::

On average over all answers, this logarithm is the **KL divergence** between the model and the reference. That is why it is called the KL penalty. In the InstructGPT study, $\beta$ was 0.02 [@ouyang2022].

So PPO for language models has **two leashes**, and they are often confused.

| | The clip | The KL penalty |
|:--|:-----|:-----|
| **Compares with** | the model a few minutes ago, when the answers were written | the model before RL started |
| **Moves along?** | yes, new in every round | no, frozen (or renewed very rarely) |
| **Protects from** | trusting old answers for too long | tricks, strange language, forgetting |
| **Limits** | the speed | the distance |

::: {.take}
If you want one picture: the clip is a speed limit, the KL penalty is a rubber band tied to your front door. You can go far with a speed limit, if you have time. With the rubber band, every step further costs more.
:::

## One round of PPO {#round}

Now everything together. Four models take part:

| Model | Its job | Is it trained? |
|:---|:-----|:--:|
| **Policy** | writes the answers. This is the one we want. | yes |
| **Critic** | estimates how it will end, after every token (the bar from page 1) | yes |
| **Reward model** | gives the grade at the end | no |
| **Reference** | the policy before RL, for the KL penalty | no |

One round:

1. **Write.** The policy answers a few hundred questions. For every token, store its probability.
2. **Grade.** The reward model gives points. Subtract the KL penalty.
3. **Distribute.** The critic runs over every answer. From the jumps of its bar we get an advantage for every token (GAE, page 1).
4. **Learn.** Go through the same answers a few times, in small portions. For each token: ratio, clip, minimum, step. At the same time, correct the critic: its bar should have shown what really came out.
5. **Throw away** the answers and start again at 1.

Steps 1 to 3 look at the past. Step 4 is the only one in which weights change.

As a sketch in code:

```python
for round in range(1000):
    answers, logp_old = policy.write(questions)                  # slow
    rewards = -beta * (logp_old - reference.logp(answers))       # one number per token: the KL penalty
    rewards[:, -1] += reward_model(answers)                      # the grade, only at the last token
    values = critic(answers)
    advantages = gae(rewards, values)                            # page 1

    for epoch in range(4):                                       # reuse the same answers
        ratio = exp(policy.logp(answers) - logp_old)             # 1.0 at the first step
        gain = min(ratio * advantages, clip(ratio, 0.8, 1.2) * advantages)
        loss = -mean(gain) + 0.5 * mean((critic(answers) - returns) ** 2)
        loss.backward(); optimizer.step(); optimizer.zero_grad()
```

`returns` is what the critic should have said: its old value plus the advantage.

:::: {.check}
::: {.q}
Which of the four models do you need after training?

Only the policy. The other three are scaffolding.
:::

::: {.q}
During training, the points of the reward model rise steadily. Is everything fine?

You can't know. This is also what reward hacking looks like. Read some answers yourself, look at the length and at the KL divergence, and have people compare the new model with the old one.
:::

::: {.q}
You set $\beta$ to a very large value. What happens?

Every change becomes too expensive. The model stays as it was, and nothing is learned.
:::
::::

## Is there no simpler way? {#dpo}

There is, for one case. If you have pairs ("A is better than B") and nothing else, you can skip the reward model, the critic and the writing. **DPO** trains directly on the pairs: make A more likely and B less likely, always measured against the reference [@rafailov2023]. It is as easy as supervised training.

What do you lose? The model learns only from answers that somebody wrote earlier, and not from its own new ones. It never tries anything, so it can't discover anything. For style and politeness that is often enough. For solving hard problems, trying is the point.

## What we have now {#summary}

- **Ratio:** how much more likely is this answer now than when it was written? It makes old answers usable.
- **Clip:** far enough for this round. Stop, write new ones.
- **KL penalty:** don't go too far from home.
- **Critic:** who deserves the praise within an answer?

PPO works, but look at the bill. Four models in the memory of the graphics card, two of them in training. A critic that is hard to train, because it must judge a half-finished answer. And many dials: $\varepsilon$, $\beta$, $\lambda$, the number of repetitions, the step size of the critic.

For tasks with a clear right or wrong, somebody asked: *what if we just let the model answer the same question eight times, and compare?* That is GRPO.
