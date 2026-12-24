---
title: "GRPO: let the answers judge each other"
kicker: "PART 3"
minutes: 35
summary: "PPO needs a second model to say what was expected. GRPO asks the same question eight times and takes the average. Why this simple trick works, what it loses, and which repairs came later."
---

## The idea {#idea}

The advantage was the most important number on the last two pages: *how much better than expected was this answer?* For "expected", PPO trains a whole extra model, the critic. It is often as large as the policy, and hard to train.

But what does "expected" mean? **What the model achieves on average on this question.** And you can simply measure that. Let the model answer the same question eight times. Each token is drawn at random, so the answers differ. Take the average grade.

That is GRPO, *group relative policy optimization* [@shao2024]. A teacher who doesn't know how hard an exam was looks at the results of the class. If the average is 3 of 10, then 5 points are a good result.

$$A_i = \frac{R_i - \text{average of the group}}{\text{spread of the group}}$$

"Spread" is the standard deviation. Everything else stays as in PPO: ratio, clip, minimum. **GRPO is PPO with another number in front.** (The idea of using the other answers as the baseline is older. A close relative, RLOO, compares each answer with the average of the *others* [@ahmadian2024].)

::: {.worked title="eight answers to 17 + 25"}
Three of the eight answers are right. Grades: 1, 0, 0, 1, 0, 0, 0, 1.

- Average: $3/8 = 0.375$.
- Spread: $\sqrt{0.375\times 0.625} = 0.484$.
- Right answers: $(1-0.375)/0.484 =$ [+1.29]{.n1}
- Wrong answers: $(0-0.375)/0.484 =$ [-0.77]{.n2}

Check: $3\times$ [1.29]{.n1} $= 3.87$ and $5\times$ [0.77]{.n2} $= 3.87$ (with the unrounded 0.775). Praise and blame are always equal in total. Remember this, we will need it soon.
:::

No critic, no bar, no GAE. Compare this with the list of models on page 2: two of the four are already gone. The critic is replaced by the group. And if a program can check the answer, the reward model isn't needed either.

**But page 2 said that writing is expensive, and now we write eight times as much?** Not in total. Instead of 512 questions with one answer each, you take 32 questions with 16 answers each, as DeepSeek-R1 did. You pay with fewer different questions per round, not with more writing.

## What a group teaches {#group}

The same right answer gets a very different push, depending on how the others did.

| Right answers in the group | Push on each right one | Push on each wrong one |
|:--:|:--:|:--:|
| 0 of 8 | - | 0 |
| 1 of 8 | **+2.65** | -0.38 |
| 3 of 8 | +1.29 | -0.77 |
| 4 of 8 | +1.00 | -1.00 |
| 7 of 8 | +0.38 | **-2.65** |
| 8 of 8 | 0 | - |

Read it like a teacher.

- **One of eight is right:** a rare success. Strong praise for the one, hardly any blame for the others. *"Look at this one!"*
- **Seven of eight are right:** the question is nearly mastered. Strong blame for the one slip.
- **All the same:** nothing happens. If everybody is right, there is nothing left to learn. If everybody is wrong, there is nothing to learn *from*.

```{=html}
<div id="fig-group"></div>
```

*How much a group of eight teaches: the total praise for its right answers. Nothing at the ends, most in the middle.*

This has a practical consequence. **The questions must have the right difficulty.** If the model solves a question in 2% of the cases, then 85% of the groups of eight contain no right answer at all. All eight answers were paid for, and nothing was learned. The same happens with questions that are too easy. In practice, one sorts questions by how often the model solves them, uses larger groups, or skips groups in which all grades are equal.

:::: {.check}
::: {.q}
What would a group of size 1 teach?

Nothing. The average is the grade itself, so the advantage is always zero. Somebody has to be there for comparison.
:::

::: {.q}
An answer is right and gets the grade 1. Can GRPO still make it *less* likely?

With grades of 0 and 1: no. A right answer is never below the average. But with finer grades, yes. If this one gets 0.6 and the others 0.9, it is pushed down.
:::
::::

## But who gets the praise within an answer? {#credit}

Here something seems to be lost. The critic told us that "carry 1" was the decisive moment. GRPO gives **every token of an answer the same number**. "Let me think" gets as much praise as "carry 1". Isn't that far too rough?

For one answer, yes. But look at the whole group. Some words occur in all answers, and others only in the right ones.

::: {.worked title="the filler cancels itself"}
Eight answers, three right ([+1.29]{.n1} each) and five wrong ([-0.77]{.n2} each). Add up the pushes for three pieces of text:

| Piece of text | In right answers | In wrong answers | Total push |
|:----|:--:|:--:|:--:|
| "Let me think." | 3 | 5 | $3.87 - 3.87 =$ **0** |
| "Write 2, carry 1." | 3 | 1 | $3.87 - 0.77 =$ **+3.10** |
| "Write 2." and no carry | 0 | 4 | $0 - 3.10 =$ **-3.10** |

(One wrong answer did carry, and slipped later.)

What occurs everywhere is praised and blamed equally, and nothing remains. **What makes the difference between right and wrong keeps its push.** Nobody had to say which token was important. The comparison found it.
:::

The zero is exact only for words with which *every* answer begins. Other filler is praised or blamed by chance: "hmm" may stand in two of the three right answers and in one of the wrong ones. This noise averages out over many groups, and that is why one needs many. And there is a catch: a habit that merely goes along with right answers is praised too, even if it didn't cause them.

So the critic wasn't replaced by nothing. It was replaced by *many answers*. The critic finds the important token within one answer. The group finds it by comparison. The second way needs more answers, but no second model.

::: {.take}
This is my favourite piece of the whole story. The advantage looks so crude, one number for a thousand tokens. But because praise and blame add up to zero in every group, most of the chatter drops out over many groups, by itself.
:::

## The whole method in code {#code}

Here is the loss, complete. It isn't a sketch: I ran it, and at the first step its gradient is exactly the one we calculated by hand.

```python
def grpo_loss(logp_new, logp_old, rewards, mask, eps=0.2):
    """One question, 8 answers. logp_*: (8, tokens). rewards: (8,). mask: 1 for real tokens, 0 for padding."""
    adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)   # the class average
    adv = adv.unsqueeze(1)                                                     # the same number for every token
    ratio = torch.exp(logp_new - logp_old)                                     # page 2
    gain = torch.min(ratio * adv, torch.clamp(ratio, 1 - eps, 1 + eps) * adv)  # page 2
    return -(gain * mask).sum() / mask.sum()
```

Five lines. Everything you need to understand them was on these three pages. Line by line:

1. **`adv`**: how much better than the others?
2. **`unsqueeze`**: every token gets the number of its answer.
3. **`ratio`**: how much more likely is this token now than when it was written?
4. **`min`, `clamp`**: far enough, stop. Wrong direction, come back.
5. **`return`**: the average over all real tokens. The minus is there because optimisers minimise.

One detail: the original GRPO also has the KL penalty from page 2 and averages first over each answer and then over the group. We come to the averaging in a moment.

One round of GRPO:

1. Take a question. Write 8 answers, store the probability of each token.
2. Grade each one, for example by comparing the number at the end with the solution.
3. Calculate the loss, take a step. Perhaps repeat.
4. Throw away and start again.

### PPO and GRPO next to each other {#compare}

| | PPO | GRPO |
|:--|:-----|:-----|
| What was expected? | A critic estimates it | The average of the group |
| Praise within an answer | Different for each token | The same for all |
| Models in training | 2 | 1 |
| Answers per question | 1 is enough | At least 2, usually 8 to 64 |
| Strong when | Grades are fine, questions differ a lot | Answers can be checked, writing is cheap |
| Weak when | The critic is bad | All answers in a group get the same grade |

## What it achieved {#results}

- **DeepSeekMath (2024),** where GRPO comes from. 64 answers per question. A model that was already fine-tuned rose from 82.9% to 88.2% on school maths (GSM8K), and from 46.8% to 51.7% on competition maths (MATH) [@shao2024].
- **DeepSeek-R1-Zero (2025).** A pretrained model, no example solutions, only the grade "right or wrong" and a point for the right format. On a hard maths competition (AIME 2024) it went from 15.6% to 77.9% [@guo2025]. Along the way it wrote longer and longer answers, checked itself and said "wait". The prompt asked it to think first, but nobody showed it how. Why this happened is debated. A later study found such checks already in the pretrained model, found that they don't necessarily make an answer better, and explains a part of the growing length by a flaw in GRPO that we will see below [@liu2025].
- **MedVLM-R1 (2025),** from Daniel Rückert's group at TUM. A small model with 2 billion weights, 600 questions about MRI images, GRPO with a grade for the right letter and the right format. Compared with supervised training on the same 600 questions, it was equally good on MRI (95% and 94%). On images it had never seen in training, it was much better: 70% instead of 54% on CT, 69% instead of 34% on X-rays [@pan2025]. To be fair: the supervised model was trained only on the answer letters, without any reasoning, and it is one small study.

::: {.warn}
**"The model learned to think."** Be careful with such words. RL made some patterns more frequent that the pretrained model already produced sometimes. And the text between the "think" marks is praised only if the *final answer* is right. Nobody checks whether the reasons in it are the real reasons.
:::

## Three problems and their repairs {#repairs}

GRPO became popular very quickly, and many people looked at it closely. The names of the improvements sound like a car park: Dr. GRPO, DAPO, GSPO. Behind each one is a simple observation.

### Wrong answers become long {#length}

The original GRPO averages over the tokens *within* each answer first. So the push of an answer is divided by its length.

A wrong answer with 100 tokens: $-0.77/100 = -0.0077$ per token. A wrong answer with 1,000 tokens: $-0.00077$ per token. **Whoever talks longer is punished less.** For right answers it is the other way round: short ones get more praise per token.

The model learns: *if you know it, be brief. If you don't, keep talking.* You may know people like this.

**Repair (Dr. GRPO):** divide by the same constant for all answers and not by their own length [@liu2025]. The code above does something similar: it divides by the number of all tokens in the group. Dr. GRPO also drops the division by the spread, so that very easy and very hard questions don't get an extra push.

### Rare ideas can't grow {#rare}

The clip allows at most 20% more. For a token with the probability 0.9, this is no limit at all, since $0.9 \times 1.2 = 1.08$ is more than 100%. A token with the probability 0.01 may only rise to 0.012 per round.

So common things become certain quickly, and rare things stay rare. But the rare token may be the beginning of a new idea. After a while the model always writes the same, and then RL stops, because all answers in a group are equal.

**Repair (DAPO):** a higher limit upwards, 1.28 instead of 1.2, while the limit downwards stays at 0.8 [@yu2025]. DAPO is a package of several such repairs. Together they raised a first simple GRPO run from 30 to 50 points on AIME 2024, with the same base model. The higher limit itself brought 2 of these 20 points. The largest step, 8 points, came from replacing the groups in which all grades are equal.

### Many small changes are a big change {#sequence}

The ratio is calculated for each token. But the grade belongs to the whole answer. Suppose each token has become only 0.1% more likely. No clip notices this. But for an answer of 1,000 tokens it means $1.001^{1000} = 2.7$: the *whole answer* is almost three times as likely as before.

And in the other direction: single tokens jump up and down by chance, the clip cuts here and there, and this is mostly noise.

**Repair (GSPO):** one ratio for the whole answer, averaged over its tokens (the geometric mean), and one decision to clip or not [@zheng2025]. The random jumps of single tokens disappear in the average. And because an average moves very little, the limit is tiny as well: about 0.0004 instead of 0.2. Our 1.001 is above it, so the push stops. This was important above all for "mixture of experts" models, where a tiny change can send a token through another part of the network.

::: {.key}
| Problem | Observation | Repair |
|:--|:----|:----|
| Long nonsense | The push is divided by the length | Dr. GRPO: divide by a constant |
| No new ideas | 20% of almost nothing is almost nothing | DAPO: higher limit upwards |
| Noise, instability | The grade is for the answer, the ratio for the token | GSPO: one ratio per answer |
:::

### How much does the clip matter? {#clipmatter}

It depends on the size of the steps. On page 2, a study found that the clip was active for less than 5% of the data. DeepSeek-R1 shows the other side. There, a small limit would have been active often, and too many tokens would have lost their push. So in one stage they set it to **10**, practically no limit [@guo2025]. They also warn that a high value can make the training unstable.

And if you use every answer only once, in a single step, the ratio is always 1 and the clip does nothing at all. This is the default in the library below.

So don't learn the 0.2 as a law. Learn the question behind it: *how far have I moved away from the model that wrote these answers?*

## If you want to try it {#settings}

The usual library is TRL from Hugging Face, with its class `GRPOTrainer`. These are the most important settings, with the default values of version 1.20 (December 2026):

| Setting | Default | In our words |
|:----|:--:|:------|
| `num_generations` | 8 | Size of the group |
| `num_iterations` | 1 | How often the same answers are used. At 1, the clip practically never acts. |
| `epsilon` | 0.2 | The clip |
| `epsilon_high` | none | The higher limit of DAPO. Off, unless you set it (to 0.28, not 1.28). |
| `beta` | 0.0 | The KL penalty. Off by default! |
| `scale_rewards` | "group" | Divide by the spread of the group |
| `loss_type` | "dapo" | Average over all tokens of the batch, so no advantage for long answers |
| `learning_rate` | 1e-6 | Very small steps |

(The library divides by the "sample" standard deviation, so 3 of 8 gives +1.21 and -0.72 there instead of +1.29 and -0.77. This changes nothing important.)

**Ignore the value of the loss.** Praise and blame add up to zero, so it is near 0 even while the model learns well. What to watch instead, in this order:

1. **Read ten answers yourself.** Every day. No curve replaces this.
2. **The share of groups with mixed grades.** If it goes to zero, nothing is learned any more.
3. **The length of the answers.** If it grows and the grade doesn't, something is wrong.
4. **The grade on questions that aren't in the training.** The training grade alone shows only that the model has learned your grader.

And build the grader with care. Each hole in it will be found. If you give too many points for the right format, you may get perfectly formatted nonsense.

## Which method for what? {#choose}

| You have... | Take | Because |
|:-----|:--|:-----|
| Good example answers | Supervised fine-tuning | Simple and stable. Always start here. |
| Pairs, "A is better than B" | DPO | No new answers necessary |
| A program that can check the answer | **GRPO** | Trying is cheap, and the grade is honest |
| Only human taste, and the model should explore | A reward model with PPO or GRPO | Watch out for reward hacking |
| Questions that the model *never* gets right | None of these yet | RL strengthens what exists. First better examples or easier questions. |

## The whole story on one page {#story}

Everything on these three pages is one formula with a changing number in front:

$$\text{step} = \boxed{\text{number}}\cdot\nabla\log\pi(\text{token})$$

| Method | The number in front | Which problem does it solve? |
|:---|:------|:-----|
| Supervised training | 1, on given answers | |
| REINFORCE | the grade | You can't differentiate through a die |
| with a baseline | grade minus average | Praise for everything teaches nothing |
| with a critic (GAE) | the jump of the bar | Which token deserved it? |
| PPO | the same, times the ratio, but only up to a limit | Answers are expensive, so use them several times |
| GRPO | grade compared with the group | The critic is expensive, so ask eight times |

If you can explain this table to somebody without looking, you have understood RL for language models.

## Check yourself {#final}

:::: {.check}
::: {.q}
Explain GRPO to a friend who knows supervised training, in three sentences.

For example: "The model answers the same question eight times, and a program checks which answers are right. Then you train on these answers as if they were examples, but the good ones count positively and the bad ones negatively, compared with the average of the eight. A safety rule stops the training when the model has moved too far from the version that wrote the answers."
:::

::: {.q}
Your colleague trains with GRPO. After a day, the share of right answers in the training is 100%, and the weights don't change any more. She is proud. What do you ask?

"All groups are all right, so nothing is learned any more. Are the questions too easy? Or did the model find a hole in the grader? What do the answers look like, and how is it on new questions?"
:::

::: {.q}
A group has the grades 1, 1, 0, 0. Calculate the advantages.

Average 0.5, spread 0.5. Right: $(1-0.5)/0.5 = +1$. Wrong: $-1$.
:::

::: {.q}
Why does GRPO need no critic, although PPO does?

The critic answers the question "what was to be expected here?". GRPO measures it, with several answers to the same question. It pays with more writing.
:::

::: {.q}
Which part of PPO is still in GRPO, unchanged?

The ratio between new and old probability, the clip, and the minimum.
:::

::: {.q}
A medical model gets a point if its diagnosis agrees with the one in the patient's record. What could go wrong?

The record can be wrong, or late, or written for billing. The model learns to imitate it, not to be right. It could also learn to name the most frequent diagnosis. And a missed heart attack costs the same as a missed cold, unless you change the grades.
:::
::::

## Go further {#further}

- **The original papers** are readable after these pages: PPO [@schulman2017], 8 pages of text, and GRPO, section 3.2 of the DeepSeekMath paper [@shao2024].
- **DeepSeek-R1** [@guo2025] for the story of what happens when you do this on a large scale.
- **Dr. GRPO** [@liu2025] for the most careful look at the details.
- **Practice:** the TRL documentation of `GRPOTrainer` has a complete short script. Start with a very small model and a grader that you write yourself.
