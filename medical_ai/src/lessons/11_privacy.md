---
title: "Privacy"
kicker: "LESSON 11"
minutes: 95
summary: "Why removing names is not enough, how a trained model can give patients away, what federated learning protects and what not, and differential privacy from a coin flip to a trained network."
fast: "Read sections 1, 3 and 5, then the cheat sheet (30 min). Section 5, differential privacy from zero, is the part you need for Paper P6 and for half of the lab's privacy papers."
---

## Half a million people for sale {#case}

::: {.story title="a dataset without names"}
UK Biobank holds genes, scans, blood values and hospital records of 500,000 British volunteers. Researchers all over the world use it. On 20 April 2026 the charity told the government that its data were offered for sale on Chinese shopping sites. At least one of the three offers seemed to contain all 500,000 people [@ukgov2026]. It was no hack. The source was research institutions that had been allowed to use the data.

There were no names in the files. Some weeks earlier, a newspaper had tested what that is worth. Other parts of the data had been put on the internet by mistake, together with analysis code. With their consent, an outside expert tried to find volunteers in it. One, who gave the dates of a fracture and a seizure, could not be found. Another gave the month and year of her birth and of a major operation. That was enough to find her record, with all the other diagnoses [@guardian2026; @rocher2026].
:::

The platform was closed for researchers in April. In autumn, a step-by-step return was planned, with a check of everything that leaves the system [@scientist2026].

**Removing names does not make data anonymous.** The danger can come from people with **permission**, not only from hackers. And when nobody may hold the data any more, everybody will hold **models** trained on them. So what does a model give away?

After this lesson, you can read a claim like "federated" or "differentially private with $\varepsilon=8$" and say what is protected, against whom, and at what price.

## Why health data are special {#special}

The European data protection law, the **GDPR**, forbids the use of some kinds of data by default. Health data, genetic data and biometric data are on this list, in Article 9. Then come the exceptions: the person has given explicit consent, or a law allows the use, for example for research [@gdpr9].

### Pseudonymous or anonymous?

| Word | Meaning | Does the GDPR apply? |
|:---|:-------|:------|
| **Pseudonymised** | The name is replaced by a code. The key is kept somewhere else, under protection. | Yes, for everybody who can get back to the person |
| **Anonymous** | Nobody can find the person any more, with all means that are "reasonably likely to be used" [@gdpr26] | No |

Many "anonymised" research datasets are really pseudonymised. The line between the two moves. In September 2025, the European Court of Justice decided that pseudonymised data are not automatically personal data for everybody. It depends on whether **the one who receives them** can realistically find the person. The hospital that shares the data still has all its duties, for example to tell patients who receives them [@cjeu2025]. The European Commission wanted to write this idea into the definition of personal data. In October 2026, the member states rejected that, but proposed a separate article with a similar rule: pseudonymised data are not personal for a third party who can't identify the person [@council2026]. As of December 2026, Parliament and Council still have to agree.

And a trained model? The European data protection authorities say: a model trained on personal data is **not automatically anonymous**. The chance to get personal data out of it must be insignificant, and somebody has to show this [@edpb2024]. So the attacks in the next section are also a legal question.

### How to find a person without a name

Every fact about you makes the group of people who fit smaller.

- **Tables.** A study estimated that 15 demographic facts would correctly identify 99.98% of all Americans in any dataset [@rocher2019].
- **Faces.** An MRI of the head contains the face. Researchers rebuilt the faces of 84 volunteers from their scans and compared them with photos, using standard face recognition. The right scan was the best match for 70 of 84 people, or 83% [@schwarz2019]. One answer is to cut the face out of the scan before sharing.
- **The body itself.** A network can say whether two chest X-rays show the same person, with an AUC of 0.994. It still recognised 86% of the pairs that were twelve years apart [@packhauser2022]. The chest is a fingerprint.

::: {.warn}
**"We removed the DICOM header, so the images are anonymous."** The header holds the name, the pixels hold the person. If anybody has another image of the patient with a name on it, the two can be linked.
:::

:::: {.check}
::: {.q}
A hospital gives you chest CTs with a random number for each patient. The list that connects numbers and names stays in the hospital. Pseudonymous or anonymous?

Pseudonymous for the hospital, without doubt. For you, it depends on whether you could realistically find the people. With images, dates and rare diseases, you should assume that you could, and treat the data as personal.
:::

::: {.q}
Why does it help so little to replace exact dates by months?

It makes the group of people who fit larger, but only a bit. A birth month, a year and one operation can still be unique among 500,000 people.
:::
::::

## Four ways a model can leak {#attacks}

Now the data stay locked, and only the trained model goes out. The attacker can ask it questions, or even see its weights.

| Attack | What the attacker wants to know | What they need |
|:---|:-------|:------|
| **Membership inference** | Was this person in the training data? | the person's record and answers of the model |
| **Reconstruction** | What did the training image look like? | usually the gradients during training |
| **Extraction** | What has the model learned by heart? | a generative model that writes or draws |
| **Attribute inference** | A hidden fact about a known person | the model and some other facts |

### Was this person in the training data?

Models are often a little more confident about examples they have seen. The attacker sends a record to the model. If the confidence is above a threshold, they say "was in the training data". The first big study did this in 2017, also with hospital records [@shokri2017].

Why does it matter? If a model was trained on patients of an HIV clinic, "she was in the training data" is a diagnosis.

**This attack is a diagnostic test.** The "disease" is being a member. So everything from Lesson 2 applies: sensitivity, false alarms, and above all the **prevalence**, here the share of people the attacker tries who were really in the data.

::: {.demo #mia title="an attack is a test with false alarms"}
:::

::: {.worked title="how good is the attacker's list?"}
The start values of the demo. The attacker tries 1,000 people. [100]{.n1} of them were in the training data. At this threshold, the attack finds 30.9% of the members and gives a false alarm for 6.7% of the others.

- Right: $0.309\times$ [100]{.n1} $=$ [31]{.n2} people.
- Wrong: $0.067\times 900 =$ [60]{.n3} people.
- Share of right accusations: [31]{.n2} $/\,($[31]{.n2} $+$ [60]{.n3}$) = 34\%$.

The AUC is 0.76, but two thirds of the names on this list are wrong. With a stricter threshold (3.0), the list gets very short: 2 right, 1 wrong. **Fewer names, but more of them are true.**
:::

So an average measure is not enough. Researchers today ask: how many members are found when almost no false alarm is allowed, for example one in a thousand [@carlini2022]? Paper P6 goes one step further and asks the question for every single patient.

### Rebuilding an image from gradients

In federated learning (next section), hospitals share only gradients. For years people thought that this is safe. In 2019, researchers rebuilt training images from them, pixel by pixel [@zhu2019]. For one kind of layer you can do it by hand.

::: {.worked title="a patient's age from two numbers"}
A model has one linear layer: $z = w_1\cdot\text{age} + w_2\cdot\text{creatinine} + b$, then a sigmoid. (Creatinine is a blood value for the kidneys.) A hospital trains on **one** patient and sends the gradients of the usual log loss. For this loss, the gradient of $b$ is the error $p-y$, and the gradient of each weight is the error times the input.

| Gradient of | Value that is sent |
|:--|:--:|
| $w_1$ (age) | [-18.6]{.n1} |
| $w_2$ (creatinine) | [-0.42]{.n2} |
| $b$ | [-0.3]{.n3} |

Divide:

- Age $=$ [-18.6]{.n1} $/$ [-0.3]{.n3} $= 62$
- Creatinine $=$ [-0.42]{.n2} $/$ [-0.3]{.n3} $= 1.4$
- The error $p-y$ is negative. So the model said less than the truth, and the truth must be $y=1$: **sick**.

The whole record is back.
:::

This works for every fully connected layer with a bias and gives back the input of **that layer** [@geiping2020]. If it is the first layer, this is the patient's record. With many patients in a batch, the gradients are mixed, and the attack becomes much harder. But an attacker who controls the server can choose settings that bring the images back [@ziller2024].

### Learned by heart

Generative models can repeat training data. In 2020, hundreds of text passages, some with names and phone numbers, were taken word for word out of the language model GPT-2 [@carlini2021]. In 2023, more than a thousand training images came out of image generators [@carlini2023].

For medical images, researchers trained diffusion models on several datasets. About 37.2% of the patients' data were memorised, and 68.7% of the generated images were found to be copies of real patients [@dar2025]. Small datasets and long training make it worse.

### A hidden fact about a known person

In 2014, researchers studied a model for the dose of warfarin, a blood thinner. The right dose depends on certain genes. With the model and some facts about a patient, they could predict the genes [@fredrikson2014].

::: {.take}
If a study shows that smoking causes cancer, everybody can now guess more about every smoker, also about those who were **not** in the study. That is science, not a leak. The fair question is always: does the attacker learn more about you **because your data were used**? Differential privacy (section 5) is built on this difference.
:::

:::: {.check}
::: {.q}
A model predicts pneumonia from X-rays of the general population of a city. Another predicts who responds to a drug against HIV. For which one is membership inference more dangerous?

The second. Everybody in its training data has HIV, so membership is the diagnosis.
:::

::: {.q}
An attack has an AUC of 0.52. The team writes "the model is safe". What is missing?

The tail. How many people can the attacker name when only very few false alarms are allowed? And who are they? A few fully exposed patients hardly change the average (Paper P6).
:::
::::

## The model travels, the data stay {#federated}

**Federated learning** turns the usual way around [@mcmahan2017]. The data don't go to the model. The model goes to the data.

1. A server sends the current model to every hospital.
2. Each hospital trains it a little on its own patients.
3. Each hospital sends the changed weights back.
4. The server takes the average, weighted by the number of patients, and starts again.

It works. 71 sites on six continents trained a model that outlines glioblastoma, an aggressive brain tumour, on 6,314 patients. For the part that surgeons can remove, it was 33% better than a model from public data [@pati2022]. During the pandemic, 20 institutes predicted together who will need oxygen. The AUC was on average 16% better than with models from single sites [@dayan2021].

### What it protects, and what not

| Danger | Does federated learning help? |
|:---|:-------|
| A copy of all data in one place is stolen or sold | **Yes.** There is no such copy. |
| A partner uses the data for something else | **Yes**, they never have them. |
| The server rebuilds images from the updates | **No**, not without extra protection. |
| Somebody attacks the finished model | **No.** The final model is as leaky as before. |
| A partner sends wrong updates, by mistake or on purpose | **No.** It becomes harder to notice, because nobody sees the data. |

::: {.key}
Federated learning protects the **data on their way**, not the **result**. It solves a problem of trust between hospitals.
:::

### Locks for the computation

Three techniques close the gap in the third row. None of them makes the finished model safer.

- **Secure aggregation.** Hospitals add random numbers to their updates that cancel out in the sum. Hospital A adds 37, hospital B subtracts 37. The server sees two meaningless values and a correct sum [@bonawitz2017].
- **Homomorphic encryption.** The server calculates with encrypted numbers. Elegant, and slow.
- **Enclaves** (confidential computing). A protected area inside the processor, which even the owner of the computer can't look into. You have to trust the maker of the chip.

### Why it is hard in practice

- **The hospitals differ.** Other scanners, other patients, other habits when setting labels (Lesson 9). The average of good local models can be a bad model for everybody.
- **The data must fit together first.** The same units, the same definitions. And nobody may look at all the images to find the errors.
- **Contracts stay.** You need agreements, a computer and a person at every site.
- **Small sites matter less.** The average is weighted by size. Always report the result **per hospital**.

:::: {.check}
::: {.q}
A company says: "Our model is trained with federated learning, so patient data can't leak." Correct the sentence.

"The raw data never left the hospitals." The model itself can still reveal who was in the training data, and without extra protection the updates can reveal more than that.
:::

::: {.q}
Would encryption or secure aggregation have prevented the UK Biobank case?

No, because the people had permission to download the data. What helps is not to hand out the data at all: the model travels to the data, or people work in a system where only checked results go out (section 7).
:::
::::

## Differential privacy from zero {#dp}

Can we put a limit on what **any** attack can learn about one person, also an attack that is invented next year? Yes, if we accept some noise.

### A coin for an embarrassing question

In 1965, Stanley Warner had an idea for surveys [@warner1965]. Here is a simple version. You want to know how many students have taken drugs. Few would answer honestly. So everybody flips a coin, in secret.

- **Heads:** answer honestly.
- **Tails:** flip again. Say "yes" for heads and "no" for tails, whatever the truth is.

Now every "yes" can be explained by the coin. But you know the rules of the coin, so you can remove its effect from the **average**.

::: {.worked title="1,000 students, 30% have taken drugs"}
A student with a true "yes" says yes with probability $0.5 + 0.25 =$ [0.75]{.n1}. A student with a true "no" says yes with probability [0.25]{.n2}.

- You hear "yes" from $300\times$ [0.75]{.n1} $+ 700\times$ [0.25]{.n2} $= 400$ students, so [40%]{.n3}.
- Remove the coin: $($[40%]{.n3} $-$ [25%]{.n2}$)\,/\,($[75%]{.n1} $-$ [25%]{.n2}$) = 30\%$. The true share is back.
- The price is uncertainty. The 95% interval is about $\pm 6$ points. With honest answers it would be $\pm 3$.

And one single student who said "yes"? Before, you would have guessed 30%. Now it is $300\times 0.75/400 = 56\%$. You have learned something, but you can't be sure of anybody.
:::

::: {.demo #coin title="everybody can deny, and the group tells the truth"}
:::

### The definition

The coin has a property that we can turn into a rule. Whatever a student says, the chance of this answer changes **at most by a factor of 3** between "true yes" and "true no" ($0.75/0.25$). The general rule was written down in 2006 [@dwork2006].

A method $M$ is **$\varepsilon$-differentially private** if, for every two datasets $D$ and $D'$ that differ in one person, and for every possible result $S$:

$$P[M(D)\in S] \le e^{\varepsilon}\cdot P[M(D')\in S]$$

| Symbol | Meaning |
|:--|:--------|
| $M$ | a method with randomness inside: a noisy average, or the whole training of a network |
| $D, D'$ | the data with you, and the data without you (or with other values in your place) |
| $S$ | anything that somebody could see at the end |
| $\varepsilon$ | the **privacy budget**. Small is strict. For the coin it is $\ln 3 = 1.1$. |

In words: **the world looks almost the same, whether you take part or not.**

In practice there is a second number, $\delta$, a tiny probability with which the promise may fail. It should be much smaller than one divided by the number of patients.

### What does epsilon mean for a person?

An attacker has a suspicion about you, written as odds. After seeing the result, these odds can grow by a factor of at most $e^{\varepsilon}$. Suppose the attacker believes at first with 10% that you were in the data (odds $1{:}9$).

| $\varepsilon$ | Largest factor $e^{\varepsilon}$ | From 10% to at most |
|:--:|:--:|:--:|
| 0.1 | 1.1 | 11% |
| 1 | 2.7 | 23% |
| 3 | 20 | 69% |
| 8 | 2,981 | 99.7% |

With $\varepsilon=8$, a common choice for neural networks, the formal promise is almost empty. That doesn't mean that an attack succeeds. It means that the mathematics no longer excludes it.

Two more rules are useful:

- **What is private stays private.** You can do anything with the result. It never gets less private.
- **Budgets add up.** Two questions with $\varepsilon=1$ cost at most $\varepsilon=2$. The same holds for people with several records. If the promise is made per image with $\varepsilon=1$, a patient with 20 images has only $\varepsilon=20$, a factor of 485 million.

::: {.warn}
**Per record or per patient?** This is the first question for every paper with differential privacy in medicine. The unit that must be protected is the person.
:::

### Cut off, then add noise

For an average, you add noise. How much? As much as one person could change it. So you first have to **limit** what one person can do. This is called **clipping**: values above a limit are set to the limit.

::: {.demo #clip title="one patient who stayed 200 days"}
:::

A low limit cuts off real information. A high limit needs a lot of noise, because one person could have a big effect. With more patients, the noise shrinks quickly.

Training a network works the same way. **DP-SGD** changes two lines of the usual algorithm [@abadi2016]:

1. Compute the gradient **for each example separately** (better: for each patient) and clip its length to a limit $C$.
2. Add up the clipped gradients, **add random noise** in proportion to $C$, and take the step.

::: {.worked title="three patients, one step"}
To keep it simple, the gradient is one number per patient: $0.4$, $-0.2$ and [5.0]{.n1}. The third patient is unusual.

- Normal step: $(0.4 - 0.2 +$ [5.0]{.n1}$)/3 = 1.73$. The third patient decides alone.
- With the limit $C=1$: the third gradient becomes [1.0]{.n2}. The average is $(0.4-0.2+$ [1.0]{.n2}$)/3 = 0.4$. Then noise is added.

The model can hardly learn this patient by heart now. It also can hardly **learn from** this patient.
:::

### The price, and who pays it

| Study | Task | No protection | Weak budget | Strict budget |
|:---|:-----|:--:|:--:|:--:|
| 1.3 million CT, MRI and ultrasound images [@ziller2024] | classification, MCC | 71.8% | 70.0% ($\varepsilon=32$) | 65.0% ($\varepsilon=1$) |
| 193,311 chest X-rays [@tayebi2024] | several findings, mean AUC | 89.7% | 87.4% ($\varepsilon=7.89$) | 83.1% ($\varepsilon=0.29$) |
| A small liver CT dataset [@ziller2024] | outline the liver, Dice | 91.6% | 79.1% ($\varepsilon=20$) | 42.8% ($\varepsilon=1$) |

The budgets of the first study are **per image**, not per patient. Large datasets pay little, small ones a lot. For the liver **tumours** in the third row, the strict model failed completely (Dice 1%).

Who pays inside a dataset? The rare ones. Their gradients are unusual, so they are clipped most. In natural images and texts, the accuracy fell much more for small groups than for large ones [@bagdasaryan2019]. The chest X-ray study found no stronger discrimination by age or sex overall, but signs that difficult diagnoses and subgroups lose more [@tayebi2024].

What reduces the price:

- **Pretraining on public data.** Models that start from large public models came within a few points of the unprotected ones, on two medical datasets too, and without larger gaps between groups [@berrada2023].
- **Very large batches.** The noise is added once per step, so it is shared by more patients [@de2022].
- **More patients.** This always helps.

### Two ways to use it

The study from this lab also looked at the other end. A very strong attacker had control over the training. Without protection, almost all images could be rebuilt. With a budget of $\varepsilon = 10^9$, which promises nothing on paper, the reconstruction failed, and the performance of the small datasets did not fall measurably [@ziller2024]. Their conclusion: using no differential privacy at all is negligent.

::: {.take}
"Our training is differentially private" can now mean $\varepsilon=1$ or $\varepsilon=10^9$. The first is a proven limit for every attack. The second is a cheap protection against the reconstruction attacks that were tested. It promises nothing against membership inference. Both are useful, but they should not have the same label.
:::

:::: {.check}
::: {.q}
Why must the clipping limit not be chosen by looking at the largest value in the data?

The limit would then depend on one patient, and by publishing it (or the amount of noise) you reveal something about this patient. Choose it from general knowledge, or spend a part of the budget on it.
:::

::: {.q}
A paper reports $\varepsilon=3$ for a chest CT model, "per slice". What does this mean for a patient with 200 slices?

By simple adding, the bound for the person is $\varepsilon=600$, which is no promise at all. Ask for a guarantee per patient.
:::
::::

## Copies, forgetting and language models {#copies}

### Synthetic data: the false promise

The idea sounds perfect. Train a generator on real patients, then share artificial ones. "These people don't exist, so there is no privacy problem."

But section 3 showed that generators copy. For tables, a careful study in 2022 found that synthetic data either did not prevent attacks or were no longer useful. The trade-off was not better than with old methods, and it was hard to predict [@stadler2022].

Can't we just sort out the copies? The lab tested such **privacy filters** on artificial chest X-rays [@koeken2025]. A filter gave the alarm "too close to a real patient" for 84.3% (or 76.8%, depending on the version) of images of people who had **never been in the training data**. And ten filters, trained in the same way, agreed on only 40.4% of the images in the better version. At the same time, some obvious copies went through.

::: {.key}
Synthetic is not the same as private. Synthetic data are private if the **generator** was trained with differential privacy, or if somebody has attacked it seriously and failed.
:::

### Forgetting on request

Article 17 of the GDPR gives people the right to have their data deleted. (There are exceptions, among them research that would be seriously harmed by the deletion.) What about a model that has learned from the file?

- **Exact:** train again without this person. Always right, usually too expensive. A trick is to train several models on separate parts of the data. Then only one part has to be trained again [@bourtoule2021].
- **Approximate** ("machine unlearning"): change the weights so that the model behaves *as if* it had not seen the person. Fast, but hard to prove.

The lab has tested such methods for medical images. They worked on the patients who should be forgotten, but the model became worse on new patients, above all when many people wanted to be forgotten [@nasirigerdeh2024]. A large group of researchers warned in 2024: removing information from the weights and hiding it in the answers are two different things. The second is easy to mistake for the first [@cooper2024].

There is another reason to care, without any attacker. A model that saw your old scans is **biased towards your old state**. If you come back with a new disease, it finds it less often than a model that doesn't know you [@knolle2026memo].

### Language models that were trained on letters

Two results about models that are fine-tuned on hospital text:

- In 2026, a study with over 13,000 real hospital records found that memorisation was common, and stronger than in general texts. In a separate test with published medical texts, up to 87% of what a model had memorised in a first training was still there after a second one [@li2026memo].
- The lab asked a harder question: what about names that appear **only in the input**, while the model learns a harmless task such as classifying? They were memorised, too. Differential privacy reduced it most reliably in the small model, but even the best methods removed only about 40% of the directly memorised personal data [@szep2026].

So: remove names **before** the training, not after. And treat a model that was fine-tuned on letters like the letters themselves.

:::: {.check}
::: {.q}
A company offers "100% synthetic, therefore GDPR-free" patient data. Which two questions do you ask?

How was the generator trained, with which privacy budget per patient? Which attacks did you try, and what was the result for the most unusual patients, not on average?
:::

::: {.q}
A patient wants to be deleted from a model that a hospital has used for a year. Which three options are there?

Train again without the patient. Use an approximate method and test whether an attack still finds a trace. Or show that the influence was never large, because the model was trained with differential privacy per patient. The third has to be planned from the start.
:::
::::

## Rules and rooms {#governance}

In the case at the start, the people had permission. How do good systems organise access?

**Data access committees** read every application. Who are you, what is the question, do you need all of these data?

**Trusted research environments** (or secure processing environments) turn the direction around. You log in, you work inside, and you can't take the data home. Only results leave, and a person or a program checks them first. A common checklist is the **Five Safes**: safe projects, people, data, settings and outputs [@fivesafes2026].

**A trained network is an output, too.** A table with 20 numbers can be checked by hand. How do you check 300 million weights? The attacks of section 3 are one way.

**The European Health Data Space** will make this the normal way. The regulation has been in force since March 2025 [@ehds2025]:

| Date | What happens |
|:--|:--------|
| March 2027 | The Commission has to finish important detailed rules |
| March 2029 | Research use starts for most kinds of data, for example health records |
| March 2031 | The remaining kinds follow, such as genomic data |

Researchers apply at a national office, get a permit, and work in a secure environment. Patients can opt out of this use in a simple way, and can change their mind. For some important public purposes, the data may still be used.

:::: {.check}
::: {.q}
You train a network inside a secure environment and want to take the weights out. Why might the answer be no?

The weights can contain traces of single patients. The people who check outputs can't see this by looking. Offer differential privacy per patient, or the results of a serious membership attack.
:::

::: {.q}
Match the protection (access committee, secure aggregation, differential privacy, secure environment) with the danger: a curious server; a researcher who sells the data; a project with a bad purpose; an attack on the published model.

Committee: bad purpose. Secure aggregation: curious server. Differential privacy: attack on the model. Secure environment: the researcher who sells. No tool replaces another one.
:::
::::

## Where this shows up in Rückert's lab {#lab}

The line of this work goes from "can we train privately at all?" to "who carries the risk?".

| Work | In one line | Connects to |
|:------|:--------|:----|
| Ziller and colleagues 2024 [@ziller2024] | Even a huge budget stops the known reconstruction attacks, almost for free | Section 5 |
| Knolle and colleagues 2026, *Nature* [@knolle2026] | The average attack hides a few patients who are fully exposed. Small groups carry more of the risk | Paper P6 |
| Knolle and colleagues 2026, memorisation bias [@knolle2026memo] | A model that knows your old data misses your new disease more often | Section 6, Lesson 9 |
| Kaiser and colleagues 2026 [@kaiser2026] | If everybody may choose their own privacy budget, the choices of the others change **your** risk. Attackers can use this on purpose | Section 5 |
| Szep and colleagues 2026 [@szep2026] | Fine-tuned language models remember names they only saw in the input | Section 6, Lesson 10 |
| Koeken and colleagues 2025 [@koeken2025] | Filters for synthetic X-rays give a false sense of security | Section 6 |

## Open research questions {#open}

::: {.research title="what does a guarantee per patient cost?"}
**Unsolved:** The usual guarantee is per image (Paper P6). For patients with many images, this says little. How much accuracy do we lose if the promise is made for the person?

**Why it is hard:** clipping per patient throws away more information from people with many images, often the sickest.

**A first small study:** take the features of a public chest X-ray model and train only a private linear classifier on top, which runs on a laptop. Compare budgets per image and per patient, with 1, 3 or all images of each person. Report the AUC, and the AUC for the patients with the most images.
:::

::: {.research title="does forgetting cure the memory of an old disease?"}
**Unsolved:** Memorisation bias was described in 2026 [@knolle2026memo]. Unlearning is tested with attacks and with accuracy. I found no study that asks whether unlearning repairs the biased prediction when the patient returns.

**Why it is hard:** you need many models, and a comparison with a model that never saw the patient.

**A first small study:** chest X-rays with several visits per patient are public. Train small models with and without the early visits of 200 patients. Apply two unlearning methods. Measure the prediction on the **later** visits. Is it closer to the model that never knew them?
:::

::: {.research title="a proper test for privacy filters"}
**Unsolved:** A filter for copies is a diagnostic test for a rare event. But filters are reported without sensitivity at a fixed rate of false alarms, and without the prevalence of copies [@koeken2025].

**Why it is hard:** there is no clear border between "similar because it is the same person" and "similar because all healthy chests look alike".

**A first small study:** plant real images with small changes (rotation, contrast, cropping) among images of strangers, at rates of 0.1%, 1% and 10%. Score three public image encoders as filters. Report the share of copies found at low false alarm rates.
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain differential privacy to a doctor in two sentences, without a formula.

For example: "We add a small, controlled amount of randomness to the training, so that the finished model would look almost the same if any one patient had not taken part. So the model says very little about whether any one person was in the study, and the price is a slightly less exact model."
:::

::: {.q}
A consortium writes: "Privacy is guaranteed by federated learning, encryption and pseudonymisation." Which danger is not covered at all?

The finished model. All three protect data during storage and training. Membership inference or extraction on the published model needs differential privacy, or at least a serious test.
:::

::: {.q}
A model has a membership attack AUC of 0.51 on average. It was trained without differential privacy on 3,000 patients with rare diseases. Would you publish the weights?

Not on this basis. With rare diseases, single patients can be fully exposed while the average is near 0.5, and membership reveals the diagnosis. Look at each patient, or train with a guarantee per patient.
:::

::: {.q}
Your private model has an AUC of 0.87 instead of 0.90. The head of the clinic says: "We don't accept worse care for privacy." What do you answer?

First ask where the 3 points are lost: for all patients or for rare groups? Then the options: public pretraining, larger batches, more sites, a weaker budget that still stops the known reconstruction attacks. And without protection, some people may refuse to give their data.
:::
::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| Article 9 GDPR | Health and genetic data are forbidden by default. You need an exception. |
| Pseudonymised / anonymous | Name replaced by a code / nobody can realistically find the person. |
| Membership inference | Was this person in the training data? A test with false alarms and a prevalence. |
| Federated learning | The model travels, the data stay. Protects the data, not the finished model. |
| Epsilon | The odds of an attacker can grow by at most $e^{\varepsilon}$. Small is strict. Per image or per patient? |
| Clipping | Limits what one person can change. Hurts the unusual ones most. |
| DP-SGD | Clip each gradient, add noise. |
| Machine unlearning | Making a model forget a person. Exact is expensive, approximate is hard to prove. |
| Trusted research environment | You go to the data. Only checked results leave. |

## Go further {#further}

- **One overview:** Rieke and colleagues, *The future of digital health with federated learning* [@rieke2020]. Free. Start here.
- **One tutorial:** [Programming Differential Privacy](https://programming-dp.com/), a free online book with Python code. The first chapters are enough to start.
- **One guide for training:** *How to DP-fy ML* [@ponomareva2023]. Free. What to report.
- **One classic:** the first pages of Dwork and Roth, *The Algorithmic Foundations of Differential Privacy* [@dwork2014].
- **One tool to try:** [Opacus](https://opacus.ai/) adds DP-SGD to a PyTorch model with a few lines. Compare $\varepsilon$ of 1, 8 and no protection, and look at the rare class first.
