---
title: "Explanations and doubt"
kicker: "LESSON 12"
minutes: 90
summary: "What a heat map can and can't tell a doctor, why 'nothing' has no natural value in an image, and how a model can say honestly that it doesn't know."
fast: "Read sections 1, 3, 5 and 7, then the cheat sheet (30 min). If you know Shapley values, the part on baselines in section 3 is the bridge from your tables to images."
---

## The heat map pointed at the bones {#case}

::: {.story title="an explanation that everybody could see"}
457 clinicians in 13 US states read short cases of patients who could hardly breathe [@jabbour2023]. For each case they had to judge three possible causes: pneumonia, heart failure, or the lung disease COPD. Without help, they were right in 73.0%.

Then they got advice from an AI. Some of the models were broken on purpose. One of them said "pneumonia" for everybody aged 80 or older. Half of the clinicians also saw a heat map of what the model looked at. For the broken models, the map pointed at things such as low bone density. That is a sign of age, not of pneumonia.

The broken advice cost 11.3 points of accuracy. With the heat map it cost 9.1 points. The difference may be chance (95% interval from -2.7 to 7.2).
:::

The explanation was true. It said: "I looked at the bones." The information was on the screen, and the damage hardly got smaller. Two of three participants had not known that an AI can be systematically biased against or for certain groups of patients.

Three things change when you leave tables:

- **A pixel means nothing alone.** "Pixel 20,417 contributed 0.03" helps nobody.
- **"Absent" has no natural value.** In a table you replace a feature by values from other rows. What do you put in the place of a lung?
- **The reader is a busy doctor**, not the person who built the model.

The first half of this lesson is about explanations: why did the model say this? The second half is about doubt: how sure should it be?

## Who wants an explanation, and for what? {#why}

"The model must be explainable" sounds like one wish. It is at least four, from four different people.

| Who asks | The question | What would answer it |
|:---|:------|:--------|
| The developer: **debugging** | Does it use a shortcut? | Patterns over many patients, and tests that change the image |
| The doctor: **trust** | Should I follow the advice for *this* patient? | Something that looks different when the advice is wrong |
| Patient and authority: **law** | On what grounds, and who decided? | Documents, main reasons in plain words, a responsible person |
| The researcher: **discovery** | What does it see that we don't know? | Ideas that can be tested in a new experiment |

**Trust** is the hardest line. An explanation helps the doctor only if it lowers trust when the model is wrong. An explanation that always looks convincing is worse than none.

**Law.** The EU AI Act asks that high-risk systems are transparent enough for their users to interpret the output and use it well (Article 13). It doesn't name a technique. The personal right to an explanation (Article 86) covers only the systems listed in Annex III. Medical devices usually become high-risk by another route, Annex I [@aiact2024]. This part is changing (Lesson 1).

**Discovery** works, with care. A team at Google generated pictures that show what raises or lowers a model's score, and gave them to experts from several fields. They found known signs of disease, some unknown but plausible ones, and also this: for low haemoglobin (too little red blood pigment), a model that looked at photos of the eye used **eye make-up** [@lang2024]. The explanation produced a question that people could check.

Do we need explanations at all? Some researchers say: not as a condition. Doctors use drugs whose mechanism is unclear, because trials show that they work [@mccoy2022]. Others warn that today's methods give false hope for single patients, and that careful validation is the more direct way to safety [@ghassemi2021].

::: {.key}
An explanation is a tool for a purpose. It never replaces the evidence that the model works. A wrong model with a nice explanation is still wrong.
:::

:::: {.check}
::: {.q}
A company writes: "Our product shows a heat map, so doctors can trust it." Which question do you ask?

"Does the map look different when the product is wrong?" If the maps for right and wrong answers look alike, they can't help a doctor to decide when to trust. They can only raise trust everywhere.
:::

::: {.q}
For which of the four purposes is it fine if an explanation is wrong for some single patients?

Debugging and discovery. There you look for patterns over many images, and you test the idea afterwards. For the doctor at one bed, the single case is all that counts.
:::
::::

## Attribution maps and how they fail {#maps}

An **attribution map** gives every pixel a number: how much did it add to the score? Four methods cover most papers.

| Method | What it does | What to watch |
|:---|:-------|:------|
| Gradient (saliency) | How much does the score move if this pixel moves a little? | Noisy. Says "sensitive", not "important". |
| Grad-CAM [@selvaraju2016] | Weights the maps of the last convolution layer by their gradients | Coarse. If the network shrinks the image 32 times, a 512-pixel image has a 16 x 16 map. A small nodule is one cell. |
| Integrated Gradients (IG) [@sundararajan2017] | Walks from a **baseline** image to the real one and adds up the gradients on the way | The result depends on the baseline. |
| SHAP on images | Hides groups of pixels and fills the hole with something | The result depends on the groups and on the filling. |

IG is the one to understand:

$$\text{IG}_i = (x_i-b_i)\int_0^1 \frac{\partial f\big(b+\alpha(x-b)\big)}{\partial x_i}\,d\alpha$$

| Symbol | Meaning |
|:--|:--------|
| $x_i,\ b_i$ | pixel $i$ in the patient's image and in the baseline |
| $f$ | the score of the model, for example for "collapsed lung" |
| $\alpha$ | the position on the way from the baseline (0) to the patient (1) |

All attributions together add up to $f(x)-f(b)$. For a linear model, $\text{IG}_i=w_i(x_i-b_i)$. You know this number: it is the interventional Shapley value with **one single background patient**, the baseline. So the old question from tables returns: what do you put in the place of a missing feature?

### What counts as absent? {#nothing}

Papers often take a black image. Zero sounds like nothing. But black has a meaning in medicine. On an X-ray, air is black. In a collapsed lung (**pneumothorax**), air in the wrong place *is* the disease.

Now look at the factor $(x_i-b_i)$. Where the patient is as black as the baseline, it is zero. **The attribution is zero there, whatever the model does.** A black baseline can't show a black disease.

::: {.demo #absent title="same patient, same model, five kinds of 'nothing'"}
:::

::: {.key}
The baseline is half of the question. "Why this score, compared with a black image?" and "why this score, compared with this patient in a healthy state?" are two questions, and both answers can be right. A heat map without its baseline is an answer without its question.
:::

A baseline that shows the same patient without the disease sounds ideal. It has to be generated, and it brings its own trap. Paper P8 tells that story.

### Five ways to be wrong

| Failure | How it was found |
|:---|:--------|
| **1. The map ignores the model.** | Replace the weights by random numbers. If the map stays the same, it shows the image, not the model. Guided Backpropagation fails this test, plain gradients and Grad-CAM pass [@adebayo2018]. On X-rays with collapsed lungs, five of eight methods failed [@arun2021]. |
| **2. It points to the wrong place.** | On chest X-rays, the best of seven methods overlapped 24% less with the reference outlines than a second group of radiologists did. For lung lesions it was 76% less [@saporta2022]. |
| **3. It doesn't notice that the model broke.** | Tiny changes to the X-rays lowered the AUC of a commercial prototype by 8.6%. The maps did not change [@zhang2024]. |
| **4. It misses shortcuts nobody expects.** | Networks were trained to use a hospital tag, a stripe or a blurred background. People who didn't know what to look for could not find it with any method. Some maps also accused networks that were clean [@adebayo2022]. |
| **5. It says where, not what.** | A red spot over the lower lung doesn't say whether the model saw fluid, a rib or a shadow of the breast. The doctor fills the gap with a story of their own [@ghassemi2021]. |

A striking example for number 2: the network recognised tubes and other devices on the X-ray almost perfectly (AUC 0.969). Its map overlapped with the devices by only 0.163 (intersection over union) [@saporta2022]. The model was right, and the map little help.

Number 4 is not the last word. In a study with three artificial confounders in chest X-rays, SHAP and one interpretable network did best and found them reliably [@sun2023]. One difference: here the test knew what to look for. Knowing what to look for helps an automatic test. It doesn't always help people: in a 2022 study, even users who were told about the fault rejected the broken model with only one of three kinds of explanation.

::: {.warn}
**"The map lights up on the tumour, so the model is fine."** You looked at the cases where the map agrees with you. Look at the errors, look at the healthy patients, and change something in the image to see whether the score moves (Lesson 9).
:::

:::: {.check}
::: {.q}
A pressure recording of the oesophagus (the food pipe) shows no pressure where a healthy person has a strong wave. The value there is almost 0. You use IG with a zero baseline. What do you see at this place?

Almost nothing, because $x_i-b_i\approx 0$. The missing wave is the disease, and exactly there the map is silent.
:::

::: {.q}
You randomise the weights of the last layers, and the heat map hardly changes. What have you learned?

The map doesn't depend on what the model learned there. It probably shows edges of the image. You can't use it to explain or to debug this model.
:::

::: {.q}
How is the choice of baseline related to "interventional or conditional" for Shapley values?

Both ask what replaces a missing feature. A fixed baseline or random other patients break the link to the rest of the image (interventional). A healthy version of the same patient keeps the rest fixed and realistic, so it is closer in spirit to the conditional view.
:::
::::

## Healthy twins and models you can read {#readable}

### Counterfactual images

A **counterfactual image** answers: "How would this image look if the model said *healthy*?" A generative model changes the image until the score flips. Then you compare the two.

This shows *what* changed, not only where. It has worked well for debugging. For five classifiers of skin images, dermatologists described what differs between such pairs. They found signs that doctors use, such as the pattern of pigment, and signs that nobody wanted, such as the colour balance of the photo [@degrave2023].

As help for single decisions, the gain so far is small. With counterfactuals instead of maps, the confidence of two radiologists in true alarms rose by 0.15 on a scale of five points [@cohen2021].

There are two ways to believe too much:

1. **It is a picture of the model, not of the patient.** If the model uses the chest tube, the "healthy" version loses its tube. That doesn't mean the patient gets healthy when you pull it out.
2. **The generator adds its own ideas.** A generator that learned from healthy images makes things look healthy. It can remove a real tumour or invent one [@cohen2018]. And it can change the person. On retinal scans of the eye, several editing methods made excellent images, but one group of methods often turned the eye into *another* eye. Choosing the method by realism did not protect against this [@posada2026].

So a counterfactual has four exams to pass, and papers often report only the first two:

| Exam | Question |
|:--|:-----|
| Success | Does the model's answer flip? |
| Realism | Does it look like a real scan? |
| Small change | Is everything else left alone? |
| **Identity** | Is it still the same person? |

### Models that are built to be read

| Idea | How it answers | Example in medicine | Weak point |
|:--|:----|:----|:----|
| **Concept bottleneck** | Image, then named concepts, then diagnosis. The doctor can correct a concept and the answer changes. | Knee X-ray: "bone spur", then the grade of arthritis [@koh2020] | A "concept" can carry hidden information and not mean what its name says [@margeloiu2021] |
| **Prototypes** | "This part looks like that example." | Edges of a mass in mammography, without loss of accuracy [@barnett2021] | Similar for the network is not always similar for you [@hoffmann2021] |
| **Graph of real parts** | Nodes are vessels, gaps or tissue regions, with properties such as width and length | Vessels of the retina [@lux2025graph], tissue slides [@weers2025] | What the graph leaves out is invisible for the model |

Graphs give the explanation the right unit. An eye doctor can check "these three narrow vessels and this empty area". Nobody can check "these 400 pixels".

### The debate you should know

Cynthia Rudin wrote the classic: *Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead* [@rudin2019]. If an explanation were completely faithful to the model, it would *be* the model, and you wouldn't need the black box. So every explanation is wrong somewhere, and you don't know where.

The answer from the other side: what protects patients is testing, not reading [@ghassemi2021; @mccoy2022].

::: {.take}
For tables with some dozens of columns I side with Rudin: try the readable model first. For images the line is less clear. In a concept model, the step from pixels to "bone spur" is still a black box, only a smaller one. Still, a doctor can check "bone spur" on the image, and can't check "score 0.83".
:::

:::: {.check}
::: {.q}
A counterfactual of an X-ray with a collapsed lung removes the chest tube and leaves the lung as it is. The score flips to "healthy". What have you found?

A shortcut. The model reads the treatment, not the disease. The counterfactual did its job. As a picture of a healthy patient it would be nonsense.
:::

::: {.q}
Why isn't a realistic image enough?

Realism only says that the image could be *somebody's* scan. For a comparison you need the same person, or you will read differences between two people as signs of the disease.
:::

::::

## Does it help? Testing explanations {#testing}

### With doctors

| Study | Who | What they found |
|:---|:---|:------|
| Prinster 2024 [@prinster2024] | 220 physicians, chest X-rays | Compared with explanations by example images, marks on the image gave better accuracy when the AI was right. They also made people follow the AI faster, *whether it was right or not*. |
| Chanda 2024 [@chanda2024] | 116 dermatologists, skin cancer | The AI raised accuracy from 66.2% to 72.3%. The explanations added no clear gain (73.2%). Confidence and trust rose. |
| Nicolson 2025 [@nicolson2025] | 10 sonographers, age of a pregnancy | The model cut the error from 23.5 to 15.7 days, explanations to 14.3 (not significant). Some people got *worse* with them. |
| Xu 2026 [@xu2026] | 623 lay people, 153 primary care doctors, skin | With explanations from a language model, lay people followed good and bad advice more. Experienced doctors were not misled. |

A systematic review from 2026 found 51 studies in medical imaging that involved clinicians. In short: attribution maps improve how clinicians *feel* about the system. The effect on decisions is unclear [@uddin2026].

::: {.key}
The goal is not trust. The goal is **appropriate** trust: more when the model is right, less when it is wrong. A study that shows only correct advice can't measure it. Look for the arm with wrong advice first.
:::

### Without a known truth {#notruth}

Two words are often mixed up. An explanation is **faithful** if it describes what the model really does. It is **plausible** if it looks right to a human [@jacovi2020]. A map of a bad model should look bad.

| Test | What it checks | Weak point |
|:---|:----|:-----|
| Randomise the weights | Does the map depend on the model at all? | Passing says little |
| Overlap with the doctor's outline | Plausible? | A *true* map of a model with a shortcut gets a bad mark |
| Delete the most important pixels and watch the score | Faithful? | The hole must be filled. The choice of baseline is back, and images with holes look like nothing the network knows [@hooker2019] |
| Plant a shortcut | Does it find a known fault? | Only faults that you thought of |
| Synthetic disease in a real scan | Faithful *and* in the right place | The world is simpler than a hospital |
| Decisions of doctors, with right and wrong advice | Useful? | Slow and expensive |

The fifth row deserves more use. In one study, artificial lesions were put into real MR images of the brain, so the pixels that decide the class are known. Popular methods, applied to the *same* network, differed vastly in how well they found them, even on images that were classified correctly [@oliveira2024].

::: {.warn}
**"Our map overlaps with the tumour, so it is more faithful."** Overlap measures agreement with the doctor. If the model really looks at the tumour, both are the same. If it doesn't, the better map gets the worse mark.
:::

:::: {.check}
::: {.q}
Method A covers the tumour in 80% of the images, method B in 50%. Both explain the same model. Which one is better?

You can't know. If the model uses something outside the tumour in half of the cases, B is honest and A is only pretty.
:::

::: {.q}
You plan a study: 30 radiologists, AI advice that is correct in all cases, with and without explanation. What is missing?

Cases with wrong advice. Without them you can only show that people follow the AI more. You can't show that they follow it *when they should*.
:::
::::

## How sure should it be? {#doubt}

Doubt has two sources, and they call for different actions.

| | Aleatoric (in the data) | Epistemic (in the model) |
|:--|:-----|:-----|
| **Meaning** | The image doesn't contain the answer | The model hasn't seen enough of this |
| **Example** | A blurred scan, a border on which experts disagree | A child, when all training patients were adults |
| **More training data?** | Doesn't help | Helps |
| **What to do** | Order another test | Don't use the model here, ask a human |

The usual tools let several models vote. An **ensemble** is the same network trained about five times with different random starts [@lakshminarayanan2017]. **Monte Carlo dropout** is cheaper: keep dropout switched on at test time and ask one network many times [@gal2016]. If the voices agree that it is 50:50, the doubt is in the data. If they contradict each other, the doubt is in the model.

::: {.worked title="two patients, both at 50%"}
Four networks give the probability of cancer. Doubt is measured by the entropy $H(p)=-p\log_2 p-(1-p)\log_2(1-p)$: 0 is certain, 1 is a coin toss.

| | Four answers | Mean | Total doubt $H(\text{mean})$ | Mean of the single $H$ | Difference |
|:--|:---:|:--:|:--:|:--:|:--:|
| Patient A | 0.50, 0.50, 0.50, 0.50 | 0.50 | [1.00]{.n1} | [1.00]{.n2} | 0 |
| Patient B | 0.95, 0.05, 0.90, 0.10 | 0.50 | [1.00]{.n1} | [0.38]{.n3} | 0.62 |

For B: $H(0.95)=H(0.05)=0.29$ and $H(0.90)=H(0.10)=0.47$, so the mean is [0.38]{.n3}.

- The mean of the single entropies is the **aleatoric** part: each network's own doubt.
- The rest is the **epistemic** part: [1.00]{.n1} $-$ [0.38]{.n3} $=0.62$.

Both patients get "50%" on the screen. For A, order another test. For B, the answer depends on which network you happened to train.
:::

Two warnings. The clean split works on simulated data, but it doesn't always carry over to real images. In the same comparison, ensembles were the most robust method across tasks [@kahl2024]. And an ensemble measures disagreement only. When all members share a wrong idea, they are certain together.

If you publish one network, you hide the disagreement. In one experiment with 50 equally good networks, at least two of them disagreed on 1.2% to 50% of the images, depending on dataset and architecture [@lockfisch2025]. Paper P7 is about this.

### Not from this world

A network with three diagnoses gives one of the three to every image, also to a photo of a shoe. **Out-of-distribution (OOD) detection** asks first: does this look like my training data at all? *Far* cases, such as the wrong body part, are easy. *Near* cases, such as a new scanner or a rare disease, are the dangerous ones.

A benchmark with 14 medical datasets and 24 methods found that the results from ordinary photos don't carry over to medical images [@gutbrod2025]. So "best on ImageNet" is no argument here.

### Doubt about an outline

For a segmentation, every pixel can have a probability. The map then shows a ring of doubt around each organ, which helps nobody. The doctor asks: **can I use this outline, or must I draw it again?**

In a comparison on five public 3D datasets, a simple method did best: let several networks draw, and measure how much their outlines overlap with each other [@zenk2025]. Low overlap means: look at this one.

:::: {.check}
::: {.q}
Experts disagree about the border of a tumour in half of the images. You collect ten times more images. Which doubt shrinks?

The epistemic part. The doubt at the border is in the data. Only a better image or a clearer definition of the border would reduce it.
:::

::: {.q}
An ensemble of ten networks is certain and wrong. How is this possible?

They saw the same data with the same bias, so they learned the same mistake. Agreement shows that the answer doesn't depend on the random start. It doesn't show that the answer is true.
:::
::::

## A promise you can check {#promises}

### Conformal prediction from zero

A probability of 0.7 from a neural network is a feeling, not a promise (Lesson 2). **Conformal prediction** turns it into a promise with a simple trick: count on patients with known answers how often the feeling was wrong [@angelopoulos2021].

The output is a **set** of diagnoses instead of one. The promise: for 80% (or 90%, you choose) of the patients, the true diagnosis is in the set. It works with any model, even a bad one.

::: {.worked title="nine patients and a promise of 80%"}
Nine patients with known diagnosis were *not* used for training (the **calibration set**). For each, take the probability $p$ that the model gave to the **true** diagnosis. The surprise is $1-p$.

| Patient | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| $p$ | .92 | .85 | .81 | .74 | .66 | .58 | .45 | .30 | .12 |
| Surprise, sorted | .08 | .15 | .19 | .26 | .34 | .42 | .55 | [.70]{.n1} | .88 |

**Step 1.** Which rank? $k=\lceil (9+1)\cdot 0.8\rceil = 8$. The eighth smallest surprise is [0.70]{.n1}.

**Step 2.** Every diagnosis with a surprise of at most [0.70]{.n1} enters the set. That means: probability of at least 0.30.

**Step 3.** New patients:

| Pneumonia | Heart failure | COPD | The set |
|:--:|:--:|:--:|:----|
| 0.85 | 0.10 | 0.05 | pneumonia |
| 0.48 | 0.34 | 0.18 | pneumonia *or* heart failure |
| 0.36 | 0.33 | 0.31 | all three: "I don't know" |

**Why it works.** If the new patient comes from the same source, their surprise is equally likely to take any of the 10 ranks among the ten patients. The chance of rank 8 or lower is $8/10$. That is the whole proof.
:::

The size of the set is the doubt, in a form that a doctor can use. Now the small print:

1. **It is an average over patients.** It is not a promise for this patient or this group. An exact promise for every individual is impossible without further assumptions [@barber2021].
2. **It is an average over calibration sets.** With nine patients, the real rate of this one system may lie anywhere between 52% and 97%. With 500 patients and a promise of 90%, it is 87% to 92%.
3. **Only the same source counts.** With a new scanner or a new hospital, the promise is gone.
4. **"All diagnoses" always keeps the promise.** So look at the size of the sets too.
5. **Small samples can't promise much.** For 95%, $k=\lceil 10\cdot0.95\rceil=10$, but there are only nine patients. You need at least 19.

Point 1 hurts most when a disease is rare. If 95% of the patients are covered in 92% of cases and the other 5% in only 50%, the average is $0.95\cdot92+0.05\cdot50\approx 90\%$. The promise is kept.

::: {.demo #conformal title="the promise is kept, but not for everybody"}
:::

A real case, from a 2026 preprint: for multiple sclerosis (MS) on brain MRI, a system promised 90%. On scans from weaker (1.5 tesla) machines, healthy people were covered in 95.2% of cases, people with MS in **16.9%**. A separate threshold for each class raised this to 77.5%. That is still below the promise. For calibration, only 123 image slices of people with MS were available [@millar2026]. Two problems mix here: the disease is rare, and the network was trained on 3 tesla scans.

It can also work well. For prostate biopsies from the same lab and scanner as in training, an AI alone made 14 errors (2%). With conformal prediction, one of 794 predictions was wrong. The price: 22% were flagged as unreliable and need a pathologist [@olsson2022].

### The right to stay silent {#silent}

"Flag it and ask a human" is called **selective prediction**. Two numbers describe it. **Coverage** is the share of patients who get an answer. **Risk** is the share of wrong answers among them.

::: {.worked title="ten patients, sorted by confidence"}
| Confidence | .99 | .98 | .95 | .93 | .90 | .85 | .80 | .70 | .65 | .55 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Right? | yes | **no** | yes | yes | yes | yes | yes | **no** | yes | **no** |

- Answer everybody: coverage 100%, risk $3/10=30\%$.
- Answer the best five: coverage 50%, risk $1/5=20\%$.
- Answer the best three: coverage 30%, risk $1/3=33\%$. **Worse than answering everybody.**

A good **risk-coverage curve** falls when you go to the left. This one rises at the end.
:::

::: {.demo #silence title="a model that is confident when it is wrong"}
:::

Two results to remember. In a large comparison of methods for finding a classifier's own errors, the simplest score, the highest softmax probability, was the best overall [@jaeger2023]. So a new uncertainty method has to beat it first. And silence can be unfair: over five datasets, the gap between groups often grew when the model answered fewer cases. One of the datasets was fluid around the lung on X-rays, where the hard group is the patients *without* a tube [@jones2021]. They are the ones who are not treated yet.

:::: {.check}
::: {.q}
You promise 90% and have 9 calibration patients. Which surprise is the threshold, and what does it mean for the sets?

$k=\lceil 10\cdot 0.9\rceil=9$, so the largest, 0.88. Every diagnosis with a probability of at least 0.12 enters. The sets get longer: the second patient of the example now has all three diagnoses.
:::

::: {.q}
A hospital buys a system with "guaranteed 95% coverage", calibrated in another country. What is the guarantee worth?

Nothing until it is calibrated again with patients of this hospital. The proof needs new patients from the same source as the calibration patients.
:::

::::

## Where this shows up in Rückert's lab {#lab}

| Work | In one line | Connects to |
|:-----|:--------|:---|
| Geiger and colleagues [@geiger2025] | Which image means "nothing" for Integrated Gradients? They use a generated healthy version of the patient. | Section 3, Paper P8 |
| Posada and colleagues [@posada2026] | Edited retinal scans look perfect and often show another person. Identity must be measured. | Section 4 |
| Atad and colleagues [@atad2026] | A "healthy edit" of a vertebra suggests where a metastasis could be. Then each candidate is shown alone to see if it counts. Outlines without a single training outline. | Section 4, Lesson 4 |
| Lux and colleagues [@lux2025graph] | The retina as a graph of vessels and gaps. As good as image networks for grading diabetic eye disease, and it names the abnormal vessels. | Section 4 |
| Lux and colleagues [@lux2026maps] | The usual segmentation loss distorts the probabilities in a way that can be computed, and corrected, for each image. | Section 6, Lesson 2 |
| Lockfisch and colleagues [@lockfisch2025] | 50 equally good networks disagree about single patients. | Section 6, Paper P7 |

Notice the third row: a counterfactual *proposes*, an intervention *tests*.

## Open research questions {#open}

::: {.research title="how much of the heat map belongs to the generator?"}
**Unsolved:** With a healthy twin as baseline, the map depends on two models: the classifier and the generator. Papers average over many twins to get a smoother map. I found no work that reports how much the map *varies*, and how much of this comes from each side.

**Why it is hard:** there is no single correct healthy twin. Many are plausible, and each gives a slightly different map.

**A first small study:** take a public set of brain MRI with tumour outlines. Train five classifiers with different random starts, and use two generators with ten samples each. Split the variance of the attributions into classifier, generator and sample. Show the doctor a map with an error bar: which parts stay red for every plausible twin?
:::

::: {.research title="which test of an explanation predicts that people find the fault?"}
**Unsolved:** Overlap, deletion and randomisation tests rank explanation methods differently. We don't know which ranking agrees with the thing we want: a person who detects that the model is broken.

**Why it is hard:** studies with people are slow, and each uses other models and other faults.

**A first small study:** plant five kinds of shortcuts of different visibility in a public X-ray set. Compute all automatic tests for five methods. Then ask for each pair of a clean and a broken model: can a simple rule, or a few volunteers, tell them apart from 20 maps? Report which automatic test agrees best with this result.
:::

::: {.research title="honest sets for rare diseases with few patients"}
**Unsolved:** One threshold for all fails the rare disease. A threshold for each disease needs calibration patients who don't exist. Grouping similar classes helps with many classes [@ding2023], but in medicine the similar class can be the harmless one.

**Why it is hard:** a strong promise, a short set and few patients pull in different directions.

**A first small study:** take a public skin image set with rare classes. Compare one threshold, one per class, and groups formed by *consequence* (needs surgery or not) instead of similarity. Calibrate in one hospital, test in another. Report coverage of the dangerous classes and the length of the sets.
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain to a doctor, in two sentences, what a heat map does and doesn't tell them.

For example: "The red area shows which part of the image moved the program's score, compared with an artificial empty image. It doesn't tell you what the program saw there, and it can look just as convincing when the program is wrong."
:::

::: {.q}
A paper: "Our explanations are more faithful: they overlap 15% more with the expert outlines." Write one sentence as a reviewer.

For example: "Overlap with expert outlines measures plausibility; please add an experiment in which the features used by the model are known, for example a planted shortcut or a synthetic lesion."
:::

::: {.q}
A model is wrong in 10% of the cases. The team adds the option to stay silent and reports 4% errors at 60% coverage. Which three questions do you ask?

Good choices: Who are the 40% without an answer, and are they the sickest? What does the simplest baseline, the highest probability, reach at 60% coverage? Does the result hold in another hospital?
:::

::: {.q}
Connect sections 3 and 7: what do the baseline of a heat map and the calibration set of a conformal predictor have in common?

Both are a reference that is easy to overlook. The map answers "compared with what?", the promise holds "for patients like whom?". Change the reference and the result changes, although the model stays the same.
:::
::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| Attribution map | A number per pixel: how much it added to the score. |
| Baseline | The image that counts as "nothing". Half of the question. |
| Integrated Gradients | Gradients added up on the way from baseline to image. The sum is the difference of the scores. |
| Sanity check | Randomise the weights. The map must change. |
| Faithful / plausible | True to the model / convincing for a human. |
| Counterfactual image | How the image must change so that the model changes its mind. |
| Identity preservation | It is still the same person after the edit. |
| Appropriate trust | More when the model is right, less when it is wrong. |
| Aleatoric / epistemic | Doubt in the data / doubt in the model. |
| Ensemble | Several trainings of one network. Shows disagreement, not shared errors. |
| Conformal prediction | A set with a promise: the truth is inside in 90% of cases, on average, for the same source. |
| Coverage | Conformal: how often the truth is in the set. Selective: how many patients get an answer. |
| Risk-coverage curve | Errors among the answers against the share of answers. Should fall to the left. |

## Go further {#further}

- **One interactive article:** Sturmfels, Lundberg and Lee, [*Visualizing the Impact of Feature Attribution Baselines*](https://distill.pub/2020/attribution-baselines/) [@sturmfels2020]. Free. Change the baseline yourself.
- **One tutorial:** Angelopoulos and Bates, *A Gentle Introduction to Conformal Prediction* [@angelopoulos2021]. Free, with [notebooks](https://github.com/aangelopoulos/conformal-prediction). Read the first two chapters and calibrate a model of your own.
- **One overview on doubt:** the review of uncertainty methods for medical images [@lambert2024].
- **One dataset:** [CheXlocalize](https://github.com/rajpurkarlab/cheXlocalize), chest X-rays with outlines by radiologists, from the benchmark in section 3.
