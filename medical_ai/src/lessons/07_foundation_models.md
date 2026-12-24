---
title: "Learning from few labels"
kicker: "LESSON 7"
minutes: 85
summary: "Self-supervision, image-report models and foundation models: where they save labels in medicine, how they are tested, and which findings their features lose."
fast: "Read sections 1, 3, 6 and 7, then the cheat sheet (30 min). Sections 6 and 7 are what you need to read a benchmark of foundation models."
---

## 54 eye doctors for one model {#case}

::: {.story title="the price of 128,175 labels"}
Diabetes can damage the retina, the light-sensitive layer at the back of the eye. A photo shows it early. In 2015 a team wanted a network that reads these photos. They had 128,175 of them. What they didn't have was labels.

So 54 licensed eye doctors and senior trainees graded the photos, **each photo 3 to 7 times**, from May to December 2015 [@gulshan2016]. The result was famous: an AUC of 0.99 on two test sets. It answered one question, "does this eye need a specialist for diabetic damage?".
:::

Three gradings for every photo are at least 384,525 gradings. If one takes half a minute (my assumption), that is 3,200 hours, or 80 working weeks of one doctor. The next question, say glaucoma, starts again from zero.

Eight years later another group trained a network on 1.6 million retina images **without any labels**, and then adapted it to several diseases with few labels each. For predicting heart failure from an eye photo, it beat the other starting points in their comparison with only 10% of the labelled data [@zhou2023]. They called it a **foundation model**: one large model, trained once on a huge amount of mostly unlabelled data, that can then be adapted to many tasks.

The training signal has to come from somewhere. There are four places. After them, the lesson asks how we know that it worked.

| Where the signal comes from | Who pays | Section |
|:-------|:------|:--:|
| Labels of other pictures (dogs, cars) | nobody, it is already done | 2 |
| The image itself | computing time | 3 |
| The report that a radiologist wrote anyway | cleaning and privacy work | 4 |
| Other data of the same patient | linking the records | 5 |

## Why labels are scarce, and what borrowed features give {#transfer}

More money solves the label problem only partly:

- **Only experts can give them.** You can't ask a crowd whether a shadow is a tumour.
- **Experts disagree.** That is why the retina team paid for 3 to 7 opinions per photo.
- **Every new question needs new labels.**
- **Rare diseases have few cases.** There is nothing more to label.
- **One scan is a lot of work.** A CT has hundreds of slices, and an outline takes much longer than a yes or no (Lesson 4).

A cheap trick is to let a program read the written report and extract labels. The CheXpert dataset did this for 224,316 chest X-rays and 14 findings [@irvin2019]. Such labels are free but noisy, and they contain only what the report mentions.

### Starting from cats and dogs

The oldest trick is **transfer learning**: train on ImageNet, a collection of everyday photos, then continue on the medical images. For years everybody did it. In 2019 a careful study asked whether it helps [@raghu2019]. The task was again diabetic damage in retina photos.

| Labelled photos | Network | Random start (AUC) | ImageNet start (AUC) |
|:----|:------|:--:|:--:|
| about 200,000 | ResNet-50 (24 million weights) | 96.4% | 96.7% |
| about 200,000 | small CNN (8.5 million weights) | 96.2% | 96.2% |
| 5,000 | ResNet-50 | 92.2% | 94.6% |
| 5,000 | small CNN | 93.6% | 93.9% |

Read the table twice. With many labels the start hardly matters. With few labels it helps the big network by 2.4 points. But the small network **without** pretraining is already almost as good. A part of the gain was only a repair for a network that was too big.

The picture has become more positive since then. A 2026 study of four retina tasks found that pretraining improved every one of them, by 5 to 18 percentage points of accuracy [@isztl2026]. One plausible reason is that today's networks are mostly transformers, which have fewer built-in assumptions about images and need more data than old CNNs.

::: {.key}
Pretraining replaces labels. So its value is large when labels are few and the network is big, and it shrinks as labels are added. **Never judge a pretrained model at one dataset size only.**
:::

:::: {.check}
::: {.q}
A paper trains on 300,000 labelled X-rays and reports that ImageNet pretraining gives no gain. A colleague with 800 labelled X-rays concludes that they can skip it. Is that right?

No. The gain depends on the number of labels. With 800 images and a large network, pretraining probably helps a lot. A small network from scratch is a good control.
:::

::: {.q}
Why did the 2019 study include small networks? What would the reader have believed without them?

They would have believed that ImageNet features carry medical knowledge worth 2.4 points. The small network shows that a different architecture gives most of that gain with no pretraining.
:::
::::

## Learning from the image itself {#ssl}

**Self-supervised learning** invents a task whose answer is already in the data. The task itself is useless. The features that the network needs to solve it are not. Four families matter.

| Family | The invented task | Known example |
|:-----|:----------|:------|
| Contrastive | Two changed copies ("views") of one image must land close together, all other images far away | SimCLR [@chen2020] |
| Masked reconstruction | Hide most of the image, fill in the missing pixels | MAE, hides 75% [@he2021] |
| Self-distillation | A student sees one view, a teacher another. Their outputs must agree. The teacher is a slow average of the student | DINO [@caron2021], DINOv2 [@oquab2023], DINOv3 [@simeoni2025] |
| Joint-embedding prediction | Predict the *features* of hidden blocks, not their pixels | I-JEPA [@assran2023] |

Contrastive learning asks "is this the same image?", so it learns what describes the whole image. Reconstruction asks "what belongs here?", so it learns local detail.

A large comparison on 3D brain MRI confirms this. With the same data and the same networks, contrastive methods were best for classification and masked reconstruction was best for segmentation. The method that won segmentation came last in classification, and none was good at both [@wald2024openmind]. This is no law: in the retina model of section 1, masked reconstruction beat the contrastive methods for disease detection on most tasks [@zhou2023].

### The contrastive loss, by hand

For image $i$ with its partner view $i^+$, the loss is

$$L_i = -\log \frac{\exp(s_{i,i^+}/T)}{\sum_{j}\exp(s_{ij}/T)}$$

| Symbol | Meaning |
|:--|:--------|
| $s_{ij}$ | similarity between the features of $i$ and $j$ (cosine, from -1 to 1) |
| $i^+$ | the partner: another view of the same image, or its report |
| $j$ | runs over the partner and all other patients in the batch |
| $T$ | temperature: small values make the loss care mostly about the closest ones |

This is cross-entropy for the question "which one is my partner?". The other patients in the sum are called **negatives**.

::: {.worked title="who gets pushed the hardest?"}
Anna has pneumonia. Her X-ray is compared with three reports, with $T = 0.5$. Ben also has pneumonia. Carla is healthy.

| Report of | Similarity | $\exp(s/T)$ | Share of the sum |
|:----|:--:|:--:|:--:|
| Anna (the partner) | 0.8 | 4.95 | [48%]{.n1} |
| Ben | 0.7 | 4.06 | [40%]{.n2} |
| Carla | 0.1 | 1.22 | [12%]{.n3} |

The loss is $-\log($[0.48]{.n1}$) = 0.73$. The share of a negative is also the strength of the push away from it. Ben is pushed with [40%]{.n2}, Carla with [12%]{.n3}.

So the network works hardest to separate Anna from **the other patient with the same disease**. Red is the partner, blue and orange are the negatives.
:::

### What is different in medicine

**1. "Negatives" that are the same disease.** Two random photos from the internet rarely show the same thing. Two random chest X-rays always show the same anatomy, and often the same finding. A study with Rückert as co-author calls the assumption that any two images differ "systematically misleading" in medical data [@holland2024]. Such a pair is called a **false negative** (not to be confused with a missed patient in Lesson 2).

::: {.demo #pairs title="a loss that separates patients with the same disease"}
:::

**2. Views that destroy the sign.** The two views of an image must keep its meaning. What is harmless for a dog can be fatal for a diagnosis:

| Change | Photo of a dog | Medical image |
|:----|:-----|:--------|
| Crop a small part | an ear is still a dog | the nodule may be outside: "with" and "without" are declared equal |
| Change brightness | the same dog | in CT, brightness is the measurement (Lesson 3) |
| Blur | the same dog | fine lung texture is the sign |

Which changes are safe has to be tested for each kind of image, as was done for chest X-rays [@vandersluijs2023].

**3. Better pairs come for free.** The hospital knows which images belong to the same patient, the same eye, the same day. Using two different X-rays of one examination as partners improved the features [@vu2021]. For retina scans, using patient, eye and time helped in five of six tasks [@holland2024].

**4. Volumes.** The largest open collection of 3D scans for pretraining held 114,000 volumes when it was released [@wald2024openmind]. DINOv3 used 1.7 billion photos. The effort can still pay: masked pretraining on 39,000 brain MRIs beat a strong nnU-Net by about 3 Dice points on average [@wald2024mae].

**5. Small signs don't matter to the loss.** A nodule of a few millimetres changes almost no pixels. A network that draws healthy lung there pays nearly nothing for it (section 7).

### Where it went furthest: pathology

A tissue slide is a picture with billions of pixels, cut into thousands of small tiles. A label usually exists only for the whole slide. This is an ideal place for self-supervision. The model UNI used more than 100 million tiles from over 100,000 slides [@chen2024].

A benchmark tested the public models on slides from everyday work in three medical centres [@campanella2025]. Four of its results are worth remembering:

- For finding cancer, **all** pathology models had AUCs above 0.9. The model trained on everyday photos was the weakest.
- For that task, a model with 22 million weights (the authors' own) was on average as good as one with 1.1 billion.
- More training slides did not mean better results. Which tissues were in the training data seemed to matter more.
- Predicting gene changes and other markers from the picture was harder. There, larger models helped a little.

:::: {.check}
::: {.q}
You pretrain with contrastive learning on X-rays from a clinic for lung disease, where 60% of the patients have the same diagnosis. What do you expect?

In a batch of 100 patients, each one with this diagnosis has about 59 false negatives. The loss may separate them by things that don't matter, like body shape or the scanner. Fix the pairs with metadata or reports, or use a method without negatives.
:::

::: {.q}
A colleague wants to segment small bleedings and pretrains with a contrastive loss, "because it won the classification benchmark". Your comment?

Segmentation needs local detail, and there reconstruction won. Compare both, and compare with a well-tuned nnU-Net from scratch.
:::
::::

## Reports as free labels {#reports}

Every X-ray in a hospital comes with a text by a radiologist. In 2020, ConVIRT used the contrastive loss between an image and **its own report**. The network then needed only 10% of the labels to reach what an ImageNet start reached with all of them [@zhang2020convirt]. A few months later, CLIP did the same with 400 million image-text pairs from the internet [@radford2021]. The medical paper came first.

### A classifier without training: zero-shot

After such training, images and sentences live in one space. So you can classify by comparing an image with two sentences. This is called **zero-shot** classification.

::: {.worked title="fluid or no fluid?"}
An X-ray has similarity 0.31 to "pleural effusion" (fluid around the lung) and 0.28 to "no pleural effusion". The model divides by its temperature and applies a softmax to the two values.

With $T = 0.07$: the difference is $(0.31-0.28)/0.07 = 0.43$, so $p = 1/(1+e^{-0.43}) = 61\%$.

With $T = 0.01$: the difference is $3$, so $p = 95\%$.

Same image, same ranking of patients, very different "probability". The number is a score, not a risk. It needs calibration (Lesson 2) before anybody reads it as a percentage.
:::

CheXzero did exactly this. It learned from 377,110 pairs of X-ray and report, with no labels. On 500 test X-rays its mean AUC over five findings was 0.889, only 0.042 below the best supervised model. On average over the five findings, it was not significantly different from three radiologists [@tiu2022].

The recipe spread quickly:

- **BiomedCLIP** learned from 15 million figures and captions of 4.4 million scientific articles [@zhang2025].
- **CT-CLIP** did it in 3D, with 25,692 chest CTs of 21,304 patients. The dataset, CT-RATE, is public [@hamamci2026].
- **Merlin** used 15,331 CTs of the abdomen with their reports and 1.8 million diagnosis codes [@blankemeier2026].

### Five limits you should ask about

1. **The model knows only what was written down.** What is never in the reports can't be learned.
2. **Negation.** Reports are full of "no": no fracture, no effusion. Models of this kind often match the word and miss the "no". In one test, two medical models dropped by 15.8% and 33.2% when the question contained a negation [@alhamoud2025].
3. **Wording.** "Fluid around the lung" and "pleural effusion" can give different answers.
4. **"No labels" is rarely quite true.** CheXzero still used labelled images to choose its settings and the thresholds for some of its scores.
5. **Right answer, wrong reason.** The next case shows it.

::: {.story title="the nodule that wasn't needed"}
In 2026, researchers inserted artificial nodules into real chest CTs and asked seven public models: is there a nodule? They compared each answer with the answer for the same CT without the nodule [@koser2026].

Four of the seven models didn't react to the nodules at all. One of the four, CT-CHAT, still had an AUC of 0.72 on CTs with **real** nodules from the same source as its training data. Then the researchers digitally removed those real nodules. The AUC stayed.

So the model was judging something, but not the nodule. A benchmark that compares answers with reports would have counted this as detection.
:::

:::: {.check}
::: {.q}
A model trained on figures from scientific articles is used in a general practice. Which bias do you expect?

Articles show striking or unusual cases, often cropped and with arrows on them. Everyday images are mostly normal, and the diseases are mild. It is spectrum bias (Lesson 2), but already in the training data.
:::

::: {.q}
What does the nodule experiment show that an AUC can't?

An AUC shows only that answer and label go together. Changing one thing in the same patient shows whether the finding itself moves the answer.
:::
::::

## More than one kind of data {#multimodal}

A doctor also has lab values, age, a heart trace (ECG), earlier letters. A model that combines several kinds of data is **multimodal**. There are three basic ways:

| Way | How | Good for |
|:----|:--------|:------|
| Late fusion | One model per kind of data, average the predictions | simple, survives a missing input |
| Joint fusion | Features are mixed inside one network | effects that need both, such as a shadow **plus** fever |
| Alignment | Contrastive loss between two kinds of data of one patient | training with two, using one |

The third way is a speciality of Rückert's group. In one study, heart MRI and 120 clinical values of 40,000 people were aligned. Afterwards the image model works alone [@hager2023]. In another, a cheap ECG learned from an expensive heart MRI, with data of about 40,000 people. Later the ECG is enough, and its predictions of disease risk improved by up to 12% [@turgut2025].

### When the second kind adds nothing

A 2026 benchmark tested "more data is better" for intensive care patients, with health records and chest X-rays from the MIMIC datasets [@yao2026]:

- For recognising diseases, combining helped, above all for those that need both sources, like pneumonia.
- For predicting death, the best AUC rose from 0.82 with the record alone to 0.85 with the X-ray. For death and for the length of stay, the gains were often not significant.
- About 75% of the stays had **no** X-ray. With all patients included, many fusion models did not beat a transformer that used the record alone.

There are three typical reasons for a zero gain. The second source repeats the first (age can be seen on an X-ray). One source is so strong that the network ignores the other. Or the second source is missing for most patients.

::: {.warn}
**Testing only on patients who have everything.** An X-ray is taken because somebody was worried. Patients with a complete set are different from the rest: usually sicker. The value of the X-ray, measured on them, doesn't hold for everybody else. This has been called the "illusion of multimodal informativeness" [@choi2025]. Lesson 8 treats missing data in general.
:::

What to do about missing inputs? Hide whole inputs at random during training, so that the network learns to live without them. Starting from a foundation model helps too. In a 2026 study from Rückert's group, one part of the MRI was taken away when sorting liver lesions. Networks that started from a foundation model kept a sensitivity of 73%, those with a random start fell to 29% [@scholz2026].

:::: {.check}
::: {.q}
A record-only model has an AUC of 0.82, the version with X-rays 0.83, on the same 900 patients. What do you ask for?

A confidence interval for the **difference**, by resampling the same patients for both models (Lesson 2). Also: how was the record-only model tuned, and how many patients had an X-ray at all?
:::

::: {.q}
Give an example where aligning two kinds of data in training is more useful than fusing them.

Whenever the second one will not be there in use: an expensive scan, a gene test, a report that is written later. The ECG that learned from heart MRI is the model case.
:::
::::

## How do we know that it works? {#judging}

You see a foundation model only through a task and through a **readout**, the way in which its features are used.

| Readout | What is trained | What it tells you | Weak point |
|:----|:-----|:-------|:------|
| k-nearest neighbours | nothing | are similar patients close together? | irrelevant features count as much as good ones |
| Zero-shot | nothing | do image and text fit together? | depends on the prompt |
| Linear probe | one linear layer on fixed ("frozen") features | is the information there, in a simple form? | can't use what is coded in a complicated way |
| Fine-tuning | all weights | how good can it get? | needs more labels, computing time and care |

On ten retina tasks, fine-tuning gave average AUCs between 0.80 and 0.83 for four models. The linear probe on the same models gave 0.76 to 0.79 [@zhou2025]. Frozen features cost a few points. In return you compute the features once, train in seconds, and one feature vector serves a hundred questions.

### Label-efficiency curves

The honest way to show a gain is a curve: performance against the number of labels, for the pretrained model **and** for a strong model from scratch. The demo is a small statistical model of this. Frozen features are few and clean, but kept only a part of the disease signal. Training from scratch can use all of it, but has to find it among thousands of features.

::: {.demo #labels title="how many labels is pretraining worth?"}
:::

Look for three things in such a plot. Where do the curves cross? How high is the flat end of the frozen curve? And is the baseline from scratch a good one?

### Why benchmarks disagree

Here are three results for the **same** public test set, the 18 findings of CT-RATE:

| Model | How it was read out | Mean AUC | Reported by |
|:------|:------|:--:|:----|
| CT-Net, supervised on chest CT | trained with labels | 0.63 | the CT-CLIP paper [@hamamci2026] |
| CT-CLIP, trained on CT and reports | zero-shot | 0.73 | the CT-CLIP paper [@hamamci2026] |
| DINOv3, trained on everyday photos | slice by slice, linear probe | 0.80 | a DINOv3 benchmark [@liu2025] |

Rows 1 and 2 say: reports beat labels. Row 3 says: a model that never saw a CT beats both. And a 2026 benchmark with ten CT models finds that a small **supervised** network is highly competitive with models that learned from text or without labels [@chevli2026]. Its other finding: the order of the models changes with the readout and with the hospital.

These papers don't contradict each other. Zero-shot is not a linear probe, and the first supervised baseline was weak. Before you compare two numbers, check **readout, number of labels, baseline, input size, and who was in the pretraining data**.

### Are general models already enough?

DINOv3 learned from 1.7 billion everyday photos. Used without changes, it does well on X-rays and CT slices. It is weaker on pathology slides, electron microscopy and PET, a scan that shows metabolism [@liu2025].

For the retina, the answers differ. The team behind the retina model found its specialist ahead of the general models when all labels were used. With 10% of the data, DINOv3 was level with it: 0.728 against 0.720 [@zhou2025]. Another group found small general models enough for three of four retina tasks. The specialist was worth its cost only for the difficult grading of diabetic damage [@isztl2026].

::: {.take}
My reading: a frozen general model with a linear probe is now the baseline that every new medical model has to beat, at several numbers of labels. If a paper leaves it out, ask why. Specialised pretraining still makes sense where images look unlike photos: 3D volumes, pathology, raw signals.
:::

### The test patients were in the training data

"We used no labels in pretraining, so there can be no leak." This is wrong. A network that has seen the test images, or other images from the same hospital, has an advantage. Pathology shows how large it can be.

TCGA is a public collection of cancer slides that nearly everybody uses, for pretraining and for testing. One model, pretrained on almost all of TCGA, reached 97.3% (balanced accuracy) for telling two types of lung cancer apart on TCGA slides. On an external test set it fell to 79.0%. A model that had never seen TCGA went from 94.7% to 96.3% [@chen2024]. On the public test, the model that was worse elsewhere won. The authors see this as evidence of contamination.

In an audit of question-answering benchmarks built from TCGA, 92% to 100% of the test cases overlapped with training cases [@zhang2026audit]. In the benchmark of ten CT models, five had used the training part of CT-RATE. The authors therefore added patients from their own hospital, which no model could have seen [@chevli2026].

::: {.key}
A foundation model is only as good as its **readout, its comparison and its test patients** make it look. Look for a curve over the number of labels, a strong simple baseline, and at least one test set that cannot have been in the pretraining data.
:::

Pretraining also copies the bias of its data. The features of one X-ray foundation model differed between men and women, and between Asian and Black patients, and its performance was worse for some groups [@glocker2023]. Lesson 9 returns to this.

:::: {.check}
::: {.q}
Model A wins with the linear probe, model B wins with fine-tuning. Which one is the better foundation model?

It depends on the use. With few labels, many questions or little computing power, A. With one important task and thousands of labels, B. A paper that shows only one of the two readouts tells half of the story.
:::

::: {.q}
You compare your new model with DINOv3 on public chest X-rays. Yours was pretrained on MIMIC-CXR, and the test set is a held-out part of MIMIC-CXR. What is the problem?

Your model knows this hospital, DINOv3 doesn't. Even with a clean split by patient, a part of your gain is home advantage. Add a test set from another hospital.
:::
::::

## What frozen features can't see {#blind}

A scan becomes thousands of patches. Each patch gets a feature vector. For a probe, these vectors are usually **averaged** into one vector for the whole scan. That is where small things disappear.

::: {.worked title="a nodule against a litre of fluid"}
A chest CT covers a cube with sides of 320 mm. With patches of 16 mm there are $20^3 =$ [8,000]{.n1} patches, each with a volume of $16^3 =$ [4,096 mm³]{.n2}.

- **A nodule of 10 mm:** its volume is $\pi \cdot 10^3/6 = 524$ mm³, so it fills $524/$[4,096]{.n2} $= 13\%$ of one patch. In the average over [8,000]{.n1} patches its share is $0.13/$[8,000]{.n1} $\approx 0.000016$.
- **One litre of fluid around the lung:** $1{,}000{,}000/$[4,096]{.n2} $= 244$ patches, a share of $244/$[8,000]{.n1} $= 3\%$.

The fluid weighs about 1,900 times as much as the nodule. Red is the number of patches, blue the volume of one patch.
:::

The nodule can be the more important finding. An average doesn't know that.

::: {.demo #dilute title="hide a lesion in the average"}
:::

The demo separates three losses. If even the orange bar is low, the patch can't show the lesion: it is too faint or too small. If orange is high and blue is low, some healthy patch among thousands looks worse by chance. If blue is high and red is low, only the averaging is to blame.

The benchmark of ten frozen CT models found the same pattern in real scans [@chevli2026]. **Among the eight better models, how well a finding is recognised depended on its contrast and size much more than on the model.** Pacemakers and fluid were easy for these eight (AUC 0.71 to 0.84), but not for the two weakest. Small faint nodules were near chance for all ten. In pairs of similar findings, more contrast added 0.18 to the mean AUC, and more extent 0.16. **Paper P3** explains this study in full.

What can be done?

- **Don't average.** Let a small attention layer choose the patches, or take the strongest ones.
- **Use smaller patches.** Models with the finest patches did best in several parts of that benchmark.
- **Pretrain on regions,** with a loss that asks about places, not only about the whole scan.
- **Accept the limit.** Use a trained detector for small lesions (Lesson 4), and the foundation model for the rest.

:::: {.check}
::: {.q}
A frozen model has an AUC of 0.55 for small nodules. A colleague says: "The encoder doesn't see nodules." Which simple test would you run before you agree?

Put the probe on the features of single patches, at places where a radiologist marked a nodule and at healthy places. If this works, the encoder sees them and the averaging loses them. If it fails too, the colleague is right.
:::

::: {.q}
Why does taking the strongest patch help for a small bright lesion, but not for a large faint one?

The strongest patch uses one value and ignores the rest. A bright spot stands out among thousands. A faint shadow never gives an extreme value anywhere. Its strength is that many patches are a little changed, and only an average collects that.
:::
::::

## Where this shows up in Rückert's lab {#lab}

Six examples, from the heart, the brain, the eye and the lung:

| Work | What it does | Connects to |
|:------|:----------|:----|
| Chevli and colleagues 2026 [@chevli2026] | Tests ten frozen 3D CT models on three groups of patients and finds that size and contrast decide what is visible | Section 7, Paper P3 |
| Holland and colleagues 2024 [@holland2024] | Uses patient, eye and date to choose better pairs for contrastive learning on retina scans | Section 3 |
| Zhang and colleagues 2025 [@zhang2025vita] | One representation from moving heart MRI and patient data, for 42,000 people | Section 5 |
| Jacob and colleagues 2026 [@jacob2026] | Joint-embedding prediction (JEPA) for heart MRI videos, tested with a frozen encoder on six tasks | Section 3 |
| Scholz and colleagues 2025 [@scholz2025] | Adapts DINOv2 to several MRI types at once, and hides whole types in training so that a missing one does less harm | Section 5 |
| Drexel and colleagues 2026 [@drexel2026] | Splits the space between X-ray and report into one part per medical concept, so that it can be inspected | Section 4, Lesson 12 |

## Open research questions {#open}

::: {.research title="where exactly does the small lesion get lost?"}
**Unsolved:** Frozen CT models miss small, faint findings. The loss can happen in the patch, in the averaging, or in the link to the text. One 2026 study found that single patches do contain the lesion (Paper P3, SALT), but it used one scan per collection and did not compare with the average or the text score. I found no study that separates all three, so it is not clear which part to repair.

**Why it is hard:** in real scans, size, contrast, place and patient all change together. And features of single patches are rarely tested, because few scans have marked lesions.

**A first small study:** insert artificial nodules with a grid of sizes and contrasts into public CTs. The nodule experiment of section 4 shows how, with a control edit. Then fit a detection curve for each stage of two or three open encoders: single patch, attention over patches, average, text score. Report the size at which each stage starts to see.
:::

::: {.research title="when are two patients 'the same'?"}
**Unsolved:** False negatives are a known problem, but the repair is not settled. One group changed the loss to avoid them and reported large gains [@wang2022]. In a 2026 study, simply relabelling such pairs as partners made results clearly worse on several datasets [@yoon2026].

**Why it is hard:** "same disease" is a matter of degree. Two patients with pneumonia share one sentence of their reports and differ in ten others.

**A first small study:** take a public X-ray dataset with reports and one small network. Build batches in which you control the share of same-finding pairs. Compare three rules (push, ignore, pull) and measure common and rare findings separately.
:::

::: {.research title="can we tell in advance that a second kind of data will help?"}
**Unsolved:** Linking images with records takes months, and then the gain may be zero. Information theory has measures for shared and extra information. How well they work for clinical data with many missing images is not clear.

**Why it is hard:** the patients with both kinds of data are a selected group, so the measured gain is biased.

**A first small study:** use the public benchmark for records and X-rays [@yao2026]. For each disease, compute a cheap forecast from simple unimodal models: does the image explain the errors of the record model? Correct for who gets an X-ray, and compare forecast and real gain over all diseases.
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain to a doctor, in two sentences, what a foundation model for CT is and what it is not.

For example: "It is a program that has looked at tens of thousands of scans and learned to describe them, so that we need far fewer examples from you to teach it a new question. It has not learned to diagnose, and it can miss small, faint findings, so we have to test it for every question."
:::

::: {.q}
A company shows: "Our model, pretrained on 2 million chest images, reaches AUC 0.93 with a linear probe on 50,000 labelled X-rays." Name three things that are missing.

A result with few labels (with 50,000 you may not need pretraining); a baseline such as DINOv3 with the same probe, or a good network from scratch; a test hospital that was not in the 2 million. Also useful: results per finding, because an average can hide the small ones.
:::

::: {.q}
Contrastive learning, masked reconstruction, image-report learning: which one would you start with to find (a) an enlarged heart, (b) the outline of a brain bleeding, (c) a finding for which you have no labels at all?

(a) Contrastive or image-report learning, since it is a property of the whole image. (b) Masked reconstruction, for local detail. (c) Image-report learning, because you can ask with a sentence. In all three cases compare with a frozen general model.
:::

::: {.q}
Why is "we average the patch features" a medical decision and not only a technical one?

It fixes which findings can be found. Averaging favours large changes such as fluid and hides small ones such as an early tumour. Whoever chooses the pooling chooses which patients are missed.
:::
::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| Foundation model | Trained once on huge, mostly unlabelled data, then adapted to many tasks. |
| Transfer learning | Start from weights learned elsewhere. Helps most with few labels and big networks. |
| Contrastive learning | Partners together, all others apart. Good for questions about the whole image. |
| False negative (here) | Another patient with the same finding, wrongly pushed away. |
| Masked reconstruction (MAE) | Fill in hidden patches. Good for local detail. |
| Self-distillation (DINO) | Student agrees with its own slow average. No negatives. |
| JEPA | Predict the features of hidden parts instead of the pixels. |
| Zero-shot | Compare the image with "X" and "no X". No training, but depends on the wording. |
| Frozen features, linear probe | Fixed encoder, one linear layer. Shows what is easily readable. |
| Label-efficiency curve | Performance against the number of labels. The honest way to show a gain. |
| Pooling | Turning many patch vectors into one. Averaging hides small lesions. |
| Contamination | Test images, or their hospital, were in the pretraining data. Harmful even without labels. |

## Go further {#further}

- **Overview:** a systematic review of self-supervised learning for medical images [@huang2023]. Free, clear tables, and it ends with practical advice.
- **Classic:** the CheXzero paper [@tiu2022]. Free to read. Look at how it compares with radiologists, and what it says about its limits.
- **Methods in depth:** *A Cookbook of Self-Supervised Learning* [@balestriero2023], for the day you train such a model yourself.
- **Code:** the [SimCLR notebook of the University of Amsterdam](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial17/SimCLR.html) builds contrastive learning step by step and tests it with 10 to 500 labels per class.
- **Small data to practise:** [MedMNIST](https://medmnist.com/), 12 datasets in 2D and 6 in 3D with tiny images [@yang2023]. You can draw your own label-efficiency curve in an evening on a laptop.
- **Real data:** [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE), the chest CTs with reports behind many papers in this lesson.
