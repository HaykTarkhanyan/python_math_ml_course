---
title: "Outlining organs and tumours"
kicker: "LESSON 4"
minutes: 90
summary: "Segmentation is the workhorse of medical imaging. How the models work, why a plain U-Net still wins, how to measure a mask without fooling yourself, and what to do when the experts disagree about the truth."
fast: "Read sections 1, 5 and 6 and play with the four demos, then read the cheat sheet (30 min). Section 5 is where most papers go wrong."
---

## A plan that costs lives {#case}

::: {.story title="the same trial, two very different survival rates"}
Patients with advanced cancer of the head and neck took part in a large international trial. All of them got radiotherapy together with chemotherapy. After the treatment, a committee looked at every radiotherapy plan again. In 12% of the patients, the plan had a serious fault: experts predicted that it would harm the control of the tumour.

Among those who received at least 60 Gy, the 87 patients with a seriously faulty plan had a two-year survival of 50%. For the 502 patients whose plan followed the protocol from the start, it was 70% [@peters2010].
:::

Gray (Gy) is the unit of radiation dose. The patients were not randomised to good and bad plans, so part of the gap may have other reasons. The paper also counts all kinds of faults, not only wrong outlines. But every radiotherapy plan starts with one manual step: somebody draws the tumour and the organs around it, slice by slice. The rays go where the outline says.

For the head and neck, an expert can spend four hours or more on one patient [@nikolov2021]. And two experts don't draw the same outline.

This is why **segmentation**, giving each pixel a label such as "liver" or "tumour", is the most studied task in medical imaging [@antonelli2022]. It looks solved: free tools outline 100 structures in one CT. This lesson shows what is solved, what isn't, and why the usual score hides the difference.

## What an outline is good for {#uses}

| Use | What the doctor needs from the mask | An error that hurts |
|:---|:-------|:-------|
| Radiotherapy | Where to send dose, where not to | Tumour edge missed; spinal cord inside the target |
| Surgery planning | Distance between tumour and vessels; how much organ remains | A vessel drawn as broken |
| Follow-up | Has the tumour grown since March? | A volume that jumps because the method changed |
| Diagnosis | How large is the heart chamber, the brain region, the prostate? | A systematic shift, always 5% too large |
| Research | Volumes of organs in tens of thousands of people | Failures that nobody notices |

This is the thread of the whole lesson: **a good mask is good for a purpose.**

### Words from radiotherapy

You will meet four abbreviations in almost every paper on tumours [@erdur2025review].

| Term | Meaning |
|:--|:--------|
| GTV, gross tumour volume | The tumour you can see in the image |
| CTV, clinical target volume | GTV plus the tissue around it where invisible tumour cells are likely |
| PTV, planning target volume | CTV plus a safety margin, because patients move and breathe |
| OAR, organ at risk | A healthy organ that should get as little dose as possible |

No image shows single tumour cells. So a network that draws a CTV learns a **habit of doctors**, not a visible border.

### From diameters to volumes

In cancer trials, tumours are usually measured with a ruler: the longest diameter in one slice. The rules are called **RECIST**. If the sum of the diameters grows by 20% (and at least 5 mm), the disease counts as progressing [@eisenhauer2009].

::: {.worked title="what one number per tumour hides"}
A tumour is roughly a ball. Its volume grows with the third power of the diameter.

- Diameter +20%: volume $1.2^3 = 1.73$, so **+73%**.
- Diameter of a 10 mm lesion: volume $\frac{\pi}{6}\cdot 10^3 =$ [524]{.n1} mm³.
- A typical CT voxel (a 3D pixel) of 0.8 x 0.8 x 5 mm has [3.2]{.n2} mm³. So the lesion covers [524]{.n1} $/$ [3.2]{.n2} $\approx$ [164]{.n3} voxels.
- The whole scan, 512 x 512 x 100, has 26.2 million voxels. The lesion is [164]{.n3} $/\,26.2$ million, about **6 in a million**.

Red is the lesion volume, blue the voxel volume, orange the number of voxels. Remember the last line. It explains the loss functions of section 4.
:::

A mask gives the volume directly. The danger is that the volume of a small lesion depends strongly on one ring of border voxels.

### Three tasks that look alike

- **Semantic segmentation:** each voxel gets a class. Two tumours that touch become one blob.
- **Instance segmentation:** each object gets its own mask. You can count tumours.
- **Detection:** each object gets a rough place (a box or a point) and a confidence. No exact border.

If the doctor asks "are there metastases, and how many?", the task is detection, even when the dataset comes with masks. Section 5 shows what goes wrong otherwise.

:::: {.check}
::: {.q}
A network draws the GTV and another one the CTV. For which one is it harder to say what "correct" means?

The CTV. The GTV is visible, so experts can point at the image and argue. The CTV includes tissue that looks healthy and is only likely to hold tumour cells. The reference is a rule or a habit, and it can differ between hospitals.
:::

::: {.q}
A lesion had a diameter of 20 mm and now has 22 mm. By how much did the volume grow? Is it progression under RECIST?

$1.1^3 = 1.33$, so the volume grew by 33%. The diameter grew by 10% and 2 mm, so it is not progression under RECIST. Volume is more sensitive to growth, and also to small drawing errors.
:::
::::

## The network: why a plain U-Net still wins {#models}

### A refresh in one minute

A classification network shrinks the image step by step. In the end it knows *what* is in the image, but not *where*. A **U-Net** [@ronneberger2015] adds a second half that grows the image back to full size. At each size, it copies the feature maps of the first half over to the second (**skip connections**). The way down collects context ("this is near the liver"). The copies bring back the fine detail ("the edge is exactly here"). A mask needs both.

Two things make it fit medicine so well. The border of an organ is mostly a **local** pattern, which suits convolutions. And every pixel is a training example, so 50 labelled scans contain a lot of supervision.

### 2D, 3D and patches

A CT is a stack of slices. How do you feed it to a network?

| Choice | Good | Bad |
|:--|:-----|:-----|
| 2D, slice by slice | Cheap; large context within a slice; fine when slices are 5 mm apart | Slices don't know each other, so the mask can flicker between them |
| 3D | Uses the neighbouring slices | A whole scan doesn't fit in GPU memory |
| 3D in patches | Fits | The network sees a window, say 128 voxels wide, and may confuse left and right |

All of this depends on the **voxel spacing**, the size of a voxel in millimetres (Lesson 3). A network that expects 1.5 mm and gets 5 mm sees a squashed body.

### nnU-Net: configuration beats novelty

Soon there were many improved U-Nets, with attention, dense blocks or residual paths. A group in Heidelberg then asked a different question: what if we keep the plain U-Net and only do everything *around* it right? Their tool looks at a new dataset, measures its **fingerprint** (image sizes, spacing, intensities), and sets the rest by fixed rules: resampling, patch size, batch size, depth of the network, normalisation. A few choices are left to cross-validation. They called it **nnU-Net**, "no new net". Without manual tuning it beat most specialised methods on 23 public datasets [@isensee2021].

The authors also looked at a kidney tumour challenge with more than 100 competitors. The 15 best methods were all children of the 3D U-Net. But teams with the *same* type of network were spread over the whole ranking.

::: {.key}
In medical segmentation, the recipe (spacing, patch size, sampling, augmentation, training length) usually matters more than the architecture. A new block that is compared with a badly configured U-Net proves nothing.
:::

### The re-evaluation

New architectures kept coming: transformers, then Mamba. Many papers reported a win over nnU-Net. In 2024 the same group trained all of them under equal conditions: six datasets, five-fold cross-validation, the same limit on GPU memory [@isensee2024].

| Method | Type | KiTS, kidney tumours | AMOS, abdominal organs |
|:----|:--|:--:|:--:|
| nnU-Net, original of 2018 | CNN | 86.0 | 88.6 |
| nnU-Net, larger (ResEnc L) | CNN | 88.2 | 89.4 |
| MedNeXt L k3 | CNN | 88.3 | 89.6 |
| SwinUNETR V2 | transformer | 84.1 | 86.2 |
| nnFormer | transformer | 75.9 | 81.6 |
| U-Mamba Enc | Mamba | 86.3 | 88.4 |

The numbers are Dice in percent, as printed in the paper. Three lessons came out:

1. **The transformers lost** against the original from 2018 on five of the six datasets. What did help was a larger plain network.
2. **The missing baseline.** The Mamba network was good, but the testers removed the Mamba layers and it stayed just as good. The gain had come from a better U-Net around them.
3. **Some datasets can't tell methods apart.** On the popular BTCV dataset (30 scans), the scatter between the folds of one method was larger than the differences between the methods.

Did transformers simply not fit? In a follow-up, the group showed that in several published "transformer" networks the transformer could be taken out without a loss. They then designed one in which the attention really does the work. It now draws level with the best CNNs over nine datasets [@wald2026]. The rule that remains: **test whether your new part does anything.**

::: {.take}
Read this pair of papers before you propose any architecture. They come from the authors of nnU-Net, who have an interest in the result. But the experiment is public and simple enough to repeat.
:::

:::: {.check}
::: {.q}
A paper adds an attention block to a U-Net and gains 1.2 Dice points over "U-Net". List three things to check.

Was the baseline an nnU-Net or a hand-made U-Net? Did both get the same compute, the same training length and the same extra data? Is the gain larger than the scatter between folds or seeds, and does it appear on several datasets? Also good: an ablation in which the block is removed and everything else stays.
:::

::: {.q}
Slices are 5 mm apart, pixels are 0.7 mm. Would you use a 2D or a 3D network?

Try both, as nnU-Net does by cross-validation. With such thick slices the neighbours carry less information, and a 2D network can be a strong competitor. A 3D network should then use flat kernels first, so that it doesn't treat 5 mm like 0.7 mm.
:::
::::

## Losses for a lesion of six in a million {#losses}

Remember the 10 mm lesion. A network that answers "background" everywhere is right for 99.9994% of the voxels. Cross-entropy, averaged over all voxels, is almost content with it.

The **Dice loss** [@milletari2016] looks only at the overlap between the predicted and the true foreground:

$$\text{loss} = 1 - \frac{2\sum_i p_i g_i}{\sum_i p_i + \sum_i g_i}$$

| Symbol | Meaning |
|:--|:--------|
| $p_i$ | predicted probability that voxel $i$ belongs to the lesion |
| $g_i$ | 1 if the voxel belongs to the lesion in the reference, else 0 |

Correct background voxels have $g_i = 0$ and $p_i \approx 0$, so they add nothing. A million of them can't drown the lesion.

::: {.worked title="two networks, two losses"}
An image has 1,000 pixels, 10 of them lesion. **Network A** says 1% everywhere. **Network B** gives the 10 lesion pixels 80%, gives 10 wrong neighbours 60%, and all others 0.1%.

Dice loss:

- A: the overlap sum is $10 \times 0.01 =$ [0.1]{.n1}, the sizes are $1000 \times 0.01 = 10$ and $10$. Loss $= 1 - 2 \times$ [0.1]{.n1} $/\,20 = 0.99$.
- B: the overlap sum is $10 \times 0.8 =$ [8]{.n2}, the sizes are $8 + 6 + 0.98 = 14.98$ and $10$. Loss $= 1 - 2 \times$ [8]{.n2} $/\,24.98 = 0.36$.

Cross-entropy, averaged over the pixels:

- A: the lesion gives $10 \times 4.61 = 46$, the rest $990 \times 0.010 = 10$. Divided by 1,000: 0.056.
- B: the lesion gives $10 \times 0.22 = 2.2$, the wrong neighbours $10 \times 0.92 = 9.2$, the rest $1.0$. Divided by 1,000: 0.012.

Both losses prefer B. But A, which has found nothing at all, has a cross-entropy of only 0.056. The Dice loss calls it what it is: a total failure (0.99). Red is A's overlap, blue is B's.
:::

Dice loss has its own problems. For tiny objects, one voxel changes it a lot, so training is noisy. If an image has no lesion, the ideal prediction makes it 0/0. And it makes networks **overconfident**: it pushes probabilities to 0 or 1, even where the border is unclear. nnU-Net therefore simply averages Dice and cross-entropy. A comparison of 20 losses on six datasets found no winner for all tasks, but combinations like this were the most robust [@ma2021].

| Loss family | What it adds | When to think of it |
|:---|:------|:------|
| Cross-entropy + Dice | Smooth gradients plus balance | Always start here |
| Boundary loss | Counts how far from the border a wrong pixel is [@kervadec2021] | Very small targets, edges matter |
| Centreline Dice (clDice) | Compares the skeletons of vessels, so a gap costs a lot [@shit2021] | Vessels, nerves, airways |
| Blob loss | Every lesion counts equally, large or small [@kofler2023blob] | Many lesions of different size |

::: {.warn}
Choosing the Dice loss "because we evaluate with Dice" has the order wrong. First ask what the doctor needs, then choose the metric, then the loss that serves it. The Metrics Reloaded group says this in almost these words [@maierhein2024].
:::

A simpler trick does much of the work: **sample patches so that a fixed share of them contains the lesion.** It costs the network its sense of how rare lesions are, so expect more false alarms and poor calibration (Lesson 2).

:::: {.check}
::: {.q}
A network for tiny brain metastases is trained with Dice loss over the whole patch. It draws the one large metastasis perfectly and ignores three small ones. Why is the loss so low, and what would you change?

The large one holds almost all foreground voxels, so the overlap is nearly perfect. The three small ones hardly appear in the sums. Use a loss that treats each lesion separately (blob loss), sample more patches around small lesions, and evaluate per lesion.
:::

::: {.q}
A radiotherapy group wants to use the predicted probability to set the safety margin. The model was trained with Dice plus cross-entropy. What do you warn them about?

The output is not a calibrated probability. The Dice part pushes it towards 0 and 1, so the zone of doubt looks too narrow. It has to be checked with a calibration plot on the border region and corrected first. Section 8 has a paper of the lab on exactly this.
:::
::::

## Measuring a mask {#metrics}

### Four numbers by hand

Write $R$ for the pixels of the reference and $P$ for the predicted ones. $|R|$ is the number of pixels in $R$, and $R \cap P$ are the pixels in both.

$$\text{Dice} = \frac{2\,|R \cap P|}{|R| + |P|}$$

$$\text{IoU} = \frac{|R \cap P|}{|R \cup P|}$$

Dice is the F1 score of the pixels. **IoU** (intersection over union, also called Jaccard) says the same in another scale: $\text{IoU} = \text{Dice}/(2 - \text{Dice})$. A paper that reports both reports one number twice.

The **Hausdorff distance** (HD) looks at the borders. For each border point of one mask, measure the way to the nearest border point of the other. Do it in both directions. HD is the longest of all these ways: the worst error anywhere. One wrong pixel decides it. So people use **HD95**: in each direction, sort the distances and take the 95th percentile instead of the maximum, then keep the larger of the two.

**Surface Dice** (or normalised surface distance, NSD) asks: which share of the two borders lies within a tolerance of the other? The tolerance is in millimetres, for example the usual gap between two experts. The paper that introduced it had a practical reason: this is the share of the outline a doctor does **not** have to redraw [@nikolov2021].

::: {.worked title="a square, shifted and with one stray pixel"}
The reference is a square of 4 x 4 pixels, so $|R| = 16$. The prediction is the same square, one pixel further right. Pixels are 1 mm wide.

- Overlap: 3 of 4 columns, [12]{.n1} pixels.
- Dice $= 2 \times$ [12]{.n1} $/\,(16+16) = 0.75$.
- IoU $=$ [12]{.n1} $/\,(16+16-$[12]{.n1}$) = 0.60$. Check: $0.75/(2-0.75) = 0.60$.
- HD $= 1$ mm. Surface Dice with 1 mm tolerance $= 1.0$. Volume error $= 0\%$.

Now one false pixel appears 7 mm away from the reference, in the same row.

- Dice $= 2 \times$ [12]{.n1} $/\,(16 + 17) = 0.73$. It hardly moves.
- HD jumps to $7$ mm. HD95 is 3.4 mm, because the predicted border has only 13 pixels and one of 13 is more than 5%. (Some tools, such as MedPy, sort both directions together. They give 1.0 mm here. So always name the tool.)

Red marks the overlap. So: 0.75 for a mask that no doctor would touch, and a "robust" HD95 that isn't robust when the object is small.
:::

::: {.demo #paint title="paint a mask and watch six numbers"}
:::

### Why Dice punishes small lesions

A careful person with a pen makes an error of about one pixel along the border, for every object. A small object is almost all border.

::: {.worked title="one millimetre too small, twice"}
Take balls and shrink them by 1 mm on all sides. With radius $r$, Dice is $2(r-1)^3/(r^3 + (r-1)^3)$.

- Diameter 10 mm: $2 \times 4^3/(5^3 + 4^3) = 128/189 = 0.68$.
- Diameter 60 mm: $2 \times 29^3/(30^3 + 29^3) = 48778/51389 = 0.95$.

Same error, same care, but one looks poor and the other excellent.
:::

::: {.demo #sizes title="the same border error on a small and a large lesion"}
:::

So you can't compare Dice between organs, or between datasets with different lesion sizes. And the **average** Dice falls when a hospital finds more small, early tumours, which is good medicine.

### Same Dice, different patients

::: {.demo #twins title="which mask would you accept?"}
:::

Dice counts wrong pixels. It doesn't know *where* they are. That matters in radiotherapy, where a wrong pixel at the spinal cord is worth more than a hundred in fat. A review of the field found that common overlap measures are not well correlated with what matters in the clinic [@sherer2021]. A 2026 analysis of a challenge with 30 organs in the head and neck estimated what each team's masks would mean for the dose. It found **no clear relationship** between the geometric scores and the dose errors [@podobnik2026].

### Counting lesions: FROC

For "find all metastases", count objects, not pixels. First choose a rule for a **hit**, for example "the prediction overlaps the lesion by at least 10%" or "its centre lies inside". Then:

::: {.worked title="three scans, ten lesions"}
Three scans contain 10 lesions. The model marks 14 spots. [8]{.n1} of them hit a lesion, [6]{.n2} hit nothing.

- Lesion sensitivity: [8]{.n1} $/\,10 = 80\%$.
- False positives per scan: [6]{.n2} $/\,3 = 2$.
- PPV per mark: [8]{.n1} $/\,14 = 57\%$.

Red are the hits, blue the false marks.
:::

Specificity is missing on purpose. There is no countable set of "places without a lesion". So instead of an ROC curve you draw a **FROC curve** (free-response ROC): lesion sensitivity against the average number of false marks per scan, while the threshold moves. The lung nodule challenge LUNA16 turned it into one score: the average sensitivity at 1/8, 1/4, 1/2, 1, 2, 4 and 8 false marks per scan [@setio2017].

### Which metric, then?

An international group with more than 70 authors worked on this question in several rounds of questionnaires. The result is **Metrics Reloaded** [@maierhein2024], a set of decision paths with a website. Its main message:

::: {.key}
Start from the clinical question and the properties of the target, never from habit. By default, combine **one overlap measure** (Dice) with **one border measure** (surface Dice). Add the volume error if volumes are used. Treat very small targets as a **detection** problem. For vessels, use a centreline measure.
:::

Two practical traps:

- **Code matters.** Eleven open-source tools gave different Hausdorff distances for the same masks, in some cases by more than 100 mm [@podobnik2025]. Compute all methods with one tool and name it.
- **Empty masks.** If a patient has no lesion and the model draws nothing, Dice is 0/0. If it draws one pixel, Dice is 0. Say what you do, or your average is decided by the healthy patients.

:::: {.check}
::: {.q}
Model A has Dice 0.86 and HD95 4 mm. Model B has Dice 0.86 and HD95 19 mm. What do you expect to see when you look at B's masks?

Parts of the mask in a wrong place: islands far from the organ, or a lost part. The volume of these parts is small, so Dice doesn't see them. More than 5% of the border must be affected.
:::

::: {.q}
A paper on lung nodules reports a mean Dice of 0.83, computed only for nodules that the model found. What is missing?

The missed nodules. They should count as 0 or be reported as lesion sensitivity with false positives per scan. As it is, a model that finds only the easy ones gets a better score.
:::

::::

## Whose outline is the truth? {#truth}

Somebody drew "the reference". Eleven radiologists drew 3,193 outlines of liver tumours, lung tumours, kidneys and bleedings in the brain in CT slices. The mean variability between two of them was 18% of the volume for liver tumours and 21% for lung tumours, but only 9% for kidneys. Experience made no significant difference. And two or three annotators were not enough to see the full range [@joskowicz2019].

The doubt starts even before the border. In the public lung dataset **LIDC-IDRI**, four radiologists read each of 1,018 scans. In a second round they could see each other's marks and change their own. At least one of them marked 2,669 nodules of 3 mm or more. All four marked only 928 of these, **35%** [@armato2011]. For two of three, at least one expert did not see a nodule of this size there.

::: {.demo #votes title="five people outline the same blurred lesion"}
:::

### What to do with five masks

| Method | Idea | Problem |
|:---|:------|:------|
| Majority vote | A pixel counts if 3 of 5 agree | Doubt disappears; a lone expert who is right loses |
| STAPLE [@warfield2004] | Estimates the hidden truth and each person's sensitivity and specificity at the same time (an EM algorithm) | Assumes there *is* one truth and that errors are independent |
| Soft labels | Train on the share of votes, 0.6 instead of 1 | Needs a loss and a metric that accept fractions |
| Generative model | Learns to draw several complete, plausible masks | Harder to train and to judge |

The last row was started by the **Probabilistic U-Net** [@kohl2018]. A pixel-wise probability of 50% can mean two things: "the border is somewhere in this ring" or "either this whole shadow is tumour, or none of it". A doctor would act differently. A map of independent pixel probabilities can't tell the two apart. A set of complete masks can.

In one comparison on two datasets, networks with the usual Dice loss and hard labels underestimated the disagreement between experts, whatever fusion method was used [@lemay2023].

::: {.key}
The agreement between experts is the ceiling and the yardstick. A Dice of 0.80 against one expert, when experts reach 0.80 among themselves, means the task is done as well as this reference can show. A Dice of 0.90 there is suspicious: the model may have learned one person's style.
:::

And experts don't always prefer expert masks. In a study led from TUM, trained raters judged masks in brain MRI and in ultrasound. They **consistently scored the masks made by computers higher** than the human reference. The usual metrics agreed only moderately with their judgement [@kofler2023].

What helps in practice is the combination. For a tumour behind the nose, eight radiation oncologists outlined the same scans twice, without and with an AI proposal. With it, the median Dice rose from 0.74 to 0.78, the variation between doctors fell by 54.5%, and the time fell by 39.4% [@lin2019]. The dark side: everybody now shares the model's mistakes.

:::: {.check}
::: {.q}
Your model reaches Dice 0.78 with annotator 1 and 0.71 with annotator 2. The two annotators reach 0.72 with each other. What do you write in the paper?

That the model lies within the range of the experts for annotator 2 and above it for annotator 1, so it probably follows annotator 1's style. Report all three numbers. Don't claim "better than human".
:::

::: {.q}
A lesion is drawn by three of five experts, and the other two see nothing there. Is a soft label of 0.6 for its pixels a good description?

Only half. It says that there is doubt, but it looks the same as "all five see a lesion and the border goes through here". The doubt is about the whole object. Keep the five masks, or model the existence of the lesion separately.
:::
::::

## One model for everything? {#foundation}

Since 2023, two different ideas have promised to end the training of one network per organ.

**Idea 1: train on many structures, no prompt.** TotalSegmentator [@wasserthal2023] is an nnU-Net built from 1,204 ordinary CT scans with 104 outlined structures. Nobody drew all these masks by hand. Where a model for an organ existed, the team started from its output. Then they outlined 5 patients, trained a first network, corrected its output, retrained, and repeated. The result has a Dice of 0.943 on its test set, runs on a normal computer, and is free. A version for MRI followed [@akinci2025].

![Organs, bones and muscles that TotalSegmentator outlines in version 2 (figure from the project's repository). Structures marked "CT" are not available for MRI.](img/04_totalsegmentator.jpg)

A question like "how does the size of the aorta change with age?" once needed months of drawing. The authors answered it on the side, with 4,004 further scans.

**Idea 2: one model for any object, with a prompt.** The **Segment Anything Model** (SAM) was trained on more than a billion masks from 11 million photos [@kirillov2023]. You click on an object or draw a box, and it returns a mask. Does it work on medical images without retraining? A test on 19 datasets found everything between an IoU of 0.11 (spine in MRI) and 0.87 (hip in X-ray) for a single prompt [@mazurowski2023]. Clear objects with sharp borders work. Tumours without sharp borders don't.

Medical versions followed:

| Model | What is new | Note |
|:---|:------|:------|
| MedSAM [@ma2024] | SAM fine-tuned on 1.57 million medical image-mask pairs, prompted with a box | 2D: one slice at a time. Two experts saved 82% and 83% of their time on adrenal tumours |
| nnInteractive [@isensee2025] | Clicks, scribbles or a loop in one slice give a mask in 3D. Trained on 221 public datasets | No new architecture, as the authors say themselves: the nnU-Net network with the prompts as extra input channels |

So even this foundation model is a well-configured U-Net.

A benchmark from TUM (2025) compared models with click and text prompts on clinical CT and MRI tasks. The 2D models were flexible but needed a lot of help and drew too much or too little. The 3D models gave smoother volumes but still missed objects. Models with text prompts depended on whether the target had been in the training data, and most didn't really understand more complex wording [@erdur2025].

::: {.warn}
**Prompts can hide the hard part.** If a paper tests with boxes computed from the reference mask, the model has been told where the lesion is and how large. That is not a test of finding it. The simulated clicks in most papers have the same problem: a program that knows the reference places them [@podvin2026].
:::

When do you still train your own network? When no tool offers your structure, or when the result must run without a person. With only a few labels, let a promptable model propose masks, correct them, and train an nnU-Net on the result.

:::: {.check}
::: {.q}
TotalSegmentator's training labels were made by a network and corrected by people. Name one advantage and one risk.

Advantage: speed, and consistent labels over 1,204 scans. Risk: people correct what they notice. Small systematic errors of the first network survive, and the test set, made in the same way, agrees with them.
:::

::: {.q}
A model gets a box around the tumour and reaches Dice 0.88. An nnU-Net without any hint reaches 0.80. Which one is better?

You can't say from these numbers. The box already contains the position and the size. Give the nnU-Net the same box (crop the image to it), or count how often the automatic model misses the tumour completely and report the two abilities separately.
:::
::::

## Where this shows up in Rückert's lab {#lab}

| Work | In one line | Connects to |
|:------|:--------|:--|
| Berger, Lux and colleagues, "Pitfalls of Topology-Aware Image Segmentation" [@berger2025] | Shows that papers on connected vessels often test in an unsuitable way: whether diagonal pixels count as neighbours can turn the ranking of methods around | Section 5 |
| Lux and colleagues, calibration maps [@lux2026maps] | A network trained with cross-entropy plus Dice puts a different meaning into its output for each image; the paper derives a formula to correct it | Section 4, Lesson 2 |
| Erdur and colleagues [@erdur2025] | Independent benchmark of promptable segmentation models on CT and MRI | Section 7 |
| Graf and colleagues, VIBESegmentator [@graf2025] | Outlines 71 structures in body MRI of two large population studies, built from earlier networks and improved step by step | Section 7, Lesson 5 |
| Wiltgen, McGinnis and colleagues, LST-AI [@wiltgen2024] | Three 3D U-Nets for lesions in multiple sclerosis; reports detection by lesion size | Section 5 |
| Atad and colleagues [@atad2026] | Finds metastases in vertebrae without any mask in training: a generative model makes a "healthy" version, and the difference is the candidate | Lesson 12 |

## Open research questions {#open}

::: {.research title="which score predicts the error that matters?"}
**Unsolved:** Dice and distances don't predict dose errors well [@podobnik2026]. But computing the dose for each mask is slow and needs planning software. Nobody has a cheap measure that is proven to follow the clinical consequence, in radiotherapy or elsewhere.

**Why it is hard:** the consequence depends on the use. The same mask can be fine for a volume and dangerous for a dose. And one needs data with masks, plans and outcomes together.

**A first small study:** take a public dataset with tumour masks at two points in time. Produce many imperfect masks (several networks, several checkpoints). The clinical number is "did the tumour grow by more than 20%?". Test which of ten metrics best predicts that this answer comes out wrong.
:::

::: {.research title="when does an automatic mask fail without a sign?"}
**Unsolved:** in a hospital there is no reference. Somebody has to notice the few masks that are nonsense. A benchmark on five 3D datasets found that a very simple method is hard to beat: train several networks and measure the Dice *between* them [@zenk2025]. But networks that were trained on the same data can all be wrong together.

**Why it is hard:** the dangerous failures are confident ones on unusual patients, and there are few examples of them.

**A first small study:** run three free tools with different training data (for example TotalSegmentator and two others) on a public dataset. Test whether disagreement *between tools* finds failures that disagreement within one ensemble misses.
:::

::: {.research title="disagreement: noise or information?"}
**Unsolved:** when experts disagree, some of it is carelessness and some is real doubt that the patient should know about. Today's methods treat all of it in one way.

**Why it is hard:** you see the disagreement but not its reason.

**A first small study:** in LIDC-IDRI, predict from the image alone how many of the four radiologists mark a nodule. If the image predicts the disagreement well, it is mostly real doubt. What can't be predicted is a candidate for noise. Compare small and large nodules.
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain to a doctor, in two sentences, why a model with a Dice of 0.95 may still not be safe for planning radiotherapy.

For example: "The score counts how much of the area is right, and it is high because most of the tumour is easy. It doesn't tell you whether the few wrong spots lie in harmless fat or on the spinal cord, so please look at the border next to the critical organs."
:::

::: {.q}
A challenge ranks methods for brain metastases by mean Dice per patient. Patients have 1 to 20 lesions of 2 to 40 mm. Describe two methods that this ranking treats unfairly, and propose a better evaluation.

Unfair to a method that finds all tiny lesions but draws them roughly, and too kind to a method that draws only the largest lesion. Better: lesion sensitivity with false positives per scan (FROC), split by size, plus a border measure for the lesions that were found.
:::

::: {.q}
You have 40 labelled MRI scans of a rare muscle disease and four weeks. What do you do first, and which comparison do you plan?

Run nnU-Net with five-fold cross-validation, split by patient. Compare it with a free multi-organ tool, if it covers the muscles, and look at the worst five cases by eye. Let a second expert outline ten scans, so that you know the ceiling. Only then think about new methods.
:::

::: {.q}
A hospital changes its segmentation software in July. In August, the average tumour volume in follow-up scans is 12% higher. What happened, most likely?

The new software draws the border a little further out. For small tumours a fraction of a millimetre is enough. Process all scans of a patient with the same software, and test a new version on old scans before switching.
:::
::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| Semantic / instance segmentation | A class for each voxel / a separate mask for each object. |
| GTV, CTV, PTV, OAR | Visible tumour, plus invisible spread, plus safety margin; organs to protect. |
| U-Net | Shrinks for context, grows back for detail, with copies between the two halves. |
| nnU-Net | A plain U-Net whose settings follow from the dataset by fixed rules. The baseline to beat. |
| Dice loss | Looks only at the foreground, so rare lesions count. Makes the output overconfident. |
| Dice, IoU | Overlap from 0 to 1. The same information twice. Low for small objects at the same care. |
| HD, HD95 | Longest border error; the same without the worst 5%. |
| Surface Dice (NSD) | Share of the border within a tolerance in mm. |
| FROC | Lesion sensitivity against false marks per scan. |
| Metrics Reloaded | Expert guide from clinical question to metric. |
| STAPLE | Estimates one truth and the skill of each annotator together. |
| Promptable model | Click, box or text in, mask out (SAM, MedSAM, nnInteractive). |
| Inter-observer variability | How much experts differ. The ceiling for any score. |

## Go further {#further}

- **One overview:** Reinke and colleagues on the pitfalls of metrics [@reinke2024]. Free, with a small drawing for each trap. Read it with one of your own results next to you.
- **One tool for decisions:** the [Metrics Reloaded website](https://metrics-reloaded.dkfz.de/) asks you about your problem and suggests metrics.
- **One classic:** the U-Net paper [@ronneberger2015]. Eight pages, and still readable.
- **One practical start:** the [nnU-Net repository](https://github.com/MIC-DKFZ/nnUNet). Its documentation is the best free text on how to prepare medical data.
- **One dataset:** the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) has ten tasks in one format [@antonelli2022]. For disagreement between experts, take [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/).
- **One thing to try today:** [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) on a public CT. Look for its mistakes at the edges of the scan and around old operations.
