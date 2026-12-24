---
title: "From raw signal to image"
kicker: "LESSON 6"
minutes: 95
summary: "How a scanner's raw data becomes a picture, why the data alone is not enough, what a prior adds, and how a beautiful image can lose a tumour or invent one."
fast: "Read sections 1, 2, 6 and 7, then the cheat sheet (30 min). Section 7 has the danger that every paper in this field must answer."
---

## The better picture that lost 23 lesions {#case}

::: {.story title="the same liver, twice in one breath"}
51 people with bowel cancer and tumours in the liver were scanned twice within one breath. The first scan had the normal X-ray dose and the classical method to compute the image. The second had 65% less dose, and a deep learning method computed the image [@jensen2022].

The radiologists rated the low-dose images as **better**. The tumours also stood out more from the noise: contrast-to-noise ratio 3.9 against 3.5.

Then the lesions were counted. With the normal dose, the readers found 159 of 161. With low dose and deep learning, they found **136 of 161**. Of the lesions of 5 mm or less, 63 of 65 became 47 of 65. For larger lesions, the authors found no difference in detection.
:::

The study changed two things at once, the dose and the method, so the network is not the only suspect. That is exactly the point. The low dose had taken information away. The network made the image look as if nothing was missing.

In this lesson you learn how an image is computed from raw signals, and why there is always a second ingredient besides the measured data: an assumption about what images look like. It is called the **prior**. It has moved from simple rules to deep networks to diffusion models. It got more powerful with each step, and its mistakes got harder to see.

How the scanners work and what the pixel values mean is in Lesson 3. Here we start from the raw data.

## Inverse problems from zero {#inverse}

A scanner never measures an image. It measures something else, and the image must be computed.

| Scanner | What it measures | What is missing |
|:---|:-----|:-----|
| MRI | Points of the image's Fourier transform, line after line | Lines that were skipped to save time |
| CT | Shadows from many angles | Angles and X-rays that were saved to lower the dose |
| MRI of a moving baby | Single slices, each at an unknown position | The positions |

All three have the same form:

$$y = A\,x + n$$

| Symbol | Meaning |
|:--|:--------|
| $x$ | the true image, as a long list of pixels |
| $A$ | the **forward model**: what the scanner does to an image. Known from physics. |
| $n$ | noise |
| $y$ | the raw data |

Going from $x$ to $y$ is easy. Going back is the **inverse problem**. It is called **ill-posed** when many images explain the data equally well, or when a little noise in $y$ gives a large error in $x$.

::: {.worked title="two pixels, one measurement"}
An image has two pixels, $x_1$ and $x_2$. The scanner measures only their sum: $y = 10$.

- $(5, 5)$ fits. So do $(10, 0)$, $(7.5, 2.5)$ and $(-90, 100)$.
- "Take the smallest image" chooses $(5,5)$.
- "Most pixels are zero" chooses $(10,0)$ or $(0,10)$.
- "In our training images, the left pixel is three times the right one" chooses $(7.5, 2.5)$.

All four have an error of exactly zero on the data. **The data can't decide. The prior does.**

The part that the scanner can't see has a name. Add 1 to the left pixel and take 1 from the right: the sum doesn't change. All such invisible changes form the **null space** of $A$.
:::

Almost every method solves one problem, written in one line:

$$\hat{x} = \arg\min_x \; \underbrace{\tfrac{1}{2}\lVert A x - y\rVert^2}_{\text{fits the data}} \; + \; \lambda \, \underbrace{R(x)}_{\text{looks like an image}}$$

$R$ is the prior: small for plausible images, large for strange ones. $\lambda$ says how much we trust it. If you think in probabilities, this is the most probable image given the data. The first term is *minus* the log-likelihood of Gaussian noise (with variance 1, up to a constant), and $\lambda R$ is minus the log of the prior probability.

::: {.key}
Where the scanner measured, the data speaks. In the null space, **only the prior speaks**. So ask of every reconstruction method: where does the prior come from, and which patients were in it?
:::

:::: {.check}
::: {.q}
Somebody says: "Our reconstruction is faithful, it agrees with all measured data." Why is this not enough?

All images that differ only in the null space agree with the data equally well. An invented structure that lives there passes the test.
:::

::: {.q}
What do you get for $\lambda = 0$, and for a very large $\lambda$?

With 0: whatever fits the data, with all noise and all gaps. Very large: the image that the prior likes best, no matter who is in the scanner.
:::
::::

## MRI: why it is slow, and what happens if you hurry {#fast-mri}

### k-space

MRI measures the **Fourier transform** of the image. This space of frequencies is called **k-space**. Its centre holds the slow changes, that is brightness and rough shape. The outer parts hold edges and fine detail.

![A brain slice, its k-space, and what two parts of k-space contain. The small centre square is 1.2% of all points and holds 90% of the energy. Alone, it gives the right contrast without any detail. All the rest gives edges without contrast. Computed from an image by user 511KeV, Wikimedia Commons, CC BY-SA 4.0. (Section 6 explains why this is fine for a picture and wrong for research.)](img/06_kspace.jpg)

k-space is filled line by line. In the simplest scan, each line needs its own radio pulse, and the scanner then waits for the time TR before the next one [@iaea2014]. That is the whole reason why MRI is slow.

::: {.worked title="how long does a knee take?"}
An image with 320 lines and $TR = 2.5$ seconds, a usual value in the fastMRI knee data [@zbontar2018]:

- One line per pulse: $320 \cdot 2.5 =$ [800 s]{.n1}, more than 13 minutes for one stack of slices.
- Four lines per pulse: [800]{.n1} $/ 4 =$ [200 s]{.n2}
- And only every fourth line measured: [200]{.n2} $/ 4 = 50$ s

A full examination needs several such stacks, so the last step matters. It is the one that creates the inverse problem. Red is the slow scan, blue the usual one.
:::

### Undersampling

Skipping lines is called **undersampling**. The factor is the **acceleration** $R$: with $R=4$, a quarter of the lines is measured. The damage depends on *which* lines you skip.

- **Every R-th line:** the image folds. $R$ shifted copies lie on top of each other. This is **aliasing**.
- **Random lines:** the same energy, but smeared out. It looks like streaky noise.
- **Only the centre:** no folding, but blur.
- **Spokes** (radial): fine streaks. The centre is measured again and again, which is useful when the patient moves.

::: {.demo #kspace title="skip lines and watch the damage"}
:::

**Parallel imaging** is the standard answer in every clinic. The signal is received by many small coils around the body. Each coil hears mostly its own neighbourhood. So the folded image looks different in each coil, and that is enough to calculate which part belongs where. One family of methods unfolds the image (SENSE) [@pruessmann1999], another fills the missing k-space lines from their neighbours (GRAPPA) [@griswold2002]. No prior about anatomy is needed, but noise grows, and the gain is limited. In the knee study below, the routine scan already uses a factor of 2.

:::: {.check}
::: {.q}
Your MRI has the right contrast, but it is blurred. Which part of k-space is missing? And if there are edges but no contrast?

Blurred: the outer part. Edges without contrast: the centre.
:::

::: {.q}
Why do methods with a prior like random undersampling better than regular?

Regular undersampling makes clean copies of real anatomy. They look like an image, so a simple rule such as sparsity can't call them implausible. (Trained networks with several coils can cope with regular patterns.) Random undersampling makes a noise-like error, and "noise is implausible" is easy to express.
:::

::: {.q}
In the demo, the blurred image from the centre has the highest PSNR. Would you use this pattern?

Not for small findings. PSNR rewards the large, bright areas, and most of their energy is in the centre. Fine detail is lost completely. You meet this problem again in section 6.
:::
::::

## Five ways to add a prior {#priors}

### 1. A simple rule: compressed sensing

Most MR images have large smooth areas and few edges. If you describe the image by its edges (or by wavelets), most numbers are close to zero. The image is **sparse**. The theory of **compressed sensing** says: a sparse image can be recovered from far fewer measurements, if the sampling is random enough and the method looks for the sparsest solution [@candes2006]. For MRI this was worked out in 2007 [@lustig2007].

A popular choice for $R$ is **total variation** (TV): the sum of all jumps between neighbouring pixels. It removes noise and keeps large edges. The price is easy to calculate. A round spot costs its height times its circumference. A small spot has much border and little area, so it is expensive to keep and cheap to delete.

::: {.demo #tv title="turn up the prior and watch two tumours"}
:::

::: {.key}
A prior removes first what is **small and faint**. Noise is small and faint. So is an early tumour.
:::

### 2. A learned rule with physics inside: unrolled networks

The classical methods repeat two steps, again and again: (a) move closer to the data, (b) make the image more plausible. An **unrolled network** writes, say, ten such rounds as ten blocks of one network. Step (a) stays physics. Step (b) becomes a small CNN with its own weights. Everything is trained together on pairs: undersampled data in, full image out.

Daniel Rückert's group, then at Imperial College London, published one of the best-known examples, the **deep cascade** by Jo Schlemper and colleagues [@schlemper2018]. After each CNN, a **data consistency** layer goes back to k-space and corrects the measured points:

$$\hat{s}_j = \frac{s_j^{\,cnn} + \lambda\, s_j}{1+\lambda} \;\; \text{if point } j \text{ was measured}, \qquad \hat{s}_j = s_j^{\,cnn} \;\; \text{if not}$$

Here $s_j$ is the measured value and $s_j^{\,cnn}$ what the network believes. If the network says 6, the scanner 8 and $\lambda = 3$, the result is $(6+3\cdot 8)/4 = 7.5$. For moving images of the heart, this worked up to 11 times acceleration, with less than 10 seconds of computing for a whole film. The **variational network** of the same time follows the same idea [@hammernik2018]. A review by Hammernik, Rückert and others gives the overview [@hammernik2023].

### 3. One network per patient: implicit neural representations

Here a small network *is* the image. The input is a coordinate, for example $(x, y, t)$, the output is the brightness there. You train it on **the data of this one patient**, until its values, pushed through the forward model, agree with the measurements. The idea became famous in computer graphics [@mildenhall2020; @sitzmann2020].

There is no training set, so nothing can leak in from other patients. The prior is the network's own preference for smooth functions. And time is just another continuous input. That is attractive for a beating heart: no need to sort the data into fixed phases first [@huang2023]. Paper P2 explains such a method in detail. The price: each patient needs a new training run, and the result depends on choices such as the size of the network.

### 4. A model of all images: diffusion

A diffusion model is trained only on finished images. It learns what MR images look like, and nothing about the scanner. During reconstruction, the denoising steps alternate with steps towards the measured data [@song2022; @chung2022].

Two things are new. The same model works for any sampling pattern, because the scanner enters only through $A$. And you get **samples**: run it again, and you get another image that fits the data. Theory and experiments suggest that such sampling is quite robust when the test data differ from the training data [@jalal2021]. The other side is in section 7.

### 5. No physics: image in, image out

A plain U-Net that turns a bad image into a good one is the simplest approach. It is fast, and it needs no raw data. But nothing in it guarantees that the output still agrees with the raw data.

| Method | Where does the prior come from? | Needs | Typical way to fail |
|:----|:-----|:----|:-----|
| Compressed sensing | A rule written by hand | One scan | Flat, painted look; faint things vanish |
| Unrolled network | Pairs of raw data and full images | Many raw scans | Other scanner, other contrast, other $R$ |
| Implicit representation | Smoothness of the network | One scan, much computing | Too smooth, or false waves |
| Diffusion | Finished images of other people | Many images, no raw data | Perfect-looking, but invented |
| Image to image | Pairs of bad and good images | Many pairs | Ignores the raw data |

:::: {.check}
::: {.q}
A hospital has 5,000 finished knee MRIs but no raw data. Which methods can it train?

A diffusion prior, because it needs images only. Implicit representations need no training set, but raw data of the patient. An unrolled network needs raw data. You can simulate it from images, with the trap from section 6.
:::

::: {.q}
What does the data consistency layer guarantee, and what not?

That the network can't overrule the scanner at measured points (up to the noise level). It guarantees nothing for the points that were not measured. That is where invented structures live.
:::

::: {.q}
Why does total variation delete a small tumour before a large one of the same brightness?

The cost of a spot grows with its circumference, the evidence for it with its area. For small spots the ratio is bad, so deleting them saves more than it costs.
:::
::::

## CT and moving patients {#ct-motion}

### CT: fewer rays, fewer angles

CT data are shadows. The classical method, **filtered back projection**, smears each shadow back over the image and sharpens the result. It has no prior, and it needs enough rays from enough angles.

![The same abdomen, computed three times by filtered back projection. In the middle, a tenth of the X-rays: about three times as much noise. On the right, only 60 angles: streaks across the whole image. Look at the soft organs, where contrast is low. The bones survive everything. Simulated from a scan in the TotalSegmentator repository [@wasserthal2023].](img/06_ct_sparse.jpg)

- **Low dose:** noise grows with one over the square root of the dose. A tenth of the dose means $\sqrt{10} \approx 3.2$ times the noise.
- **Sparse view:** few angles. The null space grows, and streaks appear.

The priors are the same as in MRI. The danger too. In a small study with 5 patients, four chest radiologists looked for false structures in deep learning images at full dose, a quarter, and 8% of the dose. Lowering the dose produced them, and how many depended on the product [@zhou2026].

### Motion: when A is unknown

So far, $A$ was known. If the patient moves, each line of k-space belongs to a slightly different body.

- **The heart** beats about once a second, and a full image takes much longer. The usual trick is to record many beats, sort the data by the phase of the beat, and build one average beat. This assumes that all beats are equal. In patients with an irregular heartbeat they are not, and these are the patients one wants to see. **Real-time imaging** takes the data as they come and leaves the rest to the prior.
- **The unborn child** can't hold still. The solution is to take each slice so fast that it is sharp in itself, and accept that every slice shows another position. **Slice-to-volume reconstruction** then estimates all the positions and one common 3D volume, in turns [@kainz2015]. Slices that don't fit are thrown out.

In both cases, two unknowns are estimated together: the image and the movement. An error in one hides in the other.

:::: {.check}
::: {.q}
A company offers "the same image with a tenth of the dose". Which three questions do you ask?

For example: How many *lesions* of which size were found, compared with the full dose? On the same patients, by readers who didn't know which was which? Which patients and scanners were in the training data? "Which PSNR?" is not one of them.
:::

::: {.q}
Why is an average heartbeat a problem in exactly the patients who need the scan?

Many heart patients have an irregular rhythm. The average mixes different beats, blurs the wall of the heart, and hides the abnormal beat.
:::
::::

## Is the image good? {#evaluate}

### The two scores in every paper

**PSNR** is the squared error on a logarithmic scale. With the largest possible brightness set to 1:

$$PSNR = 10 \cdot \log_{10} \frac{1}{MSE}$$

**SSIM** compares small windows in brightness, contrast and pattern, and averages over the image. The best value is 1 [@wang2004]. It was made to match the human eye better than PSNR. For MRI, this was tested: five radiologists gave 1,017 ratings to artificially damaged images. SSIM never agreed better with them than the plain squared error, and six other measures did better than both [@mason2020].

The deeper problem is that both are *averages over the image*, and a tumour is not an average.

::: {.worked title="what does it cost to lose a lesion?"}
An image has $320 \cdot 320 = 102{,}400$ pixels. A good reconstruction has a PSNR of [32.0 dB]{.n1}, so its mean squared error is $10^{-3.2} =$ [0.000631]{.n2}.

Now erase a lesion of $5 \cdot 5$ pixels with a contrast of 0.2.

- Extra squared error: $25 \cdot 0.2^2 = 1$, shared by all pixels: $1/102{,}400 =$ [0.0000098]{.n3}
- New error: [0.000631]{.n2} $+$ [0.0000098]{.n3} $= 0.000641$
- New PSNR: $10 \cdot \log_{10}(1/0.000641) = 31.9$ dB

The tumour is gone, and the score went from [32.0]{.n1} to 31.9. Red is the old score, blue the old error, orange the price of the lesion.
:::

A 2026 review did this calculation for a small stroke in the brain and got 0.03 dB. It also counted: of 263 studies on deep learning for brain MRI, only 18 reported both an image score and a rating by readers on the same data [@mai2026].

::: {.demo #score title="which image wins?"}
:::

### Better evidence, step by step

| Step | The question | Example |
|:--|:-----|:------|
| 1. Pixel scores | Is it close to the full image on average? | PSNR, SSIM |
| 2. Scores in the lesion | Is it close where it matters? | fastMRI+ gives boxes around findings for this [@zhao2022] |
| 3. A second model | Does a detector still find the disease? | Prostate cancer: at 4 and 8 times acceleration, SSIM improved, but detection stayed below the full scan [@vanlohuizen2024] |
| 4. Readers, same patients | Do doctors reach the same diagnosis? | Knee, 108 patients: replacing the standard scan changed the opinion in at most 4% [@recht2020] |
| 5. Prospective | Does it work in real operation? | Knee, 170 patients, really scanned faster: equivalent [@johnson2023] |

The knee results are good news, and they are real. Notice what they are about: tears and damage in a joint, at moderate acceleration. They don't transfer to faint lesions in the liver.

### The reference dataset, and a trap

**fastMRI** by New York University and Facebook AI Research made this field comparable [@zbontar2018; @knoll2020]. It contains raw data of 1,594 knee and 6,970 brain scans. The usual tests use 4 and 8 times acceleration, with 8% and 4% of the lines in the centre always measured.

::: {.warn}
**Making raw data out of finished images.** Take any MR image from the internet, Fourier transform it, delete lines, reconstruct: a complete paper without a scanner. But finished images have been processed. The scanner filled the outer k-space with zeros, or JPEG threw detail away. The missing lines are then easier to guess than in reality. Three well-known methods looked up to 48% better than they are. The authors call this an **implicit data crime** [@shimron2022].
:::

:::: {.check}
::: {.q}
Method A has 34.1 dB, method B 33.8 dB, tested on 50 patients. What do you want to see before you believe that A is better for patients?

The difference with an interval, computed per patient (Lesson 2). Then: errors inside lesions, by size, and a test of whether readers or a detector find the same disease.
:::

::: {.q}
A doctor says that the images look excellent. Is this a reader study?

No. It rates beauty, not diagnosis. In the liver study at the start, the images with the higher rating lost 23 lesions. Readers must *find* something, on patients where the truth is known.
:::
::::

## The danger: invented and removed structures {#danger}

In the fastMRI challenge of 2020, radiologists looked at the best reconstructions of brain scans. They found a false vessel, a false fold of the brain, and a bright line that looked like fluid. In other cases, something abnormal was turned into normal anatomy. And these images **had high SSIM scores** [@muckley2021]. The usual word is **hallucination**.

An invented structure is not a random error. It is what the prior considers plausible. This makes it so dangerous: noise looks like noise, but an invented vessel looks like a vessel.

::: {.worked title="the most probable image has no lesion"}
The training data show a certain kind of lesion in 2 of 100 patients. A fast scan of a new patient gives weak evidence for it: the data are 5 times more probable with the lesion than without.

- In 100 patients: [2]{.n1} with the lesion, [98]{.n2} without.
- Weighted by the evidence: [2]{.n1} $\cdot\, 5 = 10$ against [98]{.n2}.
- Probability of the lesion: $10/(10+$ [98]{.n2}$) \approx 9\%$

A method that shows the most probable image shows **no lesion**. A method that averages shows it with 9% of its contrast, which nobody can see. A method that draws a sample shows it in 1 of 11 images. All three are mathematically correct. None of them tells the doctor: "there was a hint here, please scan again".

If the model was trained in a tumour centre, where half of the patients have the lesion, the same data give $50 \cdot 5/(50 \cdot 5+50) = 83\%$. Red is the number with the lesion, blue without.
:::

::: {.demo #samples title="when the data is thin, the prior answers"}
:::

### Instability

There is a second fear: tiny changes of the raw data that cause large errors in the image. In 2020, Antun and colleagues showed this for several networks. Tiny perturbations gave severe artefacts, small added details were lost, and one network got *worse* with more data [@antun2020]. Later studies are calmer. With good training, networks were about as robust as total variation [@genzel2022]. And learned and classical methods suffered alike from other scanners and patients [@darestani2021].

::: {.take}
I would worry less about attacks and more about the ordinary case: a rare finding, a fast scan, and an image without any sign of doubt. The attack needs an enemy. The rare finding needs only a Monday.
:::

### What helps

- **Split the image in two.** One part is fixed by the data, the other comes from the null space. A map of the second part shows where the prior has spoken [@bhadra2021].
- **Draw several samples** and look at where they disagree. This works only if the samples show the right amount of doubt. Common shortcuts in diffusion sampling can make it too small or too large [@burns2026].
- **Keep the simple reconstruction next to the clever one.** Radiologists know what aliasing looks like. They don't know what your network invents.
- **Report lesions, not only decibels:** by size, by contrast, and by how rare they were in the training data.

:::: {.check}
::: {.q}
Your method is trained on healthy volunteers only. Which error do you expect in patients?

Lesions are removed or weakened, because the prior has never seen one. This is worst at high acceleration, where the prior has more to say.
:::

::: {.q}
Ten samples from a diffusion model all show the same small vessel. Does this prove that the vessel is there?

No. It shows that the model is sure. If the prior strongly expects a vessel at this place, all samples will have it. Check whether the data support it: compare the fit to the raw data with and without the vessel.
:::

::: {.q}
Which is worse, a removed lesion or an invented one?

It depends on the decision. In screening, a removed cancer may be found years later. Before an operation, an invented one can lead to unnecessary surgery. PSNR gives both the same price. This is the exchange rate from Lesson 2.
:::
::::

## Where this shows up in Rückert's lab {#lab}

This is one of the oldest lines of the group, from the deep cascade to today's continuous representations. Recent works:

| Work | What it does | Connects to |
|:------|:--------|:----|
| Huang and colleagues, 2025 [@huang2025] | A film of the beating heart in real time. Two small networks per patient, one for space, one for time | Paper P2 |
| Spieker and colleagues, 2025 [@spieker2025] | Trains an implicit representation directly in k-space. Neighbouring points must follow the same rule, without extra training data | Section 4 |
| Huang and colleagues, 2026 [@huang2026] | Builds the heart film from many small wave packets instead of a network, so that each part has a physical meaning | Section 4 |
| Dannecker and colleagues, 2025 [@dannecker2026] | 3D brain of the unborn child from moving slices, with a formula for the blur of each slice | Section 5 |
| Zhang and colleagues, 2026 [@zhang2026] | Skips the image: predicts disease and heart function straight from undersampled k-space | Section 9 |
| Wohlrapp and colleagues, 2026 [@wohlrapp2026] | Puts a diagnostic model behind the reconstruction. PSNR says little about the diagnosis, and some bias between the sexes can grow. | Section 6, Lesson 9 |

## Open research questions {#open}

::: {.research title="which cheap score predicts a lost lesion?"}
**Unsolved:** Everybody agrees that PSNR and SSIM miss lesions. Readers are expensive, so papers go on using them. It is unknown which cheap replacement (error inside the lesion, features of a network, a detector) best predicts what readers lose, and for which size and contrast.

**Why it is hard:** you need the same patients at several accelerations, with known lesions, and readers.

**A first small study:** fastMRI+ has boxes around findings in the knee and brain data. Reconstruct them with two public methods at 4, 8 and 12 times. Compare five scores with the loss of a simple lesion detector, by lesion size. Report where the order of the methods changes.
:::

::: {.research title="are the samples honest?"}
**Unsolved:** If 3 of 10 samples show a lesion, is it there in 30% of such patients? For diffusion methods this kind of calibration is rarely tested, and theory shows that common approximations can break it.

**Why it is hard:** you need a prior that you know exactly, and enough repetitions.

**A first small study:** take small MRI patches and insert artificial lesions with a known frequency. Train a small diffusion model. Sample at several accelerations, and draw a calibration plot (Lesson 2) with "share of samples with a lesion" on the horizontal axis. Then change the frequency at test time.
:::

::: {.research title="do we need the image at all?"}
**Unsolved:** A model can go from k-space to a diagnosis. In theory, the image adds no information. It is unclear from which acceleration on the direct way is better, and how a doctor could check an answer without a picture.

**Why it is hard:** almost all medical labels were made by looking at images. And large public raw data with diagnoses are rare, so many studies simulate k-space from images, with the trap from section 6.

**A first small study:** take fastMRI knee data with the fastMRI+ labels, one frequent finding, one small network. Compare three inputs: k-space, the simple zero-filled image, and a learned reconstruction, at 2 to 16 times acceleration. Test real raw data against raw data simulated from the finished images.
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain to a doctor, in two sentences, why a very clear image from a very fast scan can be wrong.

For example: "The fast scan measures only a part of the picture, and the computer fills the rest with what it has seen in other patients. If your patient has something rare and small, the computer may leave it out, or add something that is common but not there."
:::

::: {.q}
Put in order, from "says most about the patient in the scanner" to "says least": a point of k-space that was measured, a point next to it that was not, a structure that appears in only some samples of a diffusion model.

The measured point first. The neighbouring point second: it is a guess, but a well supported one. The structure that comes and goes last: the data don't decide about it, the prior does.
:::

::: {.q}
A paper takes brain images from a public website, simulates 8 times undersampling, trains on patients with tumours, and reports 38 dB. Name three problems.

The raw data are simulated from processed images (data crime). PSNR says nothing about the tumours. The prior comes from tumour patients only, so for other patients it may invent. Also valid: no comparison with parallel imaging, no intervals, no other scanner.
:::

::: {.q}
Which method would you try first for (a) a heart film of one patient with an irregular rhythm, (b) routine knee scans on one scanner type, (c) a sampling pattern that changes every week?

(a) An implicit representation or another per-patient method: no training set, continuous time. (b) An unrolled network: much data, fixed setting. (c) A diffusion prior: the scanner enters only through the forward model. Each choice needs its own test on lesions.
:::

::: {.q}
How are $\lambda$ in the first formula and "patients with such a lesion in the training data" in the last demo related?

Both say how strongly the prior pulls, and towards what. $\lambda$ sets the strength of a rule. The training data set the content of a learned prior. With little measured data, both decide the image.
:::
::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| Forward model $A$ | What the scanner does to an image. Known physics. |
| Ill-posed | Many images fit the data, or small noise gives large errors. |
| Null space | All changes of the image that the scanner can't see. |
| Prior, regulariser | The assumption that fills the gaps. A rule, a network, or a model of images. |
| k-space | Fourier transform of the image. Centre: contrast. Outside: detail. |
| Acceleration $R$ | One over the share of measured lines. |
| Aliasing | Folded copies after regular undersampling. |
| Parallel imaging | Many coils, each with its own view, unfold the image. |
| Compressed sensing | Random sampling, sparsity, and an iterative method. |
| Unrolled network | Iterations written as layers: physics step, CNN step, physics step. |
| Data consistency | Pulls the network back to the measured values. |
| Implicit representation | A small network from coordinates to brightness, one per patient. |
| PSNR, SSIM | Average scores. A lost lesion hardly changes them. |
| Hallucination | A plausible structure that is not in the patient. |
| Data crime | Testing on raw data that were made from processed images. |

## Go further {#further}

- **One introduction for ML people:** the fastMRI paper [@zbontar2018]. Its first part explains MRI from zero, for readers without any medical background.
- **One classic:** Lustig, Donoho and Pauly on compressed sensing for MRI [@lustig2007]. Lustig's [resource page](https://people.eecs.berkeley.edu/~mlustig/CS.html) has a hands-on exercise with data.
- **One overview:** physics-driven deep learning for MRI, by Hammernik, Rückert and others [@hammernik2023]. The map of this field, with the notation that the lab uses.
- **One warning:** the paper on implicit data crimes [@shimron2022]. Read it before you download your first image.
- **One dataset:** [fastMRI](https://fastmri.med.nyu.edu/), free after registration, with [code](https://github.com/facebookresearch/fastMRI) for baselines. Start with a single knee slice and repeat the first demo of this lesson with real raw data.
