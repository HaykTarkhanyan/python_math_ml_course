---
title: "How medical images are made"
kicker: "LESSON 3"
minutes: 95
summary: "What one pixel means in X-ray, CT, MRI, ultrasound, OCT and pathology slides, which errors the machines make, and how to load and prepare the data without destroying it."
fast: "Read sections 1, 2, 5 and 7, then the cheat sheet (30 min). Section 5 saves you the most debugging time."
---

## The brain that was mirrored {#case}

::: {.story title="left and right in public brain data"}
In 2020, a team at the US National Institutes of Health published a small tool. It checks whether two scans of the same person agree about left and right [@glen2020]. They tried it on public brain MRI collections.

They found scans with left and right swapped **in every large public collection they looked at**: the Functional Connectome Project, OpenFMRI and ABIDE. The owners confirmed the errors and repaired them. The error is easy to miss: a mirrored brain looks like a normal brain.
:::

The images were fine. The error was in the header, the few numbers that say where each voxel lies in the body. (A **voxel** is a pixel in 3D.) The safest protection, say the authors, is a vitamin E capsule taped to one side of the head. It shows up in the scan.

A photo is just a grid of numbers. A medical image is a **measurement**, with a unit, a position, a direction and typical errors. Treat it like a photo, and your code runs without a warning while your results are wrong.

This lesson gives you what an ML person needs from the physics: what one number means in each kind of image, which false patterns the machines produce, and how to load and prepare the data. How an image is *computed* from raw signals is the topic of Lesson 6.

| Kind of image | One pixel or voxel stands for | Good at | Weak at |
|:---|:-----|:-----|:-----|
| X-ray | How much radiation got through the whole body along one line | Bones, lungs; fast | Everything overlaps |
| CT | How strongly this small box of tissue stops X-rays | Bleeding, bone, lung, emergencies | Similar soft tissues; radiation |
| MRI | A radio signal from water and fat in this box; depends on the settings | Brain, joints, tumours, muscle | Slow; no fixed unit |
| Ultrasound | How strongly sound is reflected at this depth | Pregnancy, heart, abdomen; live pictures | Bone and air block it; depends on the operator |
| OCT | How strongly light is reflected at this depth | Layers of the retina | Doesn't reach deep |
| Pathology slide | The colour of a stained, very thin piece of tissue | Single cells; often the final diagnosis | Needs a tissue sample; colours differ between labs |

## X-ray and CT: a map of how tissue stops radiation {#xray-ct}

### X-ray: a shadow

An X-ray image is a shadow picture. Radiation goes through the body, and a detector on the other side measures what is left. Dense tissue such as bone stops more and is shown white. Air stops almost nothing and is shown black.

![A normal chest X-ray. The patient faces you, so the patient's right side is on your left. The letters Dx (right) and Sin (left) are part of the pixels: a network can read them too. Image: Mikael Häggström, Wikimedia Commons, CC0.](img/03_chest_xray.jpg)

The main weakness: **a 3D body is pressed into a 2D picture**. Each pixel is a sum over a line through the whole body. A small tumour behind the heart is there, but hidden.

### CT: many shadows, one volume

A CT scanner takes such shadows from many angles around the body. From them, a computer calculates how strongly each small box of tissue stops the radiation. The result is a real 3D volume.

This number has a fixed scale, the **Hounsfield unit** (HU). Water is 0 and air is -1000, on every scanner [@iaea2014]:

$$HU = 1000 \cdot \frac{\mu - \mu_{water}}{\mu_{water}}$$

Here $\mu$ says how strongly the tissue weakens the beam. One HU is 0.1% of what water does.

| Tissue | Typical HU | Tissue | Typical HU |
|:----|:--:|:----|:--:|
| Air | -1000 | Muscle | 10 to 40 |
| Lung | -950 to -600 | Grey matter of the brain | 30 to 40 |
| Fat | -100 to -80 | Liver | 50 to 70 |
| Water | 0 | Compact bone | 300 to 2500 |
| White matter of the brain | 20 to 30 | | |

This is a gift for machine learning: in CT, a value near -90 usually means fat, in Munich and in Boston. (The table is from the handbook [@iaea2014]. The values still move with the tube voltage, the software and the scanner, sometimes clearly. Check them for each hospital.)

### Windows: how to look at 4,000 grey levels

A CT stores at least 12 bits per voxel, about -1024 to 3071 HU. A screen shows 256 grey levels. So radiologists choose a **window**: the *level* is the centre and the *width* is the range. Everything below becomes black, everything above white.

![One slice of a real abdominal CT, shown three times. Look at the round aorta in front of the spine. On the left, the blood (with contrast agent) and the calcium in the vessel wall are both white. In the middle, the calcium stands out as a bright rim. On the right, the organs become one grey area. Computed from a test scan in the TotalSegmentator repository [@wasserthal2023].](img/03_ct_windows.jpg)

::: {.worked title="what an 8-bit export costs"}
The grey level is $255 \cdot (HU - \text{lower edge}) / \text{width}$.

**Soft-tissue window**, level 40 and width 400: the lower edge is $40-200=-160$.

- Liver, 60 HU: $255 \cdot 220/400 =$ [140]{.n1}
- A tumour in it, 40 HU: $255 \cdot 200/400 =$ [128]{.n2}
- Difference: [140]{.n1} $-$ [128]{.n2} $= 12$ grey levels. Visible.

**The full range**, -1024 to 3071: one grey level covers $4095/255 \approx$ [16 HU]{.n3}.

- The same tumour differs by $20/$[16]{.n3} $\approx 1$ grey level. Practically gone.

Colours: red is the liver, blue the tumour, orange the HU per grey level.
:::

::: {.demo #window title="find three lesions in one CT slice"}
:::

Many models get several windows at once, like the colour channels of a photo. A well-known system for head CT used three: for the brain, for bone, and for blood under the skull [@chilamkurthy2018].

Does it matter? It depends on the task. In a study of 100,002 chest X-rays, models trained on 8-bit and on 16-bit images were equally good at predicting sex, age and obesity [@takita2026]. Those are large patterns. A faint liver tumour is not.

### The price

X-rays are ionising radiation: they can damage cells. The dose is given in millisievert (mSv). Nature gives a person in the US about 3 mSv per year. A chest X-ray adds about 0.1, a chest CT about 6.1, a CT of abdomen and pelvis about 7.7 [@radiologyinfo2024].

One scan is a small risk for one person. But the USA does about 93 million CT examinations a year, and a model study projects about 103,000 later cancers from the scans of 2023 [@smithbindman2025]. So "the same image with half the dose" is a serious research goal (Lesson 6).

:::: {.check}
::: {.q}
A voxel in a chest CT has -90 HU. A pixel in a chest X-ray has the value 180. What do you know in each case?

The CT voxel is probably fat, because HU is a fixed scale. (A voxel on the border between lung and muscle can have the same value by averaging.) The X-ray value tells you nothing by itself. It is a sum along a line through the body, scaled by the machine.
:::

::: {.q}
A dataset offers head CTs as PNG files. What do you ask before you use it for bleeding detection?

Which window was used for the export. Fresh blood (about 50 to 60 HU) and brain (about 35) are close together. If the whole range was squeezed into 256 levels, they differ by one or two levels, and you can't get the rest back.
:::

::::

## MRI: the same body, many contrasts {#mri}

MRI uses no X-rays. A strong magnet lines up the hydrogen nuclei in the body, which sit mostly in water and fat. A short radio pulse pushes them out of line. They return, and while they do, they send out a weak radio signal. Different tissues return at different speeds.

Two time constants describe the return. Two settings decide what you see:

| Symbol | What it is | Who decides |
|:--|:--------|:---|
| $T_1$ | How fast the tissue is ready for the next pulse (hundreds to thousands of ms) | the tissue |
| $T_2$ | How fast the signal dies away after the pulse (tens to thousands of ms) | the tissue |
| $TR$ | Time between two pulses | the technician |
| $TE$ | Waiting time before the signal is read | the technician |
| $PD$ | How much hydrogen there is (between 0 and 1) | the tissue |

For the simplest type of scan (spin echo), the signal is

$$S = PD \cdot \left(1-e^{-TR/T_1}\right) \cdot e^{-TE/T_2}$$

Three questions in a row: How much water is there? How much of it has recovered? How much is left when we listen?

- **Short TR, short TE: "T1-weighted".** Fluid has a very long $T_1$. It has not recovered, so it is dark. Good for anatomy.
- **Long TR, long TE: "T2-weighted".** Fluid has a very long $T_2$, so it is bright. Most diseases bring extra water, so they are bright too. Good for finding disease.
- **FLAIR:** a T2-weighted scan with an extra pulse, timed so that the fluid gives no signal. Disease stays bright, fluid turns black.

::: {.worked title="why fluid is dark in T1 and bright in T2"}
Measured values at a field strength of 3 tesla: white matter $T_1 = 832$ ms, $T_2 = 79$ ms [@wansapura1999]. Brain fluid $T_1 \approx 4300$ ms [@rooney2007], $T_2 \approx 2000$ ms [@spijkerman2018]. Take $PD = 0.7$ and $1$ (rounded).

**T1-weighted**, $TR = 500$, $TE = 15$:

- White matter: $1-e^{-500/832} = 0.45$ has recovered, and $e^{-15/79} = 0.83$ is left. So $0.7 \cdot 0.45 \cdot 0.83 =$ [0.26]{.n1}
- Fluid: only $1-e^{-500/4300} = 0.11$ has recovered. So $1 \cdot 0.11 \cdot 0.99 =$ [0.11]{.n2}

**T2-weighted**, $TR = 4000$, $TE = 100$:

- White matter: $0.7 \cdot 0.99 \cdot 0.28 =$ [0.20]{.n1}
- Fluid: $1 \cdot 0.61 \cdot 0.95 =$ [0.58]{.n2}

Red is white matter, blue is fluid. Same head, same machine: the order is reversed.
:::

![One brain, four contrasts, the same slice. The butterfly shape in the middle is a space filled with fluid. It is dark in T1, white in T2 and black again in FLAIR. Only the settings have changed. Images: user 511KeV, Wikimedia Commons, CC BY-SA 4.0, cropped.](img/03_mri_contrasts.jpg)

::: {.demo #mrc title="set TR and TE yourself"}
:::

Two more types of scan appear in almost every paper:

- **Diffusion (DWI).** The scan is made sensitive to the movement of water molecules. Where water can't move freely, the signal stays high. In a fresh stroke, cells swell and water gets stuck, so the area lights up. The **ADC map** computed from it shows the same place dark.
- **Contrast agent.** A liquid with the metal gadolinium is injected. It shortens $T_1$, so the places it reaches become bright in T1-weighted images. In the brain, that marks tumours and inflammation, where the vessels leak. Patients with severe kidney disease need special care [@iaea2014].

![A stroke, four hours old. On the T2 image the authors could not see it. On the diffusion image it is the bright area on the right side of the picture, and on the ADC map the same area is dark. Images: Shen and colleagues [-@shen2011], CC BY 2.0, via Wikimedia Commons.](img/03_stroke.jpg)

A Cochrane review compared diffusion MRI and CT in the first 12 hours after a stroke caused by a blocked vessel. Sensitivity was 99% for diffusion MRI and 39% for CT [@brazzelli2009]. But look at the interval (Lesson 2): for MRI it goes from 23% to 100%. Only seven small studies with selected patients went into this number. CT is still often done first, because it quickly rules out bleeding.

::: {.warn}
**An MRI value has no unit.** The number depends on the settings, the coil, the machine and its software. $T_1$ even changes with the strength of the magnet: it grows by more than a factor of 3 between 0.2 and 7 tesla [@rooney2007]. "T1" in a file name is a family of images, not one kind of image.
:::

The price of MRI is time. In the UK, a scan takes 15 minutes to one hour, a CT appointment 10 to 20 minutes [@nhsmri2025; @nhsct2023]. An official estimate for England from 2024 uses 140 pounds for an MRI scan and 89 pounds for a CT scan [@costing2024]. Patients must lie still in a narrow, loud tube, and some implants are not allowed.

:::: {.check}
::: {.q}
On an MRI slice, the fluid in the middle of the brain is black and a small spot next to it is bright. Which type of scan is it probably, and why was it chosen?

FLAIR. On a normal T2 image, both the fluid and the spot would be bright, and the spot could hide next to the fluid. Also possible: a T1-weighted scan after contrast agent. Fluid is dark there too, and a leaking lesion lights up.
:::

::: {.q}
You train on T1-weighted images from hospital A and test on T1-weighted images from hospital B. The AUC falls. Name two reasons that have nothing to do with the patients.

Other settings and another field strength, so the contrast between tissues is different. Also valid: another coil, other voxel sizes, other software.
:::

::::

## Sound, light and glass: ultrasound, OCT, pathology {#others}

### Ultrasound: listening for echoes

A probe sends short sound pulses into the body and listens. Where the tissue changes, a part of the sound comes back. The time tells the depth, the loudness gives the brightness. The machine assumes that sound always travels at 1540 metres per second [@iaea2014]. An echo after 65 microseconds therefore comes from $1540 \cdot 0.000065 / 2 = 0.05$ m, or 5 cm. We divide by two because the sound goes there and back. High frequencies give sharper pictures but don't reach deep.

![Gallbladder with a stone. The stone is the bright spot in the upper right half. Below it is a dark stripe: the stone reflects and absorbs the sound, so hardly anything arrives behind it. Image: Nevit Dilmen, Wikimedia Commons, CC BY-SA 3.0.](img/03_ultrasound.jpg)

Three things to know before you train on ultrasound:

- **Speckle.** The grain is not camera noise. It comes from many tiny echoes that add up or cancel, and it moves with the tissue.
- **The operator is part of the measurement.** The person holding the probe chooses position, angle, depth and brightness, and freezes the picture when something looks right.
- **Writing on the image.** Measuring marks and text are drawn into the pixels. Networks that segment fetal ultrasound have been shown to use such marks as a shortcut, and to lose accuracy on clean images [@lin2024].

### OCT: ultrasound with light

Optical coherence tomography works like ultrasound, but with light [@huang1991]. The resolution is a few thousandths of a millimetre. The price is depth: light is soon scattered. The eye is the perfect place, because the way to the retina is clear.

![The healthy retina of a 24-year-old man, seen from the side by OCT. The dip in the middle is the point of sharpest vision. The bar on the right is 0.25 mm. The thin dark stripes on the right half are shadows below blood vessels, not holes. Image: user Wies6014, Wikimedia Commons, CC BY-SA 4.0.](img/03_oct.jpg)

### Pathology slides: cells in colour

A sample is taken, fixed, cut into very thin slices, stained and scanned. The standard stain, H&E, makes cell nuclei blue-purple and most of the rest pink. The scanner photographs the glass at about 0.00024 mm per pixel. One slide becomes an image of around **10 billion pixels**. The CAMELYON dataset, 1,399 slides of lymph nodes, takes up almost 3 terabytes [@litjens2018].

![Two slides, each shown whole (top) and at the highest zoom (bottom). The round red object is one blood cell. The same stain, but not the same colours. And look at the top right: somebody drew on the glass with a green pen. Image: Mikael Häggström, Wikimedia Commons, CC0.](img/03_slides.jpg)

No GPU takes 10 billion pixels at once. So a slide is cut into small **patches**. With 256 by 256 pixels, that gives $10^{10}/256^2 \approx 150{,}000$ patches. Often there is one label for the whole slide, "cancer: yes", and no information about where. Learning from a bag of patches with one label is called **multiple instance learning**. The sample size is the number of patients, not of patches.

:::: {.check}
::: {.q}
Why is there a black stripe below a gallstone, and why must you not "repair" it in preprocessing?

The stone reflects and absorbs most of the sound. The shadow is evidence for the stone, so a filter that fills it in removes a diagnostic sign.
:::

::: {.q}
A model for fetal ultrasound works very well on images saved by doctors and badly on the live video. Give a likely reason.

The saved images contain marks and text that the live video doesn't have, and the model may use them. It also never saw ordinary, badly aligned frames.
:::

::::

## Voxels and files: where most bugs live {#voxels}

### Spacing, thickness, orientation

A photo has no size. A medical volume does. Three facts belong to every array of voxels:

- **Spacing:** the distance between voxel centres in millimetres, for each axis. In CT it is usually below 1 mm inside a slice, and often larger between slices.
- **Slice thickness:** how much tissue was averaged into one slice. This is *not* the same as the distance between slices.
- **Orientation:** which direction in the body each axis of the array follows.

The CT from the figure above is a good example. Its header says **slice thickness 3 mm**. But the positions of neighbouring slices are -766.5, -768.5 and -770.5 mm. They are **2 mm** apart, so the slices overlap. If you compute a volume with the thickness instead of the distance, every organ comes out 50% too large.

When voxels are much longer in one direction, the volume is called **anisotropic**. A cubic 3D filter then mixes neighbours that are 1 mm and 5 mm apart. For thick slices, a 2D network that works slice by slice can be the better choice.

### Partial volume: small things get diluted

A voxel holds the *average* of everything inside it. At a border, or for objects smaller than a voxel, the average belongs to neither tissue.

::: {.worked title="a 4 mm nodule in a 10 mm slice"}
A solid nodule of 30 HU lies in lung tissue of -850 HU. It is 4 mm high. One slice is 10 mm thick, so in the best voxel the nodule fills 40%.

- Average: $0.4 \cdot 30 + 0.6 \cdot (-850) = 12 - 510 = -498$ HU

In a 2 mm slice through its centre, the same voxel shows 30 HU. The solid nodule has turned into something hazy at -498. Radiologists treat solid and hazy ("ground-glass") nodules differently, so the slice thickness can change the finding.
:::

Studies confirm it. Two radiologists searched for lung nodules in 100 patients. With slices of 5 mm, they found 88% and 86% of what slices of 1.25 mm showed. The losses were among the small nodules [@fischbach2003]. Computer features suffer too. A model that separates harmful from harmless nodules reached an AUC of 0.86 from thin slices and 0.79 from thick slices of the same patients (0.75 and 0.73 in the validation group) [@he2016].

::: {.demo #pv title="how thick should a slice be?"}
:::

### DICOM and NIfTI

Hospitals use **DICOM**. One file usually holds one slice, plus a long header: patient, machine, settings, position. Many research datasets use **NIfTI**: one file for the volume and a small header. The conversion has its own literature [@li2016].

Behind both headers stands a 4 by 4 matrix, the **affine**. It turns voxel numbers into millimetres in the body. NIfTI stores it. In DICOM you build it from position, direction and spacing. And the two formats count in different directions. In DICOM, x grows towards the patient's *left* and y towards the *back*. In NIfTI, as most Python tools read it, x grows towards the *right* and y towards the *front* [@nibabel2026]. Every tool that forgets this mirrors your patient.

| Mistake | What happens | How to notice |
|:----|:-----|:-----|
| Ignoring the orientation | Left and right swapped | The liver belongs to the patient's right |
| Ignoring the spacing | Squashed bodies, wrong volumes | Compute the volume of a known organ |
| Using slice thickness as spacing | Volumes wrong by a constant factor | Use the slice positions |
| Forgetting rescale slope and intercept | CT values shifted, often by 1024 | Air must be about -1000 |
| Exporting to 8 bit | Fine differences lost | Count the different values |
| Sorting slices by file name | Shuffled slices: 1, 10, 11, 2 | Sort by position; look at a side view |
| Resampling a mask like an image | Labels such as 1.5 | Use nearest neighbour for masks |

In `pydicom`, for example, `pixel_array` gives the stored values. The conversion to HU is a separate call (`apply_modality_lut`).

::: {.demo #load title="six ways to load the same scan"}
:::

::: {.key}
Before any training, look at 20 cases from three directions. Then print for every case: size, spacing, orientation, minimum, maximum. **The worst bugs give perfect-looking pictures.**
:::

:::: {.check}
::: {.q}
Flipping images left-right is a standard augmentation for photos. When is it harmful here?

When the side carries information. The liver and the heart have fixed sides, and "left kidney" and "right kidney" are different labels. Flip the label too, or don't flip.
:::

::: {.q}
A colleague's tumour volumes are all exactly 2.5 times larger than those of the radiologist. What do you check first?

The voxel size along the third axis. A constant factor points to the spacing, not to the segmentation.
:::

::::

## Artefacts: patterns that are not in the patient {#artefacts}

An **artefact** is something in the image that is not in the body. Artefacts have structure, so networks learn them. And they are not evenly spread: very ill patients move more, and patients with implants have metal. So an artefact can be a **label in disguise**.

![Five artefacts, simulated on real slices, and the untouched CT slice. Top: movement gives shifted copies of all edges. A bias field makes one side brighter. If the field of view is too small, the sides of the head fold over. Bottom: metal stops nearly all X-rays, with streaks far away from it. A badly calibrated detector element draws a ring. Brain: user 511KeV, Wikimedia Commons, CC BY-SA 4.0. CT: TotalSegmentator repository [@wasserthal2023].](img/03_artefacts.jpg)

| Image | Artefact | What it looks like | What it can imitate |
|:--|:---|:------|:----|
| CT | Metal, beam hardening | Streaks and dark bands | Bleeding, missing bone |
| CT | Movement | Double edges, blur | A tear in the aorta |
| CT | Ring | Circles around the centre | Round lesions near the centre |
| MRI | Movement, blood flow | Ghosts: weak copies along one direction | Lesions |
| MRI | Bias field | Slow change of brightness | Disease on one side |
| Ultrasound | Shadow, repeated echoes | Dark stripes, ladders of lines | Fluid, missing tissue |
| Slide | Folds, pen marks, blur | Dark lines, colour, soft areas | Dense cell regions |

The table follows the handbook and two overviews with many pictures [@iaea2014; @barrett2004; @bekiesinska2015]. The aorta is a real danger: its beating can look like a tear in the wall, and a tear is an emergency.

::: {.take}
"We excluded images of low quality" sounds careful. But those are often the sickest patients, and the clinic can't exclude them. I look for this sentence in every paper.
:::

:::: {.check}
::: {.q}
A model finds pneumonia in chest X-rays taken with a mobile machine at the bed much more often than in those from the X-ray room. Give a harmless and a harmful explanation.

Harmless: patients who can't leave the bed are sicker, so pneumonia is more common. Harmful: the model recognises the look of the mobile machine and uses it as the answer. Test both groups separately to find out (Lesson 9).
:::

::: {.q}
In an MRI of the head, you see a faint second outline of the skull, shifted to one side. What happened?

The patient moved, or something pulsed, while the scan was running. The copies appear along the direction that is recorded slowly, line by line.
:::
::::

## Preprocessing: what each step repairs and what it can destroy {#preprocessing}

Preprocessing makes scans comparable, but every step throws something away. Ask each time: *could this remove the very thing I want to find?*

| Step | Repairs | Can destroy |
|:----|:-----|:------|
| **Resampling** to one spacing | Different voxel sizes | Small lesions (going coarser); invents smooth detail (going finer) |
| **Clipping** CT to a window | Useless range, metal | Everything outside the window |
| **Normalisation** (mean 0, standard deviation 1) | MRI's missing unit | The meaning of HU; a large bright lesion shifts all other values |
| **Bias field correction**, usually N4 [@tustison2010] | Slow brightness changes | Large, smooth lesions |
| **Skull stripping** (brain only) | Distracting tissue; also hides the face | Tumours at the brain surface; adds an artificial outline |
| **Stain normalisation** | Colour differences between labs | Colour that means something |

What is standard? The segmentation tool nnU-Net decides everything by fixed rules, so it is a good reference [@isensee2021]. It brings all cases to one spacing, usually the **median** of the training set. CT values are clipped to the 0.5 and 99.5 percentiles of the labelled regions, then scaled with one mean and one standard deviation **for the whole dataset**, because HU has a meaning. Other images such as MRI are scaled **one by one**, because it doesn't.

Scaling one by one has a trap. Say healthy brain has the value 100, and a fifth of the pixels belongs to a bright lesion of 200. The mean is 120 and the standard deviation 40, so *healthy* tissue ends up at -0.5 instead of 0. The lesion has changed tissue that it didn't touch. So people often scale with one reference tissue, such as white matter.

### What studies say

- **MRI, tumour outlines.** A test of many steps on three public datasets found that most of them add nothing, and some hurt. The one step that mattered was a common **voxel spacing** [@kondrateva2024].
- **MRI, Alzheimer's disease.** With 990 scans, accuracy was the same with and without brain texture. The networks used the **outline** of the brain, made clear by skull stripping [@tinauer2025]. The preprocessing had built the shortcut.
- **Slides.** In a comparison on 9 laboratories, random colour changes *during training* were crucial. Colour normalisation was not needed for the best results [@tellez2019].
- **Slides again.** In the large cancer collection TCGA, a network can recognise the hospital that sent the slide, even after colour normalisation. The hospitals differ in survival, so a model can look good by recognising the hospital [@howard2021].

::: {.key}
Normalisation removes the differences that you can see. A network can still find the ones that you can't. The real test is a split by hospital, not a nicer picture.
:::

:::: {.check}
::: {.q}
You scale each CT volume to mean 0 and standard deviation 1. What did you lose?

The fixed meaning of the values. The mean depends on how much air is in the picture, so fat has another value in every scan. Better: clip to a window and scale everything with the same numbers.
:::

::: {.q}
A paper removes the skull, then reports a high accuracy for dementia. Which control would you ask for?

Train the same network on the bare outline, a black and white mask. If it does as well, the network uses shape, not tissue. That can be a real sign, because the brain shrinks, or a product of the cutting tool.
:::

::::

## Where this shows up in Rückert's lab {#lab}

Five recent works on exactly these problems:

| Work | What it does | Connects to |
|:------|:--------|:----|
| Graf and colleagues, 2025 [@graf2025] | In one type of MRI, the software can swap the water image and the fat image. The method finds and corrects this. It hits very thin and very heavy people more often. | Sections 3, 6 |
| Scholz and colleagues, 2025 [@scholz2025] | Makes a brain MRI look as if it came from another scanner, and keeps the anatomy | Section 7, Lesson 9 |
| Molinier and colleagues, 2026 [@molinier2026] | Trains spine segmentation on one type of scan, with strong augmentation, and tests on seven other datasets, CT and MRI mixed | Sections 3, 7, Lesson 4 |
| Kallala and colleagues, 2026 [@kallala2026] | Removes streaks from dark-field CT, a new kind of CT that measures how lung tissue *scatters* X-rays, not only how it stops them | Section 2, Lesson 6 |
| Wu and colleagues, 2026 [@wu2026] | Describes a whole slide as one continuous function instead of patches, so that the zoom level matters less | Section 4 |

## Open research questions {#open}

::: {.research title="how much of a result is preprocessing?"}
**Unsolved:** Window, spacing, orientation and normalisation are free choices, and most papers report one. For frozen CT foundation models, first studies varied the reconstruction settings of the scanner [@park2025]. I found none that varies all the choices a *user* makes and compares the effect with the gap between models.

**Why it is hard:** the choices interact, and the number of combinations explodes.

**A first small study:** take three public frozen CT models and one public dataset. Vary four choices with two or three levels each, extract features once per setting, and fit a linear probe. Report how much of the variance in AUC comes from the preprocessing, the model, and the patients (bootstrap).
:::

::: {.research title="how many public scans have a wrong header?"}
**Unsolved:** For brain MRI, a network can tell left from right with 99.8% accuracy [@nishimaki2025], so flips can be found from the picture alone. For the rest of the body, I found no count of how often orientation, spacing or units are wrong in public datasets.

**Why it is hard:** there is no ground truth. A strange spacing may be real.

**A first small study:** run a public segmentation tool on five public collections and test simple rules: liver on the right, kidney volumes in the human range, air near -1000. Check the outliers by eye and publish the list.
:::

::: {.research title="does a real unit for MRI help the model behind it?"}
**Unsolved:** Networks can now estimate $T_1$ and $T_2$ maps from ordinary clinical scans, and the values agree well between scanners [@vanlune2026]. It is not clear whether a disease model trained on such maps survives a change of hospital better.

**Why it is hard:** the maps are estimates. The network that makes them may smooth away the lesion, or fill it with healthy values (Lesson 6).

**A first small study:** take a public multi-centre brain dataset with T1, T2 and FLAIR. Compare simple normalisation, colour-style augmentation and estimated maps as input for the same small model, always leaving one centre out.
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain to a doctor, in two sentences, why your model needs the original DICOM files and not screenshots.

For example: "A screenshot keeps only the brightness range that somebody chose for the screen, so a weak spot in the liver may already be gone. It also loses the size in millimetres and the information about left and right."
:::

::: {.q}
You get 500 abdominal CTs from three hospitals. Write down your first five checks, before any training.

For example, per hospital: spacing and slice distance; orientation (liver on the patient's right); air near -1000 and fat near -90; contrast agent or not; repeated scans of one patient. If the hospitals differ in one of these *and* in the share of sick patients, a shortcut is waiting.
:::

::: {.q}
A network finds small liver lesions in 2 mm slices with a sensitivity of 80%. The hospital stores 5 mm slices. What do you expect, and how do you test it without new patients?

Lower sensitivity, mostly for the lesions below 5 mm. Average neighbouring thin slices of your test set to imitate thick ones, and report the sensitivity by lesion size.
:::

::: {.q}
Which one preprocessing step would you never leave out for 3D data from several scanners, and what does the evidence say about the rest?

A common voxel spacing. The other steps often help little and sometimes harm, so test them on your task instead of copying a recipe.
:::
::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| Voxel | A pixel with a third dimension. It holds the average of the tissue inside it. |
| Hounsfield unit (HU) | Fixed CT scale: air -1000, fat -90, water 0, liver 60, bone from 300. |
| Window (level, width) | The part of the HU scale that is shown. Outside it, everything is black or white. |
| T1 / T2 / FLAIR | Fluid dark / fluid bright / fluid switched off, disease bright. |
| DWI and ADC | Movement of water. Fresh stroke: DWI bright, ADC dark. |
| Speckle | The grain of ultrasound. It belongs to the tissue, it is not camera noise. |
| Whole-slide image | Scanned glass slide, about 10 billion pixels, cut into patches. |
| Spacing / slice thickness | Distance between voxel centres / tissue averaged into one slice. Not the same. |
| Partial volume | Small or thin things mix with their surroundings. |
| DICOM / NIfTI | Hospital format, x to the patient's left / research format, x to the right. |
| Bias field | Slow brightness change across an MRI. |

## Go further {#further}

- **One reference book, free:** the *Diagnostic Radiology Physics* handbook of the International Atomic Energy Agency [@iaea2014]. Chapters 11 (CT), 12 and 13 (ultrasound), 14 and 15 (MRI).
- **One website for MRI:** [mriquestions.com](https://mriquestions.com/index.html). Hundreds of short answers with pictures.
- **One tutorial:** the pages on [coordinate systems](https://nipy.org/nibabel/coordinate_systems.html) of the NiBabel library [@nibabel2026].
- **One tool:** [3D Slicer](https://www.slicer.org/), free. Open any CT, change the window with the mouse, and look at it from three sides.
- **One dataset to practise on:** the public data of TotalSegmentator, 1,228 CT volumes with outlines of organs and bones ([project page](https://github.com/wasserth/TotalSegmentator)). Load ten cases and run the checks from section 5.
