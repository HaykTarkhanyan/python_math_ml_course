---
title: "Aligning bodies"
kicker: "LESSON 5"
minutes: 90
summary: "Registration finds which point in one image is the same piece of tissue in another. From rigid shifts to free-form deformations and learned methods, why a perfect match can be completely wrong, and how atlases make growth and ageing visible."
fast: "Read sections 1, 3, 5 and 7 and play with the four demos, then read the cheat sheet (30 min). Section 5 has the idea that most ML people miss: a good match is not a correct match."
---

## Two scans, three years apart {#case}

::: {.story title="can you see a loss of one percent?"}
UK Biobank had scanned the brains of thousands of mostly healthy volunteers. Then came COVID-19. The project invited people back for a second scan, on average three years after the first. 401 of them had caught the virus in between, 384 had not [@douaud2022].

The brains of the infected group had changed more, for example in regions linked to smell. For the affected measures, the extra change was between about 0.2% and 2%. For comparison: in healthy people, the hippocampus, a memory region, loses about 0.2% of its volume per year in middle age and 0.3% in older age.
:::

Think about what this needs. The person lies differently in the scanner each time. The head is turned by some degrees. And 785 people have 785 differently shaped brains. To say "this small region shrank by 1%", you have to know which point in scan 2 is the *same tissue* as a point in scan 1, and which region of person A corresponds to which region of person B.

Finding this correspondence is called **image registration**. It hides inside almost every study with more than one scan. It is also the topic that made Daniel Rückert known: his 1999 paper on free-form deformations [@rueckert1999] is explained on its own page (Paper P1). This lesson gives you the whole field around it.

::: {.worked title="how small is 0.3%?"}
A structure loses 0.3% of its volume.

- Per direction, that is $1 - \sqrt[3]{0.997} = 0.1\%$. A brain region 100 mm long gets [0.1 mm]{.n1} shorter.
- Voxels in a brain MRI are about 1 mm wide. So the change is a tenth of a voxel.
- In a structure of 4 cm³, it is $4000 \times 0.003 = 12$ voxels.

No eye sees that. Averaged over many border voxels and many people, it can be measured, but only if the alignment has no systematic error of the same size as [0.1 mm]{.n1}.
:::

## What alignment is for {#uses}

| Use | The two images | What changes between them |
|:---|:------|:------|
| Follow-up | Same person, months apart | Position, growth or shrinking of a lesion |
| Fusion | CT and MRI of one person | Same body, other physics: bone is bright in CT and dark in MRI |
| Motion | Frames of one scan | Breathing, heartbeat, restlessness |
| Radiotherapy | Planning CT and the image of the day | Bladder full or empty, weight loss, a smaller tumour |
| Population studies | Many people and one reference | Everybody's anatomy |

In radiotherapy, registration also carries the outlines of organs from one day to the next and adds up the dose that each piece of tissue has received [@brock2017]. An error there is an error in the dose.

Some words. The **fixed image** stays. The **moving image** is deformed until it fits. The result is a **transformation** $T$: for each position in the fixed image, it says where to look in the moving image.

The direction is a classic trap. $T$ goes *from* fixed *to* moving. To build the deformed image, the computer walks over the empty output grid and **fetches** each value from the moving image. If you pushed the pixels forward instead, you would get holes and double entries.

:::: {.check}
::: {.q}
Which of the five uses can work with a rigid transformation (only shifts and rotations)?

Fusion and follow-up of the head, because the skull keeps the brain in shape. For the belly, a rigid transformation is only a first step. Comparing different people never works rigidly.
:::

::: {.q}
A patient had a tumour removed between two scans. What is the correct corresponding point for the middle of the tumour?

There is none. The tissue is gone. Most methods will still return an answer, because they have to assign every point somewhere. Keep this in mind for section 5.
:::
::::

## From rigid to free-form {#transforms}

### How much freedom?

| Transformation (3D) | Free numbers | What it can do |
|:--|:--:|:------|
| Rigid | 6 | 3 shifts, 3 rotations. Lengths stay |
| Affine | 12 | Also scaling and shearing. Straight lines stay straight |
| Free-form with 10 x 10 x 10 control points | 3,000 | Smooth local bending |
| One arrow per voxel, $256^3$ voxels | 50 million | Anything, also nonsense |

Real pipelines go down this table step by step. The rigid part is worth getting right: a rotation error of 1° moves a point at 100 mm from the centre by 1.7 mm.

### Free-form deformation, the idea

Imagine the image printed on a rubber sheet. A coarse grid of **control points** is attached to it. You move the control points, and the rubber between them follows smoothly. The computer then searches for the control point shifts that make the images fit. This is the model of the 1999 paper. The 3,000 numbers in the table are its own example: 1,000 points with 3 shifts each.

How does the rubber follow? With **cubic B-splines**, smooth bumps of limited width. In one dimension, the displacement at a position is a weighted average of the shifts of the four nearest control points:

$$u(x) = \sum_{l=0}^{3} B_l(t)\,\varphi_{i+l}$$

| Symbol | Meaning |
|:--|:--------|
| $u(x)$ | how far the tissue at position $x$ moves |
| $\varphi_{i+l}$ | the shifts of the four control points around $x$ |
| $t$ | where $x$ lies between its two neighbours, from 0 to 1 |
| $B_l(t)$ | the four weights; they add up to 1 |

::: {.worked title="move two control points, see where a point goes"}
Control points sit every 10 mm. The one at 10 mm is shifted by 6 mm and the one at 20 mm by 3 mm. All others stay. Where does the tissue at $x = 14$ mm go?

- $x$ lies 0.4 of the way from 10 to 20, so $t = 0.4$. The four weights are 0.036, [0.539]{.n1}, [0.415]{.n2} and 0.011.
- They belong to the control points at 0, 10, 20 and 30 mm.
- $u = 0 +$ [0.539]{.n1} $\times 6 +$ [0.415]{.n2} $\times 3 + 0 = 4.5$ mm. The point goes to 18.5 mm.

Red is the weight of the point at 10 mm, blue that of the point at 20 mm. Only four control points have a say. So a change on the left side of the body never moves the right side, and this makes the model fast.
:::

In 3D it is the same with $4 \times 4 \times 4 = 64$ neighbours. The spacing of the control points is a built-in limit: with 20 mm spacing, you can't describe a bend of 5 mm.

### The determinant: growing, shrinking, folding

Take a tiny cube of tissue. After the deformation it has another volume. The factor is the **Jacobian determinant**, written $\det J$. In one dimension it is simply $1 + u'(x)$: one plus the slope of the displacement.

| Value | Meaning |
|:--:|:--------|
| 1.10 | this piece grows by 10% |
| 1 | keeps its volume |
| 0.86 | shrinks by 14% |
| 0 or less | folded: tissue is turned inside out |

This reading holds when the **earlier** scan is the fixed image. The other way round, the factors are inverted: growth looks like shrinking.

In the worked example, the slope at $x = 14$ is $-0.14$, so the determinant is 0.86. Now push the same two points harder towards each other, by 12 mm each. In the middle between them the slope becomes $-1.5$, and the determinant is $-0.5$. The point that was left is now right of its neighbour. The rubber has **folded**. No real tissue does this.

::: {.demo #ffd title="drag the control points until the tissue folds"}
:::

::: {.key}
The determinant has two jobs. As a **safety check**, it must be positive everywhere. As a **measurement**, it is a map of local growth and shrinking, and that is what researchers want from follow-up scans.
:::

### Diffeomorphic registration in one paragraph

A deformation that is smooth, has a smooth inverse and never folds is called a **diffeomorphism**. How do you get large movements without folding? Many small safe steps, one after the other. Rückert's group did it in 2006 by chaining free-form deformations that are each small enough to be safe [@rueckert2006]. **SyN**, the method in the popular ANTs software, works with flows and treats both images in the same way [@avants2008]. The price: such a model can't describe tissue that appears, disappears or slides, such as the lung along the ribs. And on a computer with finite voxels, "never" becomes "rarely".

:::: {.check}
::: {.q}
A deformation (first scan fixed, second scan moving) has a determinant of 0.98 in the whole hippocampus. The two scans are three years apart. What does it say?

The hippocampus lost 2% of its volume, about 0.7% per year. That would be faster than usual. First check whether the determinant is also 0.98 in regions that can't shrink, such as the skull. Then it would be a scaling error of the scanner.
:::

::: {.q}
Why not always use one free arrow per voxel? It is the most flexible model.

Because the images don't contain enough information. In a uniform region, every arrow gives the same match. Some assumption about smoothness must fill the gap, and control points are one way to build it in.
:::
::::

## When do two images match? {#similarity}

The computer needs a number for "these fit". Three classics are still in use.

| Measure | Asks | Fails when |
|:---|:------|:------|
| Squared differences (SSD) | Are the gray values equal? | Brightness or contrast differ. A flexible method then deforms tissue to hide the difference |
| Correlation (CC) | Is there a straight-line relation between them? | The relation isn't a line, e.g. CT and MRI |
| Mutual information (MI) | Does one gray value *predict* the other, in any way? | Few pixels, strong shading, noise |

Correlation is often computed in small windows and averaged. This **local** version forgives slow brightness changes across the image, which are common in MRI. It is the usual choice for brain MRI, together with SyN.

**Mutual information** was a breakthrough around 1997 [@maes1997; @viola1997]. You know it from information theory. Count how often each pair of gray values meets at the same position:

$$MI = \sum_{a,b} p(a,b)\,\log_2 \frac{p(a,b)}{p(a)\,p(b)}$$

| Symbol | Meaning |
|:--|:--------|
| $p(a,b)$ | share of positions where the fixed image has value $a$ and the moving image $b$ |
| $p(a), p(b)$ | share of each value in one image alone |

If bone is always bright in CT and always dark in MRI, then knowing one tells you the other. MI is high. It doesn't matter *which* value belongs to which.

::: {.worked title="eight pixels, inverted contrast"}
The fixed image is 1 1 1 0 0 0 0 0. The moving image shows the same object with inverted contrast: 0 0 0 1 1 1 1 1. The images are already aligned. Would a computer see it?

**Correct position.** All 8 pixels differ, so SSD $= 8$, the worst possible value. For MI, there are only two pairs: (1, 0) with $3/8$ and (0, 1) with $5/8$. MI $= \frac{3}{8}\log_2\frac{3/8}{9/64} + \frac{5}{8}\log_2\frac{5/8}{25/64} =$ [0.95]{.n1} bit.

**Shifted by three** (the picture wraps around), the moving image is 1 1 1 0 0 0 1 1. Now only 2 pixels differ, so SSD $= 2$. It looks much better. The pairs (1,1), (0,0) and (0,1) appear 3, 3 and 2 times, which gives MI $=$ [0.35]{.n2} bit.

SSD prefers the wrong position (2 is better than 8). MI prefers the right one ([0.95]{.n1} against [0.35]{.n2}).
:::

::: {.demo #shiftcurve title="which measure finds the right shift?"}
:::

MI pays for this freedom. It throws away *where* the gray values are and needs many pixels to fill its table. For small patches or low-contrast images its peak becomes flat. A later idea is to compare not gray values but **descriptions of the neighbourhood**: "here is a corner, there is an edge". A descriptor called MIND does this by hand-made rules [@heinrich2012]. Today, features from neural networks do the same job.

:::: {.check}
::: {.q}
You register an MRI before contrast agent to one after it. The tumour lights up in the second image. Why are squared differences a bad choice, and what could happen?

The tumour has really changed its brightness. SSD treats this as an error and tries to reduce it, for example by shrinking the bright region. The method would hide exactly what the doctor is looking for. This was the problem of the 1999 paper, and the reason why it uses a normalised form of mutual information.
:::

::: {.q}
Mutual information is at its maximum. Can the alignment still be wrong?

Yes. MI only says that the gray values predict each other. In a region with one gray value, nothing changes if you deform it. And with a flexible deformation, a high MI can be reached by moving tissue to places where it doesn't belong.
:::
::::

## A good match is not a correct match {#regularisation}

### The bill for flexibility

A flexible deformation can make almost any two images look alike. So the search minimises two terms:

$$\text{cost} = -\,\text{similarity} + \lambda \cdot \text{roughness}$$

The roughness measures how strongly the deformation bends. In the 1999 paper it is the energy you need to bend a thin sheet of metal. The weight $\lambda$ decides between "fit the image" and "stay smooth". You know this from ridge regression. The difference: here you usually **can't tune it by cross-validation**, because the true deformation is unknown.

::: {.demo #smooth title="the match gets better while the answer gets worse"}
:::

This demo is the centre of the lesson. In it, you see the true displacement. In a hospital you would see only the first number of the table, and it would tell you to use as little smoothness as possible.

There is no weight that is right for all organs. Bones should stay rigid, lungs slide along the ribs, the bladder fills. A 2025 review with Rückert among the authors sorts the many ideas for this. Its conclusion: no "one-fits-all" method exists [@reithmeir2025].

### Searching: coarse to fine

The cost has many local minima. If you start with a shift of 3 cm, a finger can lock onto the neighbouring finger. The standard cure is a **pyramid**: first align small, blurred versions of the images with few control points, then refine step by step. Rigid first, then affine, then free-form. Almost every method does this, old or new.

### The completely useless winner

How do papers show that a registration is good? Often they report three things: the images look alike afterwards, the tissue classes overlap (grey matter on grey matter), and the way forward and back returns to the start.

In 2012, Torsten Rohlfing published a "method" that wins on these numbers. He sorted all pixels of both images by brightness and matched the darkest to the darkest and so on, up to the brightest [@rohlfing2012]. Neighbours were torn apart and thrown all over the image. The result looked **almost identical** to the target. It beat two of the best real methods in image similarity, free-form deformation and SyN. He named it the Completely Useless Registration Tool, CURT.

What did expose it? The overlap of **small, separate regions**, such as single folds of the brain (gyri). There, CURT had almost no overlap.

| Evidence | What it is worth |
|:---|:-------|
| Image similarity after registration | Almost nothing. It is what the method optimised |
| Overlap of large tissue classes | Little. CURT wins |
| Dice of many small organs or regions | Useful, but blind inside the regions |
| Distance between landmarks that experts marked | Best for the lung and vessels. Needs many points |
| Determinant: share of folded voxels, spread | A test of plausibility, not of correctness |
| Known artificial deformation | Exact, but the truth is as realistic as your generator |

Landmarks have a sample size too. A study with more than 1,100 marked point pairs in the lung calculated how many are needed to know the mean error within 0.5 mm: 36 points for one method, **1,050** for another with more scattered errors [@castillo2009].

::: {.warn}
**Testing on what you trained or guided with.** If the organ masks are part of the loss, a high Dice for the same organs proves little. The method may have pulled the borders together and guessed everything in between. Ask for landmarks, or for organs that were not used.
:::

:::: {.check}
::: {.q}
A paper reports: correlation after registration 0.97 (before 0.71), and no folded voxels. Is the registration accurate?

You don't know. Both numbers can be reached with a wrong deformation. A smooth, unfolded deformation can still put a vessel on its neighbour. Ask for landmark errors or the overlap of small regions that the method did not see.
:::

::: {.q}
You increase the smoothness weight. Name one number that will get worse and two that may get better.

Worse: the image similarity. Better, up to a point: the landmark error and the share of folded voxels. If the weight is too high, the landmark error rises again.
:::

::: {.q}
Why can't you choose $\lambda$ by cross-validation on image similarity?

Similarity always prefers less smoothness, also on new image pairs, because the freedom is used anew for each pair. You need outside evidence, such as landmarks.
:::
::::

## Learned registration {#learned}

### The idea

The classical way solves an optimisation problem for each pair of images. **VoxelMorph** (2019) trains a network that takes both images and returns the displacement field in one pass [@balakrishnan2019]. No true deformations are needed. The loss is the same cost as before: similarity plus smoothness. The network learns to *guess the solution* of the optimisation. This is called amortised optimisation.

| Method | Overlap of brain regions (Dice) | Time per pair |
|:--|:--:|:---|
| Affine only | 0.584 | - |
| ANTs (SyN) | 0.749 | about 2.5 hours, CPU |
| NiftyReg (free-form deformation) | 0.755 | 39 minutes, CPU |
| VoxelMorph | 0.753 | 57 seconds on CPU, 0.45 seconds on GPU |

The table is from the VoxelMorph paper. The accuracy was the same. The gain was speed. A second gain came with labels: if organ masks exist for the training images, they can go into the loss, and at test time no masks are needed.

### An honest comparison

From here on, many papers reported that networks are *more accurate* than the classical tools. What happened when others checked?

- **Learn2Reg** (challenge, over 65 submissions). No network architecture had an advantage over others. Networks with label supervision were strong for comparing different people. And classical methods on modern hardware need not be slow [@hering2023].
- **"Magic or Mirage?"** (2024). Several papers had reported a Dice between 0.68 and 0.75 for ANTs. With the settings that its authors recommend, ANTs got 0.79. Without labels in training, networks brought no gain in accuracy. With labels they clearly won, but only on the dataset they were trained on. On four other brain datasets, the classical tools were better [@jena2024].
- **LUMIR** (2026). With 4,014 training scans and new tasks for the test, the networks beat several classical methods and stayed robust under most changes of the data [@chen2026].
- **The classics on a GPU** (2026). The first author of "Magic or Mirage?" published a classical method that runs about as fast as a network, without any training [@jena2026].

And a footnote from December 2026. In that year's Learn2Reg challenge on breathing lungs, a team took second place among 16 with plain multi-level **B-spline registration**, rewritten for the GPU, without masks or a trained network [@liu2026]. That is the family of the 1999 method.

::: {.take}
Read these four together and you see how a field finds the truth. The first wave compared new networks with badly tuned classics. The second wave corrected it. The third shows that with enough varied data, networks do generalise. My summary for today: for one well-known task with labels, train a network. For a new kind of image, start with a classical tool. And always tune the baseline as carefully as your own method.
:::

The parallel to Lesson 4 is hard to miss. The nnU-Net story repeats itself, including the cause: baselines that nobody had taken care of.

### Foundation models for registration

A network for brains fails on knees. **uniGradICON** is one network for several body parts. It was trained and tested on twelve public datasets, also with kinds of images it had not seen [@tian2024]. **SynthMorph** goes another way: it trains only on *artificial* images with random shapes and random contrasts. The network never sees a real scan, so it can't get used to one contrast [@hoffmann2022].

Usually, one adds a short classical optimisation for the pair at hand after the network's guess. This **instance optimisation** is a good default. The network brings you close, and the optimiser finishes.

:::: {.check}
::: {.q}
VoxelMorph is trained without true deformations. Why is this both its strength and its weakness?

Strength: any set of images is training data. Weakness: it inherits everything that is wrong with the cost. If similarity plus smoothness prefers a wrong deformation, the network learns to produce it, only faster.
:::

::: {.q}
A paper trains with the masks of 35 brain regions, tests on the masks of the same 35 regions, and beats ANTs by 8 Dice points. What do you conclude, and what would you test next?

The network has learned to align these borders, which ANTs could not know about. It is a fair result for "transfer these 35 labels", not for registration in general. Next: other regions, landmarks inside the regions, folding, and another dataset.
:::
::::

## Atlases: the average body {#atlases}

### How to average people

Take 20 brain scans and average them pixel by pixel. You get fog. Align them first, and you get a sharp picture of a brain that belongs to nobody. This is an **atlas** (or template): a common map with coordinates.

::: {.demo #atlas title="an average of many heads, and one new patient"}
:::

Building one is a circle: you need a template to align to, and aligned images to build the template. So you start with a rough average, register everybody to it, average again, and repeat. To avoid copying the shape of the person you started with, the average *deformation* is also computed and taken out. Such an atlas is called **unbiased**.

### What atlases gave us

- **An address system.** Neuroscience reports results in the coordinates of a standard brain. Only because of this can a finding from Tokyo be compared with one from Munich [@evans2012]. The UK Biobank pipeline also brings each brain to such a template [@miller2016].
- **Labels for free.** Outline 50 regions once on the atlas, and carry them over to everybody.
- **Statistics per point.** After alignment, "voxel 10,482" means the same place in everyone. Now you can run a regression in each voxel: grey matter against age, disease, genes. The method is called **voxel-based morphometry** [@ashburner2000]. It has an old and serious critic: wherever the alignment is imperfect, the test measures alignment errors instead of biology [@bookstein2001].
- **A norm.** The spread around the average tells you what is unusual. That is what the demo does with the new patient.

### Growing and ageing

A child has a growth curve for height. Can we have one for the brain?

**At the start of life**, the brain changes faster than ever again. So one average is not enough, and you need an atlas **with time**. In 2012, a London team that included Rückert built one from 204 premature babies, for ages between 28 and 44 weeks after the mother's last period [@serag2012]. The **developing Human Connectome Project**, with Rückert as a leading author, then scanned babies before and after birth and released the data: 887 datasets of 783 newborns in the main release of newborn data [@edwards2022].

**Over the whole life**, a 2022 project combined 123,984 MRI scans from 101,457 people, from 115 days after conception to the age of 100, into growth charts for the brain [@bethlehem2022].

**In older adults**, UK Biobank completed its plan to scan 100,000 people in July 2025, with brain, heart and abdomen, and invites up to 60,000 of them for a second scan [@ukb2025]. With two scans per person, the determinant from section 3 becomes a map of ageing in *one person*, not only a difference between old and young people.

::: {.warn}
**Whose average?** In the COVID study at the beginning, 97% of the participants were white and all were volunteers between 47 and 80 years at the first scan. A "normal" atlas from such data describes the ageing of healthy British volunteers. A person can be unusual for the atlas and perfectly healthy.
:::

:::: {.check}
::: {.q}
An atlas is made by registering 100 people to the scan of person 1 and averaging. What is wrong with it?

It is sharp, but it has the shape of person 1. Every measured difference is a difference to this person. An unbiased atlas also averages the deformations and removes the starting shape.
:::

::: {.q}
A voxel-wise study finds less grey matter in patients, right along the edge of the ventricles, the fluid-filled chambers. What else could explain it?

Patients often have larger ventricles. If the registration does not fully correct this, fluid lies where the atlas expects grey matter. The finding then shows larger ventricles, not thinner grey matter.
:::
::::

## Where this shows up in Rückert's lab {#lab}

| Work | In one line | Connects to |
|:------|:--------|:--|
| Karbole and colleagues, MPM-Reg [@karbole2026] | Pretrains a transformer for registration: hide *where* patches come from and let the network find out; tested on eleven datasets | Section 6, Lesson 7 |
| Jian and colleagues, TimeFlow [@jian2026] | From two brain scans of a person, estimates a smooth path over age and predicts later scans | Section 7 |
| Jian and colleagues, "Disentangling Progress" [@jian2025] | Takes networks apart: fashionable blocks bring little, old registration ideas such as pyramids bring about 3% | Sections 5, 6 |
| Starck and colleagues, whole-body atlases [@starck2024] | Six average bodies from UK Biobank MRI, with maps of fat and five organs | Section 7 |
| Starck and colleagues, Diff-Def [@starck2025] | A diffusion model creates a *deformation* that turns the general atlas into one for, say, a certain age, so it can't invent tissue as easily as an image generator | Section 7, Lesson 6 |
| Mueller and colleagues [@mueller2026] | Estimates the age of single organs from 70,000 scans of two population studies and links "too old" organs to disease and smoking | Lesson 9 |

## Open research questions {#open}

::: {.research title="a score that can't be cheated"}
**Unsolved:** similarity can be cheated (CURT), Dice can be trained for, and folding can be removed afterwards. The team from the 2026 challenge writes that 20 extra steps brought their folding close to zero, while a fold-free result can still be anatomically wrong. They call the test of plausibility an open question [@liu2026].

**Why it is hard:** you need a measure of "a body could do this" that is independent of the method and doesn't need the truth.

**A first small study:** take a public dataset with landmarks (lung CT). Create registrations that are wrong in a controlled way, from "slightly" to "like CURT", all with equal similarity. Test which measure without landmarks sorts them correctly.
:::

::: {.research title="does the ageing brain depend on the software?"}
**Unsolved:** a study reports "this region shrinks by 0.3% per year". The number comes out of one tool with one smoothness weight. How much would it change with other reasonable choices? This is rarely reported.

**Why it is hard:** no choice is wrong, and each has consequences at the scale of a tenth of a voxel.

**A first small study:** take the public OASIS brain scans. Compute determinant maps with three tools and three smoothness weights each. Regress each region on age, and show the range of the age effects next to the usual confidence interval. If you like the question of equally good models that disagree (Paper P7), this is the same question for measurements.
:::

::: {.research title="saying: here is no partner"}
**Unsolved:** after an operation, some tissue has no partner in the second scan. Most methods answer anyway. The BraTS-Reg challenge has pairs of brain scans before treatment and at follow-up, with landmarks from experts. The best method was as good as a human for about 60% of the landmarks [@baheti2021].

**Why it is hard:** "no partner" and "I can't find the partner" look the same in the images.

**A first small study:** register such pairs in both directions. Points that don't return to their start are suspects. Test how well this simple signal marks the operated region, and whether excluding it improves the error next to it.
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain to a doctor, in two sentences, why a perfect overlay of two scans is not proof that the alignment is right.

For example: "The program is allowed to bend one image until it looks like the other, so a good overlay is what it was told to produce. Whether the same piece of tissue really lies on itself, we only know if we check points you can recognise in both scans, such as branches of vessels."
:::

::: {.q}
You have CT and MRI of the same head, taken on the same day. Choose a transformation, a similarity measure and an evaluation.

Rigid, because it is one head on one day. Mutual information, because the contrast differs. Evaluation: distances of landmarks in the bone and the brain surface. A deformable method would add risk without a reason, except for known distortions of the MRI scanner.
:::

::: {.q}
A determinant map shows 5% growth in a tumour region. The images were registered with a control point spacing of 40 mm, and the tumour is 12 mm wide. Do you believe the number?

No. The model can't describe changes that are much smaller than its spacing. It has spread the growth over a wider area, so the real growth is probably larger. Use a finer grid with more smoothness control, or outline the tumour in both scans.
:::

::: {.q}
A new network for registration reports Dice 0.82 against 0.70 for ANTs on brain scans. Write the three questions you would ask as a reviewer.

Were the recommended settings of ANTs used? (Others got 0.79 with them on a similar task.) Were masks of the tested regions used in training? How do landmarks, folding and a dataset from another hospital look?
:::

::: {.q}
Put in order: affine, build pyramid, free-form with fine grid, rigid, free-form with coarse grid. Why this order?

Pyramid, rigid, affine, coarse free-form, fine free-form. Each step removes the large errors, so the next, more flexible one starts close to the solution and doesn't fall into a wrong local minimum.
:::
::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| Fixed / moving image | The one that stays / the one that is deformed. |
| Rigid, affine, deformable | 6 numbers, 12 numbers, thousands or more. |
| Free-form deformation | A grid of control points with B-splines moves the tissue smoothly. |
| Control point spacing | The finest detail that the deformation can describe. |
| Jacobian determinant | Local volume factor. Above 1 grows, below 1 shrinks, 0 or less is folded. |
| Diffeomorphism | Smooth, invertible, never folds. |
| SSD, CC, MI | Same values; straight-line relation; any relation. |
| Regularisation | The price for bending. Can't be tuned on image similarity. |
| CURT | A useless method with perfect similarity. The reason to ask for landmarks. |
| Instance optimisation | A short classical search after the network's guess. |
| Atlas, template | A common map, made by averaging after alignment. Unbiased if no single person sets its shape. |
| Voxel-based morphometry | Statistics in each voxel after alignment. As good as the alignment. |

## Go further {#further}

- **One overview:** the 2025 survey on deep learning for registration [@chen2025]. Free, with good chapters on uncertainty and evaluation. For the classical part, the 2001 review by Hill and colleagues is still the clearest [@hill2001].
- **One classic:** the 1999 paper [@rueckert1999], with Paper P1 next to it.
- **One paper for a good laugh and a bad conscience:** Rohlfing on the useless method [@rohlfing2012].
- **One practical start:** the [SimpleITK notebooks](https://insightsoftwareconsortium.github.io/SimpleITK-Notebooks/). The registration notebooks run rigid, affine and free-form registration in Python. For learned methods, try [uniGradICON](https://github.com/uncbiag/uniGradICON).
- **Data and a leaderboard:** the [Learn2Reg challenge](https://learn2reg.grand-challenge.org/), with prepared pairs for brain, lung and abdomen.
- **Atlases to look at:** [brain-development.org](https://brain-development.org/) offers brain atlases of unborn babies, newborns and adults for download, among them the one from 2012 above.
