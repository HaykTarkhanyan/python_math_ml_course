---
title: "A rubber grid for moving tissue"
kicker: "PAPER P1"
minutes: 50
summary: "Rueckert et al., Nonrigid Registration Using Free-Form Deformations: Application to Breast MR Images (IEEE Transactions on Medical Imaging, August 1999). A method for one narrow problem in breast MRI became one of the most cited papers of medical imaging."
chips: ["10 pages", "about 6,000 citations", "read with Lesson 5"]
---

## The paper in one minute {#tldr}

**The question.** To find breast cancer in MRI, you take a picture, inject a contrast agent, take a second picture and subtract. The tumour lights up. But the patient has moved in between, and soft tissue doesn't move like a box. How do you align two pictures of something that bends, when the brightness has changed too?

**The answers** [@rueckert1999]:

1. **Two levels of movement.** One simple map for the breast as a whole, and a grid of control points for the local bending.
2. **A measure that forgives new brightness.** Normalised mutual information asks whether one picture predicts the other, not whether they are equal.
3. **A bill for bending.** The search balances the match against the smoothness of the deformation.
4. **It works, as far as they could see.** In volunteers, the remaining difference falls by 67%. In patients, two radiologists prefer the result in 94% of the ratings.

::: {.take}
None of the parts was new. The combination was right, simple and useful for every organ, and that made it a classic. Its weak point is the proof: the pictures look equal afterwards, but nobody checked whether the tissue lies where it belongs. Four years later, others showed that this kind of method can make tumours smaller when the smoothness term is switched off.
:::

## Background you need first {#background}

**Why MRI for the breast?** X-ray mammography is cheap and sharp, but dense breast tissue hides tumours, and young women often have dense breasts. For women with a high family risk, MRI became an alternative. A later British study, led by one of the authors of this paper, followed 649 such women: MRI found 77% of the cancers, mammography 40% [@leach2005].

**Why a contrast agent?** A liquid with gadolinium is injected. Tissue that takes it up becomes bright (Lesson 3), and malignant and benign tumours take it up in different ways. So one takes a 3D picture before the injection and several after it, about one minute apart, and looks at the **difference**.

**Why is that hard?** A shift of one or two voxels at the border of fat and gland creates a bright line in the difference picture. It looks like contrast agent.

In 1999, there were two families of methods. Each solved one half:

| Family | Can handle new brightness | Can handle bending |
|:-----|:--:|:--:|
| Rigid or affine, with mutual information | yes | no |
| Elastic, fluid, optical flow, demons | no, they expect equal brightness | yes |
| Meyer and colleagues, thin-plate splines [@meyer1997] | yes | a little: too slow for many control points |
| **This paper** | **yes** | **yes** |

The table follows the paper's introduction. Lesson 5 explains the general ideas. Here, we look at the choices of this paper.

:::: {.check}
::: {.q}
Why not simply ask the patient to lie still, and subtract?

They do ask. But breathing, a cough or a relaxing muscle is enough to move soft tissue by some millimetres. Movement makes bright edges that look like contrast agent, or that hide a small tumour.
:::
::::

## The movement: one map plus one grid {#model}

$$T(x) = T_{\text{global}}(x) + T_{\text{local}}(x)$$

- $T_{\text{global}}$ is **affine**, with 12 numbers: shift, rotation, scaling, shearing. It catches the movement of the breast as a whole.
- $T_{\text{local}}$ is the **free-form deformation** (FFD): a grid of control points with a spacing of 10 to 20 mm. Each one carries a small shift. A point between them moves by a weighted sum over the $4\times4\times4$ nearest ones. The weights are cubic B-splines (worked example in Lesson 5).

This kind of grid came from **computer graphics**, where it was used to bend pictures and surfaces [@lee1997]. Its best property is that it is **local**. If you move one control point, only its neighbourhood changes. The older thin-plate splines are global: each point influences the whole picture, and the computing time explodes with the number of points.

A grid of $10\times10\times10$ points has 3,000 free numbers. How fine should it be? Coarse grids are safe but stiff. Fine grids can follow small bends, but also noise. The paper starts coarse and **halves the spacing** step by step. This needs a trick: the finer grid must start with exactly the deformation that was already found.

::: {.worked title="halve the spacing without changing anything"}
One dimension, control points every 20 mm. The one at 0 has a shift of [8 mm]{.n1}, all others 0. Now we want points every 10 mm with the same deformation. The rule for cubic B-splines:

- a point that existed before gets $(\text{left} + 6\cdot\text{own} + \text{right})/8$,
- a new point in the middle gets the mean of its two neighbours.

| Position (mm) | -20 | -10 | 0 | 10 | 20 |
|:---|:--:|:--:|:--:|:--:|:--:|
| Coarse | 0 | | [8]{.n1} | | 0 |
| Fine | 1 | 4 | [6]{.n2} | 4 | 1 |

Test at position 0. The B-spline weights there are 1/6, 4/6, 1/6.

- Coarse: $\frac46\cdot$[8]{.n1}$ = 5.33$ mm.
- Fine: $\frac16\cdot4+\frac46\cdot$[6]{.n2}$+\frac16\cdot4 = 5.33$ mm.

The same movement, but now there are more points that can improve it. The same colour marks the same number.
:::

## The cost: does one picture predict the other? {#cost}

$$C = -\,\text{NMI} + \lambda\cdot\text{bending}$$

$$\text{NMI}=\frac{H(A)+H(B)}{H(A,B)}$$

| Symbol | Meaning |
|:--|:--------|
| $H(A)$, $H(B)$ | entropy of the gray values in each picture: how surprising is a value? |
| $H(A,B)$ | entropy of the *pairs* of values that meet at the same place |
| bending | mean of the squared second derivatives of $T$, like the energy to bend a sheet of metal |
| $\lambda$ | the exchange rate between the two, 0.01 in the paper |

If the pictures are unrelated, NMI is 1. If each predicts the other perfectly, it is 2. Why "normalised"? Plain mutual information also depends on how much the two pictures overlap, so a shift can change it for the wrong reason. The ratio repairs this. Two of the authors had proposed it shortly before [@studholme1999].

::: {.worked title="eight voxels, two of them a tumour"}
Gray value 2 is fat, 1 is gland. The last two voxels are a tumour. Before the injection, it looks like gland. After it, it has the value 3.

- **Before:** 2 2 2 2 1 1 1 1. Two values, half and half: $H(A) = 1$ bit.
- **After, well aligned:** 2 2 2 2 1 1 3 3. $H(B) = 1.5$ bit.

**Aligned.** The pairs are (2,2) four times, (1,1) twice, (1,3) twice. $H(A,B)=1.5$. NMI $= 2.5/1.5 =$ [1.67]{.n1}. The squared differences add up to $2\cdot 2^2 = 8$.

**Shifted by one voxel** (it wraps around): 3 2 2 2 2 1 1 3. Now there are five kinds of pairs, $H(A,B)=2.16$. NMI $= 2.5/2.16 =$ [1.16]{.n2}. The squared differences add up to 6.

Squared differences prefer the wrong position (6 against 8). NMI prefers the right one ([1.67]{.n1} against [1.16]{.n2}).

**And now the trap.** Let the deformation squeeze the tumour to one voxel and pull gland into its place: 2 2 2 2 1 1 1 3. Then NMI $= 2.41/1.41 =$ [1.71]{.n3}. That is **higher** than for the correct picture ([1.67]{.n1}). If the tumour vanishes, NMI is 2, the maximum.
:::

The last lines are not in the paper. NMI forgives a tumour that lights up, but it likes a smaller tumour even more. Only the stiffness of the grid and the bill for bending stand against it.

:::: {.check}
::: {.q}
The bending term is zero for every affine map. Why is this wanted?

Shifting, turning or stretching the whole breast is no bending. It should be free. The term punishes only what is added on top. So the affine step of the method needs no smoothness at all.
:::

::::

## The search: coarse to fine {#search}

1. Find the affine map alone, by maximising NMI, with several picture sizes.
2. Put a coarse grid on top. Move all control points a small step in the direction that lowers the cost. Repeat until the slope is almost zero.
3. Halve the grid spacing, use sharper pictures, and go back to 2.

This is plain gradient descent with steps of fixed length. One pair of pictures took 15 to 30 minutes on a workstation of the time.

## Finding 1: volunteers, where brightness doesn't change {#f1}

**What they did.** Eight volunteers were scanned twice, without contrast agent, and moved in between. Now the brightness is the same, and everything that remains in the difference picture is misalignment or noise. In a second experiment, two volunteers did set tasks between the scans, from lying still to lifting themselves out and lying down again.

| Allowed movement | Remaining difference (mean) | Correlation |
|:----|:--:|:--:|
| No registration | 38.52 | 0.898 |
| Rigid | 23.63 | 0.960 |
| Affine | 21.38 | 0.969 |
| Affine + grid, 20 mm | 14.35 | 0.988 |
| Affine + grid, 10 mm | **12.53** | **0.991** |

*From Table I (without the 15 mm row), averages over the volunteers. My calculation: affine removes 44% of the difference, the 10 mm grid 67%.*

![Difference pictures of one volunteer, from Figures 2 and 3 of the paper. From left to right: no registration, rigid, affine, free-form. Bright and dark lines are misaligned borders. Rigid and affine look almost alike: the problem is bending, not size.](img/P1_fig3.jpg)

In the second experiment, the method gains little when the volunteer lies still. After the strongest movement, the difference falls from about 29 to about 9 (read from Figure 4). That is about the level for lying still, so what remains is probably noise.

::: {.warn}
**Reading "finer grid, smaller difference" as "finer grid, better alignment".** A more flexible model reaches a smaller difference almost by definition. The authors are careful: they call these numbers "an indirect measure of the registration quality".
:::

## Finding 2: patients, judged by two radiologists {#f2}

**What they did.** Eight patients, with contrast agent. Now the difference can't be a measure any more, because the tumour *should* differ. So two radiologists saw the pictures without knowing the method, and ranked them.

| Comparison | First one better | Equal | Second one better |
|:-----|:--:|:--:|:--:|
| Rigid against nothing | 78% | 22% | - |
| Affine against nothing | 84% | 16% | - |
| Free-form against nothing | 94% | 6% | - |
| Affine against rigid | 13% | 78% | 9% |
| Free-form against affine | 94% | 6% | - |

*From Table II, without the row "free-form against rigid", which is equal to the last one. In the remaining 6%, the patient had hardly moved.*

![Figure 8 of the paper: the brightest value along each line of sight through the difference picture. Top left: only subtracted. Top right: rigid. Bottom left: affine. Bottom right: free-form. The bright star is the tumour. At the top left you can't find it.](img/P1_fig8.jpg)

::: {.worked title="how many ratings are 94%?"}
The paper doesn't say how many ratings stand behind the table. We can find out. All percentages must be whole numbers of ratings, divided by the same total.

- With 32 ratings: $25/32 = 78\%$, $27/32=84\%$, $30/32=94\%$, and $4+25+3=32$ gives 13%, 78% and 9%. Everything fits.
- I tried every smaller total. None fits.
- And $32 = 8$ patients $\times\,2$ breasts $\times\,2$ radiologists. Each breast was registered on its own.

So "94%" very probably means 30 of 32 ratings, from **eight people**.
:::

::: {.take}
Look again at the figure, just below the tumour. After rigid and affine alignment there is a faint gray oval. After free-form alignment it is gone. Was it an artefact that the better method removed? Or weak contrast in real tissue that the flexible method smoothed away? The paper says that the method removes artefacts "while preserving enhancing regions", but it shows only this picture and no measurement, and from the picture nobody can tell. This is the whole problem of the evaluation in one spot.
:::

:::: {.check}
::: {.q}
Why couldn't they use the remaining difference to judge the patients' pictures?

The contrast agent changes the brightness of the tumour. A perfect alignment leaves a large difference there, and a method that hides the tumour would get a better number.
:::

::: {.q}
The radiologists didn't know the method, and they agreed. What can they still not see?

Whether the tissue lies in the right place, and whether the tumour kept its size. They see a clean picture. They have no picture of the truth next to it.
:::
::::

## What they couldn't see {#shrink}

Four years later, Torsten Rohlfing and colleagues tested the same kind of method on 17 patients. With no penalty at all, not even the bending term of 1999, the bright lesions **lost between 1% and 78% of their volume, on average 26%** [@rohlfing2003]. So this number doesn't describe the 1999 method itself. They compared the bending term with a new rule: tissue may move, but every small piece should keep its volume. (The rule uses the determinant from Lesson 5.) Both reduce the shrinking, at the price of more remaining movement. At the same small volume change of 2%, the new rule removed movement better in 9 of 17 patients, equally well in 4, and worse in 4.

The authors of 1999 knew the idea. They mention incompressibility in their discussion, but leave it out.

The demo runs the cost function of the paper on a small artificial breast.

::: {.demo #subtract title="align, subtract, and check what happened to the tumour"}
:::

::: {.key}
A registration for contrast pictures has two jobs that pull in opposite directions: remove the movement, and leave the lesion alone. A picture that looks clean shows only that the first job is done.
:::

## Why this paper became the classic {#classic}

On 24 December 2026, OpenAlex counts 5,982 citations. In its journal, only four papers have more. The peak was in 2013 with 365 citations, and 2026 has 234 so far. The competitors: "demons" of 1998 [@thirion1998] has 2,904, Meyer's method of 1997 has 503.

| Part of the method | Already known from |
|:----|:------|
| B-spline grids, coarse to fine | Computer graphics [@lee1997] |
| Normalised mutual information | The same London group [@studholme1999] |
| Mutual information with bending | Meyer and colleagues [@meyer1997] |
| Bending energy as a penalty | Statistics: smoothing splines |

::: {.take}
So why this one? My reading, in the order of importance:

1. **Nothing in it is about the breast.** The title names an application, but the method takes any two pictures.
2. **You could run it.** The first author's software, IRTK, names this paper as its description [@irtk]. A method that others can run is cited by those who run it.
3. **It is made of blocks.** Exchange the similarity, the penalty or the optimiser, and the rest still works.
4. **One person can rebuild it.** The formulas fill one page. NiftyReg writes that its method is based on this paper [@niftyreg], and the elastix paper cites it [@klein2010].
:::

In 2009, a comparison of 14 methods with more than 45,000 brain registrations put IRTK among the four best, with ART, SyN and DARTEL [@klein2009]. Developers of the methods were co-authors.

## What came after {#after}

| Year | Work | What it adds |
|:--:|:-----|:-------|
| 1999 | Denton and colleagues [@denton1999] | The larger clinical test: 54 data sets, half of them with cancer. Free-form was significantly better (p < 0.01) |
| 2003 | Schnabel and colleagues [@schnabel2003] | **A truth at last:** a mechanical computer model bends a breast in a known way, then the method has to find it. The mean error is below one voxel |
| 2003 | Rohlfing and colleagues [@rohlfing2003] | Tumours shrink. Volume must be protected |
| 2006 | Rueckert and colleagues [@rueckert2006] | A chain of small deformations that can't fold, with similar accuracy |
| 2007 | Tanner and colleagues [@tanner2007] | With volume protection and simulated movement: mean error in the lesion from 1.20 down to 0.32 mm |
| 2010 | Modat and colleagues [@modat2010] | The method on a graphics card, below one minute. NiftyReg names this paper as its implementation |
| 2019 | VoxelMorph [@balakrishnan2019] | Keeps the cost (match plus smoothness), but a network guesses the solution. One arrow per voxel instead of a grid |

**Is it still in use?** Yes, in three ways:

- **In breast MRI.** A study from Berlin with scans of 154 breast cancer patients used a B-spline deformation in four resolutions, with the elastix software [@mattusch2023].
- **In large studies.** The brain pipeline of UK Biobank relies on a tool called FNIRT [@alfaro2018]. It also describes its deformations by B-splines [@fnirt].
- **In competitions.** In December 2026, a team took second place among 16 in a lung registration challenge with multi-level B-splines, rewritten for the graphics card [@liu2026].

**What is dated:** the waiting time, the fixed steps, the evaluation by similarity, and the contrast agent. The agent of the paper (Gd-DTPA, sold as Magnevist) is one of those whose suspension for injection into a vein the European Medicines Agency confirmed in 2017 [@ema2017].

:::: {.check}
::: {.q}
VoxelMorph has no control points and no search for each pair. What did it keep from 1999?

The idea that a registration is judged by a cost of two terms, similarity and smoothness, without a known truth. The network is trained with this cost. So it can inherit its weaknesses too, for example the wish to shrink a tumour that has lit up.
:::
::::

## My critique {#critique}

**What is good.** The method is described so completely that others rebuilt it. The volunteer experiment is clever: without contrast agent, the picture itself becomes the test. The radiologists were blinded.

**Code and data.** The paper mentions neither. The software IRTK is on GitHub now.

| No. | Problem | Evidence | How sure |
|:-:|:------------|:-------|:--:|
| 1 | Success is measured by similarity, and similarity is what the method increases. A finer grid must win. | Table I, equation 8 | High |
| 2 | Nobody checked the size of the tumours. The later study shows the danger, but without any smoothness term. How much the 1999 setting shrinks is unknown. | Rohlfing 2003, 17 patients | Medium |
| 3 | Folding is not mentioned. Nothing in the method excludes it. | Whole text | High |
| 4 | Few people: eight and two volunteers, eight patients, two radiologists. The text announces significance tests in Table II, but the table shows none. | Section III | High |
| 5 | Slips in print. Figure 1 *adds* the gradient of a cost that should fall. Equation 9 divides by $n$ outside the root: with 400,000 voxels, a value of 38 would need gray differences of about 24,000. Equation 3 divides by the number of points where the spacing is needed. | Figure 1, equations 3 and 9 | High |

::: {.take}
Problem 5 is a comfort for everybody who writes papers. Three slips in the formulas, and it did no harm, because the idea was clear and the software was right.
:::

## Ideas you can take from here {#ideas}

- **Test with a pair that needs no correction.** Take two pictures without movement, where only the lesion changes its brightness. Every deformation that a method now finds is an error. This control is cheap and works for any network. A public set with 1,506 breast scans and expert outlines of the tumours exists [@garrucho2025], so "how much do today's learned methods shrink lesions?" is a study for one person.
- **Never judge by what you optimise.** The paper needed another measure for its patients and found one: blinded experts. In your own work, ask first which number the method can't cheat.
- **Write the general method, show one problem.** The breast was the example. The general description made the career of the paper.

## Check yourself {#quiz}

:::: {.check}
::: {.q}
Explain to a radiologist, in two sentences, what the method does and what they should watch out for.

For example: "The program bends the second scan softly until it fits the first, so that only the contrast agent remains in the difference picture. A bright lesion can come out smaller than it is, so please measure its size in the original scan."
:::

::: {.q}
You use a spacing of 10 mm instead of 20 mm. Name one gain and one risk.

Gain: the grid can follow smaller local movements. Risk: up to eight times as many free numbers in 3D, so more noise is fitted, small lesions can be squeezed, and tissue can fold.
:::

::: {.q}
A company shows you before-and-after pictures of its registration. They look perfect. Which two things do you ask for?

An error measured on landmarks or on simulated movement that the method didn't use. And the volume of lesions before and after, or a map of the determinant.
:::
::::

## Glossary {#glossary}

| Term | Meaning |
|:----|:----------|
| Free-form deformation (FFD) | A coarse grid of control points moves, and everything between follows smoothly |
| Cubic B-spline | The bell-shaped weight with which a control point acts on its surroundings |
| NMI | Normalised mutual information, from 1 (unrelated) to 2 (each picture predicts the other) |
| Bending energy | Penalty for curved deformations, zero for affine maps |
| Subtraction image | Picture after contrast agent minus picture before it |
| Maximum intensity projection (MIP) | Look through the volume and keep the brightest value on each line |
| Incompressibility constraint | Rule that each piece of tissue keeps its volume |

## How to read the original {#reading}

1. The introduction, page 712 and the top of 713. A model of how to explain a gap in one page (10 minutes).
2. Section II-B with equation 3, then Figure 1. That is the method.
3. Figures 2 and 3, then Table I. Ask at every number: could a wrong deformation reach this too?
4. Figure 8 and Table II.
5. Skip the scanner settings and the details of equation 5.

The paper is at [IEEE](https://doi.org/10.1109/42.796284), and most university libraries have access. This page was written from the published PDF (10 pages), read in full, on 24 December 2026. Of the later works, I read the abstracts, and for the Berlin study and UK Biobank also the part on registration. Every number is listed with its place in `src/papers/facts/P1.md`.
