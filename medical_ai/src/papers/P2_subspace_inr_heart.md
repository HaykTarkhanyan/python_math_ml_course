---
title: "A film of the heart without an average beat"
kicker: "PAPER P2"
minutes: 50
summary: "Huang et al., Subspace Implicit Neural Representations for Real-Time Cardiac Cine MR Imaging (IPMI 2025). Two small networks, trained on the raw data of one person, turn two seconds of measurement into a film of the beating heart."
chips: ["16 pages with references", "free on arXiv", "read with Lesson 6"]
---

## The paper in one minute {#tldr}

**The question.** An MRI scanner is too slow for one heartbeat. So the usual heart film is glued together from many beats, and it assumes that all beats are equal. Can you compute a film from the data as they come in, second by second, without sorting and without averaging?

**The answers** [@huang2025]:

1. **A heart film is simple inside.** It can be written as six pictures times six curves over time. That is over a hundred times fewer numbers than the film itself.
2. **Two small networks hold these parts.** One turns a position into six values, the other turns a moment into six values. Nobody else's data are needed.
3. **Each measured line keeps its own moment.** The networks are compared with every single line of raw data, 2.3 milliseconds each.
4. **The pictures look sharper and cleaner** than those of two standard methods. The gain in sharpness is clear when the heart is contracted and zero when it is relaxed.

::: {.take}
A beautiful combination: an old idea from MRI (few components), a new one from computer graphics (a network as an image), and one line of maths that joins them. The proof is thin. The problem is irregular hearts, but all 17 people in the study were healthy and held their breath. And no comparison tells you whether the networks are needed at all, or only the six components.
:::

## Background you need first {#background}

**The heart film.** Doctors want to see how the heart moves: how much blood it pumps, and whether a part of the wall stands still. An MRI film of the beating heart is called **cine**. The most important number from it is the **ejection fraction**, the share of the blood that the left chamber pushes out per beat.

**Gating, the standard.** The raw data of one picture are collected over several heartbeats, a few lines per beat. An ECG says when each beat starts. The scan has to fit into one held breath. The professional guideline asks for a new picture at least every 45 milliseconds [@kramer2020].

**When it fails.** Some people can't hold their breath. And some hearts don't beat evenly. A study from Ulm compared 11 patients with an irregular rhythm with an ultrasound reference. The gated film gave an ejection fraction of 43% instead of 39%. The film taken in real time agreed well with the reference [@nita2022]. The heart looked healthier than it was.

**Real-time imaging** takes the data without a pause and gives each picture its own short time window. For irregular rhythms, the guideline accepts it as an option, with a picture every 60 milliseconds or faster. It also warns that volumes measured this way are usually less exact [@kramer2020].

**Spokes.** Here, k-space (Lesson 6) is measured in lines through its centre, like the spokes of a wheel. Each spoke takes [2.3 ms]{.n1}, and the next one is turned by 23.6°, so new spokes always fall into gaps. From one spoke, you can't compute a picture. So neighbouring spokes are put together. This is called **binning**.

::: {.worked title="how long is one picture?"}
- 20 spokes: $20\cdot$[2.3]{.n1}$ = 46$ ms. Short, but very few lines. The paper calls this an acceleration of 20.
- 40 spokes: $40\cdot$[2.3]{.n1}$ = 92$ ms. Better filled, but the heart has moved on.
- The whole measurement: 800 spokes, $800\cdot$[2.3 ms]{.n1}$ = 1.8$ s. That is two to three heartbeats.

Red is the time for one spoke.
:::

::: {.demo #spokes title="freeze the heart or fill the picture?"}
:::

So there are two different kinds of sorting, and the paper wants to get rid of both. **Gating** mixes different beats. **Binning** mixes neighbouring moments.

:::: {.check}
::: {.q}
Why does gating fail exactly in the patients who need the scan?

It builds one average beat. In an irregular rhythm, strong and weak beats are mixed, so the wall gets blurred and the numbers are wrong. Many heart patients have an irregular rhythm.
:::

::: {.q}
Somebody says: "Then take only five spokes per picture, that freezes everything." What is the price?

Five spokes leave almost all of k-space empty. Something else has to fill the gaps: a prior. The shorter the window, the more the prior decides (Lesson 6).
:::
::::

## Idea 1: few pictures times few curves {#subspace}

In a heart film, most pixels never change. Those that do change all follow the same event: the heart contracts and relaxes. So the film contains much less information than it has numbers. In linear algebra, this means that the matrix "pixels times moments" has a **low rank**.

::: {.worked title="three pixels, four moments"}
| Pixel | 1 | 2 | 3 | 4 |
|:---|:--:|:--:|:--:|:--:|
| In the blood | 10 | 10 | 10 | 10 |
| At the border | 10 | 6 | 2 | 6 |
| In the muscle | 2 | 2 | 2 | 2 |

Two curves over time are enough: $A=(1,1,1,1)$, "always there", and $B=(0,1,2,1)$, "how far contracted".

- Blood $=$ [10]{.n1}$\,A+0\,B$
- Border $=$ [10]{.n1}$\,A-$[4]{.n2}$\,B$. Test at moment 3: [10]{.n1}$\,-\,$[4]{.n2}$\cdot2=2$.
- Muscle $=2\,A+0\,B$

The matrix has rank 2. The weights of $A$, read as an image, are the resting heart. The weights of $B$ are a second image that is zero everywhere except at the moving border.

Now change the rhythm: $B=(0,1,2,1,0,\,0.5,\,0,\,1,2)$. The two images stay the same. **An irregular beat needs no new image, only another curve.** Red is the brightness at rest, blue the effect of the contraction.
:::

This is the reason why the idea fits the problem so well. Gating needs equal beats. The low-rank model doesn't care when something happens.

$$\text{film}(s,t)\approx\sum_{i=1}^{6} U_i(s)\,V_i(t)$$

Here, $s$ is a position, $t$ a moment, $U_i$ the picture number $i$ and $V_i$ its curve. The paper uses six of each.

::: {.worked title="what does it save?"}
One slice has $128\cdot128=$ [16,384]{.n1} pixels (256 mm at 2 mm). Each of the [800]{.n2} spokes is its own moment.

- The full film: [16,384]{.n1}$\,\cdot\,$[800]{.n2}$\,=13.1$ million unknown values.
- Six components: $6\cdot($[16,384]{.n1}$+$[800]{.n2}$)=103{,}104$. That is 127 times fewer.
- The scanner delivers about 200 values per spoke and coil (my estimate from size and resolution), so $200\,\cdot\,$[800]{.n2}$\,=160{,}000$ per coil.

With the full film, the scanner measures about 1% of what is unknown. With six components, there are more measurements than unknowns, at least on paper. The same colour marks the same number.
:::

::: {.demo #lowrank title="how many components does a heart need?"}
:::

:::: {.check}
::: {.q}
Which movement would need many components?

One in which many things move independently, or something small that crosses many pixels, such as a thin fluttering flap or strong breathing on top of the heartbeat. Each pixel then has its own curve.
:::

::: {.q}
A film shows 99% of all changes with four components. Is it good enough for a diagnosis?

You don't know. The 1% may be spread noise, or it may be exactly the small abnormal movement. As with PSNR, the total hides what is small.
:::
::::

## Idea 2: networks instead of tables {#networks}

You could store $U$ and $V$ as tables of numbers. The paper stores them in two **implicit neural representations** (Lesson 6):

| Network | Input | Output |
|:---|:----|:------|
| Spatial | position $(x,y)$ | six complex numbers, one per picture |
| Temporal | moment $t$ | six complex numbers, one per curve |

Both are tiny: two hidden layers with 64 nodes. Most of the memory sits in front of them, in a **hash grid**. This is a stack of 16 tables of learned features, from coarse to fine, in which the network looks up its position. It makes such networks fast [@mueller2022].

What do the networks add to plain tables?

- You can ask for **any** position and **any** moment, not only for a grid.
- Nearby inputs share their features. This prefers smooth results, so it acts as a prior.

The first point allows an elegant trick. The **Fourier slice theorem** says: take an image, add up all values along one direction to get its shadow, and Fourier transform the shadow. The result is exactly one spoke through k-space. So a predicted spoke is easy to get:

1. Turn the grid of positions by the angle of the spoke.
2. Ask the networks for the picture on this turned grid, at the moment of the spoke.
3. Multiply by the sensitivity of the receiver coil and add up the columns.
4. Fourier transform the result and compare it with the measured spoke.

With an image made of pixels, step 1 would need interpolation. A network can simply be asked at the new positions.

:::: {.check}
::: {.q}
The method doesn't need binning during training. Why is that not possible with a normal pixel image per moment?

Each moment has only one spoke, far too little for an image of its own. The two networks connect all moments: every spoke helps to train the same six pictures. The moment only decides how they are mixed.
:::
::::

## Idea 3: start from a rough film {#training}

Training from random weights fails, as the paper shows. So it starts with a cheap solution:

1. **Rough film.** Take only the centres of the spokes, bin them by 20, and compute a small, blurred film with a standard method, **GRASP** [@feng2014]. It combines compressed sensing and parallel imaging.
2. **Split it** by a singular value decomposition into pictures and curves. Keep the six strongest.
3. **Copy.** Train the two networks for 1,000 steps to repeat these pictures and curves.
4. **Refine.** Train for 150 passes on the single, unbinned spokes, with a small learning rate. In the first 10 passes, the curves stay frozen.

The errors at the outer end of a spoke get a higher weight. The outer k-space holds the fine detail but has little energy, so it would be ignored otherwise.

![Part a of Figure 3. The first four of the six pictures. Top row: after step 3, blurred. Middle: after step 4, with fine detail. Bottom: trained without the start. Picture 1 is the resting body, pictures 2 and 3 are bright where the heart moves. In the bottom row, the four pictures all look like mixtures of the same thing.](img/P2_fig3a.jpg)

::: {.take}
"Binning-free" describes step 4. The start in steps 1 to 3 bins 20 spokes. And the curves change little afterwards: in part b of the figure, the refined curves follow the rough ones closely. So the timing of the film comes to a good part from the binned start. A film in which the curves stay frozen to the end would show how much step 4 adds. It isn't in the paper.
:::

## What they found {#results}

**What they did.** 17 healthy people, a 1.5 T scanner, 7 or 8 slices each, no ECG, **during a held breath**. From about 20 seconds of data, they use 1.8. They compare with two methods that need binning: a direct Fourier reconstruction (NUFFT) and GRASP.

There is no true film to compare with, because nobody can measure it. So they take two numbers from the pictures themselves:

| Method | SNR contracted | SNR relaxed | Sharpness contracted | Sharpness relaxed |
|:---|:--:|:--:|:--:|:--:|
| NUFFT | 6.9 dB | 7.6 dB | 0.177 | 0.243 |
| GRASP | 13.6 dB | 13.9 dB | 0.201 | **0.316** |
| **Two networks** | **20.2 dB** | **20.9 dB** | **0.227** | **0.316** |

*From Table 1, rounded. SNR: brightness of the blood against brightness of the background. Sharpness: one over the width of the border between blood and muscle, in 1/mm.*

![Part a of Figure 2, one person. Top: the picture at one moment. Middle: the heart enlarged. Bottom: one line of the picture over time. From left to right: NUFFT with 20 and 40 spokes, GRASP with 20 and 40, the new method. Compare the last column with the third: the difference is small to the eye, and the new picture is a little grainier.](img/P2_fig2a.jpg)

::: {.worked title="how much sharper is that?"}
The sharpness is one over a width, so turn it around.

- GRASP, contracted: $1/0.201 = 5.0$ mm from dark to bright.
- Two networks, contracted: $1/0.227 = 4.4$ mm.
- Relaxed: $1/0.316 = 3.2$ mm for both.

The gain is 0.6 mm in the contracted heart, less than a third of a pixel (2 mm), and nothing in the relaxed heart. This makes sense: when the heart is still, binning does no harm.
:::

::: {.warn}
**Reading "real-time" as "at once".** Only the *measurement* is in real time: 1.8 seconds. Computing the film takes about 3 minutes per slice on a large graphics card. The discussion of the same paper speaks of about 15 minutes. The doctor doesn't see the heart live.
:::

:::: {.check}
::: {.q}
The SNR grows by almost 7 dB. Does the new film contain more information?

Not necessarily. Six components and a smooth network suppress everything that doesn't fit the model, and noise in the dark air is the first to go. The SNR used here rewards a black background. It can't tell whether something real was removed as well.
:::
::::

## What came after {#after}

On 24 December 2026, OpenAlex lists 15 works that cite the paper. The turn came from the same group:

| Work | What it adds |
|:-----|:--------|
| Huang and colleagues, 2023 [@huang2023] | The step **before**: one network that learns k-space directly, also without binning |
| Spieker and colleagues, 2025 [@spieker2025] | A rule between neighbouring points of k-space keeps such networks from overfitting |
| Schad and colleagues, 2026 [@schad2026] | The rival with training data: a diffusion model, tested in a clinical study. Real-time films were better for people with irregular heartbeats |
| **Huang and colleagues, March 2026** [@huang2026] | No network any more: the picture is a sum of up to 20,000 small wave packets, **Gabor primitives** |
| Wu and colleagues, May 2026 [@wu2026] | A network per scan in about 30 seconds |
| **Stolt-Ansó and colleagues, August 2026** [@stoltanso2026] | The title says it: "Implicit representations are dead. Long live explicit primitives!" |

**What is a primitive?** A soft spot with a position, a size, a direction and a brightness. Thousands of such spots make a picture. In a network, no single weight has a meaning. A spot does: you can move it, delete it, or ask how large it is. Plain spots are smooth and bad at sharp borders. A Gabor primitive carries a small wave inside, which places it anywhere in k-space.

The Gabor paper tests against known truth, on 102 radial scans with 14 spokes per picture. A network with a hash grid reaches 34.0 dB, compressed sensing 35.2, plain spots 36.7, and Gabor primitives **37.5 dB**. The film is still low-rank: the spots follow six shared movement curves.

::: {.take}
Two things keep me from burying the networks. First, the network in this comparison is a simple version, not the method of this page with its six components and its careful start. Second, the "dead" paper tests microscope images and lung CT, where a finished picture is stored, not computed from raw data. My reading: the *components* have survived, the *container* is changing. For a new project in 2027, I would start with primitives and keep the low rank.
:::

:::: {.check}
::: {.q}
Which part of the 2025 paper lives on in the Gabor paper, and which was replaced?

The low-rank idea lives on: few shared curves over time, trained on one scan. Replaced: the networks. Position, size and wave of each spot are now learned directly.
:::
::::

## My critique {#critique}

**What is good.** The idea fits the physics of the problem. The method needs no training set, so it can't copy anatomy from other patients. The failure without the good start is shown openly. The limits are named: computing time, unclear stopping, no clinical numbers.

**Code and data.** The code is on [GitHub](https://github.com/wenqihuang/SubspaceINR-CMR). On 24 December 2026, it had no description, and I found no data there.

| No. | Problem | Evidence | How sure |
|:-:|:------------|:-------|:--:|
| 1 | The method is motivated by irregular hearts. It was tested on healthy people who held their breath. The authors name tests on patients as future work. | Section 3 | High |
| 2 | It is unclear what the networks add. Low-rank methods without networks exist [@feng2020]. The paper builds on them but doesn't compare with them. Nor with its own network from 2023. | Section 4 | High |
| 3 | The SNR rewards a dark background and smoothness. The usual definition compares with the *spread* of the noise, not with its mean brightness. | Section 3 | High |
| 4 | No ejection fraction, no volumes, no readers. The authors say so. | Section 5 | High |
| 5 | Table 1 doesn't say whether GRASP used 20 or 40 spokes. This matters: 40 blurs more. There is no test and no interval. | Table 1 | High |
| 6 | "20 times faster" depends on the count. For 128 pixels, about 200 spokes are complete ($128\cdot\pi/2$), so 20 spokes would be 10 times. The factor 20 fits if you count 256 points along a spoke. | My calculation | Medium |
| 7 | Unclear: 3 minutes per slice in Section 3, 15 minutes without a unit in Section 5. In Figure 3b, the caption and the legend give the colours differently. The legend fits the text. | Sections 3 and 5, Figure 3 | High |

## Ideas you can take from here {#ideas}

- **The missing baseline is a small study.** Same start, same loss, but tables of numbers instead of networks, with a simple smoothness penalty. If the result is equal, the networks are decoration. If not, you can say what they add. The Gabor paper cites a set of radial heart data that was released for replication.
- **Test the irregular beat with a known truth.** Take a complete, gated film. Play it with an irregular timing and different strengths, and compute the spokes a scanner would have measured. Now the true film is known. Does the early beat survive?
- **Look at what the six components drop.** The difference between data and model is available for each patient, without any truth. Is it noise, or does it have a shape at the heart? A structured rest is a warning that something was left out. This is a kind of uncertainty that comes for free.

## Check yourself {#quiz}

:::: {.check}
::: {.q}
Explain to a cardiologist, in two sentences, what this film is.

For example: "The scanner measured two seconds of your patient's real heartbeats, and the computer described them as a few basic pictures that are mixed differently at each moment. Movements that are very small or very unusual may be missing, so compare with an ultrasound if something doesn't fit."
:::

::: {.q}
A colleague wants to add 50 other patients as training data to make the film better. What is gained, what is lost?

Gained: a stronger prior, so fewer spokes may be enough and the computing can be faster. Lost: the independence from other people's anatomy. A rare heart may be pulled towards a normal one.
:::
::::

## Glossary {#glossary}

| Term | Meaning |
|:----|:----------|
| Cine | MRI film of the beating heart |
| Gating | Sorting data from many beats by their place in the beat |
| Binning | Putting neighbouring moments together into one picture |
| Spoke | A straight line through the centre of k-space |
| Low rank, subspace | The film is a mix of a few pictures with a few curves |
| Hash grid | Tables of learned features in front of a small network, from coarse to fine |
| Fourier slice theorem | The Fourier transform of a shadow is a line through the image's Fourier transform |
| GRASP | Standard method for radial data: compressed sensing plus several coils |
| Explicit primitive | A small spot with its own position, size and brightness |

## How to read the original {#reading}

1. Abstract and Figure 1. Follow one spoke through panels (a) to (d) (10 minutes).
2. Section 2.2, from "To address this, we leverage" on. Then equation 8.
3. Figure 3, both parts. Trust the legend, not the caption.
4. Table 1 with the definitions in "Evaluation Settings" next to it.
5. The limitations in Section 5. They are honest.
6. Skip the introduction's list of methods, unless you need references.

The free version is on [arXiv](https://arxiv.org/abs/2412.12742). This page was written from this version (December 2024, 16 pages with references), read in full, on 24 December 2026. I didn't compare it with the published version. Every number is listed with its place in `src/papers/facts/P2.md`.
