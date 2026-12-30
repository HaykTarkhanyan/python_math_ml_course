"""Assemble and execute ml/ch16_jepa/xx_tiny_jepa_collapse_solution.ipynb: the practical after L39, a tiny JEPA that collapses
and is repaired, on scikit-learn's 8 x 8 digits (no download, no GPU).

The notebook is executed in the `ma` kernel. Its last cell writes results/tiny_jepa.json, and the numbers in the text are filled
in from that file: "{{path.to.value|.2f}}" in a markdown cell becomes the number of the saved run. The sentences around the numbers
are checked by check_claims below: if a rerun no longer supports one of them, the build stops. The slides of L39 read the same
file (py_src/tiny_jepa_figs.py). The machinery is that of llms/13_pretraining/py_src/build_tiny_gpt_nb.py.

Run with the project venv (3 to 10 min on one CPU core, depending on what else is running; no key, no GPU):
    ./ma/.venv/Scripts/python.exe ml/ch16_jepa/py_src/build_tiny_jepa_nb.py
    ... build_tiny_jepa_nb.py --markdown-only     # text changes: keeps the outputs, runs nothing
"""
import argparse
import json
import logging
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import nbformat as nbf
import plotly.graph_objects as go
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

HERE = Path(__file__).resolve()
CH = HERE.parents[1]
REPO_ROOT = HERE.parents[3]
OUT = CH / "xx_tiny_jepa_collapse_solution.ipynb"
RESULTS = CH / "results" / "tiny_jepa.json"
KERNELSPEC = {"name": "python3", "display_name": "Python 3", "language": "python"}
PLOTLY = "application/vnd.plotly.v1+json"
SLOW = 2.0                               # a cell slower than this gets a "# ~N s" line
CELLS = []
log = logging.getLogger("build_tiny_jepa_nb")


def md(src):
    CELLS.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    CELLS.append(nbf.v4.new_code_cell(src.strip("\n")))


# ================================================================ 0. what we do
md(r"""
# A tiny JEPA, and how it collapses

*The practical for L39. Slides: `L39_jepa_objective.pdf`.*

L39 made three claims. Today we test each of them on a laptop:

1. **A JEPA without protection collapses**, and its loss looks wonderful while it happens.
2. **Protection repairs it.** We write three kinds and compare them.
3. **The leaves:** a model that predicts pixels spends itself on what is bright, a JEPA on what is predictable.

The parts:

1. **A small world**: a digit that stays, leaves that sway.
2. **Encoder, predictor, probe.**
3. **No protection.** Predict first, then watch.
4. **Three protections**, over three seeds.
5. **Turn up the leaves**: pixels against representations.
6. **Can the loss choose the best model?**
7. **What separates this from I-JEPA**, and homework.

> **Running it.** No key, no GPU, no download: the digits come with scikit-learn. The saved run took
> {{runtime.total_s|.0f}} seconds on the instructor's laptop while other programs were running. Cells slower than 2 seconds say so
> in their first line. The numbers in the text come from the saved run you are reading.
""")

code(r"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn as nn
import torch.nn.functional as F
from plotly.subplots import make_subplots
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 509
SEEDS = [SEED, SEED + 1, SEED + 2]
torch.set_num_threads(1)      # networks this small are not faster on more cores

RED, BLUE, ORANGE, GREEN, GREY = "#D90012", "#0033A0", "#F2A800", "#1A7F37", "#9AA0A6"
notebook_start = time.perf_counter()
print("torch", torch.__version__)
""")

# ================================================================ 1. the world
md(r"""
---
## 1. A small world

L39 told the story of a car that watches the road: the signs stay, the leaves sway, and the leaves have far more pixels. We build
the smallest version of it. One frame is 8 × 16 pixels:

- on the left a handwritten **digit**. It is the same in the next frame.
- on the right a patch of **leaves**: random brightness. In the next frame each leaf keeps *half* of its value and gets a new random part.

So the digit can be predicted perfectly, and the leaves only partly. What we care about is the digit. **The model is never told.**
""")

code(r"""
digits, labels = load_digits(return_X_y=True)
digits = (digits / 16).astype("float32").reshape(-1, 8, 8)          # brightness between 0 and 1

train_digits, test_digits, train_labels, test_labels = [
    torch.tensor(part)
    for part in train_test_split(digits, labels, test_size=0.3, random_state=SEED, stratify=labels)
]
print(f"{len(train_digits)} digits for training, {len(test_digits)} for testing")
""")

code(r"""
SWAY = 0.5          # how much of a leaf survives into the next frame


def two_frames(digit_pictures, brightness, generator):
    '''Frame 1 and frame 2 of the same scene, each as one row of 128 pixels.'''
    n = len(digit_pictures)

    # 1. the leaves of frame 1: pure chance
    leaves_1 = torch.randn(n, 8, 8, generator=generator)

    # 2. the leaves of frame 2: half of the old value, plus something new (their spread stays 1)
    something_new = torch.randn(n, 8, 8, generator=generator)
    leaves_2 = SWAY * leaves_1 + (1 - SWAY**2) ** 0.5 * something_new

    # 3. digit on the left, leaves on the right
    frame_1 = torch.cat([digit_pictures, brightness * leaves_1], dim=2)
    frame_2 = torch.cat([digit_pictures, brightness * leaves_2], dim=2)
    return frame_1.flatten(1), frame_2.flatten(1)


generator = torch.Generator().manual_seed(SEED)
frame_1, frame_2 = two_frames(train_digits[:4], brightness=1.0, generator=generator)
example_frames = [[frame_1[i].view(8, 16).tolist(), frame_2[i].view(8, 16).tolist()] for i in range(4)]

figure = make_subplots(rows=2, cols=4, vertical_spacing=0.08, horizontal_spacing=0.03,
                       row_titles=["frame 1", "frame 2"])
for i in range(4):
    for row in range(2):
        picture = go.Heatmap(z=example_frames[i][row], colorscale="Greys", zmin=-2, zmax=2, showscale=False)
        figure.add_trace(picture, row=row + 1, col=i + 1)
figure.update_xaxes(visible=False)
figure.update_yaxes(visible=False, autorange="reversed")
figure.update_layout(width=900, height=300, margin=dict(l=10, r=30, t=20, b=10), title=None)
figure.show()
""")

md(r"""
**How much louder are the leaves?** Compare the variance (statistics part): how much the pixels of each half change from picture
to picture. The next cell adds it up.
""")

code(r"""
frame_1, frame_2 = two_frames(train_digits, brightness=1.0, generator=torch.Generator().manual_seed(SEED))
variance = frame_1.view(-1, 8, 16).var(dim=0)
digit_variance = variance[:, :8].sum().item()
leaf_variance = variance[:, 8:].sum().item()
print(f"digit half: {digit_variance:.1f}    leaves half: {leaf_variance:.1f}    ratio: {leaf_variance / digit_variance:.0f}")
""")

md(r"""
The leaves carry about {{world.ratio|.0f}} times as much variance as the digit. For a pixel loss that is the bill.

---
## 2. Encoder, predictor, probe

**The encoder** turns 128 pixels into **16 numbers**, the representation. **The predictor** turns the representation of frame 1 into
a guess about frame 2. Both are small MLPs, like the ones of the neural-network part.
""")

code(r"""
SIZE = 16           # numbers in a representation


def small_network(inputs, outputs, width=128):
    return nn.Sequential(
        nn.Linear(inputs, width), nn.BatchNorm1d(width), nn.ReLU(),
        nn.Linear(width, width), nn.BatchNorm1d(width), nn.ReLU(),
        nn.Linear(width, outputs),
    )


encoder = small_network(128, SIZE)
print("a batch of 5 frames becomes", tuple(encoder(frame_1[:5]).shape))
""")

md(r"""
**The probe.** The loss can't tell us whether a representation is any good (that is the topic of today). So we ask it a question:
*which digit was it?* We freeze the encoder and fit one **linear** layer on its 16 numbers. Linear regression on ten 0/1 columns, one
per digit, is enough, and it has a formula, so it takes milliseconds.

We also measure the **spread**: the standard deviation of each of the 16 numbers over many pictures, averaged.
""")

code(r"""
def probe(train_inputs, test_inputs):
    '''Accuracy of a linear classifier for the digit.'''
    # 1. bring every number to mean 0 and spread 1, with the statistics of the training pictures
    mean, spread = train_inputs.mean(dim=0), train_inputs.std(dim=0) + 1e-8
    train_inputs = (train_inputs - mean) / spread
    test_inputs = (test_inputs - mean) / spread

    # 2. a column of ones for the intercept
    train_inputs = torch.cat([train_inputs, torch.ones(len(train_inputs), 1)], dim=1)
    test_inputs = torch.cat([test_inputs, torch.ones(len(test_inputs), 1)], dim=1)

    # 3. ridge regression on ten 0/1 columns
    targets = F.one_hot(train_labels, 10).float()
    ridge = 0.01 * len(train_inputs) * torch.eye(train_inputs.shape[1])
    weights = torch.linalg.solve(train_inputs.T @ train_inputs + ridge, train_inputs.T @ targets)

    # 4. the largest of the ten outputs is the answer
    return ((test_inputs @ weights).argmax(dim=1) == test_labels).float().mean().item()


def look_at(encoder, brightness):
    '''Freeze the encoder and measure: the spread of its numbers, and what the probe can read.'''
    generator = torch.Generator().manual_seed(1000)              # the same leaves for every model
    train_frames, _ = two_frames(train_digits, brightness, generator)
    test_frames, _ = two_frames(test_digits, brightness, generator)
    encoder.eval()
    with torch.no_grad():
        train_numbers, test_numbers = encoder(train_frames), encoder(test_frames)
    encoder.train()
    return train_numbers.std(dim=0).mean().item(), probe(train_numbers, test_numbers)


generator = torch.Generator().manual_seed(1000)
raw_train, _ = two_frames(train_digits, 1.0, generator)
raw_test, _ = two_frames(test_digits, 1.0, generator)
raw_accuracy = probe(raw_train, raw_test)
torch.manual_seed(SEED)
untrained_accuracy = look_at(small_network(128, SIZE), 1.0)[1]
print(f"probe on all 128 pixels:            {raw_accuracy:.1%}")
print(f"probe on 16 numbers, untrained net: {untrained_accuracy:.1%}")
print( "guessing:                           10.0%")
""")

md(r"""
Two rulers for the rest of the notebook: **{{world.raw_accuracy|.0%}}** is what the pixels allow (with 128 numbers), and
**{{world.untrained_accuracy|.0%}}** is what 16 numbers of an *untrained* encoder give. A trained encoder should beat the second and
come close to the first.

---
## 3. No protection

The JEPA loss: encode both frames, predict the second representation from the first, take the squared distance. That is all. The
gradient flows into both encoders, they are the same network.

> **Predict first.** The loss starts at about {{collapse.none.loss.0|.2f}}. After {{settings.epochs}} passes over the data, will it be
> higher or lower than that? And what will the probe read: more or less than the {{world.untrained_accuracy|.0%}} of the untrained network?
""")

code(r"""
EPOCHS = 80
BATCH = 256


def train(recipe, brightness=1.0, seed=SEED, watch=False):
    '''Train one encoder. The recipe says what is predicted and what protects it.'''
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    encoder = small_network(128, SIZE)
    predictor = small_network(SIZE, 128 if recipe == "pixels" else SIZE)
    teacher = copy.deepcopy(encoder)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *predictor.parameters()], lr=3e-3, weight_decay=1e-4)
    history = []

    for epoch in range(EPOCHS):
        frame_1, frame_2 = two_frames(train_digits, brightness, generator)       # new leaves in every epoch
        order = torch.randperm(len(frame_1), generator=generator)
        losses = []
        for start in range(0, len(order) - BATCH + 1, BATCH):
            rows = order[start:start + BATCH]
            loss, extra = losses_of(recipe, encoder, predictor, teacher, frame_1[rows], frame_2[rows])
            optimizer.zero_grad()
            (loss + extra).backward()
            optimizer.step()
            if recipe == "slow teacher":
                move_teacher(teacher, encoder)
            losses.append(loss.item())
        spread, accuracy = look_at(encoder, brightness) if watch else (None, None)
        history.append({"loss": sum(losses) / len(losses), "spread": spread, "accuracy": accuracy})

    spread, accuracy = look_at(teacher if recipe == "slow teacher" else encoder, brightness)
    return {"loss_first": history[0]["loss"], "loss_last": history[-1]["loss"], "spread": spread, "accuracy": accuracy,
            "history": history, "encoder": encoder}


def losses_of(recipe, encoder, predictor, teacher, frame_1, frame_2):
    '''The prediction error, and the extra term that protects (0 for now).'''
    representation = encoder(frame_1)
    guess = predictor(representation)
    if recipe == "pixels":
        return F.mse_loss(guess, frame_2), 0.0
    if recipe == "nothing":
        target = encoder(frame_2)
        return F.mse_loss(guess, target), 0.0
    raise ValueError(recipe)


unprotected = train("nothing", watch=True)
for epoch in [0, 1, 4, 9, 19, EPOCHS - 1]:
    row = unprotected["history"][epoch]
    print(f"epoch {epoch + 1:3d}   loss {row['loss']:.5f}   spread {row['spread']:.3f}   probe {row['accuracy']:.1%}")
""")

md(r"""
**The loss fell {{collapse.loss_drop|,.0f}} times lower, and the encoder learned very little:** the probe reads
{{collapse.none_accuracy|.0%}} of the digits, not far from the {{world.untrained_accuracy|.0%}} of the untrained network. The small spread that is left
still carries a trace of the digit, no more.

Look at the middle column. The 16 numbers hardly change from picture to picture any more. The network found the cheap way: if every
picture gets nearly the same representation, the second one is easy to predict from the first.

*Why is the loss not exactly 0?* It would be with a perfectly constant encoder. Gradient descent only gets close: the closer the
numbers are to each other, the smaller the gradient that pushes them together.

Let us look at the representations themselves, squeezed to two directions with PCA.
""")

code(r"""
def two_directions(encoder):
    '''PCA: the two directions in which the 16 numbers vary most.'''
    frames, _ = two_frames(test_digits, 1.0, torch.Generator().manual_seed(1000))
    encoder.eval()
    with torch.no_grad():
        numbers = encoder(frames)
    centered = numbers - numbers.mean(dim=0)
    _, _, directions = torch.linalg.svd(centered, full_matrices=False)
    return (centered @ directions[:2].T).numpy()


torch.manual_seed(SEED)
views = {"before training": two_directions(small_network(128, SIZE)), "after, no protection": two_directions(unprotected["encoder"])}

figure = make_subplots(rows=1, cols=2, subplot_titles=list(views))
for column, points in enumerate(views.values(), start=1):
    dots = go.Scatter(x=points[:, 0], y=points[:, 1], mode="markers", showlegend=False,
                      marker=dict(color=test_labels.numpy(), colorscale="Turbo", size=5),
                      text=[f"digit {digit}" for digit in test_labels.tolist()], hoverinfo="text")
    figure.add_trace(dots, row=1, col=column)
limit = float(np.abs(views["before training"]).max()) * 1.1
figure.update_xaxes(range=[-limit, limit])
figure.update_yaxes(range=[-limit, limit])
figure.update_layout(width=900, height=420, margin=dict(l=10, r=10, t=40, b=10))
figure.show()
""")

md(r"""
Same scale on both sides. On the right, {{world.test_pictures}} pictures sit on nearly one point. That is a collapse.

---
## 4. Three protections

Now we write what L39 described. All of them keep the same prediction error and change one thing.

**a) Stop the gradient.** The target is a fixed number for this step: `encoder(frame_2).detach()`. The loss may move the guess towards
the target, but not the target towards the guess.

**b) A slow teacher.** The target comes from a copy of the encoder that follows slowly:
`teacher = 0.99 * teacher + 0.01 * encoder` after every step. (I-JEPA starts at 0.996; we train far fewer steps, so ours follows
faster.)

**c) Ask for spread.** An extra loss term, straight from the statistics part. It has two halves:

- every number should have a standard deviation of at least 1,
- two different numbers should not be correlated.
""")

code(r"""
def spread_term(numbers):
    '''0 when every number varies enough and none copies another. (VICReg, Bardes et al., 2021)'''
    covariance = torch.cov(numbers.T)                                # 16 x 16
    variances = torch.diag(covariance)

    # 1. a standard deviation below 1 costs
    too_flat = F.relu(1 - torch.sqrt(variances + 1e-4)).mean()

    # 2. everything off the diagonal costs
    off_diagonal = covariance - torch.diag(variances)
    copies = (off_diagonal ** 2).sum() / SIZE
    return too_flat + copies


def move_teacher(teacher, student, keep=0.99):
    with torch.no_grad():
        for slow, fast in zip(teacher.parameters(), student.parameters()):
            slow.mul_(keep).add_(fast, alpha=1 - keep)


# the three batches of the slide. (PyTorch divides by n - 1, the slide by n, so 1.15 here is 1 there.)
for name, batch in {"healthy": [[1, 1], [1, -1], [-1, 1], [-1, -1]],
                    "collapsed": [[0.1, 0.2]] * 4,
                    "copied": [[1, 1], [1, 1], [-1, -1], [-1, -1]]}.items():
    numbers = torch.tensor(batch, dtype=torch.float)
    covariance = torch.cov(numbers.T)
    print(f"{name:10s} spreads {numbers.std(dim=0).numpy().round(2)}   off the diagonal {covariance[0, 1]:.2f}")
""")

code(r"""
def losses_of(recipe, encoder, predictor, teacher, frame_1, frame_2):
    '''The prediction error, and the extra term that protects.'''
    representation = encoder(frame_1)
    guess = predictor(representation)

    if recipe == "pixels":                                   # not a JEPA: the target is the picture itself
        return F.mse_loss(guess, frame_2), 0.0

    if recipe == "nothing":
        target = encoder(frame_2)
        return F.mse_loss(guess, target), 0.0

    if recipe == "stop the gradient":
        target = encoder(frame_2).detach()
        return F.mse_loss(guess, target), 0.0

    if recipe == "slow teacher":
        with torch.no_grad():
            target = teacher(frame_2)
        return F.mse_loss(guess, target), 0.0

    if recipe == "ask for spread":
        target = encoder(frame_2)
        extra = (spread_term(representation) + spread_term(target)) / 2
        return F.mse_loss(guess, target), extra

    raise ValueError(recipe)


RECIPES = ["nothing", "stop the gradient", "slow teacher", "ask for spread"]
runs = {recipe: [train(recipe, seed=seed) for seed in SEEDS] for recipe in RECIPES}

print(f"{'protection':20s} {'last loss':>10s} {'spread':>8s}   probe, three seeds")
for recipe, results in runs.items():
    loss = np.mean([run["loss_last"] for run in results])
    spread = np.mean([run["spread"] for run in results])
    accuracies = "  ".join(f"{run['accuracy']:.1%}" for run in results)
    print(f"{recipe:20s} {loss:10.4f} {spread:8.2f}   {accuracies}")
""")

md(r"""
**The order by loss is not the order by quality.** The unprotected runs have the lowest loss of all and the worst probe, for every
seed. "Ask for spread" reads the digit in {{protect.ask_for_spread.mean|.0%}} of the pictures, with 16 numbers and without having seen a
single label, close to the {{world.raw_accuracy|.0%}} of all 128 pixels.

Two things to be honest about:

- **Stopping the gradient alone already prevents the collapse here** ({{protect.stop_the_gradient.mean|.0%}}). No slow teacher, no
  extra term. Chen and He found the same on ImageNet in 2020 (*SimSiam*). Why it works is still argued about.
- This is one tiny world with one set of settings. It shows *what* each protection does. It does **not** rank them for real pictures.

Now the training curves side by side.
""")

code(r"""
protected = train("ask for spread", watch=True)
curves = {"no protection": (unprotected, RED), "ask for spread": (protected, BLUE)}
epochs = list(range(1, EPOCHS + 1))

figure = make_subplots(rows=1, cols=3, subplot_titles=["prediction loss (log scale)", "spread", "probe accuracy"])
for name, (run, color) in curves.items():
    for column, key in enumerate(["loss", "spread", "accuracy"], start=1):
        values = [row[key] for row in run["history"]]
        line = go.Scatter(x=epochs, y=values, name=name, line=dict(color=color), showlegend=column == 1)
        figure.add_trace(line, row=1, col=column)
figure.update_yaxes(type="log", row=1, col=1)
figure.update_yaxes(tickformat=".0%", range=[0, 1], row=1, col=3)
figure.update_xaxes(title="epoch")
figure.update_layout(width=1000, height=360, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
figure.show()
""")

md(r"""
If you only had the left panel, which run would you keep?

---
## 5. Turn up the leaves

Now the second claim. We train two encoders of the same size on the same films. The target differs, and the JEPA also gets its protection, without which it
collapses. So we compare two complete recipes:

- **pixels**: predict the pixels of frame 2 from 16 numbers,
- **JEPA**: predict the representation of frame 2, with "ask for spread" as protection.

And we turn the brightness of the leaves from 0 to 2.

> **Predict first.** Which of the two suffers more from bright leaves? Think of PCA: which directions does it keep?
""")

code(r"""
BRIGHTNESS = [0.0, 0.5, 1.0, 2.0]
leaves = {}
for brightness in BRIGHTNESS:
    leaves[brightness] = {}
    for name, recipe in {"pixels": "pixels", "jepa": "ask for spread"}.items():
        if brightness == 1.0 and name == "jepa":
            results = runs["ask for spread"]                     # trained above
        else:
            results = [train(recipe, brightness, seed) for seed in SEEDS]
        leaves[brightness][name] = [run["accuracy"] for run in results]
    row = "   ".join(f"{name}: {np.mean(values):.1%}" for name, values in leaves[brightness].items())
    print(f"brightness {brightness}:   {row}")
""")

code(r"""
figure = go.Figure()
for name, label, color in [("jepa", "JEPA: predict the representation", RED), ("pixels", "predict the pixels", GREY)]:
    means = [np.mean(leaves[brightness][name]) for brightness in BRIGHTNESS]
    above = [max(leaves[brightness][name]) - mean for brightness, mean in zip(BRIGHTNESS, means)]
    below = [mean - min(leaves[brightness][name]) for brightness, mean in zip(BRIGHTNESS, means)]
    line = go.Scatter(x=BRIGHTNESS, y=means, name=label, mode="lines+markers", line=dict(color=color, width=3),
                      error_y=dict(type="data", array=above, arrayminus=below))
    figure.add_trace(line)
figure.update_layout(width=800, height=400, xaxis_title="brightness of the leaves", yaxis_title="probe: which digit?",
                     yaxis=dict(tickformat=".0%", range=[0, 1]), margin=dict(l=10, r=10, t=20, b=10))
figure.show()
""")

md(r"""
With no leaves the two are close ({{leaves.none.pixels|.0%}} and {{leaves.none.jepa|.0%}}). At brightness 2 the pixel model reads
**{{leaves.bright.pixels|.0%}}** of the digits, no more than guessing, and the JEPA **{{leaves.bright.jepa|.0%}}**.

Why? Each model has 16 numbers to spend.

- The **pixel** model gets the largest reward for whatever lowers the pixel error most: something *bright* that can be predicted at
  least a little. Half of every leaf can be predicted, and bright leaves are a large part of the error. So the numbers go to leaves.
- The **JEPA** is asked for 16 numbers of the *same* spread. Brightness buys nothing. The best numbers are those that can be
  predicted best, and the digit can be predicted perfectly.

> **Careful with the slogan "it ignores the noise".** A JEPA keeps what is *predictable*, not what is *important*. Here the digit was
> both. Homework 3 makes the leaves **just as** predictable as the digit. Then nothing in the loss prefers the digit any more.

---
## 6. Can the loss choose the best model?

You train twelve models. Normally you keep the one with the lowest loss. Let us do that with the twelve runs of part 4.
""")

code(r"""
table = [(recipe, run["loss_last"], run["accuracy"]) for recipe, results in runs.items() for run in results]
by_loss = sorted(table, key=lambda row: row[1])
by_probe = sorted(table, key=lambda row: -row[2])
print(f"lowest loss:  {by_loss[0][0]:20s} loss {by_loss[0][1]:.5f}   probe {by_loss[0][2]:.1%}")
print(f"best probe:   {by_probe[0][0]:20s} loss {by_probe[0][1]:.5f}   probe {by_probe[0][2]:.1%}")

figure = go.Figure()
for recipe, color in zip(RECIPES, [RED, GREY, ORANGE, BLUE]):
    points = [row for row in table if row[0] == recipe]
    dots = go.Scatter(x=[row[1] for row in points], y=[row[2] for row in points], name=recipe, mode="markers",
                      marker=dict(color=color, size=12))
    figure.add_trace(dots)
figure.update_layout(width=800, height=400, xaxis=dict(title="last prediction loss (log scale)", type="log"),
                     yaxis=dict(title="probe: which digit?", tickformat=".0%", range=[0, 1]), margin=dict(l=10, r=10, t=20, b=10))
figure.show()
""")

md(r"""
The lowest loss picks a collapsed model. **To choose a model you need labels for a probe, or a loss that can't be cheated.** The
second is what LeJEPA (2025) is after, and L51 looks at it.

---
## 7. What separates this from I-JEPA

| | Here | I-JEPA (Assran et al., 2023) |
|---|---|---|
| input | 128 pixels, two frames | a 224 × 224 photo cut into patches |
| what is predicted | the next frame | hidden blocks of the same photo |
| encoder | a small MLP | a vision transformer |
| protection | three, to compare | slow teacher, starting at 0.996 |
| training | {{settings.epochs}} epochs, seconds | 300 epochs on 16 GPUs, under 72 hours |

---
## Homework

**1. Shrinking is not learning. 🧀** Take the encoder of `protected` and multiply its last layer (weights and bias) by 0.1. By how much
does the spread fall? What does the probe say? *Check:* the spread falls by a factor of 10 and the probe's accuracy does not change at
all. Why not? (Look at step 1 of `probe`.)

**2. How strong must the protection be? 🧀🧀** Multiply the extra term by 0, 0.01, 0.1, 1 and 10 and plot probe and spread. *Check:* with
0 you must get exactly the unprotected run back.

**3. Make the leaves the predictable part. 🧀🧀** Set `SWAY = 1.0`: the leaves don't change at all, and there are as many of them as
digit pixels. Predict first, then train the JEPA. *Check:* the probe falls from {{protect.ask_for_spread.mean|.0%}} to below 40% (ours: 29%), although the
spread stays at 1. What did the model keep, and was it wrong to do so? L51 shows the same failure on a real robot's films.

**4. A teacher that never moves. 🧀🧀** Set `keep=1.0` in `move_teacher`. The targets then come from a network with random weights. Does the
student collapse? Careful: with this recipe `run["accuracy"]` belongs to the **teacher**. Measure the student yourself with
`look_at(run["encoder"], 1.0)`. *Check:* the student's spread stays near 1, and it reads more digits than its teacher: ours 31% and 37%, the
teachers 14% and 18% (two seeds). How can a student learn something from a teacher that knows nothing?

**5. Half a collapse. 🧀🧀🧀** Remove the second half of `spread_term` (the copies). The spread stays at 1, so it looks healthy. Compute
the correlation matrix of the 16 numbers with `torch.corrcoef`. How many different numbers does the model really have? Count the
singular values of the centred numbers that are larger than 1% of the largest one.

**Next: L40.** We add actions. The predictor, which I-JEPA throws away after training, becomes the interesting part: a model of what
happens when you do something.
""")

code(r"""
def per_seed(results, key):
    return [run[key] for run in results]


record = {
    "settings": {"epochs": EPOCHS, "batch": BATCH, "size": SIZE, "sway": SWAY, "seeds": SEEDS, "brightness": BRIGHTNESS},
    "world": {
        "ratio": leaf_variance / digit_variance,
        "raw_accuracy": raw_accuracy,
        "untrained_accuracy": untrained_accuracy,
        "test_pictures": len(test_digits),
        "example_frames": example_frames,
    },
    "collapse": {
        "none": {key: [row[key] for row in unprotected["history"]] for key in ["loss", "spread", "accuracy"]},
        "spread": {key: [row[key] for row in protected["history"]] for key in ["loss", "spread", "accuracy"]},
        "loss_drop": unprotected["loss_first"] / unprotected["loss_last"],
        "none_accuracy": unprotected["accuracy"],
    },
    "protect": {
        recipe.replace(" ", "_"): {
            "mean": float(np.mean(per_seed(results, "accuracy"))),
            "accuracy": per_seed(results, "accuracy"),
            "spread": per_seed(results, "spread"),
            "loss_last": per_seed(results, "loss_last"),
        }
        for recipe, results in runs.items()
    },
    "leaves": {
        "table": {str(brightness): values for brightness, values in leaves.items()},
        "none": {name: float(np.mean(values)) for name, values in leaves[0.0].items()},
        "bright": {name: float(np.mean(values)) for name, values in leaves[2.0].items()},
    },
    "choice": {"lowest_loss": by_loss[0], "best_probe": by_probe[0]},
    "runtime": {"code_s": time.perf_counter() - notebook_start},
}
Path("results").mkdir(exist_ok=True)
Path("results/tiny_jepa.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
print(f"saved results/tiny_jepa.json after {record['runtime']['code_s']:.0f} s")
""")


# ================================================================ building
def check_claims(r):
    """The sentences of the text and of L39 that a rerun could make false. Each must hold in the saved run."""
    none, protect, table = r["collapse"]["none"], r["protect"], r["leaves"]["table"]
    others = [name for name in protect if name != "nothing"]
    claims = {
        "1: the leaves carry much more variance": r["world"]["ratio"] > 5,
        "2: 16 untrained numbers are far worse than the pixels": r["world"]["untrained_accuracy"] < r["world"]["raw_accuracy"] - 0.2,
        "3: the loss falls at least 100 times": r["collapse"]["loss_drop"] > 100,
        "3: the probe learns very little: it ends near the untrained network and stays below 40% all the way":
            r["collapse"]["none_accuracy"] < r["world"]["untrained_accuracy"] + 0.12 and max(none["accuracy"]) < 0.4,
        "3: the spread is nearly gone": none["spread"][-1] < 0.05,
        "4: unprotected has the lowest loss and the worst probe for every seed": all(
            max(protect["nothing"]["loss_last"]) < min(protect[name]["loss_last"]) and
            max(protect["nothing"]["accuracy"]) < min(protect[name]["accuracy"]) for name in others),
        "4: asking for spread comes close to the pixels": protect["ask_for_spread"]["mean"] > r["world"]["raw_accuracy"] - 0.08,
        "4: stopping the gradient alone prevents the collapse": min(protect["stop_the_gradient"]["accuracy"]) > 0.6,
        "5: without leaves the two are close": abs(r["leaves"]["none"]["pixels"] - r["leaves"]["none"]["jepa"]) < 0.08,
        "5: with bright leaves the JEPA reads far more, for every seed": min(table["2.0"]["jepa"]) > max(table["2.0"]["pixels"]) + 0.5,
        "5: with bright leaves the pixel model only guesses": max(table["2.0"]["pixels"]) < 0.15,
        "5: the pixel model gets worse with every step of brightness": all(
            sum(table[a]["pixels"]) > sum(table[b]["pixels"]) for a, b in (("0.0", "0.5"), ("0.5", "1.0"), ("1.0", "2.0"))),
        "6: the lowest loss picks a collapsed model": r["choice"]["lowest_loss"][0] == "nothing",
    }
    broken = [claim for claim, holds in claims.items() if not holds]
    if broken:
        raise SystemExit("the text no longer fits this run:\n  " + "\n  ".join(broken))
    log.info(f"{len(claims)} claims of the text hold in this run")


def fill(text, record):
    """{{a.b.c|.2f}} -> the number at record["a"]["b"]["c"], formatted. A missing number stops the build."""
    def number(match):
        value = record
        for key in match[1].split("."):
            value = value[int(key)] if isinstance(value, list) else value[key]
        return format(value, match[2] or "")
    return re.sub(r"\{\{([\w.]+)(?:\|([^}]*))?\}\}", number, text)


def seconds_of(cell):
    times = cell.metadata.get("execution", {})
    if "shell.execute_reply" not in times:
        return 0.0
    begin, end = (datetime.fromisoformat(times[key]) for key in ("iopub.execute_input", "shell.execute_reply"))
    return (end - begin).total_seconds()


def without_time(source):
    return re.sub(r"\A# ~\d+ s\n", "", source)


def write_text(nb):
    """Fill the numbers into the markdown and the measured times into the slow cells, then save."""
    record = json.loads(RESULTS.read_text(encoding="utf-8"))
    record["runtime"]["total_s"] = sum(seconds_of(cell) for cell in nb.cells)
    RESULTS.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    for cell, template in zip(nb.cells, CELLS):
        if cell.cell_type == "markdown":
            cell.source = fill(template.source, record)
        elif seconds_of(cell) > SLOW:
            cell.source = f"# ~{seconds_of(cell):.0f} s\n" + without_time(template.source)
            log.info(f"  {seconds_of(cell):5.1f} s  {template.source.splitlines()[0][:90]}")
    nbf.write(nb, OUT)
    check_claims(record)


def refresh_text():
    nb = nbf.read(OUT, as_version=4)
    if [c.cell_type for c in nb.cells] != [c.cell_type for c in CELLS] or any(
            without_time(a.source) != b.source for a, b in zip(nb.cells, CELLS) if a.cell_type == "code"):
        raise SystemExit("the code cells changed since the last run: rebuild and execute instead")
    write_text(nb)
    log.info(f"text refreshed in {OUT}")


def execute():
    nb = nbf.v4.new_notebook(cells=[nbf.from_dict(dict(cell)) for cell in CELLS])
    nb.metadata["kernelspec"] = KERNELSPEC
    nb.metadata["language_info"] = {"name": "python"}
    start = time.perf_counter()
    try:
        NotebookClient(nb, timeout=1800, kernel_name="ma", startup_timeout=300, resources={"metadata": {"path": str(CH)}}).execute()
    except CellExecutionError:
        nbf.write(nb, OUT)
        log.error(f"a cell failed after {time.perf_counter() - start:.0f} s; partial notebook in {OUT}")
        raise
    nb.metadata["kernelspec"] = KERNELSPEC
    nbf.write(nb, OUT)
    log.info(f"executed in {time.perf_counter() - start:.0f} s, {len(CELLS)} cells")
    write_text(nb)


def export_html():
    """notebook_to_html.py leaves out Plotly's notebook format without an error, so it gets a copy in which every chart is plain HTML."""
    nb = nbf.read(OUT, as_version=4)
    charts = 0
    for output in [o for cell in nb.cells for o in cell.get("outputs", [])]:
        if PLOTLY not in output.get("data", {}):
            continue
        chart = output["data"].pop(PLOTLY)
        figure = go.Figure(data=chart["data"], layout=chart["layout"])
        output["data"]["text/html"] = figure.to_html(full_html=False, include_plotlyjs=charts == 0)
        charts += 1
    with tempfile.TemporaryDirectory() as folder:
        twin = Path(folder) / OUT.name
        nbf.write(nb, twin)
        subprocess.run([sys.executable, str(REPO_ROOT / "non_essential" / "notebook_to_html.py"), str(twin)], check=True, cwd=REPO_ROOT)
        page = twin.with_suffix(".html").read_text(encoding="utf-8")
    drawn = page.count("Plotly.newPlot(")
    if drawn < charts:
        raise SystemExit(f"{charts} charts in the notebook, {drawn} in the page")
    OUT.with_suffix(".html").write_text(page, encoding="utf-8")
    log.info(f"wrote {OUT.with_suffix('.html')} with {charts} charts, {len(page) / 1e6:.1f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown-only", action="store_true", help="refresh the text, keep the outputs, run nothing")
    args = parser.parse_args()
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(REPO_ROOT / "logs" / "build_tiny_jepa_nb.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    if args.markdown_only:
        refresh_text()
    else:
        execute()
    export_html()


if __name__ == "__main__":
    main()
