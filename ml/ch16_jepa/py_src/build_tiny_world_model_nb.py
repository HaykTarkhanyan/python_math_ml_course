"""Assemble and execute ml/ch16_jepa/xx_tiny_world_model_solution.ipynb: the practical after L40, a small latent world model
learned from pictures of a table with a pusher and a block, and a planner that uses it (no download, no GPU).

The notebook is executed in the `ma` kernel. Its last code cell writes results/tiny_world_model.json, and the numbers in the
text are filled in from that file: "{{path.to.value|.2f}}" in a markdown cell becomes the number of the saved run. The
sentences around the numbers are checked by check_claims below: if a rerun no longer supports one of them, the build stops.
The slides of L40 read the same file (py_src/twm_figs.py). The machinery is that of
llms/13_pretraining/py_src/build_tiny_gpt_nb.py.

Run with the project venv (2 to 6 min on one CPU core, depending on what else is running; no key, no GPU):
    ./ma/.venv/Scripts/python.exe ml/ch16_jepa/py_src/build_tiny_world_model_nb.py
    ... build_tiny_world_model_nb.py --markdown-only     # text changes: keeps the outputs, runs nothing
The reference numbers of the homework come from py_src/twm_homework.py, which runs the cells of this notebook with changes.

What was tried before the settings were fixed (30 December 2026, mostly one training each, on training seeds and practice tables other
than those of the notebook, 40 to 60 tables, so differences below 15 points mean nothing):
- grey photos of 16, 24 or 32 pixels, vectors of 8 or 16 numbers, 1,000 or 3,000 tables, two loss terms: always R2 of about 0.62 for the pusher
  and 0.82 for the block, which is what the centre of brightness alone gives; 0 to 5% of the push tables solved;
- colour photos, two loss terms: the block at 0.98, the pusher between 0.04 and 0.86 for vectors of 4 to 64 numbers, weights of the spread term
  from 1 to 25, or SIGReg; at most 5% solved after 600 steps, 15% after 1,500;
- plus the question about the action (weight 1): the pusher at 0.99, the block at 0.95 to 0.98 for 8 and 32 numbers; 40 to 73% solved after 1,500 steps;
- a player that is curious 80% of the time was not better than 50%; 3,000 steps gave 77% against 70% for 1,500;
- planner: a new photo every 2 moves, plans of 4 to 16 moves, 0, 0.3 or 1 for the way; the end alone was clearly worse;
- a small CNN as encoder took 7 times as long per step as the MLP on this laptop; two threads were slower than one.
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
import numpy as np
import plotly.graph_objects as go
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

HERE = Path(__file__).resolve()
CH = HERE.parents[1]
REPO_ROOT = HERE.parents[3]
OUT = CH / "xx_tiny_world_model_solution.ipynb"
RESULTS = CH / "results" / "tiny_world_model.json"
KERNELSPEC = {"name": "python3", "display_name": "Python 3", "language": "python"}
PLOTLY = "application/vnd.plotly.v1+json"
SLOW = 2.0                               # a cell slower than this gets a "# ~N s" line
CELLS = []
log = logging.getLogger("build_tiny_world_model_nb")


def md(src):
    CELLS.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    CELLS.append(nbf.v4.new_code_cell(src.strip("\n")))


# ================================================================ 0. what we build
md(r"""
# A tiny world model: learn a small world from pixels, then plan in it

*The practical for L40. Slides: `L40_jepa_world_models.pdf`. The loss comes from L39 and its practical,
`xx_tiny_jepa_collapse_solution.ipynb`.*

L40 showed a robot that watches, imagines and then acts. Today we build the whole thing on a laptop: a table with one block, a
model that learns this table **from pictures only**, and a planner that pushes the block to where a goal picture shows it.

1. **The world**: a pusher, a block, a camera.
2. **Playing without a goal.** How often does anything happen?
3. **The model**: encoder, predictor, loss. The first try forgets half of the world.
4. **Does it know where things are?** The probe.
5. **Imagine**: let it run in its own head, and watch it drift.
6. **Plan**: search for actions in the imagination.
7. **Break it**: look too rarely, plan too short, show the wrong picture.
8. **What separates this from LeWorldModel**, and from a robot.
9. **Homework.**

The colours are those of the slides: **blue** is real, **red** is imagined, **orange** is an action, **green** is the goal.

> **Running it.** No key, no GPU, no download. The saved run took {{runtime.total_s|.0f}} seconds on the instructor's laptop, {{runtime.training_s|.0f}} of
> them training. Other runs took between 2 and 6 minutes, depending on what else the laptop had to do. Cells slower than 2 seconds say so in their first
> line. The numbers in the text come from the saved run you are reading. On another computer the last digits can change.
""")

code(r"""
import json
import math
import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn as nn
import torch.nn.functional as F
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 509
torch.set_num_threads(1)      # networks this small are not faster on more cores

RED, BLUE, ORANGE, GREEN, GREY = "#D90012", "#0033A0", "#F2A800", "#1A7F37", "#9AA0A6"
notebook_start = time.perf_counter()
training_seconds = 0.0        # every training below adds its time here
print("torch", torch.__version__)
""")

# ================================================================ 1. the world
md(r"""
---
## 1. The world

A square table, seen from above. Its side is 1. On it are two discs:

- the **pusher** (radius 0.07). It is ours: one **action** moves it by up to 0.1 in x and up to 0.1 in y.
- the **block** (radius 0.12). It has no motor. It moves only when the pusher pushes it.

The rule is short: *two discs can't overlap, and the block gives way.* At the edge of the table the block can't give way any more, so
there the pusher has to stop.

The functions below work on **many tables at once**, one row per table. We will need that: a planner tries hundreds of futures.
""")

code(r"""
PUSHER, BLOCK = 0.07, 0.12        # the two radii
MAX_MOVE = 0.10                   # the longest move in x and in y
SMALL_STEPS = 4                   # a move is made in 4 small steps, so that the pusher can't jump over the block


def give_way(mover, other):
    '''Two discs can't overlap. How far does `other` have to move? (0 when they don't touch)'''
    gap = other - mover
    distance = np.sqrt((gap ** 2).sum(axis=1, keepdims=True))
    overlap = np.maximum(PUSHER + BLOCK - distance, 0)
    return overlap * gap / np.maximum(distance, 1e-6)


def world_step(pusher, block, action):
    '''One move on every table. All three arrays have one row (x, y) per table.'''
    for _ in range(SMALL_STEPS):
        # 1. the pusher moves, but stays on the table
        pusher = np.clip(pusher + action / SMALL_STEPS, PUSHER, 1 - PUSHER)

        # 2. a block in its way gives way, but stays on the table too
        block = np.clip(block + give_way(pusher, block), BLOCK, 1 - BLOCK)

        # 3. a block at the edge could not give way far enough: then the pusher has to
        pusher = np.clip(pusher + give_way(block, pusher), PUSHER, 1 - PUSHER)
    return pusher, block


def random_tables(n, rng):
    '''Pusher and block at random places.'''
    pusher = rng.uniform(PUSHER, 1 - PUSHER, (n, 2)).astype(np.float32)
    block = rng.uniform(BLOCK, 1 - BLOCK, (n, 2)).astype(np.float32)
    return world_step(pusher, block, np.zeros((n, 2), np.float32))        # a step without a move separates discs that overlap


# by hand: the pusher stands left of the block and moves 0.1 to the right
pusher, block = np.array([[0.30, 0.50]]), np.array([[0.52, 0.50]])
print("they touch when the centres are", PUSHER + BLOCK, "apart; now they are", round(block[0, 0] - pusher[0, 0], 2), "apart")
pusher, block = world_step(pusher, block, np.array([[0.10, 0.00]]))
print("pusher x:", pusher[0, 0].round(3), "  block x:", block[0, 0].round(3), "  it was pushed by", (block[0, 0] - 0.52).round(3))
""")

md(r"""
Check the last line by hand: the pusher has 0.03 of free way. Of its move of 0.10 the last 0.07 push the block.

**The camera.** The complete state of a table is 4 numbers: x and y of both discs. **The model never gets them.** It gets a photo with
24 × 24 pixels in three colours. We use the 4 numbers to draw the photos, and later, as a referee, to check the model.
""")

code(r"""
SIZE = 24                                               # pixels per side
TABLE_COLOUR = np.array([0.07, 0.08, 0.12], np.float32)
PUSHER_COLOUR = np.array([1.00, 0.72, 0.10], np.float32)
BLOCK_COLOUR = np.array([0.25, 0.50, 1.00], np.float32)
pixel = (np.arange(SIZE, dtype=np.float32) + 0.5) / SIZE     # where the middle of each pixel is on the table


def disc(centre, radius):
    '''1 inside the disc, 0 outside, something in between on its edge. (tables, SIZE, SIZE, 1)'''
    dx = pixel[None, None, :] - centre[:, 0, None, None]
    dy = pixel[None, :, None] - centre[:, 1, None, None]
    distance = np.sqrt(dx ** 2 + dy ** 2)
    return np.clip((radius - distance) * SIZE + 0.5, 0, 1)[..., None]


def photo(pusher, block, block_colour=BLOCK_COLOUR):
    '''One photo per table, as bytes from 0 to 255: (tables, SIZE, SIZE, 3).'''
    pusher, block = pusher.astype(np.float32), block.astype(np.float32)
    picture = np.ones((len(pusher), SIZE, SIZE, 1), np.float32) * TABLE_COLOUR
    for where, colour in [(disc(block, BLOCK), block_colour), (disc(pusher, PUSHER), PUSHER_COLOUR)]:
        picture = picture * (1 - where) + colour * where
    return (255 * picture).round().astype(np.uint8)


def show_strip(pictures, titles, rows=1, height=230, title=None):
    '''Photos side by side.'''
    columns = len(pictures) // rows
    figure = make_subplots(rows=rows, cols=columns, subplot_titles=titles, horizontal_spacing=0.01, vertical_spacing=0.1)
    for i, picture in enumerate(pictures):
        figure.add_trace(go.Image(z=picture, hoverinfo="skip"), row=i // columns + 1, col=i % columns + 1)
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.update_layout(width=150 * columns + 40, height=height, margin=dict(l=10, r=10, t=60 if title else 30, b=10), title=title)
    figure.show()


print(f"a photo has {SIZE} x {SIZE} x 3 = {SIZE * SIZE * 3:,} numbers, the true state has 4")
""")

md(r"""
**A short film.** We choose the actions ourselves: go right, then up. Press play. The orange disc is the pusher.
""")

code(r"""
def carry_out(pusher, block, actions):
    '''Carry out actions (tables, moves, 2). Returns all positions: (tables, moves + 1, 4), as pusher x, y, block x, y.'''
    positions = [np.hstack([pusher, block])]
    for move in range(actions.shape[1]):
        pusher, block = world_step(pusher, block, actions[:, move])
        positions.append(np.hstack([pusher, block]))
    return np.stack(positions, axis=1)


def photos_of(positions):
    '''Photos for an array whose last axis is (pusher x, y, block x, y).'''
    parts = np.array_split(positions.reshape(-1, 4), positions.size // 8000 + 1)          # in parts, to save RAM
    return np.concatenate([photo(part[:, :2], part[:, 2:]) for part in parts]).reshape(*positions.shape[:-1], SIZE, SIZE, 3)


def show_film(pictures, title, circle=None, milliseconds=250):
    '''A film with a play button. circle: the goal of the block, drawn in green.'''
    figure = go.Figure(go.Image(z=pictures[0], hoverinfo="skip"))
    figure.frames = [go.Frame(data=[go.Image(z=picture)], name=str(i)) for i, picture in enumerate(pictures)]
    speed = dict(frame=dict(duration=milliseconds, redraw=True), transition=dict(duration=0))
    play = dict(label="play", method="animate", args=[None, dict(**speed, fromcurrent=True)])
    slider = dict(steps=[dict(label=frame.name, method="animate", args=[[frame.name], dict(**speed, mode="immediate")])
                         for frame in figure.frames],
                  currentvalue=dict(prefix="move "), len=0.8, x=0.2)
    figure.update_layout(title=title, width=430, height=520, margin=dict(l=10, r=10, t=50, b=10), sliders=[slider],
                         updatemenus=[dict(type="buttons", buttons=[play], x=0.12, y=-0.04)])
    if circle is not None:
        x, y, radius = circle[0] * SIZE - 0.5, circle[1] * SIZE - 0.5, BLOCK * SIZE
        figure.add_shape(type="circle", x0=x - radius, x1=x + radius, y0=y - radius, y1=y + radius, line=dict(color="#39D353", width=4))
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.show()


moves = [[0.08, 0.0]] * 7 + [[0.0, 0.1]] * 2 + [[0.1, 0.0]] * 2 + [[0.0, -0.1]] * 6         # y grows downwards, as in every picture file
film = carry_out(np.array([[0.12, 0.55]]), np.array([[0.45, 0.50]]), np.array([moves]))[0]
show_film(photos_of(film), "17 moves chosen by hand")
""")

md(r"""
Look at the first pushes: the pusher hits the block a little below its middle, so the block slides **up and away**. Pushing a round thing with a
round thing is not easy. You have to stand behind it, exactly.

---
## 2. Playing without a goal

The model learns from (photo, action, next photo). Nobody tells it a goal, nobody gives points. In LeWorldModel's paper it is called a
*reward-free* setting. So who chooses the actions? The simplest player rolls dice.

> **Predict before you run.** The player makes a new random move at every step. In what share of the steps does the block move?
""")

code(r"""
def play(n_tables, n_moves, curiosity, lasting=0.7, seed=SEED):
    '''Play without a goal. curiosity: the share of the time in which the player walks towards the block.'''
    rng = np.random.default_rng(seed)
    pusher, block = random_tables(n_tables, rng)
    stroll = rng.uniform(-MAX_MOVE, MAX_MOVE, (n_tables, 2))
    curious = rng.random(n_tables) < curiosity
    positions, actions = [np.hstack([pusher, block])], []
    for _ in range(n_moves):
        # 1. now and then the player changes the direction of the stroll, and the mood
        change = rng.random(n_tables) > lasting
        stroll[change] = rng.uniform(-MAX_MOVE, MAX_MOVE, (change.sum(), 2))
        change = rng.random(n_tables) < 0.2
        curious[change] = rng.random(change.sum()) < curiosity

        # 2. a curious player walks towards the block, with a shaky hand
        towards = block - pusher
        towards = MAX_MOVE * towards / np.linalg.norm(towards, axis=1, keepdims=True) + rng.normal(0, 0.04, (n_tables, 2))
        action = np.where(curious[:, None], np.clip(towards, -MAX_MOVE, MAX_MOVE), stroll)

        # 3. do it, and write down where everything is
        actions.append(action.astype(np.float32))
        pusher, block = world_step(pusher, block, actions[-1])
        positions.append(np.hstack([pusher, block]))
    return np.stack(positions, axis=1), np.stack(actions, axis=1)


def share_of_pushes(positions):
    '''In what share of the moves did the block move?'''
    way_of_block = np.linalg.norm(np.diff(positions[:, :, 2:], axis=1), axis=2)
    return float((way_of_block > 1e-6).mean())


players = {
    "new dice at every step": share_of_pushes(play(1000, 20, curiosity=0.0, lasting=0.0)[0]),
    "strolling: a direction lasts a few steps": share_of_pushes(play(1000, 20, curiosity=0.0)[0]),
    "strolling, half of the time curious": share_of_pushes(play(1000, 20, curiosity=0.5)[0]),
}
figure = go.Figure(go.Bar(x=list(players.values()), y=list(players), orientation="h", marker_color=[GREY, GREY, BLUE],
                          text=[f"  {share:.0%}" for share in players.values()], textposition="outside", cliponaxis=False))
figure.update_layout(title="In what share of the moves does the block move?", width=820, height=260, template="plotly_white",
                     xaxis=dict(tickformat=".0%", range=[0, 0.5]), yaxis=dict(autorange="reversed"), margin=dict(l=10, r=40))
figure.show()
""")

md(r"""
**Only {{play.dice|.0%}}.** With pure dice the block would stand still nearly all the time, and a model that learns "the block never moves"
would almost always be right. Strolling helps a little.

So we let the player be **curious** half of the time: walk towards the block, with a shaky hand. That is still not a goal. Nobody
says where the block should go. It only makes the interesting thing happen often enough: {{play.curious|.0%}} of the moves.

This choice is part of every world model, only often in the small print. LeWorldModel (Maes et al., 2026) learned its pushing game PushT from
20,000 recordings of **experts** playing it. A model knows what its data showed.
""")

code(r"""
TABLES, MOVES = 2000, 20

positions, actions = play(TABLES, MOVES, curiosity=0.5)
pictures = photos_of(positions)                                               # (tables, moves + 1, 24, 24, 3)
test_positions, test_actions = play(500, MOVES, curiosity=0.5, seed=SEED + 1)     # other tables, never used in training
test_pictures = photos_of(test_positions)

print(f"{TABLES:,} tables x {MOVES} moves = {TABLES * MOVES:,} moves, {pictures.nbytes / 1e6:.0f} MB of photos")
print(f"at one move per second: {TABLES * MOVES / 3600:.0f} hours of play")
show_strip(pictures[0, ::3], [f"move {i}" for i in range(0, MOVES + 1, 3)], title="One of the 2,000 tables, every third photo")
""")

# ================================================================ 3. the model
md(r"""
---
## 3. The model

Two small networks, with the names of the slides:

- the **encoder**, `s = E(photo)`: a photo (1,728 numbers) becomes a **vector of 8 numbers**;
- the **predictor**, `next s = P(s, action)`: the vector and the action (2 numbers) become the next vector.

The predictor says only what **changes**, and we add that to the old vector: most of the table stays as it is.

LeWorldModel has the same two parts, a vision transformer and a transformer. Ours are MLPs, because the photos are tiny.
""")

code(r"""
NUMBERS = 8               # the length of a vector
empty_table = torch.tensor(TABLE_COLOUR).repeat(SIZE * SIZE)


def as_input(pictures):
    '''Bytes from 0 to 255 -> one row of 1,728 numbers per photo, minus the empty table.'''
    return torch.as_tensor(pictures).flatten(-3).float() / 255 - empty_table


def make_encoder():
    return nn.Sequential(
        nn.Linear(SIZE * SIZE * 3, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, NUMBERS),
    )


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.change = nn.Sequential(
            nn.Linear(NUMBERS + 2, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, NUMBERS),
        )

    def forward(self, vector, action):
        both = torch.cat([vector, action / MAX_MOVE], dim=-1)          # actions between -1 and 1
        return vector + self.change(both)


def count(network):
    return sum(p.numel() for p in network.parameters())


print(f"encoder: {count(make_encoder()):,} parameters, predictor: {count(Predictor()):,}")
""")

md(r"""
### 3.1 The loss, first try

**Term 1, the prediction error.** Encode three photos in a row. Start from the first vector, predict the second, then predict the third *from
the predicted second*. Compare both with the real vectors. The gradient flows everywhere: no teacher, no stop.

**Term 2, against the collapse.** On its own, term 1 has a cheap solution: make all vectors equal (L39). So we ask for **spread**, with the term
from the other practical: each of the 8 numbers has a standard deviation of at least 1 over the batch, and no two of them are
correlated (this second half counts a tenth here).

LeWorldModel uses another term for the same job, SIGReg: look at the vectors from many random directions, and each time they should look like a
bell curve.
""")

code(r"""
def spread_term(vectors):
    '''0 when every number varies enough and none copies another. (VICReg, Bardes et al., 2021)'''
    covariance = torch.cov(vectors.T)                                # 8 x 8
    variances = torch.diag(covariance)

    # 1. a standard deviation below 1 costs
    too_flat = F.relu(1 - torch.sqrt(variances + 1e-4)).mean()

    # 2. everything off the diagonal costs
    off_diagonal = covariance - torch.diag(variances)
    copies = (off_diagonal ** 2).sum() / NUMBERS
    return too_flat + 0.1 * copies
""")

md(r"""
**The training loop** cuts random windows out of the play: 3 photos and the 2 actions between them. There is one more argument,
`ask_for_the_action`. Leave it alone for a moment, we need it in 3.3.
""")

code(r"""
STEPS = 1500
BATCH = 96
WINDOW = 2              # predict 2 moves in a row


def random_windows():
    '''96 random pieces of play: photos (96, 3, 1728) and the actions between them (96, 2, 2).'''
    table = torch.randint(TABLES, (BATCH, 1))
    first = torch.randint(MOVES - WINDOW + 1, (BATCH, 1))
    moves = first + torch.arange(WINDOW + 1)
    return as_input(pictures[table, moves]), torch.as_tensor(actions[table, moves[:, :WINDOW]])


def train(ask_for_the_action, steps=STEPS, seed=SEED):
    global training_seconds
    start = time.perf_counter()
    torch.manual_seed(seed)
    encoder, predictor = make_encoder(), Predictor()
    action_reader = nn.Linear(NUMBERS, 2)                                     # only for 3.3
    parameters = [*encoder.parameters(), *predictor.parameters(), *action_reader.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=6e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=6e-3, total_steps=steps, pct_start=0.1)
    history = []

    for step in range(1, steps + 1):
        # 1. photos -> vectors
        photos, moves = random_windows()
        vectors = encoder(photos)                                             # (96, 3, 8)

        # 2. predict move by move; the second guess starts from the first guess
        guess, prediction_error = vectors[:, 0], 0.0
        for move in range(WINDOW):
            guess = predictor(guess, moves[:, move])
            prediction_error = prediction_error + F.mse_loss(guess, vectors[:, move + 1]) / WINDOW

        # 3. the protection
        loss = prediction_error + spread_term(vectors.flatten(0, 1))
        if ask_for_the_action:
            loss = loss + action_term(action_reader, vectors, moves)

        # 4. one step downhill
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        history.append(prediction_error.item())
        if step % 500 == 0:
            elapsed = time.perf_counter() - start
            print(f"step {step:,}/{steps:,}: prediction error {np.mean(history[-100:]):.4f}   "
                  f"{elapsed:.0f} s elapsed, ~{elapsed / step * (steps - step):.0f} s left")
    training_seconds += time.perf_counter() - start
    return {"encoder": encoder.eval(), "predictor": predictor.eval(), "history": history}


first_try = train(ask_for_the_action=False)
""")

md(r"""
The prediction error is **{{model.first_try.error|.3f}}**. The vectors have a variance of about 1, so the model is wrong by only about
{{model.first_try.error|.0%}} of what there is to know. That looks fine. Is it?

### 3.2 Ask it: where are the things?

The tool is the **probe** (L39): freeze the encoder, fit a **linear** regression from its 8 numbers to the 4 true positions, and measure R² on
tables that nobody has trained on. R² = 1: the vector knows it exactly. R² = 0: the probe does no better than always answering with the mean.

> **Predict before you run.** Which of the two does it know better: the pusher, which it hears about in every action, or the block, which mostly
> stands still?
""")

code(r"""
@torch.no_grad()
def encode(encoder, pictures):
    '''Photos of any shape (..., 24, 24, 3) -> vectors (..., 8), as numpy.'''
    flat = pictures.reshape(-1, SIZE, SIZE, 3)
    vectors = torch.cat([encoder(as_input(part)) for part in np.array_split(flat, len(flat) // 2000 + 1)])
    return vectors.numpy().reshape(*pictures.shape[:-3], -1)


def fit_probe(inputs, targets):
    '''Linear regression (a little ridge) on standardised inputs.'''
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(inputs.reshape(-1, inputs.shape[-1]), targets.reshape(-1, 4))


def ask(encoder):
    '''Fit the probe on 400 training tables, measure R2 on the 500 test tables.'''
    probe = fit_probe(encode(encoder, pictures[:400]), positions[:400])
    answers = probe.predict(encode(encoder, test_pictures).reshape(-1, NUMBERS))
    r2 = r2_score(test_positions.reshape(-1, 4), answers, multioutput="raw_values")
    return probe, {"pusher": float(r2[:2].mean()), "block": float(r2[2:].mean())}


first_probe, first_r2 = ask(first_try["encoder"])
print(f"first try, R2 on new tables:   pusher {first_r2['pusher']:.2f}   block {first_r2['block']:.2f}")
""")

md(r"""
**It knows the block and has half forgotten the pusher**, the only thing it can control. And no number in the training said so: the prediction
error was small, the spread was fine.

Our explanation: the loss asks for vectors that are **easy to predict** and not all equal. The block is the easy part, it mostly stands
still. The pusher moves all the time, and only somebody who understands the actions can predict it. At the beginning the predictor doesn't.
So the 8 numbers fill up early with things about the block: its x, its y, and curved functions of them, which are not correlated with x and y and please term 2.
The spread term can't tell "8 facts about the table" from "8 facts about the block".

This is a known weakness. *Joint embedding predictive architectures focus on slow features* is the title of a paper by Sobal et al. (2022, with LeCun). Zhang et al. describe
it in H-JEPA (2026): the encoder can keep what is "predictable over the horizon" and discard "the moving agent, which is only predictable with actions".

> **A trap from the preparation of this notebook.** Our first camera was grey. The probe said {{preparation.grey.pusher|.2f}} for the pusher and {{preparation.grey.block|.2f}} for the block. Then we asked how well one can guess both
> positions from a **single point**, the centre of brightness of the whole photo. The answer: {{preparation.grey.centre_pusher|.2f}} and {{preparation.grey.centre_block|.2f}}. As far as the probe can see, the encoder had learned that one point and nothing else. Two discs, one centre, a small loss.
> With colours a network can tell the two apart more easily.

### 3.3 One more question in the loss

Their remedy is one more question: **here are two vectors in a row. Which action was between them?** If the vector has forgotten the pusher, nobody can
answer. The term is called *inverse dynamics*. PLDM and H-JEPA use it, LeWorldModel gets along without it, with a vector of 192 numbers and far more data.

Ours is as small as possible: one linear layer that reads the action off the **difference** of the two vectors.
""")

code(r"""
def action_term(action_reader, vectors, moves):
    '''Read the action off the difference between two vectors in a row.'''
    differences = vectors[:, 1:] - vectors[:, :-1]                       # (96, 2, 8)
    return F.mse_loss(action_reader(differences), moves / MAX_MOVE)


model = train(ask_for_the_action=True)
encoder, predictor = model["encoder"], model["predictor"]
probe, r2 = ask(encoder)
print(f"\nwith the question, R2 on new tables:   pusher {r2['pusher']:.2f}   block {r2['block']:.2f}")
""")

code(r"""
def smooth(values, width=50):
    return np.convolve(values, np.ones(width) / width, mode="valid")


figure = go.Figure()
for name, run, colour in [("two terms", first_try, GREY), ("two terms and the question", model, RED)]:
    figure.add_scatter(y=smooth(run["history"]), name=name, line=dict(color=colour, width=2))
figure.update_layout(
    title="Prediction error during training (average of 50 steps)",
    xaxis_title="step",
    yaxis=dict(title="prediction error", type="log"),
    legend=dict(x=0.99, y=0.98, xanchor="right"),
    width=820, height=380, template="plotly_white",
)
figure.show()
""")

md(r"""
The pusher's R² goes from {{probe.first_try.pusher|.2f}} to **{{probe.model.pusher|.3f}}**, and the block stays at {{probe.model.block|.2f}}. From here on we use this model.

Look at the two curves once more: the model that answers one question **more** has the **smaller** prediction error. So the pusher was never too hard to predict. The first model just never got there: its 8 numbers were taken.

---
## 4. Does it know where things are?

{{probe.model.pusher|.3f}} sounds good. But compared with what? Two honest rivals:

- the same probe on the **raw pixels**, all 1,728 of them;
- the same probe on an **untrained encoder**: random weights, also 8 numbers.
""")

code(r"""
# 1. the raw pixels (every second photo is enough for the fit)
pixel_probe = fit_probe(as_input(pictures[:400, ::2]).numpy(), positions[:400, ::2])
answers = pixel_probe.predict(as_input(test_pictures).flatten(0, 1).numpy())
raw = r2_score(test_positions.reshape(-1, 4), answers, multioutput="raw_values")

# 2. an untrained encoder
torch.manual_seed(SEED)
_, untrained_r2 = ask(make_encoder())

table = {
    "raw pixels, 1,728 numbers": {"pusher": float(raw[:2].mean()), "block": float(raw[2:].mean())},
    "untrained encoder, 8 numbers": untrained_r2,
    "two terms, 8 numbers": first_r2,
    "two terms and the question, 8 numbers": r2,
}
figure = go.Figure()
for thing, colour in [("pusher", ORANGE), ("block", BLUE)]:
    values = [row[thing] for row in table.values()]
    figure.add_bar(name=thing, y=list(table), x=values, orientation="h", marker_color=colour,
                   text=[f"{value:.2f}" for value in values], textposition="outside", cliponaxis=False)
figure.update_layout(
    title="R² of a linear probe on new tables",
    xaxis=dict(range=[0, 1.12]),
    yaxis=dict(autorange="reversed"),
    legend=dict(orientation="h", y=1.12, x=0.75),
    barmode="group", width=860, height=380, template="plotly_white",
)
figure.show()
""")

md(r"""
**The raw pixels win.** Of course: everything is in the photo, and because the two discs have different colours, each position is nearly a weighted sum of pixels. Our 8 numbers know almost as much
({{probe.model.pusher|.3f}} and {{probe.model.block|.2f}}), the 8 numbers of an untrained network much less.

So why not plan with pixels? A planner needs more than "the information is in there". It asks all the time: **is this future closer to the goal than that
one?** So let us measure how the **distance** to a goal picture behaves. We move the block away from its goal, step by step.
""")

code(r"""
rng = np.random.default_rng(SEED)
shifts = np.arange(0, 0.61, 0.05)
n = 300
# the goals are at the top left, so that there is room to the right; the pusher is at the bottom, out of the way
goal_block = np.stack([rng.uniform(BLOCK, 0.28, n), rng.uniform(BLOCK, 0.40, n)], axis=1)
some_pusher = np.stack([rng.uniform(PUSHER, 1 - PUSHER, n), rng.uniform(0.62, 1 - PUSHER, n)], axis=1)

distances = {"pixels": [], "vectors": []}
goal_photo = photo(some_pusher, goal_block)
for shift in shifts:
    shifted = photo(some_pusher, goal_block + [shift, 0])
    distances["pixels"].append(float(((as_input(shifted) - as_input(goal_photo)) ** 2).sum(dim=1).mean()))
    distances["vectors"].append(float(((encode(encoder, shifted) - encode(encoder, goal_photo)) ** 2).sum(axis=1).mean()))

figure = go.Figure()
for name, colour in [("pixels", GREY), ("vectors", RED)]:
    curve = np.array(distances[name]) / distances[name][-1]
    distances[name] = curve.tolist()
    figure.add_scatter(x=shifts, y=curve, name=f"squared distance between {name}", mode="lines+markers", line=dict(color=colour, width=2))
figure.add_vline(x=2 * BLOCK, line=dict(color=GREY, dash="dash", width=1),
                 annotation_text="from here on the two blocks don't overlap", annotation_position="bottom right")
figure.update_layout(
    title="How far is the photo from the goal photo? (1 = the value at a shift of 0.6)",
    xaxis_title="how far the block really is from its goal",
    yaxis_title="distance to the goal photo",
    legend=dict(x=0.99, y=0.2, xanchor="right"),
    width=860, height=400, template="plotly_white",
)
figure.show()
""")

md(r"""
**Pixels stop counting as soon as the two blocks no longer overlap.** After that "a bit too far" and "at the other end of the table" look equally wrong. A planner that is
lost there gets no hint. The distance between vectors goes on growing. That is what the encoder is for: not more information, but a **space in which distance means something**.

---
## 5. Imagine

Now we let the model run on its own. It gets **one** photo and a list of actions. It never looks again: each vector comes from the vector before.

The answers are vectors, and nobody can look at a vector. So we send each one through the probe, which turns it into positions. (The probe is our window.
The model doesn't use it.)
""")

code(r"""
@torch.no_grad()
def imagine(vectors, actions):
    '''Roll the model forward. vectors (n, 8) and actions (n, moves, 2) -> the imagined vectors (n, moves, 8).'''
    imagined = []
    for move in range(actions.shape[1]):
        vectors = predictor(vectors, actions[:, move])
        imagined.append(vectors)
    return torch.stack(imagined, dim=1)


def positions_from(vectors):
    '''Vectors -> positions, through the probe.'''
    vectors = np.asarray(vectors)
    return probe.predict(vectors.reshape(-1, NUMBERS)).reshape(*vectors.shape[:-1], 4)


test_vectors = encode(encoder, test_pictures)
imagined = positions_from(imagine(torch.tensor(test_vectors[:, 0]), torch.tensor(test_actions)))
real = test_positions[:, 1:]

way_of_block = np.linalg.norm(real[:, -1, 2:] - test_positions[:, 0, 2:], axis=1)
pushed = way_of_block > 0.1
print(f"in {pushed.sum()} of {len(pushed)} test tables the block ends up more than 0.1 from where it started: we look at these")

# one example, chosen by a rule and not by hand: among the tables where the block went far, the one with the median error
far = np.flatnonzero(way_of_block > 0.25)
error_at_the_end = np.linalg.norm(imagined[far, -1, 2:] - real[far, -1, 2:], axis=1)
example = int(far[np.argsort(error_at_the_end)[len(far) // 2]])
""")

code(r"""
def draw_way(figure, path, colour, name, column, dash=None):
    '''The way of one disc over the table, with a dot for every move.'''
    figure.add_scatter(x=path[:, 0], y=path[:, 1], mode="lines+markers", name=name, line=dict(color=colour, width=2, dash=dash),
                       marker=dict(size=[10] + [5] * (len(path) - 1)), row=1, col=column, showlegend=column == 1)


start = test_positions[example, :1]
figure = make_subplots(rows=1, cols=2, subplot_titles=["the pusher", "the block"], horizontal_spacing=0.06)
for column, axes in [(1, slice(0, 2)), (2, slice(2, 4))]:
    draw_way(figure, np.concatenate([start, real[example]])[:, axes], BLUE, "real", column)
    draw_way(figure, np.concatenate([start, imagined[example]])[:, axes], RED, "imagined from the first photo", column, dash="dot")
figure.update_xaxes(range=[0, 1], showgrid=False, mirror=True, showline=True)
figure.update_yaxes(range=[1, 0], showgrid=False, mirror=True, showline=True)
figure.update_layout(
    title="The same 20 actions, on the table and in the head (large dot: the start)",
    legend=dict(orientation="h", y=-0.08),
    width=900, height=480, template="plotly_white",
)
figure.show()
""")

md(r"""
At first the red way follows the blue one. Then they part, and they don't find each other again. This table was picked by a rule: it is the **median** of all tables where the block went far.

> **Predict before you run.** How does the error grow with the number of imagined moves? And for how many moves is "nothing moves" the better answer?
""")

code(r"""
def error(guess, truth, axes):
    '''Mean distance between guess and truth on the pushed tables, one number per move.'''
    return np.linalg.norm((guess - truth)[pushed][:, :, axes], axis=2).mean(axis=0)


# a rival that looks at every photo and predicts only one move ahead
one_ahead = predictor(torch.tensor(test_vectors[:, :-1]), torch.tensor(test_actions)).detach()
curves = {}
for thing, axes in [("pusher", slice(0, 2)), ("block", slice(2, 4))]:
    curves[thing] = {
        "imagined": error(imagined, real, axes).tolist(),
        "looks every time": error(positions_from(one_ahead), real, axes).tolist(),
        "nothing moves": error(np.repeat(test_positions[:, :1], MOVES, axis=1), real, axes).tolist(),
    }

# the window itself is not perfect: what does the probe make of a real photo?
reading_error = error(positions_from(test_vectors[:, 1:]), real, slice(2, 4)).mean()
print(f"even from a real photo the probe reads the block with an error of {reading_error:.3f}")

figure = make_subplots(rows=1, cols=2, subplot_titles=["the pusher", "the block"], shared_yaxes=True, horizontal_spacing=0.04)
styles = {
    "imagined": (RED, None, "imagined from one photo"),
    "looks every time": (BLUE, None, "looks at every photo, one move ahead"),
    "nothing moves": (GREY, "dash", "'nothing moves'"),
}
for column, thing in enumerate(curves, start=1):
    for name, (colour, dash, label) in styles.items():
        figure.add_scatter(
            x=list(range(1, MOVES + 1)), y=curves[thing][name], name=label, mode="lines+markers",
            line=dict(color=colour, dash=dash, width=2), marker=dict(size=4),
            showlegend=column == 1, row=1, col=column,
        )
figure.update_xaxes(title_text="moves ahead")
figure.update_yaxes(title_text="mean error (the table is 1 wide)", row=1, col=1)
figure.update_layout(
    title=f"Drift, {pushed.sum()} test tables",
    legend=dict(orientation="h", y=-0.2),
    width=940, height=420, template="plotly_white",
)
figure.show()
for thing in curves:
    print(f"{thing}: after 1, 5, 10, 20 moves", [round(curves[thing]["imagined"][m - 1], 3) for m in (1, 5, 10, 20)])
""")

md(r"""
**Errors feed themselves.** One move ahead from a real photo the block is off by about {{drift.block_one|.2f}}, whenever you ask (blue). Nearly all of that is our window: the probe
reads the block with an error of {{drift.reading_error|.2f}} even from a real photo. Imagined without looking, the error grows to {{drift.block_10|.2f}} after 10 moves and {{drift.block_20|.2f}} after 20. The block itself has a radius of 0.12.

**But it is far better than "nothing moves"** ({{drift.still_20|.2f}} after 20 moves), except at the very beginning: for the first {{drift.beaten_until|d}} moves the block has mostly not been touched
yet, and "nothing moves" is hard to beat.

So the head is good for a handful of moves. Is that enough to get something done?

---
## 6. Plan

You get a photo of the table now and a photo of the goal. Nothing else: no coordinates, no reward. The recipe is on the slides:

1. draw 100 random lists of 8 moves;
2. imagine each one;
3. measure how far the imagined vectors are from the vector of the goal photo;
4. keep the 10 best, the **elite**, and draw 100 new lists around them. 4 rounds.

This is the **cross-entropy method**. Then do the first 2 moves, take a new photo, and plan again.

**What does a plan cost?** The slide counts the distance at the end of the plan. We add 0.3 times the distance at every move on the way. With the end alone a
planner can **postpone**: a plan that waits and pushes later scores as well as one that starts now, and because we make a new plan every 2 moves, "later" may never come.
(While preparing this notebook: {{preparation.end_only|.0%}} of 60 practice tables solved with the end alone, {{preparation.with_way|.0%}} with the way.)
""")

code(r"""
CANDIDATES, ELITE, ROUNDS = 100, 10, 4
PLAN_AHEAD = 8                # moves in a plan
LOOK_EVERY = 2                # moves until the next photo
WAY = 0.3                     # what a move on the way counts, compared with the end


def total_cost(distances):
    '''distances (lists, moves) -> one cost per list of moves.'''
    return distances[:, -1] + WAY * distances[:, :-1].sum(axis=1)


def plan(cost_of, n_tables, n_moves, rng, first_guess=None, diary=None):
    '''The cross-entropy method, for many tables side by side. Returns one list of moves per table.'''
    mean = np.zeros((n_tables, n_moves, 2)) if first_guess is None else first_guess
    spread = np.full((n_tables, n_moves, 2), MAX_MOVE)
    for _ in range(ROUNDS):
        # 1. draw lists of moves around the mean; the mean itself takes part
        noise = rng.standard_normal((n_tables, CANDIDATES, n_moves, 2))
        lists = np.clip(mean[:, None] + spread[:, None] * noise, -MAX_MOVE, MAX_MOVE)
        lists[:, 0] = mean

        # 2. what does each one cost?
        cost = cost_of(lists)                                                  # (tables, candidates)

        # 3. the elite
        best = np.argsort(cost, axis=1)[:, :ELITE]
        elite = np.take_along_axis(lists, best[:, :, None, None], axis=1)
        if diary is not None:
            diary.append({"lists": lists, "best": best, "cost": cost})

        # 4. the next round is drawn around the elite
        mean = elite.mean(axis=1)
        spread = elite.std(axis=1) + 0.02 * MAX_MOVE                           # never quite 0
    return mean


def cost_in_the_head(photos_now, photos_of_goal):
    '''The judge that only sees photos: imagine every list, compare with the goal photo.'''
    now = torch.tensor(encode(encoder, photos_now))
    goal = torch.tensor(encode(encoder, photos_of_goal))

    def cost_of(lists):
        n_tables, n_lists, n_moves, _ = lists.shape
        # every table is copied once per list
        moves = torch.tensor(lists, dtype=torch.float32).flatten(0, 1)
        imagined = imagine(now.repeat_interleave(n_lists, dim=0), moves)
        distances = ((imagined - goal.repeat_interleave(n_lists, dim=0)[:, None]) ** 2).sum(dim=2)
        return total_cost(distances).reshape(n_tables, n_lists).numpy()

    return cost_of
""")

md(r"""
**The tasks.** An easy one and a hard one, 100 tables each:

- **reach:** the goal photo shows the pusher somewhere else. The block stays where it is.
- **push:** the goal photo shows the *block* somewhere else, 0.2 to 0.35 away, and the pusher behind it, as if it had just pushed it there.

**The referee** looks at the true positions. A table is solved when the right disc has been within **0.06** of its goal, half the radius of the block. There are 12 moves
for *reach* and 20 for *push*.
""")

code(r"""
CLOSE = 0.06


def on_the_table(places, radius):
    return ((places > radius) & (places < 1 - radius)).all(axis=1)


def push_tasks(n, rng):
    # 1. many random tables, and a random way for each block
    pusher, block = random_tables(20 * n, rng)
    angle = rng.uniform(0, 2 * np.pi, len(block))
    direction = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    goal_block = block + rng.uniform(0.2, 0.35, (len(block), 1)) * direction

    # 2. at the end the pusher stands behind the block
    behind = (PUSHER + BLOCK) * direction
    goal_pusher = goal_block - behind

    # 3. keep the tables where everything fits, also the place from which the pusher has to start
    fits = on_the_table(goal_block, BLOCK) & on_the_table(goal_pusher, PUSHER) & on_the_table(block - behind, PUSHER)
    rows = np.flatnonzero(fits)[:n]
    return {
        "pusher": pusher[rows], "block": block[rows],
        "goal_pusher": goal_pusher[rows], "goal_block": goal_block[rows],
        "what": "block", "moves": 20,
    }


def reach_tasks(n, rng):
    pusher, block = random_tables(20 * n, rng)
    goal_pusher = rng.uniform(PUSHER, 1 - PUSHER, pusher.shape)
    far_enough = np.linalg.norm(goal_pusher - pusher, axis=1) > 0.3
    free = np.linalg.norm(goal_pusher - block, axis=1) > PUSHER + BLOCK
    rows = np.flatnonzero(far_enough & free)[:n]
    return {
        "pusher": pusher[rows], "block": block[rows],
        "goal_pusher": goal_pusher[rows], "goal_block": block[rows],
        "what": "pusher", "moves": 12,
    }


def solve(task, planner, look_every=LOOK_EVERY, seed=SEED):
    '''Plan, move, look, plan again, on all tables at once. A solved table rests.'''
    rng = np.random.default_rng(seed)
    pusher, block = task["pusher"], task["block"]
    closest = np.full(len(pusher), np.inf)
    path = [np.hstack([pusher, block])]
    rest_of_plan = None
    while len(path) <= task["moves"]:
        lists = planner(pusher, block, task, rng, rest_of_plan)
        moves_left = task["moves"] + 1 - len(path)
        for move in range(min(look_every, lists.shape[1], moves_left)):
            action = np.where((closest <= CLOSE)[:, None], 0, lists[:, move])
            pusher, block = world_step(pusher, block, action)
            now, goal = (block, task["goal_block"]) if task["what"] == "block" else (pusher, task["goal_pusher"])
            closest = np.minimum(closest, np.linalg.norm(now - goal, axis=1))
            path.append(np.hstack([pusher, block]))
        # what is left of the plan is the first guess of the next one
        rest_of_plan = np.concatenate([lists[:, look_every:], np.zeros_like(lists[:, :look_every])], axis=1)
    return {"solved": closest <= CLOSE, "path": np.stack(path, axis=1)}


reach = reach_tasks(100, np.random.default_rng([SEED, 1]))
push = push_tasks(100, np.random.default_rng([SEED, 2]))
show_strip([photo(task[a][:1], task[b][:1])[0] for task in (reach, push) for a, b in [("pusher", "block"), ("goal_pusher", "goal_block")]],
           ["reach: now", "reach: goal photo", "push: now", "push: goal photo"], height=210)
""")

md(r"""
**The players.** Our model gets two rivals:

- **dice**: random moves. What does luck alone solve?
- **the same search with perfect imagination**: it plans in the *real* world of part 1 and knows the true positions. Whatever it can't solve is not the fault of our
  model but of the search: 100 lists of 8 moves, 4 rounds. It has **two** advantages over our model: a world that is always right, and a better ruler (true distances
  instead of distances between vectors).

An honest score needs an interval. We take the Wilson interval (L38), because 100 tables are not many.
""")

code(r"""
def dice(pusher, block, task, rng, rest_of_plan):
    return rng.uniform(-MAX_MOVE, MAX_MOVE, (len(pusher), LOOK_EVERY, 2))


def with_model(n_moves=PLAN_AHEAD, goal_photo=photo):
    '''Sees photos only. goal_photo: how the goal photo is taken (we will tamper with it in part 7).'''
    def planner(pusher, block, task, rng, rest_of_plan):
        cost_of = cost_in_the_head(photo(pusher, block), goal_photo(task["goal_pusher"], task["goal_block"]))
        return plan(cost_of, len(pusher), n_moves, rng, rest_of_plan)
    return planner


def with_perfect_imagination(n_moves=PLAN_AHEAD, pusher_counts=0.1):
    '''Plans in the real world. The place of the pusher counts little: that was the best of three settings on practice tables.'''
    def planner(pusher, block, task, rng, rest_of_plan):
        def cost_of(lists):
            n_tables, n_lists, n_moves, _ = lists.shape
            p, b, goal_p, goal_b = [np.repeat(x, n_lists, axis=0) for x in (pusher, block, task["goal_pusher"], task["goal_block"])]
            moves = lists.reshape(-1, n_moves, 2).astype(np.float32)
            distances = []
            for move in range(n_moves):
                p, b = world_step(p, b, moves[:, move])
                distances.append(((b - goal_b) ** 2).sum(axis=1) + pusher_counts * ((p - goal_p) ** 2).sum(axis=1))
            return total_cost(np.stack(distances, axis=1)).reshape(n_tables, n_lists)
        return plan(cost_of, len(pusher), n_moves, rng, rest_of_plan)
    return planner


def wilson(solved, z=1.96):
    '''Share of solved tables with its 95% interval.'''
    n, share = len(solved), float(np.mean(solved))
    centre = (share + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * math.sqrt(share * (1 - share) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return {"solved": int(np.sum(solved)), "n": n, "share": share, "low": max(centre - half, 0.0), "high": min(centre + half, 1.0)}


reach_runs = {"dice": solve(reach, dice), "our model": solve(reach, with_model())}
reach_scores = {name: wilson(run["solved"]) for name, run in reach_runs.items()}
for name, score in reach_scores.items():
    print(f"reach, {name:<10} {score['solved']:>3} of {score['n']}   95% interval {score['low']:.0%} to {score['high']:.0%}")
""")

md(r"""
**Reach works.** From photos alone, with a goal photo it has never seen, and without having been trained for this or any other task.

> **Predict before you run.** Now the block. The pusher often stands on the **wrong side**: it has to walk around the block first, and while it does, nothing gets
> better in the photo. How many of 100 will our model solve? And how many the perfect imagination?
""")

code(r"""
push_runs = {
    "dice": solve(push, dice),
    "our model": solve(push, with_model()),
    "perfect imagination": solve(push, with_perfect_imagination()),
}
push_scores = {name: wilson(run["solved"]) for name, run in push_runs.items()}


def error_bars(scores):
    '''The Wilson intervals, in the form Plotly wants.'''
    return dict(type="data", symmetric=False, thickness=1.2, width=4,
                array=[score["high"] - score["share"] for score in scores],
                arrayminus=[score["share"] - score["low"] for score in scores])


for name, score in push_scores.items():
    print(f"push, {name:<20} {score['solved']:>3} of {score['n']}   95% interval {score['low']:.0%} to {score['high']:.0%}")

figure = go.Figure()
for task_name, scores, pattern in [("reach", reach_scores, "/"), ("push", push_scores, "")]:
    colours = [{"dice": GREY, "our model": RED, "perfect imagination": BLUE}[name] for name in scores]
    figure.add_bar(
        name=task_name, x=list(scores), y=[score["share"] for score in scores.values()],
        marker=dict(color=colours, pattern_shape=pattern),
        error_y=error_bars(scores.values()),
        text=[f"{task_name} {score['share']:.0%}" for score in scores.values()], textposition="inside", insidetextanchor="start",
    )
figure.update_layout(
    title="Solved tables, with 95% intervals (striped: reach, full: push)",
    yaxis=dict(tickformat=".0%", range=[0, 1.08], title="solved"),
    width=820, height=420, template="plotly_white", barmode="group", showlegend=False,
)
figure.show()
""")

md(r"""
**{{success.push.model.share|.0%}} against {{success.push.dice.share|.0%}} for dice.** The model has never been told what pushing is. It learned a small world, and the search does the rest.

Without the extra question of part 3.3 the same planner solves only {{preparation.first_try.push.solved|d}} of these tables, and {{preparation.first_try.reach.solved|d}} of 100 at *reach*. A model that has half forgotten the pusher can't plan with it.
And one training is one roll of the dice: with two other seeds for the starting weights we got {{preparation.other_seeds.510.push.solved|d}} and {{preparation.other_seeds.511.push.solved|d}} of 100.

It is not perfect: it fails on {{success.push.model.failed|d}} of 100 tables. The perfect imagination fails on {{success.push.perfect.failed|d}}. So a good part of the failures belongs to the **search**: with 100 lists of 8 moves it doesn't always find the
way around the block. The rest has two possible owners that this comparison can't tell apart: the **imagination**, which sees a push that
doesn't happen like that, and the **ruler**, a distance between vectors.

### 6.1 Watch it narrow

Now one table where the pusher starts on the wrong side. We look at the very first plan: what do the 100 candidates look like in each round? Everything you see is imagined.
(Of all such tables that the model solves we take the one where the pusher starts about half a table away from the block: far enough to see the way.)
""")

code(r"""
# 1. the tables where the pusher starts on the goal's side of the block (angle below about 70 degrees) and that the model solves
to_goal = push["goal_block"] - push["block"]
to_pusher = push["pusher"] - push["block"]
way_to_pusher = np.linalg.norm(to_pusher, axis=1)
cosine = (to_goal * to_pusher).sum(axis=1) / np.linalg.norm(to_goal, axis=1) / way_to_pusher
rows = np.flatnonzero((cosine > 0.3) & push_runs["our model"]["solved"])

# 2. of these the one where the pusher starts about 0.5 away from the block
chosen = rows[np.argmin(np.abs(way_to_pusher[rows] - 0.5))]
one = {name: push[name][[chosen]] for name in ["pusher", "block", "goal_pusher", "goal_block"]}
print(f"{len(rows)} tables to choose from, we take table {chosen}")

# 3. the first plan, with a diary of the four rounds
diary = []
photo_now = photo(one["pusher"], one["block"])
cost_of = cost_in_the_head(photo_now, photo(one["goal_pusher"], one["goal_block"]))
first_plan = plan(cost_of, 1, PLAN_AHEAD, np.random.default_rng(SEED), diary=diary)

# 4. what the 100 candidates look like in the head
vector_now = torch.tensor(encode(encoder, photo_now))
for page in diary:
    moves = torch.tensor(page["lists"][0], dtype=torch.float32)
    page["ways"] = positions_from(imagine(vector_now.repeat(CANDIDATES, 1), moves))              # (100, 8, 4)
    page["elite"] = page["best"][0].tolist()
    page["mean_cost"] = float(page["cost"].mean())
print("average cost of the 100 candidates, round by round:", [round(page["mean_cost"], 1) for page in diary])
""")

code(r"""
def circle(centre, radius, colour, dash=None, fill=None):
    return dict(type="circle", x0=centre[0] - radius, x1=centre[0] + radius, y0=centre[1] - radius, y1=centre[1] + radius,
                line=dict(color=colour, width=2, dash=dash), fillcolor=fill, layer="below")


figure = make_subplots(rows=1, cols=4, subplot_titles=[f"round {i}" for i in range(1, ROUNDS + 1)], horizontal_spacing=0.015)
for column, page in enumerate(diary, start=1):
    here = dict(row=1, col=column)

    # 1. the ways of the pusher, the elite last, so that it lies on top
    for i in sorted(range(CANDIDATES), key=lambda i: i in page["elite"]):
        way = np.concatenate([one["pusher"], page["ways"][i, :, :2]])
        line = dict(color=RED, width=1.5) if i in page["elite"] else dict(color="rgba(120,120,120,0.25)", width=1)
        figure.add_scatter(x=way[:, 0], y=way[:, 1], mode="lines", line=line, hoverinfo="skip", showlegend=False, **here)

    # 2. the table
    figure.add_shape(circle(one["block"][0], BLOCK, BLUE, fill="rgba(0,51,160,0.15)"), **here)
    figure.add_shape(circle(one["pusher"][0], PUSHER, ORANGE, fill="rgba(242,168,0,0.5)"), **here)
    figure.add_shape(circle(one["goal_block"][0], BLOCK, GREEN, dash="dash"), **here)
figure.update_xaxes(range=[0, 1], showticklabels=False, showgrid=False, showline=True, mirror=True)
figure.update_yaxes(range=[1, 0], showticklabels=False, showgrid=False, showline=True, mirror=True)
figure.update_layout(
    title="100 imagined ways of the pusher (orange). Red: the elite. Blue: the block. Green: its goal",
    width=1080, height=340, template="plotly_white", margin=dict(l=10, r=10, b=10),
)
figure.show()
""")

md(r"""
Round 1 is noise. The elite of each round pulls the next one closer together, and a way that leads **around the block** appears by itself. Nobody programmed "go behind it first". Of 100
random ways a few happened to go there, and they scored a little better. The average cost falls from {{cem.rounds.0.mean_cost|.0f}} to {{cem.rounds.3.mean_cost|.0f}}.

### 6.2 In the head and on the table

The plan of the last round, 8 moves. Above: what the model imagines. Below: the same 8 moves on the real table, without looking again.

(The model can't draw. The upper row is our camera, pointed at the positions that the probe reads from the imagined vectors.)
""")

code(r"""
moves = torch.tensor(first_plan, dtype=torch.float32)
start = np.hstack([one["pusher"], one["block"]])
in_the_head = np.concatenate([start, positions_from(imagine(vector_now, moves))[0]])
on_the_real_table = carry_out(one["pusher"], one["block"], first_plan)[0]

shown = [0, 2, 4, 6, 8]
show_strip(
    [*photos_of(in_the_head)[shown], *photos_of(on_the_real_table)[shown]],
    [f"move {i}, imagined" for i in shown] + [f"move {i}, real" for i in shown],
    rows=2, height=370,
)
apart = {"pusher": float(np.linalg.norm(in_the_head[-1, :2] - on_the_real_table[-1, :2])),
         "block": float(np.linalg.norm(in_the_head[-1, 2:] - on_the_real_table[-1, 2:]))}
print(f"after 8 moves head and table are {apart['pusher']:.2f} apart for the pusher and {apart['block']:.2f} for the block")
""")

md(r"""
Two things to see:

- **The block moves in the head before anybody touches it.** Compare move 2 in both rows. That is the reading error of the probe and the drift of part 5, in one picture.
- **The plan isn't finished.** After 8 moves the pusher is still on its way around the block. It doesn't have to be finished: only the first 2 moves are carried out, then there is a new photo and a new plan.

Here is the whole job. The green circle is the goal:
""")

code(r"""
solved_path = push_runs["our model"]["path"][chosen]
way_to_go = np.linalg.norm(solved_path[:, 2:] - one["goal_block"], axis=1)
last = int(np.flatnonzero(way_to_go <= CLOSE)[0])
show_film(photos_of(solved_path[:last + 1]), f"A new plan every 2 moves: {last} moves", circle=one["goal_block"][0], milliseconds=350)
""")

# ================================================================ 7. break it
md(r"""
---
## 7. Break it

### 7.1 How far ahead, and how often to look?

L40 says that drift limits how far ahead you can plan. We test it with plans of 2, 4, 8, 12 and 20 moves. Two players, our model and the perfect imagination, and each of them plays in two ways:

- **with a new photo every 2 moves**, as above;
- **blind**: it carries out the whole plan before it looks again.

> **Predict before you run.** Four curves. Which of them falls at the end?
""")

code(r"""
LENGTHS = [2, 4, 8, 12, 20]
sweep = {"model": [], "model, blind": [], "perfect": [], "perfect, blind": []}
for n_moves in LENGTHS:
    for name, player in [("model", with_model(n_moves)), ("perfect", with_perfect_imagination(n_moves))]:
        sweep[name].append(wilson(solve(push, player)["solved"]))
        sweep[f"{name}, blind"].append(wilson(solve(push, player, look_every=n_moves)["solved"]))
    print(f"plans of {n_moves:>2} moves:  " + "   ".join(f"{name} {scores[-1]['share']:.0%}" for name, scores in sweep.items()))
""")

code(r"""
figure = go.Figure()
styles = {
    "perfect": (BLUE, None, "top right", "perfect imagination, looks every 2 moves"),
    "perfect, blind": (BLUE, "dot", "bottom right", "perfect imagination, blind"),
    "model": (RED, None, "top right", "our model, looks every 2 moves"),
    "model, blind": (RED, "dot", "bottom right", "our model, blind"),
}
for name, (colour, dash, where, label) in styles.items():
    figure.add_scatter(
        x=LENGTHS, y=[score["share"] for score in sweep[name]], name=label,
        mode="lines+markers+text", line=dict(color=colour, dash=dash, width=2),
        text=[f"{score['share']:.0%}" for score in sweep[name]], textposition=where, textfont=dict(color=colour),
        error_y=error_bars(sweep[name]),
    )
figure.update_layout(
    title="Push: solved tables by length of the plan (100 tables per point, 95% intervals)",
    xaxis=dict(title="moves in a plan", tickvals=LENGTHS, range=[1, 21.5]),
    yaxis=dict(title="solved", tickformat=".0%", range=[0, 1.08]),
    legend=dict(orientation="h", y=-0.18),
    width=900, height=500, template="plotly_white",
)
figure.show()
""")

md(r"""
**Too short is bad for everybody.** With 2 moves the perfect imagination solves only {{horizon.perfect.0.share|.0%}}. The way around the block costs more moves than the plan has, so every plan that starts it looks useless. This is the detour
problem of L40, and drift has nothing to do with it.

**Blind and long is bad, and not because of drift.** Our model falls from {{horizon.blind.2.share|.0%}} (8 moves, blind) to {{horizon.blind.4.share|.0%}} (20 moves, blind). It is tempting to say: of course, the imagination drifts. But look at the dotted **blue** curve. The perfect
imagination can't drift, and it falls too, from {{horizon.perfect_blind.2.share|.0%}} to {{horizon.perfect_blind.4.share|.0%}}. The reason is the search: 20 moves are 40 numbers, and 100 lists in 4 rounds don't find them in one go. Whoever looks every 2 moves searches
ten times, and each search continues where the last one stopped. Without the blue control we would have told you the wrong story.

**What our model costs us is the distance between red and blue:** the drift of its imagination and its less exact ruler, together. With 8 moves and a photo every 2 moves it is {{horizon.perfect.2.share|.0%}} against {{horizon.model.2.share|.0%}}, with 20 moves {{horizon.perfect.4.share|.0%}} against {{horizon.model.4.share|.0%}}. (At 8 moves the two intervals still overlap, at 20 they don't.) The perfect imagination turns longer plans into more solved tables. Our model
hardly does: the far end of its plan is made up. It doesn't crash, because only the first 2 moves are ever carried out. It just stops getting better.

### 7.2 A photo it can't read

The goal is a photo. So let us take worse photos. The task stays exactly the same, and so does the referee: only the block counts.

1. **The pusher is somewhere else** in the goal photo (in a corner), because whoever took the photo didn't care about it.
2. **No pusher at all**: somebody put the finished table in front of the camera and took the robot away.
3. **A red block**: same size, same place, but a colour that never appeared in training.

> **Predict before you run.** Order them from harmless to fatal.
""")

code(r"""
RED_BLOCK = np.array([0.90, 0.20, 0.20], np.float32)


def pusher_in_a_corner(goal_pusher, goal_block):
    # the corner that is farthest from the block
    corner = np.where(goal_block > 0.5, PUSHER, 1 - PUSHER)
    return photo(corner, goal_block)


def no_pusher(goal_pusher, goal_block):
    # a pusher far outside of the photo
    return photo(np.full_like(goal_pusher, -9.0), goal_block)


def red_block(goal_pusher, goal_block):
    return photo(goal_pusher, goal_block, block_colour=RED_BLOCK)


goal_photos = {"as in part 6": photo, "no pusher": no_pusher, "pusher in a corner": pusher_in_a_corner, "red block": red_block}
show_strip([take(push["goal_pusher"][:1], push["goal_block"][:1])[0] for take in goal_photos.values()], list(goal_photos), height=210)

photo_scores = {"as in part 6": push_scores["our model"]}
for name in list(goal_photos)[1:]:
    photo_scores[name] = wilson(solve(push, with_model(goal_photo=goal_photos[name]))["solved"])
for name, score in photo_scores.items():
    print(f"{name:<20} {score['solved']:>3} of {score['n']}   95% interval {score['low']:.0%} to {score['high']:.0%}")
""")

md(r"""
- **No pusher: {{photos.no_pusher.share|.0%}}** instead of {{photos.normal.share|.0%}}. The encoder has never seen a table without a pusher, so it invents a vector.
- **The pusher in a corner: {{photos.corner.share|.0%}}.** The photo is perfectly normal, and the model reads it perfectly well. That is the trouble. The goal photo also says where the **pusher** should be, and "I don't care" can't be photographed. So the
  planner walks to the corner, or it stops half way between two wishes. This is L40's "what a goal picture can't say", measured.
- **The red block: {{photos.red.share|.0%}}.** For you it is the same table. For an encoder that has only ever seen blue blocks it is not a block. No error message, no warning: the planner calmly works towards a goal that doesn't exist.

The referee's rule and the physics are the same in all four rows. Only the photo changed.
""")

# ================================================================ 8. LeWorldModel
md(r"""
---
## 8. What separates this from LeWorldModel, and from a robot?

| | our model | LeWorldModel (Maes et al., 2026), on PushT |
|---|---|---|
| parameters | {{model.parameters|,d}} | about 15 million |
| photo | 24 × 24 | 224 × 224 |
| vector | 8 numbers | 192 numbers |
| encoder, predictor | two MLPs | a vision transformer, a transformer |
| looks back at | 1 photo | 3 photos |
| the block | a disc, 2 numbers | a T that can turn, 3 numbers |
| data | {{data.moves|,d}} moves of a half-curious player | 20,000 recordings of experts, 196 steps on average: about 3.9 million steps |
| against the collapse | spread term, plus "which action was it?" | SIGReg |
| training | {{runtime.model_s|.0f}} seconds on one CPU core | a few hours on one GPU |
| search | 100 lists, 4 rounds, 8 moves | 300 lists, 30 rounds, 5 blocks of 5 steps |
| cost of a plan | the end, and 0.3 for the way | the end |
| looks again | after 2 moves | after the whole plan |
| solved | {{success.push.model.share|.0%}} of 100 tables | 96% of 50 tables, mean of three trainings |

Their numbers are from the paper. **Don't compare the last row**: another world, another tolerance, another goal distance. What is the same is the idea, line by line: encoder, predictor, a loss on vectors, a goal photo, the
cross-entropy method.

**And from a robot?**

- **One camera sees everything.** A real gripper hides the thing it holds.
- **The world waits.** Our table stands still while we plan. One plan for one table takes {{runtime.one_plan_ms|.0f}} milliseconds here. A falling cup doesn't wait.
- **Playing is free.** Our player pushed the block {{data.pushes|,d}} times and broke nothing.
- **Everything that can happen has happened in the data.** Part 7.2 shows what one new colour does.
- **The referee knows the truth.** On a real table somebody has to check whether the job is done.
""")

md(r"""
The numbers of this run go into a file. The slides of L40 draw their figures from it.
""")

code(r"""
# how long does one plan for one table take?
start = time.perf_counter()
for _ in range(20):
    plan(cost_in_the_head(photo_now, photo_now), 1, PLAN_AHEAD, np.random.default_rng(SEED))
one_plan_ms = (time.perf_counter() - start) / 20 * 1000

still = np.array(curves["block"]["nothing moves"])
better = np.array(curves["block"]["imagined"]) < still
world_example = carry_out(np.array([[0.30, 0.56]]), np.array([[0.52, 0.50]]), np.array([[[0.10, 0.0]]]))[0]


def rounded(values, digits=4):
    return np.asarray(values, dtype=float).round(digits).tolist()


record = {
    "about": "written by the last code cell of xx_tiny_world_model_solution.ipynb",
    "torch": torch.__version__,
    "seed": SEED,
    "world": {
        "pusher_radius": PUSHER,
        "block_radius": BLOCK,
        "max_move": MAX_MOVE,
        "example_positions": rounded(world_example),
        "example_action": [0.10, 0.0],
        "example_photos": photos_of(world_example).tolist(),
    },
    "play": {
        "dice": players["new dice at every step"],
        "stroll": players["strolling: a direction lasts a few steps"],
        "curious": share_of_pushes(positions),
    },
    "data": {"tables": TABLES, "moves": TABLES * MOVES, "pushes": int(round(share_of_pushes(positions) * TABLES * MOVES))},
    "model": {
        "numbers": NUMBERS,
        "parameters": count(encoder) + count(predictor),
        "first_try": {"error": float(np.mean(first_try["history"][-100:]))},
        "with_question": {"error": float(np.mean(model["history"][-100:]))},
    },
    "probe": {"raw": table["raw pixels, 1,728 numbers"], "untrained": untrained_r2, "first_try": first_r2, "model": r2},
    "distance": {"shifts": rounded(shifts, 2), **distances},
    "drift": {
        "tables": int(pushed.sum()),
        "curves": curves,
        "reading_error": float(reading_error),
        "block_one": float(np.mean(curves["block"]["looks every time"])),
        "block_10": curves["block"]["imagined"][9],
        "block_20": curves["block"]["imagined"][19],
        "still_20": curves["block"]["nothing moves"][19],
        "beaten_until": int(np.argmax(better)),
        "example_real": rounded(np.concatenate([test_positions[example, :1], real[example]])),
        "example_imagined": rounded(np.concatenate([test_positions[example, :1], imagined[example]])),
    },
    "success": {
        "close": CLOSE,
        "reach": {"dice": reach_scores["dice"], "model": reach_scores["our model"]},
        "push": {short: {**push_scores[name], "failed": push_scores[name]["n"] - push_scores[name]["solved"]}
                 for short, name in [("dice", "dice"), ("model", "our model"), ("perfect", "perfect imagination")]},
    },
    "cem": {
        "pusher": rounded(one["pusher"][0]),
        "block": rounded(one["block"][0]),
        "goal_block": rounded(one["goal_block"][0]),
        "goal_pusher": rounded(one["goal_pusher"][0]),
        "rounds": [{"ways": rounded(page["ways"], 3), "elite": page["elite"], "mean_cost": page["mean_cost"]} for page in diary],
        "plan_imagined": rounded(in_the_head),
        "plan_real": rounded(on_the_real_table),
        "plan_apart": apart,
        "solved_after": last,
        "solved_path": rounded(solved_path[:last + 1]),
    },
    "horizon": {
        "lengths": LENGTHS,
        "model": sweep["model"],
        "blind": sweep["model, blind"],
        "perfect": sweep["perfect"],
        "perfect_blind": sweep["perfect, blind"],
    },
    "photos": {
        "normal": photo_scores["as in part 6"],
        "no_pusher": photo_scores["no pusher"],
        "corner": photo_scores["pusher in a corner"],
        "red": photo_scores["red block"],
    },
    "runtime": {
        "training_s": training_seconds,
        "model_s": training_seconds / 2,
        "one_plan_ms": one_plan_ms,
        "notebook_s": time.perf_counter() - notebook_start,
    },
}
results = Path("results/tiny_world_model.json")
results.parent.mkdir(exist_ok=True)
results.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"trained for {training_seconds:.0f} s, the whole notebook took {time.perf_counter() - notebook_start:.0f} s")
print("numbers saved in", results)
""")

# ================================================================ 9. homework
md(r"""
---
## 9. Homework

Every task ends with a number, so that you can check yourself. 🧀 easy, 🧀🧀 medium, 🧀🧀🧀 hard. Our reference numbers were measured on the 100 *push* tables of part 6 (`push`). There our model solved {{success.push.model.solved|d}}. On another
computer yours can differ by a few tables.

**1. Look after every move. 🧀** Use `solve(push, with_model(), look_every=1)`. Then `look_every=4` and `8`.

*Check:* we got {{homework.look.1.solved|d}}, {{homework.look.4.solved|d}} and {{homework.look.8.solved|d}} of 100. What does the better score cost, on a robot whose planning takes 16 seconds (L40)?

**2. Search less, search more. 🧀** The model stays as it is. Set `CANDIDATES` to 20, 50 and 300, with `ELITE` always a tenth of it.

*Check:* {{homework.candidates.20.solved|d}}, {{homework.candidates.50.solved|d}} and {{homework.candidates.300.solved|d}} of 100. Compute the Wilson interval for each and say which of the differences you would defend in front of a colleague.

**3. A lazy player. 🧀🧀** Collect the training data with `curiosity=0.0`, train again with the question, and measure three things: the share of moves in which the block moves, R² of the block, and the solved *push* tables.

*Check:* {{homework.lazy.pushes|.0%}} of the moves, R² = {{homework.lazy.block|.2f}}, and {{homework.lazy.push.solved|d}} of 100 solved. *Reach* still works ({{homework.lazy.reach.solved|d}} of 100). Look at the last prediction error of this training: it is **lower** than ours ({{homework.lazy.error|.4f}} against {{model.with_question.error|.4f}}).
Why is the better predictor the worse planner?

**4. "I don't care about the pusher". 🧀🧀** In part 7.2 the photo with the pusher in a corner ruined the plan.

- *First idea:* send the imagined vectors through the probe and let only the **block** positions count. Predict what happens, then measure. With the corner photo we got {{homework.block_only.corner.solved|d}} of 100 instead of {{photos.corner.solved|d}}. A little better. But with the normal goal photo we got
  {{homework.block_only.normal.solved|d}} instead of {{photos.normal.solved|d}}, much **worse**. Why? (Hint: how does this cost change while the pusher walks to the block?)
- *Second idea:* stage your own goal photo. Read from the two photos, with the probe, where the block is and where it should be. Put a pusher behind the block, take the picture with `photo`, and give that to the planner.

*Check:* with the corner photo the second idea solves {{homework.staged.solved|d}} of 100. What does your planner know now that LeWorldModel's planner doesn't?

**5. SIGReg instead of the spread term. 🧀🧀🧀** Write the protection of LeWorldModel. In a batch of `n` vectors:

- draw 64 random directions of length 1 and project the vectors onto each: `h = vectors @ u`;
- for 17 values of `t` between 0.2 and 4 compute the mean of `cos(t * h)` and the mean of `sin(t * h)` over the batch. For a bell curve with mean 0 and spread 1 they would be `exp(-t²/2)` and 0;
- add up the squared differences, weighted with `exp(-t²/2)` (`torch.trapezoid`), average over the directions, multiply by `n`.

Train with `prediction error + 0.02 * sigreg + question`.

*Check the term first:* for `torch.randn(300, 8)` it should be below 1, for `torch.zeros(300, 8)` above 50. *Then the model:* R² = {{homework.sigreg.pusher|.2f}} for the pusher and {{homework.sigreg.block|.2f}} for the block, {{homework.sigreg.push.solved|d}} of 100 solved. A bell curve in 8 directions, for a table
with 4 numbers: which sentence of LeWorldModel's authors about their simplest world does this remind you of? (Section 4.2 of the paper: the Two-Room results.)

**Next: L51.** Three things from today come back there: the question about the action, plans on two levels against the detour problem, and scores that look alike and are not.
""")


# ================================================================ building
def check_claims(r):
    """The sentences of the text that a rerun could make false. Each must hold in the saved run."""
    probe, drift, push, reach = r["probe"], r["drift"], r["success"]["push"], r["success"]["reach"]
    horizon, photos, homework = r["horizon"], r["photos"], r["homework"]
    share = lambda name, row: horizon[name][row]["share"]
    claims = {
        "2: with dice the block moves in about 1 of 20 moves": 0.035 < r["play"]["dice"] < 0.065,
        "2: strolling helps a little, curiosity much": r["play"]["dice"] < r["play"]["stroll"] < 0.12 and r["play"]["curious"] > 0.3,
        "3.1: the prediction error of the first try looks fine": r["model"]["first_try"]["error"] < 0.05,
        "3.2: it knows the block and has half forgotten the pusher": probe["first_try"]["block"] > 0.9 and probe["first_try"]["pusher"] < 0.75,
        "3.3: with the question both are there": probe["model"]["pusher"] > 0.97 and probe["model"]["block"] > 0.93,
        "3.3: with the question the prediction error is smaller too": r["model"]["with_question"]["error"] < r["model"]["first_try"]["error"],
        "6.1: the search gets cheaper from round to round": all(
            a["mean_cost"] > b["mean_cost"] for a, b in zip(r["cem"]["rounds"], r["cem"]["rounds"][1:])),
        "6.2: after 8 moves the block has hardly moved": np.linalg.norm(
            np.subtract(r["cem"]["plan_real"][-1][2:], r["cem"]["block"])) < 0.12,
        "4: raw pixels win, the untrained encoder is much worse":
            min(probe["raw"].values()) > max(probe["model"].values()) - 0.005 and max(probe["untrained"].values()) < 0.7,
        "4: pixel distance is flat after 0.25, vector distance keeps growing":
            r["distance"]["pixels"][5] > 0.95 and r["distance"]["vectors"][5] < 0.5 and all(
                a < b for a, b in zip(r["distance"]["vectors"], r["distance"]["vectors"][1:])),
        "5: the error grows, the block ends far better than 'nothing moves'":
            drift["block_20"] > 1.3 * drift["block_10"] > 1.3 * drift["block_one"] and drift["block_20"] < 0.75 * drift["still_20"],
        "5: nearly all of the blue error is the probe's": drift["reading_error"] > 0.75 * drift["block_one"],
        "5: 'nothing moves' wins only at the beginning": 1 <= drift["beaten_until"] <= 6,
        "6: reach works": reach["model"]["share"] >= 0.95 and reach["dice"]["share"] < 0.15,
        "6: push beats dice clearly, perfect imagination is at least as good": push["model"]["low"] > push["dice"]["high"] + 0.2
            and push["perfect"]["share"] >= push["model"]["share"],
        "7.1: 2 moves are too short for everybody": share("perfect", 0) < share("perfect", 2) - 0.1 and share("model", 0) < share("model", 2) - 0.2,
        "7.1: blind and long is bad for both": share("blind", 4) < share("blind", 2) - 0.1
            and share("perfect_blind", 4) < share("perfect_blind", 2) - 0.1,
        "7.1: the intervals overlap at 8 moves and not at 20": horizon["perfect"][2]["low"] < horizon["model"][2]["high"]
            and horizon["perfect"][4]["low"] > horizon["model"][4]["high"],
        "7.1: the model is below the perfect imagination everywhere": all(
            share("model", i) < share("perfect", i) and share("blind", i) < share("perfect_blind", i) for i in range(5)),
        "7.1: the perfect imagination gains from long plans, the model hardly, and it doesn't fall": share("perfect", 4) > share("perfect", 2) + 0.1
            and share("model", 2) - 0.05 < share("model", 4) < share("model", 2) + 0.1,
        "7.2: no pusher hurts, corner and red block ruin": photos["no_pusher"]["share"] < photos["normal"]["share"]
            and photos["corner"]["share"] < 0.4 and photos["red"]["share"] < 0.2,
        "6: the way counts": r["preparation"]["with_way"] > r["preparation"]["end_only"] + 0.1,
        "homework 3: reach works, push suffers": homework["lazy"]["reach"]["share"] > 0.9 and homework["lazy"]["push"]["share"] < push["model"]["share"] - 0.1
            and homework["lazy"]["error"] < r["model"]["with_question"]["error"],
        "homework 4: the block alone is worse, the staged photo better": homework["block_only"]["normal"]["share"] < photos["normal"]["share"] - 0.1
            and photos["corner"]["share"] < homework["block_only"]["corner"]["share"] < homework["staged"]["share"] - 0.1,
        "3.2: the grey encoder knows what one point knows": all(
            abs(r["preparation"]["grey"][thing] - r["preparation"]["grey"][f"centre_{thing}"]) < 0.04 for thing in ("pusher", "block")),
        "6: the first try plans badly": r["preparation"]["first_try"]["push"]["share"] < 0.3 and r["preparation"]["first_try"]["reach"]["share"] < 0.85,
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
    reference = json.loads((CH / "results" / "twm_homework.json").read_text(encoding="utf-8"))
    record["homework"], record["preparation"] = reference["homework"], reference["preparation"]
    RESULTS.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    check_claims(record)
    for cell, template in zip(nb.cells, CELLS):
        if cell.cell_type == "markdown":
            cell.source = fill(template.source, record)
        elif seconds_of(cell) > SLOW:
            seconds = seconds_of(cell)
            cell.source = f"# ~{seconds:.0f} s\n" + without_time(template.source)
            log.info(f"  {seconds:5.1f} s  {template.source.splitlines()[0][:90]}")
    nbf.write(nb, OUT)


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
        NotebookClient(nb, timeout=900, kernel_name="ma", startup_timeout=300,
                       resources={"metadata": {"path": str(CH)}}).execute()
    except CellExecutionError:
        nbf.write(nb, OUT)
        log.error(f"a cell failed after {time.perf_counter() - start:.0f} s; partial notebook in {OUT}")
        raise
    nb.metadata["kernelspec"] = KERNELSPEC
    nbf.write(nb, OUT)
    log.info(f"executed in {time.perf_counter() - start:.0f} s, {len(CELLS)} cells")
    write_text(nb)


def export_html():
    """notebook_to_html.py leaves out Plotly's notebook format without an error, so it gets a copy of the notebook in which
    every chart is plain HTML. The page stays standalone: plotly.js goes in once, with the first chart."""
    nb = nbf.read(OUT, as_version=4)
    charts = 0
    for output in [o for cell in nb.cells for o in cell.get("outputs", [])]:
        if PLOTLY not in output.get("data", {}):
            continue
        chart = output["data"].pop(PLOTLY)
        figure = go.Figure(data=chart["data"], layout=chart["layout"], frames=chart.get("frames"))        # films have frames
        output["data"]["text/html"] = figure.to_html(full_html=False, include_plotlyjs=charts == 0, auto_play=False)
        charts += 1
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / OUT.name
        nbf.write(nb, copy)
        subprocess.run([sys.executable, str(REPO_ROOT / "non_essential" / "notebook_to_html.py"), str(copy)], check=True, cwd=REPO_ROOT)
        page = copy.with_suffix(".html").read_text(encoding="utf-8")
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
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(REPO_ROOT / "logs" / "build_tiny_world_model_nb.log", encoding="utf-8")):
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
