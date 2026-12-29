"""Assemble and execute llms/13_pretraining/xx_tiny_armenian_gpt_solution.ipynb: practical P1 of LLM_CHAPTER_PLAN.md, a
tiny GPT trained from nothing on the 689 Armenian surnames of [47] (ml/11_neural_networks/47_name_inventor_solution.ipynb).

The notebook is executed in the `ma` kernel. Its last cell writes results/tiny_gpt.json, and the numbers in the text are
filled in from that file: "{{path.to.value|.2f}}" in a markdown cell becomes the number of the run that is saved. The
sentences around the numbers are checked by CLAIMS below: if a rerun no longer supports one of them, the build stops.
The "# ~N s" line on a slow cell is the time that cell took in the saved run.

Run with the project venv (2 to 4 min on one CPU core, depending on what else is running; no key, no GPU):
    ./ma/.venv/Scripts/python.exe llms/13_pretraining/py_src/build_tiny_gpt_nb.py
    ... build_tiny_gpt_nb.py --markdown-only     # text changes: keeps the outputs, runs nothing
Writes the .html next to the notebook (non_essential/notebook_to_html.py).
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
OUT = CH / "xx_tiny_armenian_gpt_solution.ipynb"
RESULTS = CH / "results" / "tiny_gpt.json"
KERNELSPEC = {"name": "python3", "display_name": "Python 3", "language": "python"}
PLOTLY = "application/vnd.plotly.v1+json"
SLOW = 2.0                               # a cell slower than this gets a "# ~N s" line
CELLS = []
# Measured on 29 and 30 December 2026, three seeds each, with the training loops of the notebook but outside the saved run:
# the reference numbers of the homework, and one more rival for part 5.4 (the one-hot MLP of [47] with a window of 5 letters
# and 20% dropout, 30,759 parameters).
PREPARATION = {
    "one_hot_mlp": [1.6229, 1.6222, 1.6232], "one_hot_mlp_mean": 1.6228,
    "homework_1_one_block": [1.606, 1.614, 1.606],
    "homework_2_no_dropout": [1.649, 1.631, 1.629], "homework_2_best_epochs": [20, 16, 17],
    "homework_4_no_positions": {"one_block": [1.633, 1.634, 1.633], "two_blocks": [1.614, 1.602, 1.606]},
    "homework_5_packed_40_epochs": [1.659, 1.646, 1.667],
}
log = logging.getLogger("build_tiny_gpt_nb")


def md(src):
    CELLS.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    CELLS.append(nbf.v4.new_code_cell(src.strip("\n")))


# ================================================================ 0. what we build
md(r"""
# A tiny GPT that invents Armenian surnames

*The practical for LLM-7. Slides: `LLM7_pretraining.pdf`; the parts come from LLM-3 to LLM-6, the knobs from
`03_decoding.pdf` (LLM-2). It is the sequel to the name inventor, [47].*

In [47] an MLP read 551 Armenian surnames and learned to invent new ones. Today the same surnames go into a transformer. It
has every part of GPT-2 and about 2,100 times fewer parameters, and we train it from nothing on a laptop.

The data, the split and the metric are those of [47], so we can ask an honest question: **bigram, MLP, transformer - what
does each step buy?**

1. **The data and the tokenizer**: one surname is one training window.
2. **The model**: attention, block, GPT. We count its parameters by hand.
3. **The loss before training**: predict it, then check.
4. **Training**, and watching it learn.
5. **The comparison** with [47], over three seeds. Then: what helps more, a better model or more names?
6. **A look inside**: which letters does it look at when it writes «-յան»?
7. **The knobs of LLM-2**, and how much the model recites.
8. **What separates this from GPT-2.**
9. **Homework.**

> **Running it.** No key, no GPU, no download. The saved run took {{runtime.total_s|.0f}} seconds on the instructor's laptop,
> {{runtime.training_s|.0f}} of them training. With other programs running it took twice as long. Cells
> slower than 2 seconds say so in their first line. The numbers in the text come from the saved run you are reading. If you run
> it again on another computer, the last digits may change a little.
""")

code(r"""
import copy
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

SEED = 509
torch.manual_seed(SEED)
torch.set_num_threads(1)      # as in [47]: with matrices this small, four cores are no faster than one (measured)

torch.optim.AdamW([torch.zeros(1)])      # the first optimizer loads a large part of PyTorch: here, not inside a timed training

RED, BLUE, ORANGE, GREY = "#D90012", "#0033A0", "#F2A800", "#9AA0A6"
notebook_start = time.perf_counter()
training_seconds = 0.0        # every training below adds its time here
print("torch", torch.__version__)
""")

# ================================================================ 1. data and tokenizer
md(r"""
---
## 1. The data and the tokenizer

**The same names, the same split.** [47] shuffled the 689 surnames with seed 509, trained on the first 80% and kept the rest
for validation. We repeat its three lines, so both models learn from the same names and are tested on the same names.
""")

code(r"""
names = Path("../../ml/11_neural_networks/data/surnames_hy.txt").read_text(encoding="utf-8").split()

# the split of [47]: shuffle the names, the first 80% train, the rest validate
shuffled = np.random.default_rng(SEED).permutation(len(names))
n_train = int(0.8 * len(names))
train_names = [names[i] for i in shuffled[:n_train]]
val_names = [names[i] for i in shuffled[n_train:]]

print("surnames:  ", len(names))
print("training:  ", len(train_names), train_names[:5])
print("validation:", len(val_names), val_names[:5])
print(f"ending in -յան: {sum(name.endswith('յան') for name in names) / len(names):.0%}")
assert (len(train_names), len(val_names), train_names[0]) == (551, 138, "մեխակյան"), "this is not the split of [47]"
""")

md(r"""
**The tokenizer.** One token per letter, as in [47], plus one special token `.` for "a name ends here and the next one can
begin".

[47] had two special symbols, `^` for the start and `.` for the end. GPT-2 has one token for both jobs, `<|endoftext|>`
(LLM-1), so we use one too. What the model can **write** stays the same: 38 letters and `.`, 39 choices. So its loss can be
compared with [47].
""")

code(r"""
symbols = ["."] + sorted(set("".join(names)))               # 0 is the end-and-start token, 1 to 38 are letters
id_of = {symbol: i for i, symbol in enumerate(symbols)}     # stoi in [47]
VOCAB = len(symbols)
END = id_of["."]


def encode(text):
    '''Letters -> token ids. A letter without an id is an error, never skipped.'''
    unknown = sorted(set(text) - set(symbols))
    if unknown:
        raise ValueError(f"{unknown} never occur in the {len(names)} surnames, so they have no token")
    return [id_of[symbol] for symbol in text]


def decode(ids):
    return "".join(symbols[i] for i in ids)


print(f"{VOCAB} tokens:", " ".join(symbols))
print("encode('պողոսյան') ->", encode("պողոսյան"))
print("and back           ->", decode(encode("պողոսյան")))
""")

md(r"""
### One surname is one training window

LLM-4 and LLM-7 showed it on English: with a causal mask one pass over a text makes a guess at every position.

> **Predict before you run.** «մեխակյան» has 8 letters. How many guesses does one pass over it give?
""")

code(r"""
name = train_names[0]

# 1. a dot at both ends
ids = [END] + encode(name) + [END]
print("the name with its dots:", decode(ids), "->", ids)

# 2. inputs are everything but the last token, targets are everything but the first
inputs, targets = ids[:-1], ids[1:]
print("inputs: ", " ".join(decode(inputs)))
print("targets:", " ".join(decode(targets)))

# 3. what each position sees, and what it has to say
print(f"\n{len(name)} letters give {len(inputs)} guesses in one pass:")
for position in range(len(inputs)):
    print(f"   sees {decode(inputs[:position + 1]):<10} must say {decode([targets[position]])}")
""")

md(r"""
**n letters give n + 1 guesses**, because the model must also learn to stop.

[47] cut the same name into 9 separate windows of 3 letters. Here one row gives the same 9 guesses, and the last one sees the
whole name instead of «յան».

**A batch.** Names have different lengths, a tensor is a rectangle. LLM-7 packs documents end to end and cuts them into equal
windows. We give every name its own row and fill the rest up, because [47] also judged every name on its own. Two things keep
the filling harmless:

- as a **target** it is -100, the value that `F.cross_entropy` is told to skip;
- as an **input** it stands on the right, and the causal mask hides everything on the right (LLM-4, "One more mask:
  padding").
""")

code(r"""
CONTEXT = max(len(name) for name in names) + 1      # the longest name has 14 letters, plus the dot in front
IGNORE = -100


def make_batch(name_list):
    '''Names -> (inputs, targets), one row per name, filled up on the right to CONTEXT tokens.'''
    inputs = torch.full((len(name_list), CONTEXT), END)
    targets = torch.full((len(name_list), CONTEXT), IGNORE)
    for row, name in enumerate(name_list):
        ids = [END] + encode(name) + [END]
        inputs[row, :len(ids) - 1] = torch.tensor(ids[:-1])
        targets[row, :len(ids) - 1] = torch.tensor(ids[1:])
    return inputs, targets


small_inputs, small_targets = make_batch(train_names[:3])
print("inputs, 3 names:\n", small_inputs)
print("targets:\n", small_targets)

train_inputs, train_targets = make_batch(train_names)
val_inputs, val_targets = make_batch(val_names)
n_train_guesses = int((train_targets != IGNORE).sum())
n_val_guesses = int((val_targets != IGNORE).sum())
print(f"\ntraining:   {tuple(train_inputs.shape)}, {n_train_guesses:,} real guesses, "
      f"{1 - n_train_guesses / train_targets.numel():.0%} of the rectangle is filling")
print(f"validation: {tuple(val_inputs.shape)}, {n_val_guesses:,} real guesses")
assert (n_train_guesses, n_val_guesses) == (5208, 1322), "[47] had 5,208 training and 1,322 validation windows"
""")

md(r"""
5,208 and 1,322 are exactly the window counts of [47]. Both models answer the same questions; they only see different amounts
of what came before.
""")

# ================================================================ 2. the model
md(r"""
---
## 2. The model

### 2.1 The causal mask, once more, on four letters

The scores here are random. Watch what the mask and the softmax do to them.
""")

code(r"""
torch.manual_seed(SEED)
scores = torch.randn(4, 4)                                             # row = who looks, column = at whom
print("1. scores:\n", scores.round(decimals=2))

future = torch.ones(4, 4, dtype=torch.bool).triu(diagonal=1)           # True above the diagonal
masked = scores.masked_fill(future, -math.inf)
print("\n2. the future gets minus infinity:\n", masked.round(decimals=2))

weights = masked.softmax(dim=-1)
print("\n3. softmax over each row:\n", weights.round(decimals=2))
print("\neach row sums to", weights.sum(dim=-1).round(decimals=2).tolist())
""")

md(r"""
### 2.2 Attention

The line from LLM-4, `softmax(Q @ K.T / sqrt(d)) @ V`, with several heads side by side (LLM-5). We keep the last grid of
weights for part 6.
""")

code(r"""
class CausalSelfAttention(nn.Module):
    def __init__(self, width, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.query_key_value = nn.Linear(width, 3 * width)      # W_Q, W_K, W_V in one matrix, as in GPT-2's file
        self.output = nn.Linear(width, width)                   # W_O
        self.dropout = nn.Dropout(dropout)
        self.last_weights = None

    def forward(self, x):
        n_names, n_positions, width = x.shape
        head_width = width // self.n_heads

        # 1. query, key and value of every position, cut into heads: (names, heads, positions, head_width)
        query, key, value = [part.view(n_names, n_positions, self.n_heads, head_width).transpose(1, 2)
                             for part in self.query_key_value(x).chunk(3, dim=-1)]

        # 2. how much does position i want from position j?
        scores = query @ key.transpose(-2, -1) / math.sqrt(head_width)

        # 3. nobody looks to the right
        future = torch.ones(n_positions, n_positions, dtype=torch.bool).triu(diagonal=1)
        weights = scores.masked_fill(future, -math.inf).softmax(dim=-1)
        self.last_weights = weights.detach()

        # 4. the weighted sum of the values, heads glued back together
        mixed = self.dropout(weights) @ value
        mixed = mixed.transpose(1, 2).reshape(n_names, n_positions, width)
        return self.output(mixed)
""")

md(r"""
### 2.3 The block

GPT-2's order (LLM-5): normalise a copy, compute an update, add it to the stream. First attention, where letters see each
other, then the MLP, where each letter works alone.

**Dropout** switches off a random share of the numbers during training. GPT-2 used 10%. With only 551 names we use 20%.
Homework 2 asks what happens without it.
""")

code(r"""
class Block(nn.Module):
    def __init__(self, width, n_heads, dropout):
        super().__init__()
        self.norm_1 = nn.LayerNorm(width)
        self.attention = CausalSelfAttention(width, n_heads, dropout)
        self.norm_2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attention(self.norm_1(x)))
        x = x + self.dropout(self.mlp(self.norm_2(x)))
        return x
""")

md(r"""
### 2.4 The whole model

- **In:** a row of the token table plus a row of the position table (LLM-3).
- **Middle:** two blocks.
- **Out:** a last norm, then the dot product with every row of the **same** token table (LLM-3, "The same table, used
  twice"). The head is **tied**, as in GPT-2: it needs no parameters of its own. One `.` for both ends makes this easy, since
  the model reads and writes the same 39 tokens.

The starting weights are small random numbers with spread 0.02, as in GPT-2. Part 3 shows why that matters.
""")

code(r"""
def small_start(layer):
    '''GPT-2's starting point: weights with standard deviation 0.02, biases at zero.'''
    if isinstance(layer, (nn.Linear, nn.Embedding)):
        nn.init.normal_(layer.weight, std=0.02)
    if isinstance(layer, nn.Linear):
        nn.init.zeros_(layer.bias)


class TinyGPT(nn.Module):
    def __init__(self, width=48, n_heads=4, n_blocks=2, dropout=0.2):
        super().__init__()
        self.token_table = nn.Embedding(VOCAB, width)
        self.position_table = nn.Embedding(CONTEXT, width)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(width, n_heads, dropout) for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(width)
        self.apply(small_start)

    def forward(self, ids):                                         # ids: (names, positions)
        positions = torch.arange(ids.shape[1])
        x = self.token_table(ids) + self.position_table(positions)  # (names, positions, width)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x) @ self.token_table.weight.T       # (names, positions, VOCAB): the logits
""")

md(r"""
One batch on its way through the fresh model:
""")

code(r"""
torch.manual_seed(SEED)
model = TinyGPT()

x = model.token_table(small_inputs) + model.position_table(torch.arange(CONTEXT))
print("token ids            ", tuple(small_inputs.shape))
print("token + position     ", tuple(x.shape))
for number, block in enumerate(model.blocks, start=1):
    x = block(x)
    grid = block.attention.last_weights
    print(f"after block {number}        ", tuple(x.shape), "  its attention grids:", tuple(grid.shape))
logits = model.final_norm(x) @ model.token_table.weight.T
print("logits               ", tuple(logits.shape), "  39 scores for every position of every name")
""")

md(r"""
### 2.5 Count the parameters by hand

> **Work it out before you run.** Width 48, 39 tokens, 15 positions, 2 blocks. Which part holds most of the parameters?
""")

code(r"""
def count_by_hand(vocab, context, width, n_blocks):
    '''Weights plus biases of every part. The head is the token table again, so it adds nothing.'''
    return {
        "token table (also the head)": vocab * width,
        "position table":              context * width,
        "attention, all blocks":       n_blocks * ((width * 3 * width + 3 * width) + (width * width + width)),
        "MLP, all blocks":             n_blocks * ((width * 4 * width + 4 * width) + (4 * width * width + width)),
        "norms in the blocks":         n_blocks * 2 * (2 * width),
        "final norm":                  2 * width,
    }


def count(model):
    return sum(p.numel() for p in model.parameters())


by_hand = count_by_hand(VOCAB, CONTEXT, width=48, n_blocks=2)
total_by_hand = sum(by_hand.values())
for part, size in by_hand.items():
    print(f"{part:<28} {size:>7,}  {size / total_by_hand:>5.1%}")

n_parameters = count(model)
print(f"{'total by hand':<28} {total_by_hand:>7,}")
print(f"{'total in PyTorch':<28} {n_parameters:>7,}")
assert total_by_hand == n_parameters

all_blocks = by_hand["attention, all blocks"] + by_hand["MLP, all blocks"] + by_hand["norms in the blocks"]
mlp_share = by_hand["MLP, all blocks"] / all_blocks
print(f"\nshare of the MLP in a block: {mlp_share:.1%}  (GPT-2, LLM-5: 66.6%)")

# the same formula with GPT-2's four numbers
gpt2_parameters = sum(count_by_hand(vocab=50_257, context=1_024, width=768, n_blocks=12).values())
print(f"GPT-2 small by the same formula: {gpt2_parameters:,}")
assert gpt2_parameters == 124_439_808, "LLM-5 read this number from GPT-2's weight file"
""")

md(r"""
**{{model.parameters|,d}} parameters**, against 8,551 for the MLP of [47]. Two thirds of every block is MLP, the same share
as in GPT-2, because the MLP is four times wider in both. And if we put GPT-2's sizes into our formula, we get GPT-2's number
to the last digit: our model has the same parts, only smaller.

### 2.6 Can it cheat?

If the mask had a mistake, the model could read the answer from its own input. The training loss would look wonderful and the
generated names would be nonsense (LLM-4, "The cheat"). So we test it: we change the last four letters of a name. The five
positions before them must not notice.
""")

code(r"""
model.eval()                                                          # dropout off, otherwise two passes always differ
original = torch.tensor([[END] + encode("պողոսյան")])
changed = original.clone()
changed[0, 5:] = torch.tensor(encode("աբգդ"))
print("original:", " ".join(decode(original[0])))
print("changed: ", " ".join(decode(changed[0])))

with torch.no_grad():
    difference = (model(original) - model(changed)).abs().amax(dim=-1)[0]
print("largest change of a logit, position by position:", [round(d, 4) for d in difference.tolist()])
assert difference[:5].max() == 0 and difference[5:].min() > 0, "a position sees the future"
""")

# ================================================================ 3. loss before training
md(r"""
---
## 3. The loss before training

The loss is the average surprise, `-ln p` of the right token, over all real guesses (LLM-7). Perplexity is `e^loss`.

> **Predict before you run.** The weights are random and small. What loss should the model have on names it has never seen?
> You can work it out from one number, the size of the vocabulary.
""")

code(r"""
def loss_of(model, inputs, targets):
    '''Average surprise over the real guesses; the filling (-100) is skipped.'''
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE)


@torch.no_grad()
def evaluate(model, inputs, targets):
    was_training = model.training
    model.eval()                                    # dropout off
    loss = loss_of(model, inputs, targets).item()
    model.train(was_training)                       # dropout back to where it was
    return loss


uniform_loss = math.log(VOCAB)
start_loss = evaluate(model, val_inputs, val_targets)
print(f"predicted: ln({VOCAB}) = {uniform_loss:.3f}   perplexity {VOCAB}")
print(f"measured:          {start_loss:.3f}   perplexity {math.exp(start_loss):.1f}")
assert abs(start_loss - uniform_loss) < 0.1, "the starting loss is wrong: check the starting weights and the targets"

# the same model, but with PyTorch's default start for the two tables: standard deviation 1 instead of 0.02
torch.manual_seed(SEED)
loud_model = TinyGPT()
nn.init.normal_(loud_model.token_table.weight, std=1.0)
nn.init.normal_(loud_model.position_table.weight, std=1.0)
loud_loss = evaluate(loud_model, val_inputs, val_targets)
print(f"\nwith PyTorch's default tables: {loud_loss:.3f}")
""")

md(r"""
**ln 39 = 3.66.** A model that knows nothing gives each of the 39 tokens the same 1/39. This is a free test of every new
training script: for GPT-2 the number is ln 50,257 = 10.8. Something else at step 0 means a mistake, and you find it before
you pay for the training.

The last line is such a mistake. PyTorch fills an embedding table with numbers of spread 1. Our head is tied to the same
table, so the logits come out large, and the model is very sure of random answers. Its loss is {{start.default_tables|.1f}},
far worse than knowing nothing. With small starting weights all logits are close to 0, and the model starts out honestly
unsure.
""")

# ================================================================ 4. training
md(r"""
---
## 4. Training

The loop is the one from [47]: shuffle, take a batch, loss, gradients, step.

- **One epoch** is all 551 names in 9 batches of 62 (the last one is smaller), so 9 steps.
- **The optimizer** is AdamW, Adam with weight decay ([44]).
- **Early stopping** ([43]): we keep the weights of the epoch with the lowest validation loss.

First the function that lets the model write. It starts from a dot, takes the probabilities at the **last** position, draws a
letter, adds it, and repeats. A thousand names are written side by side, as one batch. `temperature` and `top_p` are for part
7.
""")

code(r"""
def next_probabilities(logits, temperature=1.0, top_p=1.0):
    '''Logits of the last position -> probabilities, with the two knobs of LLM-2. Temperature first, as in Hugging Face.'''
    probabilities = (logits / temperature).softmax(dim=-1)
    if top_p < 1:
        # keep the smallest set of top tokens that holds at least top_p, drop the rest, rescale
        ordered, order = probabilities.sort(dim=-1, descending=True)
        before = ordered.cumsum(dim=-1) - ordered               # how much the tokens in front already hold
        ordered[before >= top_p] = 0
        probabilities = torch.zeros_like(probabilities).scatter(-1, order, ordered)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    return probabilities


@torch.no_grad()
def write_names(model, how_many, temperature=1.0, top_p=1.0, seed=SEED):
    '''Let the model write names. One without a dot after CONTEXT letters is cut there.'''
    was_training = model.training
    model.eval()
    generator = torch.Generator().manual_seed(seed)             # our own dice, so the training is not disturbed
    ids = torch.full((how_many, 1), END)
    for _ in range(CONTEXT):
        last_logits = model(ids)[:, -1]
        probabilities = next_probabilities(last_logits, temperature, top_p)
        drawn = torch.multinomial(probabilities, 1, generator=generator)
        ids = torch.cat([ids, drawn], dim=1)
    model.train(was_training)
    return [decode(row).split(".")[0] for row in ids[:, 1:].tolist()]


print("the untrained model writes:", ", ".join(write_names(model, 5)))
""")

code(r"""
EPOCHS = 32


def train(name_list, epochs=EPOCHS, seed=SEED, dropout=0.2, after_epoch=None):
    '''Train a fresh TinyGPT on these names and keep the best epoch. after_epoch(epoch, model, val_loss) lets us watch.'''
    global training_seconds
    start = time.perf_counter()
    torch.manual_seed(seed)                             # decides the starting weights, the shuffling and the dropout
    model = TinyGPT(dropout=dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.01)
    inputs, targets = make_batch(name_list)
    batch_size = math.ceil(len(name_list) / 9)          # 9 steps per epoch, also when we take names away in part 5

    val_history = []
    best = {"val": math.inf}
    for epoch in range(epochs + 1):                     # epoch 0 only measures
        if epoch > 0:
            for rows in torch.randperm(len(inputs)).split(batch_size):
                longest = int((targets[rows] != IGNORE).sum(dim=1).max())       # leave out columns that are all filling
                loss = loss_of(model, inputs[rows, :longest], targets[rows, :longest])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        val_loss = evaluate(model, val_inputs, val_targets)
        val_history.append(val_loss)
        if val_loss < best["val"]:
            best = {"val": val_loss, "epoch": epoch, "weights": copy.deepcopy(model.state_dict())}
        if after_epoch:
            after_epoch(epoch, model, val_loss)

    best_model = TinyGPT(dropout=dropout)
    best_model.load_state_dict(best["weights"])
    training_seconds += time.perf_counter() - start
    return {"model": best_model.eval(), "last_model": model.eval(), "val_history": val_history,
            "best_epoch": best["epoch"], "best_val": best["val"]}
""")

md(r"""
Now the training. While it runs we look over its shoulder: at some epochs the model writes 200 names, always with the same
dice.

> **Predict before you run.** What will it learn first: how names begin, how long they are, or how they end?
""")

code(r"""
WATCH = [0, 1, 2, 4, 8, 16, EPOCHS]
diary = []                                      # what the model writes along the way
train_history = []
start = time.perf_counter()


def watch(epoch, model, val_loss):
    # the training loss on 138 names, as many as there are validation names
    train_loss = evaluate(model, train_inputs[:138], train_targets[:138])
    train_history.append(train_loss)
    if epoch in WATCH:
        diary.append({"epoch": epoch, "val": val_loss, "names": write_names(model, 200)})
    if epoch % 5 == 0:
        elapsed = time.perf_counter() - start
        left = f"~{elapsed / epoch * (EPOCHS - epoch):.0f} s left" if epoch else ""
        print(f"epoch {epoch:>2}/{EPOCHS}: training {train_loss:.3f}, validation {val_loss:.3f}   {elapsed:.0f} s elapsed {left}")


main_run = train(train_names, after_epoch=watch)
print(f"\nlowest validation loss {main_run['best_val']:.3f} at epoch {main_run['best_epoch']}: we keep those weights")
""")

code(r"""
epochs = list(range(EPOCHS + 1))
fig = go.Figure()
fig.add_scatter(x=epochs, y=train_history, name="training names", line=dict(color=BLUE, width=2))
fig.add_scatter(x=epochs, y=main_run["val_history"], name="validation names", line=dict(color=RED, width=2))
fig.add_hline(y=uniform_loss, line=dict(color=GREY, dash="dash", width=1),
              annotation_text="knows nothing: ln 39", annotation_position="bottom")
fig.add_vline(x=main_run["best_epoch"], line=dict(color=GREY, dash="dash", width=1),
              annotation_text=f"kept: epoch {main_run['best_epoch']}", annotation_position="bottom left")
fig.update_layout(title="The training loss keeps falling, the validation loss stops",
                  xaxis_title="epoch", yaxis_title="loss (average surprise)", width=820, height=420,
                  template="plotly_white", legend=dict(x=0.99, y=0.8, xanchor="right"))
fig.show()
""")

code(r"""
for page in diary:
    endings = sum(name.endswith("յան") for name in page["names"]) / 200
    page["share_yan"] = endings
    print(f"epoch {page['epoch']:>2}   validation loss {page['val']:.2f}   ending in -յան: {endings:>4.0%}")
    print("   ", ", ".join(name.capitalize() or "(stops at once)" for name in page["names"][:6]), "\n")
""")

md(r"""
**The ending comes first.** The untrained model writes random letters and rarely stops. After {{training.first_yan_epoch|d}}
epochs {{training.first_yan_share|.0%}} of the names end in «-յան»; in the data it is 96%. LLM-7 said the same about GPT-2
("Watching it learn"): first the local structure, because it lowers the loss most. The stems get better slowly, and some
never do.

**Then the names run out.** The training loss keeps falling, to {{training.last_train|.2f}}. The validation loss gets stuck
near {{training.best_val|.2f}}. From there on the model does not learn more about Armenian surnames, it learns more about
these 551. We have {{model.parameters_per_guess|.0f}} parameters for every guess in the training data, so there is room for
that.
""")

# ================================================================ 5. comparison
md(r"""
---
## 5. Does the transformer beat the MLP?

### 5.1 The two rivals from [47], recomputed

First we check that we get the numbers of [47] in this notebook. Otherwise the comparison means nothing.

**The bigram** counts which letter follows which in the training names (plus one for every pair, so that no pair has
probability 0).
""")

code(r"""
def bigram_table(name_list):
    '''P(next token | this token), counted, with add-one smoothing.'''
    counts = torch.ones(VOCAB, VOCAB)
    for name in name_list:
        ids = [END] + encode(name) + [END]
        for current, following in zip(ids, ids[1:]):
            counts[current, following] += 1
    return counts / counts.sum(dim=1, keepdim=True)


def bigram_loss(table):
    real = val_targets != IGNORE
    return float(-table[val_inputs[real], val_targets[real]].log().mean())


bigram = bigram_table(train_names)
loss_bigram = bigram_loss(bigram)
print(f"bigram: validation loss {loss_bigram:.3f}, perplexity {math.exp(loss_bigram):.1f}   ([47]: 1.948 and 7.0)")
assert abs(loss_bigram - 1.948) < 0.001
""")

md(r"""
**The MLP** is copied from [47]: the last 3 letters, 8 numbers per letter, 128 hidden units, 8,551 parameters, batches of
1,024 windows. `window` and `dropout` are arguments, because we will need them in 5.3. The best epochs in [47] were 51, 34
and 39, so 52 epochs are enough.
""")

code(r"""
START = VOCAB                       # [47] had a separate start symbol; it filled the window before the first letter


def make_windows(name_list, window):
    '''The data of [47]: `window` symbols and the one that comes next.'''
    contexts, answers = [], []
    for name in name_list:
        context = [START] * window
        for token in encode(name) + [END]:
            contexts.append(context)
            answers.append(token)
            context = context[1:] + [token]
    return torch.tensor(contexts), torch.tensor(answers)


class SurnameMLP(nn.Module):
    def __init__(self, window, dropout):
        super().__init__()
        self.emb = nn.Embedding(VOCAB + 1, 8)
        self.fc1 = nn.Linear(window * 8, 128)
        self.fc2 = nn.Linear(128, VOCAB)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        glued = self.dropout(self.emb(x)).view(len(x), -1)
        return self.fc2(self.dropout(torch.relu(self.fc1(glued))))


def train_mlp(name_list=train_names, window=3, dropout=0.0, lr=3e-3, epochs=52, seed=SEED):
    '''The training loop of [47]: Adam, 6 steps per epoch, keep the best epoch.'''
    global training_seconds
    start = time.perf_counter()
    torch.manual_seed(seed)
    contexts, answers = make_windows(name_list, window)
    val_contexts, val_answers = make_windows(val_names, window)
    model = SurnameMLP(window, dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    dice = torch.Generator().manual_seed(seed)
    batch_size = 1024 * len(name_list) // len(train_names)      # 1,024 windows, as in [47]; fewer when we take names away
    best = {"val": math.inf}
    for epoch in range(1, epochs + 1):
        model.train()
        for rows in torch.randperm(len(contexts), generator=dice).split(batch_size):
            loss = F.cross_entropy(model(contexts[rows]), answers[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(model(val_contexts), val_answers).item()
        if val_loss < best["val"]:
            best = {"val": val_loss, "epoch": epoch, "weights": copy.deepcopy(model.state_dict())}
    model.load_state_dict(best["weights"])
    training_seconds += time.perf_counter() - start
    return {"model": model, "best_val": best["val"], "best_epoch": best["epoch"], "window": window}
""")

code(r"""
SEEDS = [SEED, SEED + 1, SEED + 2]                  # the three seeds of [47]

mlp_runs = [train_mlp(seed=seed) for seed in SEEDS]
for seed, run, in_47 in zip(SEEDS, mlp_runs, [1.671, 1.669, 1.664]):
    print(f"seed {seed}: validation loss {run['best_val']:.3f} at epoch {run['best_epoch']}   ([47]: {in_47})")
    assert abs(run["best_val"] - in_47) < 0.005, "this is not the MLP of [47]"
""")

md(r"""
The same numbers as in [47], for all three seeds.

### 5.2 The transformer, three seeds

One run proves little: other starting weights give another loss. So we train two more, as [47] did.

> **Predict before you run.** Perplexity: the bigram has 7.0, the MLP 5.3. Our transformer has
> {{comparison.weights_ratio|.0f}} times the parameters of the MLP and sees the whole name instead of 3 letters. Where does
> it land: near 3, near 4, or near 5?
""")

code(r"""
gpt_runs = [main_run]                               # seed 509 is already trained
for seed in SEEDS[1:]:
    gpt_runs.append(train(train_names, seed=seed))
for seed, run in zip(SEEDS, gpt_runs):
    print(f"seed {seed}: validation loss {run['best_val']:.3f} at epoch {run['best_epoch']}")


def summary(label, parameters, losses):
    '''One row of the comparison: the mean over the seeds and the distance between the best and the worst.'''
    mean = sum(losses) / len(losses)
    return {"label": label, "parameters": parameters, "losses": losses, "mean": mean,
            "spread": max(losses) - min(losses), "perplexity": math.exp(mean)}


def show_table(rows):
    print(f"\n{'model':<34} {'parameters':>10} {'loss':>7} {'spread':>7} {'perplexity':>11}")
    for row in rows:
        print(f"{row['label']:<34} {row['parameters']:>10,} {row['mean']:>7.3f} {row['spread']:>7.3f} {row['perplexity']:>11.2f}")


rows = [summary("knows nothing", 0, [uniform_loss]),
        summary("bigram", VOCAB * VOCAB, [loss_bigram]),
        summary("MLP of [47], sees 3 letters", count(mlp_runs[0]["model"]), [run["best_val"] for run in mlp_runs]),
        summary("transformer, sees the whole name", count(main_run["model"]), [run["best_val"] for run in gpt_runs])]
show_table(rows)
""")

md(r"""
**It lands near 5.** Perplexity {{comparison.mlp_47.perplexity|.2f}} becomes {{comparison.transformer.perplexity|.2f}}. The
gap in the loss, {{comparison.gap_to_47|.3f}}, is larger than the spread between seeds ({{comparison.mlp_47.spread|.3f}} and
{{comparison.transformer.spread|.3f}}), so this is a win. But a small one: the step from the bigram to the MLP was
{{comparison.gap_bigram_mlp|.2f}}, more than four times as big, and this one cost {{comparison.weights_ratio|.0f}} times the
parameters.

### 5.3 What exactly won?

We changed more than the architecture. Our transformer also has **dropout**, and it sees **more than 3 letters**. The MLP of
[47] had neither. An honest comparison gives the rival the same help: 20% dropout, and a window of 5 letters, the best one
for this MLP in [47] (section 9).

> **Predict before you run.** How much of the gap will be left?
""")

code(r"""
helped_runs = [train_mlp(window=5, dropout=0.2, lr=6e-3, epochs=55, seed=seed) for seed in SEEDS]
for seed, run in zip(SEEDS, helped_runs):
    print(f"seed {seed}: validation loss {run['best_val']:.3f} at epoch {run['best_epoch']}")

rows.insert(3, summary("the MLP with 5 letters and dropout", count(helped_runs[0]["model"]), [run["best_val"] for run in helped_runs]))
show_table(rows)
""")

code(r"""
shown = rows[1:]
fig = go.Figure(go.Bar(
    x=[row["mean"] for row in shown], y=[row["label"] for row in shown], orientation="h",
    marker_color=[GREY, BLUE, ORANGE, RED],
    text=[f"  {row['mean']:.3f}   (perplexity {row['perplexity']:.1f}, {row['parameters']:,} parameters)" for row in shown],
    textposition="outside", cliponaxis=False))
fig.add_scatter(x=[loss for row in shown for loss in row["losses"]], y=[row["label"] for row in shown for _ in row["losses"]],
                mode="markers", marker=dict(color="black", size=6, symbol="line-ns-open"), hoverinfo="x")
fig.update_layout(title="Validation loss, mean of three seeds (black ticks: the single seeds)",
                  xaxis=dict(title="validation loss (lower is better)", range=[0, 3.2]), yaxis=dict(autorange="reversed"),
                  width=940, height=320, template="plotly_white", showlegend=False)
fig.show()
""")

md(r"""
With the same help the MLP comes down to {{comparison.mlp_helped.mean|.3f}}. Of the gap of {{comparison.gap_to_47|.3f}},
dropout and two more letters explain **{{comparison.explained_share|.0%}}**. For the transformer itself
{{comparison.gap_to_helped|.3f}} is left.

The same thing happens in papers: the new model gets a careful training, the old one keeps its old settings. Before you
believe such a table, ask what the rival was given.

### 5.4 Is the rest a real difference?

Three seeds tell us how much the **training** varies. They do not tell us how much the result depends on **which 138 names**
we happened to keep for validation. For that we draw 138 names from the validation set again and again, with repetition (the
bootstrap), and compute the gap each time.
""")

code(r"""
real = val_targets != IGNORE                                            # (138 names, 15 positions): where the guesses are


@torch.no_grad()
def surprises_gpt(run):
    logits = run["model"](val_inputs)
    return F.cross_entropy(logits.transpose(1, 2), val_targets, ignore_index=IGNORE, reduction="none")


@torch.no_grad()
def surprises_mlp(run):
    contexts, answers = make_windows(val_names, run["window"])
    grid = torch.zeros(val_targets.shape)
    grid[real] = F.cross_entropy(run["model"](contexts), answers, reduction="none")     # same order: name by name
    return grid


# the surprise at every guess of every validation name, averaged over the three seeds
surprise = {
    "bigram": -bigram[val_inputs, val_targets.clamp(min=0)].log() * real,
    "MLP of [47]": torch.stack([surprises_mlp(run) for run in mlp_runs]).mean(dim=0),
    "MLP with help": torch.stack([surprises_mlp(run) for run in helped_runs]).mean(dim=0),
    "transformer": torch.stack([surprises_gpt(run) for run in gpt_runs]).mean(dim=0),
}
for label, row in zip(surprise, rows[1:]):
    overall = float(surprise[label].sum() / real.sum())
    print(f"{label:<14} {overall:.3f}")
    assert abs(overall - row["mean"]) < 1e-3, "these surprises do not add up to the loss in the table"

# bootstrap: draw 138 validation names with repetition, 5,000 times
draws = torch.randint(len(val_names), (5000, len(val_names)), generator=torch.Generator().manual_seed(SEED))
guesses_per_name = real.sum(dim=1)


def redrawn_gap(worse, better):
    '''How much lower is the loss of `better`, and where does this gap lie in 95% of the redrawn validation sets?'''
    per_name = (worse - better).sum(dim=1)
    gaps = per_name[draws].sum(dim=1) / guesses_per_name[draws].sum(dim=1)
    low, high = torch.quantile(gaps, torch.tensor([0.025, 0.975])).tolist()
    return {"gap": float(per_name.sum() / guesses_per_name.sum()), "low": low, "high": high}


bootstrap = {}
print(f"\n{'the transformer is better than':<32} {'by':>6}   95% of the redrawn validation sets")
for rival in ["MLP of [47]", "MLP with help"]:
    bootstrap[rival] = redrawn_gap(surprise[rival], surprise["transformer"])
    print(f"{rival:<32} {bootstrap[rival]['gap']:>6.3f}   {bootstrap[rival]['low']:.3f} to {bootstrap[rival]['high']:.3f}")
""")

md(r"""
**Against the MLP of [47] the transformer wins:** the interval, {{bootstrap.mlp_47.low|.3f}} to
{{bootstrap.mlp_47.high|.3f}}, stays above 0.

**Against the MLP with help we cannot say.** The transformer is ahead by {{bootstrap.mlp_helped.gap|.3f}}, but the interval
goes from {{bootstrap.mlp_helped.low|.3f}} to {{bootstrap.mlp_helped.high|.3f}}, and 0 is inside. With another 138 names the
MLP might come first. Three seeds that agree are not enough: they all took the same exam.

> **How honest is this comparison?** All models pick their best epoch on the same 138 names that then give the score, as in
> [47]. We also tried a few learning rates and dropout settings of the transformer and of the MLP on these names while
> preparing this notebook. So all these losses are a little too good. And there is an even stronger rival: the MLP without an
> embedding table ([47], section 4.4) came down to {{preparation.one_hot_mlp_mean|.3f}} with the same help. For a real claim
> you would keep a third set of names that nobody looks at until the end.

**Why is there so little left to win?** Look at where the surprise sits. We take the validation names that end in «-յան» and
split their guesses into the stem and the ending.
""")

code(r"""
yan_rows = [row for row, name in enumerate(val_names) if name.endswith("յան") and len(name) >= 5]


def surprise_by_part(grid):
    '''Average surprise of the first letter, the rest of the stem, and each guess of the ending.'''
    parts = {"first letter": [], "rest of the stem": [], "յ": [], "ա": [], "ն": [], "stop": []}
    for row in yan_rows:
        length = len(val_names[row])
        values = grid[row].tolist()
        parts["first letter"].append(values[0])
        parts["rest of the stem"] += values[1:length - 3]
        for part, position in zip(["յ", "ա", "ն", "stop"], range(length - 3, length + 1)):
            parts[part].append(values[position])
    return {part: sum(v) / len(v) for part, v in parts.items()}, sum(parts["first letter"] + parts["rest of the stem"])


fig = go.Figure()
by_part = {}
for label, color in [("bigram", GREY), ("MLP with help", ORANGE), ("transformer", RED)]:
    grid = surprise[label]
    by_part[label], stem_total = surprise_by_part(grid)
    stem_share = stem_total / float(grid[yan_rows].sum())
    by_part[label]["stem share of the loss"] = stem_share
    heights = {part: value for part, value in by_part[label].items() if part != "stem share of the loss"}
    fig.add_bar(name=label, x=list(heights), y=list(heights.values()), marker_color=color,
                text=[f"{value:.2f}" for value in heights.values()], textposition="outside", cliponaxis=False)
    print(f"{label:<14} the stem holds {stem_share:.0%} of the whole loss")
fig.update_layout(title=f"Where the surprise sits: {len(yan_rows)} validation names ending in -յան",
                  xaxis_title="what has to be guessed", yaxis_title="average surprise", barmode="group",
                  width=900, height=420, template="plotly_white", legend=dict(x=0.99, y=0.98, xanchor="right"))
fig.show()
""")

md(r"""
For the two networks the ending is nearly free: once «յ» stands there, they pay 0.01 or less for each guess. The bigram pays
more, because it sees only one letter. The rest of the surprise is in the stem, and there the two networks are close to each
other.

Nobody can know the first letter of the next surname: the bigram pays {{where.first_letter.bigram|.2f}} for it, the
transformer {{where.first_letter.transformer|.2f}}. A better architecture cannot remove a surprise that is really there.
LLM-8 will call it the floor.

### 5.5 A better model, or more names?

> **Predict before you run.** We hide half of the training names and train everything again. Which is better: the transformer
> on half the names, or the MLP with help on all of them?
""")

code(r"""
half = train_names[:len(train_names) // 2]
half_runs = [train(half, epochs=28, seed=seed) for seed in SEEDS]       # we keep these models for part 7
half_losses = {
    "bigram": [bigram_loss(bigram_table(half))],
    "MLP with help": [train_mlp(half, window=5, dropout=0.2, lr=6e-3, epochs=40, seed=seed)["best_val"] for seed in SEEDS],
    "transformer": [run["best_val"] for run in half_runs],
}
all_losses = {"bigram": rows[1]["losses"], "MLP with help": rows[3]["losses"], "transformer": rows[4]["losses"]}

more = {}
print(f"{'':<14} {len(half):>5} names {len(train_names):>5} names   what the other half is worth")
for label in half_losses:
    more[label] = {
        "half": sum(half_losses[label]) / len(half_losses[label]),
        "all": sum(all_losses[label]) / len(all_losses[label]),
        "half_losses": half_losses[label],
    }
    more[label]["gain"] = more[label]["half"] - more[label]["all"]
    print(f"{label:<14} {more[label]['half']:>11.3f} {more[label]['all']:>11.3f}   {more[label]['gain']:.3f}")

# the same exam as in 5.4: is the gain of the transformer larger than the luck of the 138 names?
surprise_half = torch.stack([surprises_gpt(run) for run in half_runs]).mean(dim=0)
bootstrap["more names"] = redrawn_gap(surprise_half, surprise["transformer"])
print(f"\ntransformer, all names instead of half: better by {bootstrap['more names']['gap']:.3f}, "
      f"95% of the redrawn validation sets give {bootstrap['more names']['low']:.3f} to {bootstrap['more names']['high']:.3f}")
""")

code(r"""
fig = go.Figure()
for amount, label, color in [("half", f"{len(half)} names", GREY), ("all", f"{len(train_names)} names", RED)]:
    values = [more[name][amount] for name in more]
    fig.add_bar(name=label, x=list(more), y=values, marker_color=color, text=[f"{value:.2f}" for value in values],
                textposition="outside", cliponaxis=False)
fig.update_layout(title="Half of the names against all of them", yaxis=dict(title="validation loss (lower is better)", range=[0, 2.3]),
                  barmode="group", width=760, height=400, template="plotly_white", legend=dict(x=0.99, y=0.99, xanchor="right"))
fig.show()
""")

md(r"""
Two answers:

- **The transformer does not suffer more than the others.** LLM-6 says that a transformer has very little built in and
  needs a lot of data. So we could expect it to fall behind when names are missing. Here it does not: on half of the names it
  still has the lowest loss of the three ({{more.transformer.half|.3f}}), and it even beats the bigram that has all of them
  ({{comparison.bigram.mean|.3f}}). Dropout and early stopping hold its many parameters back. And its rival, an MLP, has
  hardly more built in.
- **More names are a sure gain, the architecture is not.** With the second half of the names the transformer gets better by
  {{bootstrap.more_names.gap|.3f}}, and the interval ({{bootstrap.more_names.low|.3f}} to {{bootstrap.more_names.high|.3f}})
  stays above 0. Changing the MLP with help into a transformer gave {{bootstrap.mlp_helped.gap|.3f}}, and there 0 was inside.
  The transformer on half of the names ({{more.transformer.half|.3f}}) does not even reach the MLP on all of them
  ({{comparison.mlp_helped.mean|.3f}}).

An architecture decides how well you use the text you have. It does not replace text you do not have. That is why LLM-7 spent
most of its time on the data.
""")

# ================================================================ 6. inside
md(r"""
---
## 6. A look inside: how does it write «-յան»?

First one validation name, «{{attention.example}}», and the four heads of block 1. A row is a letter that has just been read;
from it the model guesses the next one. The colours of a row say where the head looked.
""")

code(r"""
model = main_run["model"]
example = val_names[0]
ids = torch.tensor([[END] + encode(example)])
with torch.no_grad():
    model(ids)
grids = model.blocks[0].attention.last_weights[0]                       # (heads, positions, positions)

tokens = [f"{i}:{token}" for i, token in enumerate(decode(ids[0]))]     # numbered, because letters repeat
fig = make_subplots(rows=1, cols=4, shared_yaxes=True, horizontal_spacing=0.02, subplot_titles=[f"head {h}" for h in range(1, 5)])
for h in range(4):
    fig.add_heatmap(z=grids[h].numpy(), x=tokens, y=tokens, zmin=0, zmax=1, colorscale=[[0, "white"], [1, BLUE]], showscale=h == 3,
                    hovertemplate="after reading %{y}<br>looks at %{x}: %{z:.2f}<extra></extra>", row=1, col=h + 1)
fig.update_yaxes(autorange="reversed")
fig.update_yaxes(title_text="has just read", row=1, col=1)
fig.update_layout(title=f"«{example}», block 1: where each head looks", width=1080, height=360, template="plotly_white")
fig.show()
""")

md(r"""
One name can mislead. So we average over all validation names that end in «-յան», and ask one question: at the moment when
the model writes յ, ա, ն and the final dot, how far back does block 1 look?
""")

code(r"""
@torch.no_grad()
def look_back(run, farthest=5):
    '''Rows: what is written next (յ, ա, ն, stop). Columns: how many letters back block 1 looks, averaged over heads and names.'''
    run["model"](val_inputs[yan_rows])
    weights = run["model"].blocks[0].attention.last_weights.mean(dim=1)     # average of the heads: (names, positions, positions)
    table = torch.zeros(4, farthest + 1)
    for grid, row in zip(weights, yan_rows):
        for step in range(4):
            position = len(val_names[row]) - 3 + step                       # the last letter read before this step
            for back in range(farthest + 1):
                if position - back >= 0:
                    table[step, back] += grid[position, position - back]
    return table / len(yan_rows)


steps = ["writes յ", "writes ա (has read յ)", "writes ն (has read յա)", "stops (has read յան)"]
distances = ["the last letter", "1 before it", "2 before it", "3 before it", "4 before it", "5 before it"]
tables = [look_back(run) for run in gpt_runs]
fig = go.Figure(go.Heatmap(z=tables[0].numpy(), x=distances, y=steps, zmin=0, zmax=1, colorscale=[[0, "white"], [1, BLUE]],
                           text=[[f"{value:.0%}" for value in line] for line in tables[0].tolist()], texttemplate="%{text}"))
fig.update_yaxes(autorange="reversed")
fig.update_layout(title=f"Block 1, average of 4 heads and {len(yan_rows)} names: how far back it looks",
                  width=860, height=330, template="plotly_white")
fig.show()

print("weight on the letter յ, for the three seeds:")
print("   before writing ն:  ", [f"{table[2, 1]:.0%}" for table in tables])
print("   before stopping:   ", [f"{table[3, 2]:.0%}" for table in tables])
""")

md(r"""
**Read the last two rows.** To write «ն» the model looks one letter back, to stop it looks two letters back. Both times that
is the same letter: **«յ»**. In the last row it skips «ա», its neighbour, almost completely.

That is the right letter to check. [47] counted it: after «ան» a name ends in 83% of the cases, after «յան» in 99%. The «յ»
makes the difference, and all three seeds found it.

Before «յ» itself the picture is spread out. No single letter says that the stem is finished.

### Does it use what it looks at?

A weight shows where a head looked, not why the model answered (LLM-4, "Careful: attention weights are not explanations"). To
test the why, change something and watch the answer. We replace the «յ» of the ending by another letter («տան», «րան», ...)
and measure how sure the model is that the name is over. As a control we do the same to the letter **before** «յ».
""")

code(r"""
common = sorted(symbols[1:], key="".join(train_names).count, reverse=True)[:10]         # the ten most common letters
last_position = torch.tensor([len(val_names[row]) for row in yan_rows])                  # where the final ն stands


@torch.no_grad()
def stop_probability(model, letter_from_end=None):
    '''P(stop) after the final ն, averaged over names. One letter, counted from the end, can be replaced by the common letters.'''
    line = torch.arange(len(yan_rows))
    found = []
    for letter in common if letter_from_end else [None]:
        ids = val_inputs[yan_rows].clone()
        changed = torch.ones(len(yan_rows), dtype=torch.bool)
        if letter_from_end:
            place = last_position + 1 - letter_from_end
            changed = ids[line, place] != id_of[letter]                 # replacing a letter by itself does not count
            ids[line, place] = id_of[letter]
        stop = model(ids)[line, last_position].softmax(dim=-1)[:, END]
        found.append(stop[changed])
    return float(torch.cat(found).mean())


print("the common letters:", " ".join(common))
print(f"\n{'P(stop) after the final ն':<36}" + "".join(f"  seed {seed}" for seed in SEEDS))
stop = {}
for label, letter in [("the name as it is", None), ("another letter in place of յ", 3), ("another letter in place before յ", 4)]:
    stop[label] = [stop_probability(run["model"], letter) for run in gpt_runs]
    print(f"{label:<36}" + "".join(f"  {value:>7.1%} " for value in stop[label]))
""")

md(r"""
Without «յ» the model goes on writing: {{stop.original.0|.0%}} falls to {{stop.without_j.0|.0%}} (seed 509). The letter
before it does not matter ({{stop.control.0|.0%}}). So here the picture and the experiment agree: the model stops **because**
it has read «յան». «ան» alone is not enough.

We claim no more than that. For block 2 the grids look different from seed to seed, and a grid alone would not tell us what
they do.
""")

# ================================================================ 7. knobs
md(r"""
---
## 7. The knobs, and what the model recites

We ask for 1,000 names at five settings of temperature and top-p (LLM-2), and sort every name into one of four boxes:

- **new**: in neither list, written for the first time;
- **repeat**: in neither list, but already written in this batch;
- **copied**: one of the 551 training names;
- **real, never seen**: one of the 138 validation names.

> **Predict before you run.** Which setting copies the most: temperature 0.5, 1 or 1.5?
""")

code(r"""
train_set, val_set = set(train_names), set(val_names)


def sort_names(written):
    '''How many of these names are new, repeats, copied from training, or real names from the validation set.'''
    boxes = {"new": 0, "repeat": 0, "copied": 0, "real, never seen": 0}
    seen = set()
    for name in written:
        if name in train_set:
            boxes["copied"] += 1
        elif name in val_set:
            boxes["real, never seen"] += 1
        elif name in seen:
            boxes["repeat"] += 1
        else:
            boxes["new"] += 1
        seen.add(name)
    return boxes


settings = [(0.5, 1.0), (1.0, 1.0), (1.5, 1.0), (1.0, 0.9), (1.5, 0.9)]
knobs = []
for temperature, top_p in settings:
    written = write_names(model, 1000, temperature, top_p)
    knobs.append({"temperature": temperature, "top_p": top_p, **sort_names(written),
                  "share_yan": sum(name.endswith("յան") for name in written) / 1000,
                  "length": sum(len(name) for name in written) / 1000, "examples": written[:7]})
    print(f"temperature {temperature}, top-p {top_p}:  -յան {knobs[-1]['share_yan']:.0%}, {knobs[-1]['length']:.1f} letters on average")
    print("    " + ", ".join(name.capitalize() for name in written[:7]))
""")

code(r"""
labels = [f"T = {row['temperature']}, top-p = {row['top_p']}" for row in knobs]
fig = go.Figure()
for box, color in [("new", BLUE), ("repeat", GREY), ("copied", RED), ("real, never seen", ORANGE)]:
    values = [row[box] for row in knobs]
    fig.add_bar(name=box, y=labels, x=values, orientation="h", marker_color=color, text=values, textposition="outside", cliponaxis=False)
fig.update_layout(barmode="group", title="1,000 names at each setting", xaxis_title="names", yaxis=dict(autorange="reversed"),
                  width=900, height=560, template="plotly_white", legend=dict(orientation="h", y=1.06, x=0.4))
fig.show()
""")

md(r"""
- **Temperature 0.5** plays safe: {{knobs.cold.copied|d}} copies and {{knobs.cold.repeat|d}} repeats in 1,000 names. The
  safest name is one that the model has already read.
- **Temperature 1** is the model's own distribution: {{knobs.plain.new|d}} new names, {{knobs.plain.copied|d}} copies.
- **Temperature 1.5** gives {{knobs.hot.copied|d}} copies, but only {{knobs.hot.share_yan|.0%}} of the names still end in
  «-յան», and some fall apart.
- **Top-p 0.9 repairs the hot setting**: with the long tail cut off, {{knobs.hot_cut.share_yan|.0%}} end in «-յան» again, and
  still only {{knobs.hot_cut.copied|d}} are copies.

### Is a copy a sign of memorisation?

Not by itself. «Բալյան» is a likely name, and a model that has understood surnames will write likely names, also ones from
the list. We need to know how many real names a model writes **without** having read them.

Part 5.5 left us the right models: they read one half of the training names and never saw the other half. Both halves were
picked at random, so luck treats them alike. If the model writes more names from the half it read, that is memory.

And we do not have to roll dice. The probability of a whole name is the product of the probabilities of its guesses, which is
`e^-(sum of its surprises)`. Add this up over a list, and you know how many of its names to expect.
""")

code(r"""
@torch.no_grad()
def expected_names(model, name_list, how_many=1000):
    '''How many of these names do we expect among `how_many` names written at temperature 1?'''
    inputs, targets = make_batch(name_list)
    surprises = F.cross_entropy(model(inputs).transpose(1, 2), targets, ignore_index=IGNORE, reduction="none")
    name_probability = (-surprises.sum(dim=1)).exp()
    return float(how_many * name_probability.sum())


# first a check: does this agree with the counting above?
print(f"our model, 551 training names: {expected_names(model, train_names):.0f} expected in 1,000, {knobs[1]['copied']} counted at temperature 1")

never_read = train_names[len(half):]
print(f"\nthe half-models, in 1,000 names:      from the {len(half)} they read   from the {len(never_read)} they never saw")
recite = {"careful": []}
for seed, run in zip(SEEDS, half_runs):
    recite["careful"].append({"read": expected_names(run["model"], half), "never_read": expected_names(run["model"], never_read)})
    print(f"   seed {seed} {recite['careful'][-1]['read']:>40.0f} {recite['careful'][-1]['never_read']:>31.0f}")
""")

md(r"""
So a part of the copies is not memory at all: the models also write {{recite.careful_never_read|.0f}} names out of 1,000 that
they never saw (average of the three seeds). But {{recite.careful_read|.0f}} come from the half they read. Even with dropout
and early stopping the model remembers a little.

Now we take the brakes off. LLM-7 told us how ("It recites, and it leaks"): train too long. We train on the same half,
without dropout, and keep the **last** epoch instead of the best one.

> **Predict before you run.** How do the two numbers change?
""")

code(r"""
no_brakes = train(half, epochs=28, dropout=0.0)["last_model"]
recite["no_brakes"] = {"read": expected_names(no_brakes, half), "never_read": expected_names(no_brakes, never_read)}
print(f"without brakes: training loss {evaluate(no_brakes, *make_batch(half)):.2f}, "
      f"validation loss {evaluate(no_brakes, val_inputs, val_targets):.2f}")

average = {key: sum(row[key] for row in recite["careful"]) / 3 for key in ["read", "never_read"]}
fig = go.Figure()
for key, label, color in [("read", "from the half it read", RED), ("never_read", "from the half it never saw", BLUE)]:
    values = [average[key], recite["no_brakes"][key]]
    fig.add_bar(name=label, x=["dropout, best epoch", "no dropout, last epoch"], y=values, marker_color=color,
                text=[f"{value:.0f}" for value in values], textposition="outside", cliponaxis=False)
fig.update_layout(title="Real surnames expected in 1,000 written names", yaxis_title="names", barmode="group",
                  width=760, height=400, template="plotly_white", legend=dict(x=0.02, y=0.98))
fig.show()
""")

md(r"""
Without brakes the model writes {{recite.no_brakes.read|.0f}} names from the half it read, and
{{recite.no_brakes.never_read|.0f}} from the half it never saw. It did not get better at surnames: its validation loss is
worse. It got better at **these** surnames.

This is LLM-7's "it recites" as a number. The same question is asked about big models: is the model more certain about a text
that it has read than about a similar one that it has not? It is called **membership inference**.
""")

# ================================================================ 8. GPT-2
md(r"""
---
## 8. What separates this from GPT-2?

| | our model | GPT-2 small | where the number is from |
|---|---|---|---|
| tokens in the vocabulary | 39 | 50,257 | LLM-3 |
| context | 15 tokens | 1,024 tokens | LLM-7 |
| blocks | 2 | 12 | LLM-5 |
| heads x width of a head | 4 x 12 = 48 | 12 x 64 = 768 | LLM-5 |
| parameters | {{model.parameters|,d}} | 124,439,808 | LLM-5 |
| share of the token table | {{model.token_table_share|.0%}} | 31% | LLM-3, LLM-6 |
| training text | 551 names | about 8 million web pages, 40 GB | LLM-7 |
| tokens read in training | {{model.tokens_read|,d}} (the same names, {{training.best_epoch|d}} times) | about 33 billion, in Karpathy's reproduction | LLM-7 |
| tokens read per parameter | {{model.tokens_per_parameter|.1f}} | about {{model.gpt2_tokens_per_parameter|.0f}} | the two rows above |
| loss before training | ln 39 = 3.66 | ln 50,257 = 10.82 | part 3 |

**What is the same:** the mask, attention, the pre-norm block, the tied head, the loss, the training loop, the sampling. If
you change four numbers in `TinyGPT(...)` and the size of two tables, you have GPT-2's shape.

**What is different:** scale, and above all text. Our model stopped getting better because the names ran out, not because the
training was too short. The 33 billion tokens are about {{model.token_ratio_rounded|,d}} times ours, and ours are the same
5,208 again and again.
""")

md(r"""
The numbers of this run go into a file, so that they can be compared later.
""")

code(r"""
# the numbers of this run, for the text of this notebook and for later comparisons
bigram_row, mlp_row, helped_row, gpt_row = rows[1:]
tokens_read = main_run["best_epoch"] * n_train_guesses
first_yan = next(page for page in diary if page["share_yan"] > 0.5)

record = {
    "about": "written by the last code cell of xx_tiny_armenian_gpt_solution.ipynb",
    "torch": torch.__version__,
    "threads": torch.get_num_threads(),
    "seeds": SEEDS,
    "data": {
        "train_names": len(train_names),
        "val_names": len(val_names),
        "train_guesses": n_train_guesses,
        "val_guesses": n_val_guesses,
    },
    "model": {
        "parameters": n_parameters,
        "by_hand": by_hand,
        "mlp_share_of_a_block": mlp_share,
        "token_table_share": model.token_table.weight.numel() / n_parameters,
        "parameters_per_guess": n_parameters / n_train_guesses,
        "tokens_read": tokens_read,
        "tokens_per_parameter": tokens_read / n_parameters,
        "gpt2_tokens_per_parameter": 33e9 / gpt2_parameters,
        "token_ratio_rounded": int(round(33e9 / tokens_read, -4)),
    },
    "start": {"uniform": uniform_loss, "measured": start_loss, "default_tables": loud_loss},
    "training": {
        "train_history": train_history,
        "val_history": main_run["val_history"],
        "best_epoch": main_run["best_epoch"],
        "best_val": main_run["best_val"],
        "last_train": train_history[-1],
        "last_val": main_run["val_history"][-1],
        "first_yan_epoch": first_yan["epoch"],
        "first_yan_share": first_yan["share_yan"],
        "diary": [{**page, "names": page["names"][:10]} for page in diary],
    },
    "comparison": {
        "bigram": bigram_row,
        "mlp_47": mlp_row,
        "mlp_helped": helped_row,
        "transformer": gpt_row,
        "best_epochs": [run["best_epoch"] for run in gpt_runs],
        "weights_ratio": n_parameters / mlp_row["parameters"],
        "gap_bigram_mlp": bigram_row["mean"] - mlp_row["mean"],
        "gap_to_47": mlp_row["mean"] - gpt_row["mean"],
        "gap_to_helped": helped_row["mean"] - gpt_row["mean"],
        "steps_ratio": (bigram_row["mean"] - mlp_row["mean"]) / (mlp_row["mean"] - gpt_row["mean"]),
        "explained_share": (mlp_row["mean"] - helped_row["mean"]) / (mlp_row["mean"] - gpt_row["mean"]),
    },
    "bootstrap": {
        "mlp_47": bootstrap["MLP of [47]"],
        "mlp_helped": bootstrap["MLP with help"],
        "more_names": bootstrap["more names"],
    },
    "where": {
        "bigram": by_part["bigram"],
        "mlp": by_part["MLP with help"],
        "transformer": by_part["transformer"],
        "first_letter": {name: by_part[name]["first letter"] for name in ["bigram", "transformer"]},
    },
    "more": {
        "half_names": len(half),
        "bigram": more["bigram"],
        "mlp": more["MLP with help"],
        "transformer": more["transformer"],
    },
    "attention": {"example": example, "names": len(yan_rows), "look_back": [table.tolist() for table in tables]},
    "stop": {
        "original": stop["the name as it is"],
        "without_j": stop["another letter in place of յ"],
        "control": stop["another letter in place before յ"],
    },
    "knobs": dict(zip(["cold", "plain", "hot", "cut", "hot_cut"], knobs)),
    "recite": {**recite, "careful_read": average["read"], "careful_never_read": average["never_read"]},
    "runtime": {"training_s": training_seconds, "notebook_s": time.perf_counter() - notebook_start},
}
results = Path("results/tiny_gpt.json")
results.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"trained for {training_seconds:.0f} s, the whole notebook took {time.perf_counter() - notebook_start:.0f} s")
print("numbers saved in", results)
""")

# ================================================================ 9. homework
md(r"""
---
## 9. Homework

Every task ends with a number or an `assert`, so that you can check yourself. 🧀 easy, 🧀🧀 medium, 🧀🧀🧀 hard. On another
computer the losses can come out a little different. Every training takes about as long as one training above.

**1. Half of the model. 🧀** Build the model with one block instead of two. First work out by hand how many parameters are
left. Then give `train` an argument `n_blocks` and train with the three seeds.

*Check:* `assert count(TinyGPT(n_blocks=1)) == 30_960`. On our laptop the three seeds gave 1.606, 1.606 and 1.614. What did
the second block buy?

**2. Without dropout. 🧀** Train on all training names with `dropout=0.0`, three seeds, and keep the best epoch as usual.

*Check:* the mean loss should land between 1.62 and 1.66, and the best epoch comes before epoch 25 for every seed (ours:
1.636, epochs 20, 16 and 17). Compare with the MLP with help: who is ahead now?

**3. Top-k. 🧀🧀** Add the third knob of LLM-2 to `next_probabilities`: keep the `top_k` largest logits, set the others to
minus infinity, and only then divide by the temperature. Pass it through `write_names`.

*Check:* with `top_k=1` all names are the same one, `assert len(set(names)) == 1`. With `top_k=39` nothing changes: `assert
write_names(model, 1000, top_k=39) == write_names(model, 1000)`. Is the one name of `top_k=1` a new name or a copy?

**4. Take the positions away. 🧀🧀🧀** Set `position_table` to zero and freeze it (`requires_grad_(False)`). LLM-5 showed that
attention alone is blind to order, so predict first: what happens to the loss?

*Check, before training:* feed two fresh models, one with one block and one with two, the names «պողոսյան» and «սոպոաղյն»,
the same letters in another order with the same last letter. With one block the logits at the last position are the same,
`assert difference < 1e-5`. With two blocks they are not, `assert difference > 1e-3`. How does the second block find out
about the order? (Hint: what does the causal mask let position 3 see, and what position 4? LLM-3, "Or no position at all".)

*Check, after training:* our means over three seeds were 1.633 for one block and 1.607 for two. Which of them needed the
positions?

**5. Pack the names, as GPT-2 does. 🧀🧀🧀** Join all training names into one long line, `.մեխակյան.թագակչյան.դևեջյան.`, and cut
it into windows of 15 tokens. The targets are the same line, one step further. Train on these windows for 40 epochs, but
measure the validation loss as before, name by name.

*Check:* the line has 5,209 tokens, which gives `assert inputs.shape == (347, 15)`, and no filling at all. The loss gets
**worse**: ours was 1.657 on average, above 1.63 for every seed. Find two reasons. (Hint: where in the window did a name
start before, and where does it start now? And what does the window contain when a name was cut in the middle?) Why does
GPT-2 pack its documents anyway?

**Next: LLM-8 (Scaling).** From the MLP to the transformer the parameters grew almost six times and the loss hardly moved.
Twice the names did move it. We read {{model.tokens_per_parameter|.1f}} tokens per parameter, the GPT-2 run about
{{model.gpt2_tokens_per_parameter|.0f}}. If you have money for more of one of the two, which should you buy? That question
has a formula.
""")


# ================================================================ building
def check_claims(r):
    """The sentences of the text that a rerun could make false. Each must hold in the saved run."""
    training, comparison, more, knobs, recite = r["training"], r["comparison"], r["more"], r["knobs"], r["recite"]
    gpt, helped, bigram = comparison["transformer"], comparison["mlp_helped"], comparison["bigram"]
    look_back = r["attention"]["look_back"]
    claims = {
        "3: the default tables start far worse than knowing nothing": r["start"]["default_tables"] > 3 * r["start"]["uniform"],
        "4: the training loss ends well below the validation loss, which is stuck":
            training["last_train"] < training["best_val"] - 0.1 and training["last_val"] < training["best_val"] + 0.05,
        "5.2: near 5, and the gap to [47] is larger than the seed spreads":
            4.7 < gpt["perplexity"] < 5.2 and comparison["steps_ratio"] > 4 and comparison["gap_to_47"] > max(gpt["spread"], comparison["mlp_47"]["spread"]),
        "5.3: the help explains more than half of the gap": 0.5 < comparison["explained_share"] < 1,
        "5.4: the transformer beats [47] for sure, the MLP with help not for sure":
            r["bootstrap"]["mlp_47"]["low"] > 0 and r["bootstrap"]["mlp_helped"]["low"] < 0 < r["bootstrap"]["mlp_helped"]["high"],
        "5.4: with the MLP and the transformer the stem holds more than 90% of the loss":
            min(r["where"]["mlp"]["stem share of the loss"], r["where"]["transformer"]["stem share of the loss"]) > 0.9,
        "5.5: on half of the names the transformer is the best of three and beats the bigram on all":
            more["transformer"]["half"] < min(more["mlp"]["half"], more["bigram"]["half"], bigram["mean"]),
        "5.5: the transformer on half loses to the MLP on all": more["transformer"]["half"] > helped["mean"],
        "5.5: more names are a sure gain, larger than the architecture's": r["bootstrap"]["more_names"]["low"] > 0
            and r["bootstrap"]["more_names"]["gap"] > r["bootstrap"]["mlp_helped"]["gap"],
        "5.4: once the letter յ is there, the networks pay about 0.01 or less": max(
            r["where"][name][part] for name in ["mlp", "transformer"] for part in ["ա", "ն", "stop"]) < 0.015,
        "6: most weight is on the letter յ, for every seed": all(table[2][1] > 0.6 and table[3][2] > 0.8 for table in look_back),
        "6: without յ it does not stop, the control changes nothing":
            max(r["stop"]["without_j"]) < 0.1 and min(r["stop"]["original"] + r["stop"]["control"]) > 0.95,
        "7: T = 0.5 copies most, T = 1.5 least": max(knobs.values(), key=lambda row: row["copied"]) is knobs["cold"]
            and min(knobs.values(), key=lambda row: row["copied"]) is knobs["hot"],
        "7: top-p repairs the hot setting": knobs["hot_cut"]["share_yan"] > knobs["hot"]["share_yan"] + 0.1,
        "7: every half-model writes more names that it read": all(row["read"] > row["never_read"] for row in recite["careful"]),
        "7: without brakes it recites much more": recite["no_brakes"]["read"] > 3 * recite["careful_read"],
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
    record["preparation"] = PREPARATION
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
        figure = go.Figure(data=chart["data"], layout=chart["layout"])
        output["data"]["text/html"] = figure.to_html(full_html=False, include_plotlyjs=charts == 0)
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
                    logging.FileHandler(REPO_ROOT / "logs" / "build_tiny_gpt_nb.log", encoding="utf-8")):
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
