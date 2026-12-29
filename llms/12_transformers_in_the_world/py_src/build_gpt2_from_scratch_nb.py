"""Assemble and execute llms/12_transformers_in_the_world/xx_gpt2_from_scratch_solution.ipynb: the practical for
LLM-3 to LLM-6. Students write GPT-2 small in PyTorch, load the published weights into their own code, compare every
logit with the Hugging Face model, break the model on purpose, and add a KV cache.

The notebook is executed in the `ma` kernel, and every number that the text quotes is looked up in the saved outputs
(QUOTED below): a quote that is not there stops the build. Writes the .html next to the notebook
(non_essential/notebook_to_html.py).

Run with the project venv (91 to 246 s on 2026-12-29/30, the slow runs on a busy laptop; needs GPT-2 small in the
Hugging Face cache, or downloads its 550 MB; up to 2.6 GB of RAM):
    ./ma/.venv/Scripts/python.exe llms/12_transformers_in_the_world/py_src/build_gpt2_from_scratch_nb.py
    ... build_gpt2_from_scratch_nb.py --markdown-only     # text changes: keeps the outputs, runs nothing
"""
import argparse
import logging
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

HERE = Path(__file__).resolve()
CH = HERE.parents[1]
REPO_ROOT = HERE.parents[3]
OUT = CH / "xx_gpt2_from_scratch_solution.ipynb"
KERNELSPEC = {"name": "python3", "display_name": "Python 3", "language": "python"}
CELLS = []
log = logging.getLogger("build_gpt2_from_scratch_nb")


def md(src):
    CELLS.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    CELLS.append(nbf.v4.new_code_cell(src.strip("\n")))


# ================================================================ 0. what we build
md(r"""
# GPT-2 from scratch: open the box

*The practical for LLM-3 to LLM-6. Slides: `LLM3_embeddings_position.pdf`, `LLM4_attention.pdf`,
`LLM5_transformer_block.pdf`, `LLM6_transformers_in_the_world.pdf`.*

Since video 04 we have been calling a box: text goes in, text comes out. We gave it tools, documents and a voice, and
never looked inside. Today we build the box ourselves, piece by piece in the order of the lectures, and put the weights
that OpenAI published for GPT-2 small (2019) into our own code.

**How will we know that it is right?** The slides already hold the answers:

| lecture | the number our code must give | part |
|---|---|---|
| LLM-4 | creature's row of the toy: (0, 0.48, 0.48, 0.08) | 3 |
| LLM-5 | one block has 7,087,872 weights, the whole model 124,439,808 | 5, 6 |
| LLM-6 | "The cat sat on the": floor 7.64%, bed 6.53%, logits near -80 | 7 |
| LLM-5 | creature looks at fluffy with weight 0.62 | 10 |

And the strictest test, in part 7: every logit at every position, next to the Hugging Face model's.

1. **The weights file**: what is in it, and which lecture each piece belongs to.
2. **Tokens and positions become vectors** (LLM-3).
3. **One head** and the causal mask (LLM-4).
4. **Twelve heads at once** (LLM-5).
5. **The block**: LayerNorm, MLP, residual stream (LLM-5).
6. **The whole model** (LLM-6), still with random weights.
7. **The real weights**, and the comparison.
8. **Break it on purpose**: which piece does what, as a number.
9. **Writing text**, first the slow way, then with a KV cache (LLM-6).
10. **Look at one real head** (LLM-5).
11. **Homework.**

> **Running it.** No key, no GPU, no cost. The first run downloads GPT-2 small (about 550 MB). After that the whole
> notebook takes about two minutes on a laptop, four if the laptop is busy with other things. It needs up to 2.6 GB of RAM,
> at the moment when two GPT-2 are loaded side by side. We borrow only the tokenizer. Everything between the token IDs and the
> logits is our code.
""")

code(r"""
# ~20 s, almost all of it importing
import json
import math
import os
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"      # download over plain HTTP: the newer way gave a 404 for GPT-2 in November
os.environ["HF_HUB_VERBOSITY"] = "error"    # no reminder to log in: GPT-2 needs no account

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from huggingface_hub import hf_hub_download
from matplotlib.colors import LinearSegmentedColormap
from pypdf import PdfReader
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()
torch.set_printoptions(precision=2, sci_mode=False, linewidth=110)

torch.set_num_threads(2)           # two threads: with more, small passes stall whenever other programs are busy
torch.set_grad_enabled(False)      # today we only run the model; nothing is trained, so no gradients are kept
torch.manual_seed(509)

RED, BLUE, GREY = "#D90012", "#0033A0", "#9AA0A6"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
print("torch", torch.__version__, "| transformers", transformers.__version__)
""")

# ================================================================ 1. the weights file
md(r"""
---
## 1. The weights file

A published model is two things: a small file of settings and a big file of numbers. There is no code in either.
""")

code(r"""
# the first time: a few minutes of download; later: ~1 s
WEIGHTS = hf_hub_download("gpt2", "model.safetensors")
CONFIG = json.loads(Path(hf_hub_download("gpt2", "config.json")).read_text(encoding="utf-8"))

print(f"model.safetensors: {os.path.getsize(WEIGHTS) / 1e6:.0f} MB")
for name in ("vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "activation_function"):
    print(f"{name:<20} {CONFIG[name]}")
""")

md(r"""
You know all of these: 50,257 tokens (LLM-1), 1,024 slots (LLM-3), 768 numbers per vector, 12 blocks, 12 heads. The last
line waits for part 5.

Now the big file. It is a list of named tables of numbers. We read the names and shapes only, not the numbers yet.
""")

code(r"""
shapes = {}
with safe_open(WEIGHTS, framework="pt") as file:
    for name in file.keys():
        shapes[name] = tuple(file.get_slice(name).get_shape())

print(len(shapes), "tables. The ones of the first block, and the ones outside the blocks:\n")
for name, shape in shapes.items():
    if name.startswith("h.0.") or not name.startswith("h."):
        print(f"{name:<22} {shape}")
""")

md(r"""
`h.0` to `h.11` are the twelve blocks; all twelve have the same thirteen tables. Every name has a lecture:

| name in the file | what it is | lecture |
|---|---|---|
| `wte` | the token table (word token embedding), used a second time as the LM head | LLM-3, LLM-6 |
| `wpe` | the position table | LLM-3 |
| `ln_1`, `ln_2` | the two LayerNorms of a block: `weight` = the learned scale, `bias` = the learned shift | LLM-5 |
| `attn.c_attn` | `W_Q`, `W_K` and `W_V` of all twelve heads | LLM-4, LLM-5 |
| `attn.c_proj` | `W_O` | LLM-5 |
| `mlp.c_fc`, `mlp.c_proj` | `W_up` and `W_down` | LLM-5 |
| `ln_f` | the last LayerNorm, before the LM head | LLM-6 |

There is no table for the LM head. It is **tied**: the token table again (LLM-6).

> **Predict before you run.** LLM-5 says GPT-2 small has 124,439,808 parameters. We add up every number in this file.
> Do we get exactly that?
""")

code(r"""
in_the_file = sum(math.prod(shape) for shape in shapes.values())
print(f"numbers in the file: {in_the_file:>12,}")
print(f"LLM-5's count:       {124_439_808:>12,}")
print(f"too many:            {in_the_file - 124_439_808:>12,}  =  12 x 1,024 x 1,024")

with safe_open(WEIGHTS, framework="pt") as file:
    extra = file.get_tensor("h.0.attn.bias")
print("\nh.0.attn.bias, the top left corner:")
print(extra[0, 0, :5, :5].int())
""")

md(r"""
**No: 12.6 million too many.** `attn.bias` is not a bias. It is the **causal mask** of LLM-4, a triangle of ones, stored
once per block. It is fixed, nobody learned it, so it does not count as a parameter. We will build our own.

Without the twelve masks the count is exact. Here is where the parameters live, LLM-5's chart from the file itself:
""")

code(r"""
def group_of(name):
    if name.startswith("wte"):
        return "token table"
    if name.startswith("wpe"):
        return "position table"
    if ".mlp." in name:
        return "MLP, 12 blocks"
    if ".attn." in name:
        return "attention, 12 blocks"
    return "LayerNorms"


parameters = {}
for name, shape in shapes.items():
    if name.endswith(".attn.bias"):          # the stored masks (".attn.bias", not "c_attn.bias")
        continue
    parameters[group_of(name)] = parameters.get(group_of(name), 0) + math.prod(shape)

total = sum(parameters.values())
assert total == 124_439_808, total

groups = sorted(parameters, key=parameters.get)
fig, ax = plt.subplots(figsize=(8, 2.6))
bars = ax.barh(groups, [parameters[group] for group in groups], color=BLUE)
ax.bar_label(bars, labels=[f"{parameters[group]:,} ({parameters[group] / total:.1%})" for group in groups], padding=4)
ax.set_xlim(0, 1.45 * max(parameters.values()))
ax.xaxis.set_visible(False)
ax.spines["bottom"].set_visible(False)
ax.set_title(f"GPT-2 small: {total:,} parameters", loc="left")
plt.tight_layout()
plt.show()
""")

md(r"""
### Two traps in this file

**Trap 1: the matrices lie on their side.** LLM-4 wrote q = `W_Q` e, and then in code, with one token per
row, `X @ Wq`, where `Wq` is `W_Q` transposed. GPT-2's file uses the second form (its old layer class is called `Conv1D`).
PyTorch's own layer, `nn.Linear`, stores the first form. So every matrix has to be **transposed** on its way into an
`nn.Linear`.

**Trap 2: three matrices in one.** `c_attn` is 768 x 2,304, and 2,304 = 3 x 768: `W_Q`, `W_K` and `W_V` side by side. Inside
each of the three, the twelve heads lie side by side, 64 columns per head.
""")

code(r"""
with safe_open(WEIGHTS, framework="pt") as file:
    c_attn = file.get_tensor("h.0.attn.c_attn.weight")

print("in the file:            ", tuple(c_attn.shape))
print("nn.Linear(768, 2304):   ", tuple(nn.Linear(768, 2304).weight.shape), "  <- the other way round")

# 1. cut the 2,304 columns into three
W_Q_all, W_K_all, W_V_all = c_attn.split(768, dim=1)
print("W_Q of all twelve heads:", tuple(W_Q_all.shape))

# 2. head 0 owns the first 64 columns, head 1 the next 64, ...
print("W_Q of head 0:          ", tuple(W_Q_all[:, 0:64].shape), "  <- LLM-4's W_Q, transposed")
""")

# ================================================================ 2. tokens and positions
md(r"""
---
## 2. Tokens and positions become vectors (LLM-3)

The tokenizer turns text into IDs. This is the only part we borrow.
""")

code(r"""
# ~3 s
tokenizer = AutoTokenizer.from_pretrained("gpt2")


def to_ids(text):
    return torch.tensor(tokenizer(text)["input_ids"])


def to_tokens(ids):
    return [tokenizer.decode([number]) for number in ids.tolist()]


cat = to_ids("The cat sat on the")
print("IDs:   ", cat.tolist())
print("tokens:", to_tokens(cat))
""")

md(r"""
Two tables, two lookups, one sum. "Embedding" sounds like a computation, and it is only picking rows.
""")

code(r"""
with safe_open(WEIGHTS, framework="pt") as file:
    token_table = file.get_tensor("wte.weight")
    position_table = file.get_tensor("wpe.weight")

# 1. each token's row
token_vectors = token_table[cat]

# 2. each slot's row: slot 0, 1, 2, 3, 4
slots = torch.arange(len(cat))
position_vectors = position_table[slots]

# 3. added together: this is what enters the first block
X = token_vectors + position_vectors

print("token table:   ", tuple(token_table.shape))
print("token vectors: ", tuple(token_vectors.shape), " one row per token of the sentence")
print("X:             ", tuple(X.shape))
print("\n' cat', its first four numbers:")
print("  token row    ", token_vectors[1, :4])
print("  + slot 1     ", position_vectors[1, :4])
print("  = enters     ", X[1, :4])
""")

md(r"""
LLM-3 opened with a dog and a man. The check, on the real table:
""")

code(r"""
dog_bites = to_ids("The dog bites the man")
man_bites = to_ids("The man bites the dog")
print("the same IDs, in another order:", sorted(dog_bites.tolist()) == sorted(man_bites.tolist()))

DOG = to_ids(" dog").item()
slot_1 = dog_bites.tolist().index(DOG)
slot_2 = man_bites.tolist().index(DOG)
print("' dog' sits in slot", slot_1, "and in slot", slot_2)


def enters_block_1(ids):
    return token_table[ids] + position_table[torch.arange(len(ids))]


token_rows = (token_table[dog_bites][slot_1] - token_table[man_bites][slot_2]).abs().max()
with_slots = (enters_block_1(dog_bites)[slot_1] - enters_block_1(man_bites)[slot_2]).abs().max()
print(f"largest difference between the two dogs, token rows only:  {token_rows:.2f}")
print(f"largest difference between the two dogs, positions added:  {with_slots:.2f}")
""")

md(r"""
Without the position table both sentences are the same five vectors. Part 8 switches it off and looks at what that does to
the whole model.
""")

# ================================================================ 3. one head
md(r"""
---
## 3. One head, by hand (LLM-4)

First on LLM-4's toy, so that you can check every number against the slides: three words, four numbers each, read as
[adjective, fluffy, blue, noun]. The matrices are the ones from the frame "Run the 10 lines on the toy".
""")

code(r"""
toy_X = torch.tensor([[1., 1., 0., 0.],            # fluffy
                      [1., 0., 1., 0.],            # blue
                      [0., 0., 0., 2.]])           # creature

# tokens are rows, so every matrix is the slide's matrix transposed (.T): 4 numbers in, d_k numbers out
toy_W_Q = torch.tensor([[0.5, 0., 0., 1.], [0., 0.5, 0.5, 0.5]]).T
toy_W_K = torch.tensor([[1., 0., 0., 0.], [0., 0.5, 0.5, -0.5]]).T
toy_W_V = torch.diag(torch.tensor([0., 1., 1., 1.])).T

# 1. three views of every word
Q = toy_X @ toy_W_Q
K = toy_X @ toy_W_K
V = toy_X @ toy_W_V
print("Q, what each word asks:\n", Q)
print("K, what each word answers:\n", K)
""")

code(r"""
# 2. every query against every key, divided by the square root of d_k = 2
d_k = Q.shape[1]
scores = Q @ K.T / math.sqrt(d_k)
print("scores (rows ask, columns answer):\n", scores)

# 3. softmax: each row becomes weights that add up to 1
weights = scores.softmax(dim=1)
print("weights:\n", weights)

# 4. each word's blend of the values
output = weights @ V
print("output:\n", output)

slide = torch.tensor([[0, 0.41, 0.41, 0.34], [0, 0.41, 0.41, 0.34], [0, 0.48, 0.48, 0.08]])
assert torch.allclose(output, slide, atol=0.005), "this is not the slide's result"
""")

md(r"""
The last row is creature's result from the slides, (0, 0.48, 0.48, 0.08): a fluffy, blue creature.

### The causal mask

GPT-2 writes from left to right, so no token may look at a later one.

> **Predict before you run.** We hide the future. What are fluffy's three weights now? Does creature's row change?
""")

code(r"""
# 1. True = this column is in the row's future
n = len(toy_X)
future = torch.ones(n, n, dtype=torch.bool).triu(diagonal=1)
print("the future:\n", future)

# 2. minus infinity BEFORE the softmax
masked_scores = scores.masked_fill(future, -torch.inf)
print("masked scores:\n", masked_scores)

# 3. e to the minus infinity is 0, and every row still adds up to 1
print("weights:\n", masked_scores.softmax(dim=1))
""")

md(r"""
Fluffy is the first word, so it can only look at itself: (1, 0, 0). Creature is the last one, it had no future to lose, and
its row is the same as before.

All of LLM-4 in one function. It is the slide's ten lines plus the mask:
""")

code(r"""
def one_head(X, W_Q, W_K, W_V, causal=True):
    # 1. three views of every token
    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V

    # 2. every query against every key, scaled
    d_k = Q.shape[1]
    scores = Q @ K.T / math.sqrt(d_k)

    # 3. hide the future
    if causal:
        n = len(X)
        future = torch.ones(n, n, dtype=torch.bool).triu(diagonal=1)
        scores = scores.masked_fill(future, -torch.inf)

    # 4. weights, then the blend of the values
    weights = scores.softmax(dim=1)
    return weights @ V, weights


# check 1: without the mask, the same output as step by step
output_again, _ = one_head(toy_X, toy_W_Q, toy_W_K, toy_W_V, causal=False)
assert torch.allclose(output_again, output)

# check 2: LLM-4's frame "By hand: the mask on creature's grid", where a query and a key are one number each
noun_asks = torch.tensor([[0., 0., 0., 1.]]).T
adjective_answers = torch.tensor([[1., 0., 0., 0.]]).T
_, grid = one_head(toy_X, noun_asks, adjective_answers, toy_W_V)
print(grid)
assert torch.allclose(grid, torch.tensor([[1, 0, 0], [0.5, 0.5, 0], [0.47, 0.47, 0.06]]), atol=0.005)
""")

# ================================================================ 4. twelve heads
md(r"""
---
## 4. Twelve heads at once (LLM-5)

GPT-2 runs twelve of these heads side by side, 64 numbers each. A loop over `one_head` would do. Everybody does it in one
matrix product instead, and the price is one confusing step: cutting a row of 768 numbers into twelve pieces of 64.

The same step on something small: 2 tokens, 6 numbers each, for 2 heads of 3 numbers.
""")

code(r"""
small = torch.tensor([[10, 11, 12, 13, 14, 15],          # token 1
                      [20, 21, 22, 23, 24, 25]])         # token 2

# 1. cut each row into heads:  (tokens, heads, numbers)
cut = small.view(2, 2, 3)
print("cut:\n", cut)

# 2. swap the first two axes:  (heads, tokens, numbers)
by_head = cut.transpose(0, 1)
print("by head:\n", by_head)
""")

md(r"""
Now the first axis is the head, and each head has its own small table with one row per token, exactly what `one_head` works on.
Matrix products in PyTorch use the last two axes and repeat over the rest, so twelve heads cost one line.

> **Predict before you run.** `small.view(2, 2, 3)` has the shape (heads, tokens, numbers) already, because both are 2. Can we
> skip the swap? What would head 1 get?
""")

code(r"""
print("without the swap, head 1 gets:\n", small.view(2, 2, 3)[0])
print("with the swap, head 1 gets:\n", by_head[0])
""")

md(r"""
Without the swap "head 1" holds all of token 1 and nothing of token 2. The shape is right and the content is wrong, and
PyTorch says nothing. Most bugs in this kind of code look like that, and it is why we check every piece against a number.

The real thing. `W_QKV` is `c_attn`: one layer that makes all queries, keys and values in one go.
""")

code(r"""
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=768, n_heads=12, context=1024):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads                         # 64
        self.divide_by = math.sqrt(self.d_k)                  # 8
        self.W_QKV = nn.Linear(d_model, 3 * d_model)          # W_Q, W_K, W_V of all heads
        self.W_O = nn.Linear(d_model, d_model)
        future = torch.ones(context, context, dtype=torch.bool).triu(diagonal=1)
        self.register_buffer("future", future, persistent=False)      # part of the module, but not a parameter

    def three_views(self, x):
        # (tokens, 768) -> Q, K and V, each (heads, tokens, 64)
        views = []
        for big in self.W_QKV(x).chunk(3, dim=-1):
            cut = big.view(len(x), self.n_heads, self.d_k)
            views.append(cut.transpose(0, 1))
        return views

    def attention_weights(self, Q, K):
        # (heads, tokens, tokens): who looks at whom, one grid per head
        n = Q.shape[1]
        scores = Q @ K.transpose(-2, -1) / self.divide_by
        scores = scores.masked_fill(self.future[:n, :n], -torch.inf)
        return scores.softmax(dim=-1)

    def forward(self, x):
        # 1. all heads at once
        Q, K, V = self.three_views(x)
        blends = self.attention_weights(Q, K) @ V             # (heads, tokens, 64)

        # 2. the twelve answers side by side: 12 x 64 = 768 numbers per token
        side_by_side = blends.transpose(0, 1).reshape(len(x), -1)

        # 3. W_O mixes them into one update
        return self.W_O(side_by_side)
""")

md(r"""
Check it against `one_head`. We give it the real matrices of block 1 and compare all twelve heads. (In the real block a LayerNorm
comes first. For checking the cutting, any input will do, so we take `X` from part 2.)
""")

code(r"""
attention = MultiHeadAttention()
with safe_open(WEIGHTS, framework="pt") as file:
    attention.W_QKV.weight.copy_(file.get_tensor("h.0.attn.c_attn.weight").T)       # trap 1: transposed
attention.W_QKV.bias.zero_()                                                        # one_head has no biases

# 1. all twelve at once
Q, K, V = attention.three_views(X)
all_heads = attention.attention_weights(Q, K) @ V
print("all heads:", tuple(all_heads.shape), "= (heads, tokens, numbers)")

# 2. one by one, with the function from part 3
largest = 0
for head in range(12):
    columns = slice(64 * head, 64 * (head + 1))
    alone, _ = one_head(X, W_Q_all[:, columns], W_K_all[:, columns], W_V_all[:, columns])
    largest = max(largest, (alone - all_heads[head]).abs().max().item())
print(f"largest difference over the twelve heads: {largest:.7f}")
assert largest < 1e-4
""")

md(r"""
The difference is not exactly zero because the two ways add the same numbers up in a different order, and every addition of
32-bit numbers rounds a little. Remember this for part 7.
""")

# ================================================================ 5. the block
md(r"""
---
## 5. The block (LLM-5)

Three small pieces are missing: LayerNorm, the MLP and the residual stream.

**LayerNorm** gives every token's vector mean 0 and spread 1, then applies a learned scale and shift. LLM-5 did it by hand for
creature, (0, 0.47, 0.47, 2.13).
""")

code(r"""
class LayerNorm(nn.Module):
    def __init__(self, d_model=768):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d_model))
        self.shift = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        # each token on its own numbers: the last axis, never across tokens
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)       # divide by n, not n - 1
        normalised = (x - mean) / torch.sqrt(variance + 1e-5)        # 1e-5: never divide by zero
        return self.scale * normalised + self.shift


creature = torch.tensor([0, 0.47, 0.47, 2.13])
print("creature normalised:", LayerNorm(4)(creature))
assert torch.allclose(LayerNorm(4)(creature), torch.tensor([-0.95, -0.37, -0.37, 1.68]), atol=0.005)
""")

md(r"""
**The MLP**: up to 3,072 numbers, a nonlinearity, down to 768. The slides drew it with ReLU and said that GPT-2 uses GELU, a
smoothed one. The settings file calls it `gelu_new`: a formula with a tanh that is almost, but not exactly, GELU. In PyTorch
that is `approximate="tanh"`.
""")

code(r"""
x = torch.tensor([-3., -1., -0.1, 0., 0.1, 1., 3.])
torch.set_printoptions(precision=4, sci_mode=False)
print("x              ", x)
print("ReLU           ", F.relu(x))
print("GELU           ", F.gelu(x))
print("GPT-2's version", F.gelu(x, approximate="tanh"))
torch.set_printoptions(precision=2, sci_mode=False)


class MLP(nn.Module):
    def __init__(self, d_model=768):
        super().__init__()
        self.W_up = nn.Linear(d_model, 4 * d_model)
        self.W_down = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        neurons = F.gelu(self.W_up(x), approximate="tanh")
        return self.W_down(neurons)
""")

md(r"""
**The block.** LLM-5's two lines, word for word: each half reads a **normalised copy** of the stream and **adds** its update to
the stream itself.
""")

code(r"""
class Block(nn.Module):
    def __init__(self, d_model=768, n_heads=12, context=1024):
        super().__init__()
        self.norm_1 = LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads, context)
        self.norm_2 = LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x):
        x = x + self.attention(self.norm_1(x))      # tokens talk
        x = x + self.mlp(self.norm_2(x))            # each token thinks alone
        return x


def count(module):
    return sum(parameter.numel() for parameter in module.parameters())


block = Block()
print(f"attention {count(block.attention):>9,}")
print(f"MLP       {count(block.mlp):>9,}")
print(f"the block {count(block):>9,}")
print("in:", tuple(X.shape), " out:", tuple(block(X).shape))
assert count(block) == 7_087_872
""")

md(r"""
7,087,872, LLM-5's number, and the MLP is two thirds of it. The shape that comes out is the shape that went in, which is why
blocks can be stacked.
""")

# ================================================================ 6. the whole model
md(r"""
---
## 6. The whole model (LLM-6)

Two tables, twelve blocks, a last LayerNorm, and the token table again as the LM head. `stream` stops before the head, because
later we will want to look at the vectors themselves.
""")

code(r"""
class GPT2(nn.Module):
    def __init__(self, n_blocks=12, d_model=768, n_heads=12, vocabulary=50257, context=1024):
        super().__init__()
        self.token_table = nn.Embedding(vocabulary, d_model)
        self.position_table = nn.Embedding(context, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, context) for _ in range(n_blocks)])
        self.final_norm = LayerNorm(d_model)

    def embed(self, ids, first_slot=0):
        # part 9 starts at a later slot; until then it is always 0
        slots = torch.arange(first_slot, first_slot + len(ids))
        return self.token_table(ids) + self.position_table(slots)

    def stream(self, ids):
        # IDs -> one vector per token, after the last block
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return x

    def lm_head(self, x):
        # one dot product with every row of the token table: 50,257 logits
        return self.final_norm(x) @ self.token_table.weight.T

    def forward(self, ids):
        return self.lm_head(self.stream(ids))
""")

code(r"""
# ~6 s
del token_table, position_table, c_attn, W_Q_all, W_K_all, W_V_all, attention, block     # loose pieces, 200 MB of RAM

model = GPT2()
for parameter in model.parameters():
    if parameter.dim() == 2:                             # every matrix starts as small random numbers
        nn.init.normal_(parameter, mean=0, std=0.02)

logits = model(cat)
print(f"parameters: {count(model):,}")
print("logits:", tuple(logits.shape), "= (tokens, vocabulary)")
print("after 'The cat sat on the':", to_tokens(logits[-1].topk(5).indices))
assert count(model) == 124_439_808
""")

md(r"""
124,439,808 again, now from our own code. The architecture is complete, and the model knows nothing: five random tokens. What is
missing is not code.

We need a number for "knows nothing". The one from practical [47]: at every position, how surprised is the model by the
token that really comes next (minus the logarithm of its probability), averaged over a text. And its friendlier form,
**perplexity**, `e ** loss`: the model is as unsure as if it were choosing among that many equally likely tokens. The text is new, written for this notebook,
so GPT-2 cannot have seen it.
""")

code(r'''
STORY = """The bus from Yerevan to Gyumri leaves at nine in the morning. It takes about two hours, and in winter \
sometimes three, because the road goes over a high plain where the wind blows the snow across the asphalt. The driver \
knows every bend. Half of the passengers sleep, and the other half eat sunflower seeds and talk about the price of \
potatoes. When the bus stops at the only cafe on the way, everybody gets out, drinks a small cup of coffee, and \
complains that it used to be cheaper. Then the driver honks twice, and they all run back to their seats."""
story = to_ids(STORY)


def loss_on(model, ids):
    # 1. predict at every position except the last one
    logits = model(ids[:-1])
    # 2. the right answers: the same text, one step later
    targets = ids[1:]
    # 3. the average surprise, -ln p(right answer)
    return F.cross_entropy(logits, targets).item()


print(len(story), "tokens")
untrained = loss_on(model, story)
print(f"our model, random weights:       loss {untrained:.2f}, perplexity {math.exp(untrained):,.0f}")
print(f"every token equally likely:      loss {math.log(50257):.2f}, perplexity {50257:,}")
''')

md(r"""
Random weights are about as good as rolling a die with 50,257 sides. That is what training starts from (LLM-7).

One more check does not need good weights at all. **The mask must hold through all twelve blocks**: if we change the last
token, no earlier prediction may move.
""")

code(r"""
changed = cat.clone()
changed[-1] = to_ids(" sofa").item()

difference = (model(cat) - model(changed)).abs().amax(dim=1)
for token, value in zip(to_tokens(cat), difference.tolist()):
    print(f"{token!r:<8} its logits moved by {value:.6f}")
assert difference[:-1].max() < 1e-3 and difference[-1] > 0.1
""")

# ================================================================ 7. the real weights
md(r"""
---
## 7. The real weights

Now we copy OpenAI's numbers into our layers. First the map: name in the file, our parameter, and whether the file stores it on its
side (trap 1).
""")

code(r"""
def weight_map(model):
    pairs = [
        ("wte.weight", model.token_table.weight, False),
        ("wpe.weight", model.position_table.weight, False),
        ("ln_f.weight", model.final_norm.scale, False),
        ("ln_f.bias", model.final_norm.shift, False),
    ]
    for number, block in enumerate(model.blocks):
        pairs += [
            (f"h.{number}.ln_1.weight", block.norm_1.scale, False),
            (f"h.{number}.ln_1.bias", block.norm_1.shift, False),
            (f"h.{number}.attn.c_attn.weight", block.attention.W_QKV.weight, True),
            (f"h.{number}.attn.c_attn.bias", block.attention.W_QKV.bias, False),
            (f"h.{number}.attn.c_proj.weight", block.attention.W_O.weight, True),
            (f"h.{number}.attn.c_proj.bias", block.attention.W_O.bias, False),
            (f"h.{number}.ln_2.weight", block.norm_2.scale, False),
            (f"h.{number}.ln_2.bias", block.norm_2.shift, False),
            (f"h.{number}.mlp.c_fc.weight", block.mlp.W_up.weight, True),
            (f"h.{number}.mlp.c_fc.bias", block.mlp.W_up.bias, False),
            (f"h.{number}.mlp.c_proj.weight", block.mlp.W_down.weight, True),
            (f"h.{number}.mlp.c_proj.bias", block.mlp.W_down.bias, False),
        ]
    return pairs
""")

md(r"""
Then the copying. It stops if a shape does not fit, and it stops if the file holds something that we did not use. Both would
otherwise pass in silence.
""")

code(r"""
# ~5 s
def load_weights(model, path):
    pairs = weight_map(model)
    with safe_open(path, framework="pt") as file:
        # 1. copy every table into its place
        for name, ours, on_its_side in pairs:
            table = file.get_tensor(name)
            if on_its_side:
                table = table.T
            assert table.shape == ours.shape, f"{name}: {tuple(table.shape)} does not fit {tuple(ours.shape)}"
            ours.copy_(table)

        # 2. nothing may be left over, except the stored masks
        left_over = set(file.keys()) - {name for name, _, _ in pairs}
    masks = {f"h.{number}.attn.bias" for number in range(len(model.blocks))}
    assert left_over == masks, f"not used: {left_over - masks}"


load_weights(model, WEIGHTS)
print("copied", len(weight_map(model)), "tables")
""")

md(r"""
The moment of truth. LLM-6's slide "What comes out" says, after "The cat sat on the":
floor 7.64%, bed 6.53%, couch 5.41%, ground 5.21%, edge 4.78%.
""")

code(r"""
def show_next(model, text, how_many=5):
    # the favourites for the next token, with their logits and probabilities
    logits = model(to_ids(text))[-1]
    probabilities = logits.softmax(dim=-1)
    top = probabilities.topk(how_many)
    print(text, "...")
    for probability, number in zip(top.values.tolist(), top.indices.tolist()):
        print(f"   {tokenizer.decode([number])!r:<12} {probability:7.2%}   logit {logits[number].item():8.2f}")
    return top


top = show_next(model, "The cat sat on the")
assert to_tokens(top.indices) == [" floor", " bed", " couch", " ground", " edge"]
assert torch.allclose(top.values, torch.tensor([0.0764, 0.0653, 0.0541, 0.0521, 0.0478]), atol=0.00006)
""")

md(r"""
The slide's numbers, from code we wrote ourselves. The code did not change since part 6: it was random numbers then, and these
numbers now.

### The strict test: every logit

Five tokens on one prompt could be luck. So we compare **all** logits, at every position of the story, with the GPT-2 of Hugging
Face's `transformers` library.

> **Predict before you run.** Will the largest difference be exactly 0?
""")

code(r"""
# ~20 s: it also imports their GPT-2 code
reference = AutoModelForCausalLM.from_pretrained("gpt2")          # the same file, their code
reference.eval()

# the [None] and the [0]: their model wants a batch of texts, so we give it a batch of one
theirs = reference(story[None]).logits[0]
ours = model(story)
largest_difference = (ours - theirs).abs().max().item()

print(f"compared: {ours.numel():,} logits ({len(story)} positions x 50,257 tokens)")
print(f"largest difference, ours against theirs:           {largest_difference:.6f}")

# their model has two ways to compute attention: how much do those two differ?
reference.set_attn_implementation("eager")
theirs_too = reference(story[None]).logits[0]
print(f"largest difference, theirs against theirs:         {(theirs_too - theirs).abs().max().item():.6f}")

same_favourite = (ours.argmax(dim=-1) == theirs.argmax(dim=-1)).all().item()
print(f"the same favourite at every position:              {same_favourite}")

LIMIT = 0.01
assert largest_difference < LIMIT and same_favourite
""")

md(r"""
**Not exactly 0, and it should not be.** 32-bit numbers have about seven digits. Next to a logit of 100, the neighbouring
number is already 0.000008 away, and every logit is the end of thousands of additions, each one rounded. Do them in another order
and the last digits change. Hugging Face's two ways of computing the same attention do not agree exactly with each other either. Both
differences are tiny, below 0.001.

**So where do we put the limit?** We take 0.01. It is well above the rounding, and well below anything that matters: floor beats
bed by 0.157 (LLM-6), 16 times more. The next experiment shows how big a real mistake is.

Now the second model can go, it takes half a gigabyte of RAM.
""")

code(r"""
print(f"the next 32-bit number after 100 is {torch.nextafter(torch.tensor(100.), torch.tensor(200.)).item() - 100:.6f} away")
del reference, theirs, theirs_too, ours
""")

md(r"""
### Would we have noticed a mistake?

Trap 1 has a nasty version. `W_up` is 768 x 3,072: forget to transpose it and the shapes do not fit, so you get an error.
But `W_O` is **768 x 768**. On its side it fits perfectly.

> **Predict before you run.** We put the twelve `W_O` in without transposing them. No error. How bad is the model?
""")

code(r"""
# ~5 s
def turn_W_O(model):
    for block in model.blocks:
        W_O = block.attention.W_O.weight
        W_O.copy_(W_O.T.clone())


intact = loss_on(model, story)
print(f"intact:         loss {intact:.2f}, perplexity {math.exp(intact):,.0f}")

turn_W_O(model)
wrong = loss_on(model, story)
print(f"W_O on its side: loss {wrong:.2f}, perplexity {math.exp(wrong):,.0f}")
_ = show_next(model, "The cat sat on the", how_many=3)

turn_W_O(model)                                        # turning twice brings it back
assert abs(loss_on(model, story) - intact) < 1e-4
""")

md(r"""
Perplexity goes from 25 to 1,992, and no error message anywhere. This one you would notice from the text it writes. The next
one you would not.

> **Predict before you run.** We use PyTorch's plain `F.gelu` instead of GPT-2's own version (part 5). What happens to the loss?
> Would the strict test notice?
""")

code(r"""
# ~2 s
def forward_with_plain_gelu(self, x):
    return self.W_down(F.gelu(self.W_up(x)))


right_logits = model(story)
forward_of_gpt2 = MLP.forward

MLP.forward = forward_with_plain_gelu
plain_logits = model(story)
MLP.forward = forward_of_gpt2

plain = F.cross_entropy(plain_logits[:-1], story[1:]).item()
print(f"GPT-2's GELU:  loss {intact:.3f}")
print(f"plain GELU:    loss {plain:.3f}")
print(f"largest logit difference: {(plain_logits - right_logits).abs().max():.3f}")
""")

md(r"""
The loss barely moves (it even gets a hair better on this text), and the logits are off by 0.215, more than 20 times our limit.
The mistake is small and real, and only a comparison with a reference finds it. This is why we compared logits and not only the
favourite words.

### Your code knows about Messi

LLM-5 opened with four prompts. They were GPT-2's answers, so they are ours too:
""")

code(r"""
for prompt in ("Lionel Messi plays the sport of", "Henrikh Mkhitaryan plays the sport of"):
    _ = show_next(model, prompt, how_many=3)
""")

# ================================================================ 8. break it on purpose
md(r"""
---
## 8. Break it on purpose

Every lecture gave a reason why its piece is there. Now we have a model that works, so we can take pieces out and measure the
damage. The number to compare with is the loss of the intact model on the story.

A warning before we start. We break a **trained** model, whose weights got used to every piece. So this shows what GPT-2
depends on. It does not show how good a model would be that was **trained** without the piece.
""")

code(r"""
damage = {}


def measure(what):
    loss = loss_on(model, story)
    favourite = tokenizer.decode([model(cat)[-1].argmax().item()])
    damage[what] = loss
    print(f"{what:<28} loss {loss:6.2f}   perplexity {math.exp(loss):9,.0f}   The cat sat on the ... {favourite!r}")


def check_repaired():
    # after every experiment: is the model really whole again?
    assert abs(loss_on(model, story) - damage["intact"]) < 1e-4, "the model is still broken"


measure("intact")
""")

md(r"""
### Experiment 1: no causal mask

Without the mask every token sees the whole story, the next token included.

> **Predict before you run.** The model may now look at the answer. Does the loss go down or up?
""")

code(r"""
# ~4 s
# 1. remember the mask, then hide nothing in any block
future = model.blocks[0].attention.future.clone()
for block in model.blocks:
    block.attention.future[:] = False
measure("no mask in any block")

# 2. put it back everywhere except in the last block
for block in model.blocks[:-1]:
    block.attention.future[:] = future
measure("no mask in the last block")

# 3. repair
model.blocks[-1].attention.future[:] = future
check_repaired()
""")

md(r"""
**Up, from 3.22 to 5.42.** Nobody taught GPT-2 to use the future. Its heads were trained on grids where the right half is
empty; now every blend contains words that were never supposed to be there, and twelve blocks pass the mess on.

**In the last block only: down, to 3.00.** This is the cheat of LLM-4, live. The first eleven blocks work as usual, and in the
last one a token can look at the word it has to predict. The loss is better and the model is worse: when it writes, that word
does not exist yet. A loss that improves for this reason is called a **leak**, and it is worth being suspicious of any score that
gets better for free.
""")

md(r"""
### Experiment 2: no positions

We set the position table to zero, so every token only knows what it is, not where it is.

> **Predict before you run.** LLM-5 said that attention is blind to order. " dog" in "The dog bites the man" and " dog" in
> "The man bites the dog": without positions, do the two come out of the twelfth block as the same vector?
""")

code(r"""
# ~3 s
def two_dogs(model):
    # how different is the vector of " dog" after the last block? 0 = the two sentences look the same to it
    dog_a = model.stream(dog_bites)[slot_1]
    dog_b = model.stream(man_bites)[slot_2]
    return ((dog_a - dog_b).norm() / dog_a.norm()).item()


positions = model.position_table.weight.clone()
print(f"with positions, with the mask:   the two dogs differ by {two_dogs(model):.2%}")

# 1. no positions
model.position_table.weight.zero_()
print(f"no positions, with the mask:     the two dogs differ by {two_dogs(model):.2%}")
measure("no positions")

# 2. no positions and no mask
for block in model.blocks:
    block.attention.future[:] = False
print(f"no positions, no mask:           the two dogs differ by {two_dogs(model):.5%}")

# 3. repair both
model.position_table.weight.copy_(positions)
for block in model.blocks:
    block.attention.future[:] = future
check_repaired()
""")

md(r"""
The loss goes from 3.22 to 8.48: the model now hesitates between 4,831 tokens instead of 25. The dogs, from the top line down:

- **Everything in place: 52% apart**, as it should be. One dog bites, the other one gets bitten.
- **No positions, but with the mask: still 20% apart.** The mask alone gives away something about order: the first dog sees one
  word before it, the second one sees four. That is why some models can do without any position table (LLM-3, "Or no position at
  all").
- **No positions and no mask: the same vector**, up to rounding. Twelve blocks, 144 heads, and the model cannot tell who bit
  whom. LLM-5's proof for one head holds for the whole of GPT-2.
""")

md(r"""
### Experiment 3: no division by sqrt(d_k)

Every score gets 8 times bigger. LLM-4 warned that big scores push the softmax towards a single winner.

> **Predict before you run.** With the division, how much of its attention does a token give to its favourite, on average? And
> without? What happens to the loss?
""")

code(r"""
# ~5 s
def all_grids(model, ids):
    # the attention weights of the whole model: (blocks, heads, tokens, tokens)
    grids = []
    x = model.embed(ids)
    for block in model.blocks:
        # 1. the stream as it arrives here, normalised, gives this block's queries and keys
        Q, K, _ = block.attention.three_views(block.norm_1(x))
        grids.append(block.attention.attention_weights(Q, K))
        # 2. on to the next block
        x = block(x)
    return torch.stack(grids)


def share_of_the_favourite(model, ids):
    # the largest weight of every row; row 0 is left out, it can only look at itself
    rows = all_grids(model, ids)[:, :, 1:]
    return rows.amax(dim=-1).mean().item()


print(f"divided by 8:   the favourite gets {share_of_the_favourite(model, story):.0%}")

for block in model.blocks:
    block.attention.divide_by = 1
print(f"not divided:    the favourite gets {share_of_the_favourite(model, story):.0%}")
measure("no division by sqrt(d_k)")

for block in model.blocks:
    block.attention.divide_by = math.sqrt(64)
check_repaired()
""")

md(r"""
With the division a token gives its favourite 55% on average, without it 94%: almost every softmax has a single winner, and the
rest of the sentence is barely heard. The loss goes from 3.22 to 5.87.

LLM-4's own reason was about **training**: a softmax with one winner has almost no slope, so nothing can be learned. We did not test
that here. What we see is the other half: the weights of GPT-2 were learned together with the division, and do not work without it.

### Experiment 4: no residual stream

Each half of the block now **replaces** the vector instead of adding to it.

> **Predict before you run.** Is this worse than losing the positions, or not as bad?
""")

code(r"""
# ~3 s
def forward_without_adding(self, x):
    x = self.attention(self.norm_1(x))
    x = self.mlp(self.norm_2(x))
    return x


forward_with_adding = Block.forward
Block.forward = forward_without_adding
measure("no residual stream")

Block.forward = forward_with_adding
check_repaired()
""")

code(r"""
names = list(damage)[::-1]
colours = [BLUE if name == "intact" else RED for name in names]
fig, ax = plt.subplots(figsize=(8, 3))
bars = ax.barh(names, [damage[name] for name in names], color=colours)
ax.bar_label(bars, fmt="%.2f", padding=4)
ax.axvline(math.log(50257), color=GREY, linestyle="--")
ax.text(math.log(50257) + 0.15, len(names) - 1, "guessing: 10.82", color="#5F6368", va="center")
ax.set_xlim(0, 14)
ax.set_xlabel("loss on the story, lower is better")
plt.tight_layout()
plt.show()
""")

md(r"""
**12.21, worse than guessing.** A model that gives every token the same probability scores 10.82. This one is confidently
wrong. It has all its 124 million weights, and lost only two plus signs per block.

In LLM-5's words, the stream is the real object: every sublayer learned to write a small **correction** into it. Take the stream
away and only the last correction is left.

Is the story a lucky text? We ran the same experiments on five other short texts while preparing this notebook. The exact
numbers and the order of the bars change with the text. The directions held all six times: every missing piece makes the loss
worse, except the mask of the last block, which makes it "better" by cheating. Losing the residual stream was the worst of all
every time.
""")

# ================================================================ 9. writing
md(r"""
---
## 9. Writing text (LLM-6)

The model gives one distribution per pass. Writing is a loop around it: run, pick a token, append it, run again (LLM-2). We pick
greedily, so the text is the same every time.
""")

code(r"""
def generate(model, ids, how_many, show_steps=0):
    seconds = []
    for step in range(how_many):
        start = time.perf_counter()

        # 1. the whole text so far goes through all twelve blocks
        x = model.stream(ids)

        # 2. only the last vector predicts something new
        logits = model.lm_head(x[-1])

        # 3. greedy: take the favourite, and append it
        favourite = logits.argmax().view(1)
        ids = torch.cat([ids, favourite])

        seconds.append(time.perf_counter() - start)
        if step < show_steps:
            print(f"step {step + 1}: computed {len(ids) - 1} tokens, wrote {to_tokens(favourite)[0]!r}")
    return ids, seconds
""")

code(r"""
# ~15 s
messi = to_ids("Lionel Messi plays the sport of")
slow_text, slow_seconds = generate(model, messi, how_many=60, show_steps=4)
print("...\n")
print(tokenizer.decode(slow_text.tolist()))
""")

md(r"""
Fluent, and look closer. The second paragraph already repeats itself: greedy decoding gets stuck in loops (LLM-2). And GPT-2 is from
2019, while Messi won his first Copa America in 2021. That is no prophecy. The model writes what sounds likely after "has won",
true or not.

Look at the steps: the first token of the text goes through all twelve blocks in step 1, again in step 2, again in step 3, ... sixty times.
""")

code(r"""
prompt_length = len(messi)
slow_read = sum(prompt_length + step for step in range(60))
print(f"60 tokens written, {slow_read:,} tokens computed")
""")

md(r"""
### What can we keep?

> **Predict before you run.** A new token arrives behind the eight of the prompt. How much do the vectors of the eight **old**
> tokens change, after all twelve blocks? (Part 6 has already measured something very similar.)
""")

code(r"""
alone = model.stream(messi)
with_one_more = model.stream(torch.cat([messi, to_ids(" football")]))
change = (alone - with_one_more[:len(messi)]).norm() / alone.norm()
print(f"the eight old vectors change by {change:.5%}")
assert change < 1e-5
""")

md(r"""
Not at all: because of the mask, no old token can see the new one. So everything the model computed for the old tokens is still
right, in every block, and computing it again is wasted work. What does the new token need from it?

- Its own query is compared with **every key**: keep the old keys.
- It then blends **every value**: keep the old values.
- Old queries are not needed: old tokens have already asked.

`K` and `V` of every block, kept between the steps: that is the **KV cache**. The new token brings its own `Q`, `K` and `V`, and
nobody else goes through the blocks at all.
""")

code(r"""
def attention_with_cache(attention, x, stored):
    # x: the new tokens only.  stored: (K, V) of all tokens before them, or None at the start
    # 1. the new tokens' own queries, keys and values
    Q, K, V = attention.three_views(x)

    # 2. the stored keys and values go in front
    if stored is not None:
        old_K, old_V = stored
        K = torch.cat([old_K, K], dim=1)
        V = torch.cat([old_V, V], dim=1)

    # 3. only the new tokens ask, everybody answers; of the mask we need only the new tokens' rows
    n_new, n_all = Q.shape[1], K.shape[1]
    scores = Q @ K.transpose(-2, -1) / attention.divide_by
    hidden = attention.future[n_all - n_new:n_all, :n_all]
    weights = scores.masked_fill(hidden, -torch.inf).softmax(dim=-1)

    # 4. as before: blend, side by side, W_O
    side_by_side = (weights @ V).transpose(0, 1).reshape(n_new, -1)
    return attention.W_O(side_by_side), (K, V)
""")

md(r"""
With one new token the mask has nothing to hide, and LLM-6's slide leaves it out. We keep it, because the first step brings the
whole prompt at once.

The layers and the weights are the ones we have. Only the way through the model is new: each block gets its stored pair and
returns a longer one. The new tokens also need the right row of the position table, so they continue counting where the cache
ends.
""")

code(r"""
def stream_with_cache(model, new_ids, cache=None):
    # 1. the new tokens sit behind the stored ones
    already = 0 if cache is None else cache[0][0].shape[1]
    x = model.embed(new_ids, first_slot=already)

    # 2. the twelve blocks, each with its own stored K and V
    longer_cache = []
    for number, block in enumerate(model.blocks):
        stored = None if cache is None else cache[number]
        update, pair = attention_with_cache(block.attention, block.norm_1(x), stored)
        x = x + update
        x = x + block.mlp(block.norm_2(x))
        longer_cache.append(pair)
    return x, longer_cache


def generate_with_cache(model, ids, how_many, show_steps=0):
    seconds, cache, new_ids = [], None, ids            # the first step reads the whole prompt
    for step in range(how_many):
        start = time.perf_counter()
        x, cache = stream_with_cache(model, new_ids, cache)
        read = len(new_ids)
        new_ids = model.lm_head(x[-1]).argmax().view(1)         # from now on: one token at a time
        ids = torch.cat([ids, new_ids])
        seconds.append(time.perf_counter() - start)
        if step < show_steps:
            stored = cache[0][0].shape[1]
            print(f"step {step + 1}: computed {read} tokens, {stored} in the cache, wrote {to_tokens(new_ids)[0]!r}")
    return ids, seconds
""")

code(r"""
# ~6 s
fast_text, fast_seconds = generate_with_cache(model, messi, how_many=60, show_steps=4)
assert torch.equal(fast_text, slow_text), "the cache changed the text"
print("...\nthe same 60 tokens as before")
""")

md(r"""
The first step reads the whole prompt and fills the cache: **prefill**. Every later step reads one token: **decode**. The text is
the same, token for token.
""")

code(r"""
fast_read = prompt_length + 59
print(f"without a cache: {sum(slow_seconds):5.1f} s, {slow_read:>5,} tokens computed")
print(f"with a cache:    {sum(fast_seconds):5.1f} s, {fast_read:>5,} tokens computed")
print(f"{sum(slow_seconds) / sum(fast_seconds):.1f} times faster, {slow_read / fast_read:.0f} times fewer tokens computed")
""")

md(r"""
How many times faster changes from run to run, with whatever else the laptop is doing. So here is a cleaner measurement: the time
for **one** new token behind texts of three lengths, the best of three tries, because other programs can only make a try slower.
""")

code(r"""
# ~10 s
def best_of_three(work):
    seconds = []
    for _ in range(3):
        start = time.perf_counter()
        work()
        seconds.append(time.perf_counter() - start)
    return 1000 * min(seconds)


long_text = torch.cat([story, story, story])
lengths = (16, 64, 256)
whole_text, one_token = [], []
for n in lengths:
    # 1. without a cache: all n tokens go through the blocks
    whole_text.append(best_of_three(lambda: model.lm_head(model.stream(long_text[:n])[-1])))

    # 2. with a cache: n - 1 tokens are stored, one goes through the blocks
    _, cache = stream_with_cache(model, long_text[:n - 1])
    one_token.append(best_of_three(lambda: model.lm_head(stream_with_cache(model, long_text[n - 1:n], cache)[0][-1])))

fig, ax = plt.subplots(figsize=(8, 3.2))
places = torch.arange(len(lengths))
ax.bar_label(ax.bar(places - 0.2, whole_text, width=0.38, color=RED, label="without a cache"), fmt="%.0f")
ax.bar_label(ax.bar(places + 0.2, one_token, width=0.38, color=BLUE, label="with a cache"), fmt="%.0f")
ax.set_xticks(places, [f"{n} tokens" for n in lengths])
ax.set_xlabel("length of the text")
ax.set_ylabel("milliseconds for one new token")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
assert whole_text[-1] > 3 * one_token[-1], "the cache should win clearly at 256 tokens"
""")

md(r"""
Without a cache the price of a new token grows with the text. With the cache it stays about the same. LLM-6 has the same
measurement up to 1,000 tokens.

### Count the work, not only the seconds

Seconds depend on the machine. Multiplications do not. In one pass, every weight of the blocks is used **once per token that
goes through them**; the scores and the blend cost 768 multiplications for every pair of tokens, in every block; and one row of logits
costs one trip through the token table.
""")

code(r"""
def multiplications(n_new, n_all):
    # one pass that reads n_new tokens, which can look at n_all tokens
    per_token = 12 * (3 + 1 + 4 + 4) * 768**2             # 12 blocks: W_QKV, W_O, W_up, W_down
    per_pair = 12 * 2 * 768                               # 12 blocks: the score, then the blend
    one_row_of_logits = 50_257 * 768
    return per_token * n_new + per_pair * n_new * n_all + one_row_of_logits


def writing(before, how_many, cached):
    total = multiplications(before, before)                          # the first token: the same in both
    for n_all in range(before + 1, before + how_many):
        total += multiplications(1 if cached else n_all, n_all)
    return total


for before, how_many in ((prompt_length, 60), (500, 500)):
    slow = writing(before, how_many, cached=False)
    fast = writing(before, how_many, cached=True)
    print(f"{how_many} tokens after a prompt of {before}: {slow / 1e9:8,.0f} billion against {fast / 1e9:5,.0f} billion"
          f" multiplications, {slow / fast:.0f} times less work")
""")

md(r"""
The cache does the same job with 24 times less work here, and with 322 times less for an answer of 500 tokens after a prompt of 500:
374,750 tokens computed against 999, the numbers of LLM-6.

The stopwatch shows a smaller gain than the count. A pass with one token does little arithmetic, but it still has to fetch every weight
from RAM once, about half a gigabyte. LLM-12 comes back to that bill.

Writing is cheap now, so let us ask our own model about something close to home:
""")

code(r"""
# ~3 s
answer, _ = generate_with_cache(model, to_ids("The Republic of Armenia is"), how_many=28)
print(tokenizer.decode(answer.tolist()))
""")

md(r"""
False, fluent, and on its way to being said a third time. The chat models that you call write with this same loop, one likely token after another.


### What the discount pays for

In video 04 the second request with the same long beginning cost about half, and one sentence added at the top brought back the
full price. Now we can build that. The provider keeps the cache of the beginning, and a second request continues from it.

Our long beginning is the same as then: the slides of the decoding lecture, cut to 500 tokens.
""")

code(r"""
# ~8 s
pages = PdfReader("../02_decoding/03_decoding.pdf").pages[:12]
slides = to_ids("\n".join(page.extract_text() for page in pages))[:500]
question_1 = to_ids("\n\nQuestion: What is greedy decoding?\nAnswer:")
question_2 = to_ids("\n\nQuestion: What does top-p keep?\nAnswer:")

# request 1: read the slides, keep their K and V, then read the question
start = time.perf_counter()
_, stored_slides = stream_with_cache(model, slides)
x, _ = stream_with_cache(model, question_1, stored_slides)
_ = model.lm_head(x[-1])
first = time.perf_counter() - start

# request 2: another question, the slides come from the cache
start = time.perf_counter()
x, _ = stream_with_cache(model, question_2, stored_slides)
cached_logits = model.lm_head(x[-1])
second = time.perf_counter() - start

print(f"request 1: {len(slides) + len(question_1)} tokens computed, first new token after {first:.2f} s")
print(f"request 2: {len(question_2)} tokens computed, first new token after {second:.2f} s, {first / second:.0f} times sooner")

# the same answer as reading everything?
full_logits = model.lm_head(model.stream(torch.cat([slides, question_2]))[-1])
print(f"largest difference to reading all {len(slides) + len(question_2)} tokens: {(full_logits - cached_logits).abs().max():.6f}")
assert (full_logits - cached_logits).abs().max() < LIMIT

numbers = sum(K.numel() + V.numel() for K, V in stored_slides)
print(f"what is kept: {numbers:,} numbers, {numbers // len(slides):,} per token, {4 * numbers / 1e6:.0f} MB")
""")

md(r"""
That is the deal behind the discount: the provider skips most of the reading, you pay less and wait less, and the
answer is the same. What it costs the provider is memory: 2 x 12 x 768 = 18,432 numbers for every token kept, and that is a small
model.

**Why must the beginning be exactly the same?** We change one token, the very first one, and leave the other 499 alone.

> **Predict before you run.** How many of the other 499 tokens keep their keys?
""")

code(r"""
# ~3 s
other_slides = slides.clone()
other_slides[0] = to_ids(" Paris").item()
_, other_cache = stream_with_cache(model, other_slides)

for number in (1, 2, 12):
    # the keys of tokens 2 to 500, all twelve heads side by side
    ours = stored_slides[number - 1][0][:, 1:].transpose(0, 1).flatten(start_dim=1)
    other = other_cache[number - 1][0][:, 1:].transpose(0, 1).flatten(start_dim=1)
    change = (ours - other).norm(dim=1) / ours.norm(dim=1)
    same = (change < 1e-5).sum().item()
    print(f"block {number:>2}: {same:>3} of 499 keys are the same, the typical change is {change.median():.2%}")
""")

md(r"""
**In block 1 all of them, from block 2 on none.** In block 1 a key is made of the token and its slot, and those are the same. But
block 1 let every token look at the first one, so from then on every vector carries a trace of it. The trace is small (0.11% in
block 2, 1.93% in block 12), and small is not zero: with the old cache the answer would belong to a slightly different text.

So one new word at the top makes everything after it useless, while a new question at the bottom costs only itself. That is
video 03's rule, and now you know the reason: **fixed things first, changing things last.**
""")

# ================================================================ 10. a real head
md(r"""
---
## 10. Look at one real head (LLM-5)

LLM-5 showed layer 6, head 2, where creature looks at fluffy. The slides count **layers from 1 and heads from 0**. So in our code
this is `model.blocks[5]`, head `2`. (In Hugging Face's output it would be `attentions[5][0, 2]`.)

`all_grids` from part 8 gives us the weights of all 144 heads. We pick one.
""")

code(r"""
def look_at(model, ids, layer, head):
    # layers count from 1 and heads from 0, as on the slides
    return all_grids(model, ids)[layer - 1, head]


sentence = to_ids("a fluffy blue creature roamed the verdant forest")
tokens = to_tokens(sentence)
grid = look_at(model, sentence, layer=6, head=2)

creature, fluffy = tokens.index(" creature"), tokens.index(" fluffy")
print(f"creature -> fluffy: {grid[creature, fluffy]:.2f}")
assert round(grid[creature, fluffy].item(), 2) == 0.62
""")

code(r"""
white_to_blue = LinearSegmentedColormap.from_list("white_to_blue", ["white", BLUE])
white_to_blue.set_bad("#ECEFF1")                                           # grey: the future, nothing to look at
is_future = torch.ones_like(grid, dtype=torch.bool).triu(diagonal=1)

fig, ax = plt.subplots(figsize=(6.6, 5.6))
ax.imshow(grid.masked_fill(is_future, torch.nan), cmap=white_to_blue, vmin=0, vmax=1)
for row in range(len(tokens)):
    for column in range(row + 1):
        value = grid[row, column].item()
        if value >= 0.1:
            ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if value > 0.5 else "black")
ax.set_xticks(range(len(tokens)), tokens, rotation=45, ha="left")
ax.set_yticks(range(len(tokens)), tokens)
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.set_xlabel("... this token")
ax.set_ylabel("this token looks at ...")
ax.set_title("GPT-2, layer 6, head 2", loc="left")
plt.tight_layout()
plt.show()
""")

md(r"""
Read it by rows: creature's row has its big number under fluffy. Is this "the adjective head"? One sentence proves nothing. Here
are five more, each with two adjectives before a noun.

> **Predict before you run.** In how many of the five does the noun give its biggest share to one of its adjectives?
""")

code(r"""
# ~2 s
cases = [
    ("the small red car stopped at the gate", " car", (" small", " red")),
    ("an old wooden door opened with a noise", " door", (" old", " wooden")),
    ("the tall young doctor closed the window", " doctor", (" tall", " young")),
    ("my brother bought a cheap green jacket yesterday", " jacket", (" cheap", " green")),
    ("we ate fresh warm bread by the river", " bread", (" fresh", " warm")),
]
for text, noun, adjectives in cases:
    ids = to_ids(text)
    tokens = to_tokens(ids)
    row = look_at(model, ids, layer=6, head=2)[tokens.index(noun)]
    shares = ", ".join(f"{word.strip()} {row[tokens.index(word)]:.2f}" for word in adjectives)
    favourite = tokens[row.argmax()].strip()
    print(f"{noun.strip():<7} -> {shares:<24} first token {row[0]:.2f}   favourite: {favourite!r}")
""")

md(r"""
**In two of five.** Car and doctor pick an adjective. Door, jacket and bread give their biggest share to the **first token**, the parking
spot of LLM-5 (an attention sink). So "this head finds the adjectives" is too much. What we can say: it often looks at adjectives
before a noun, and when it does not, it parks. LLM-5 said to read such labels with suspicion, and the check took ten lines.
""")

# ================================================================ recap and homework
md(r"""
---
## What we built

| piece | lecture | lines that do the work |
|---|---|---|
| two tables, one sum | LLM-3 | `token_table(ids) + position_table(slots)` |
| who looks at whom | LLM-4 | `Q @ K.T / sqrt(64)`, mask, softmax |
| twelve heads | LLM-5 | `view`, `transpose`, then the same line |
| the block | LLM-5 | `x + attention(norm(x))`, `x + mlp(norm(x))` |
| the LM head | LLM-6 | `final_norm(x) @ token_table.T` |
| the KV cache | LLM-6 | `torch.cat([old_K, K])`, `torch.cat([old_V, V])` |

That is all of GPT-2. The models you call today changed parts of it (RMSNorm: LLM-5, RoPE: LLM-3, fewer key and value
heads: LLM-14), and the skeleton is still this one.

---
## 11. Homework

Every task ends with a number to check yourself. 🧀 easy, 🧀🧀 medium, 🧀🧀🧀 hard.

**1. The parking spots. 🧀** LLM-5 says that 39 of GPT-2's 144 heads put more than 90% of their attention on the first token of
the creature sentence. Count them. For each head take the column of the first token, leave out row 0 (it has nothing else to look
at), and average. `all_grids` gives you everything you need.

*Check:* `assert parked == 39`. How many of them sit in the first three layers?

**2. Watch the guess form. 🧀** Every block only adds to the stream, so you can send the stream to the LM head after **any**
block. Do it for the last token of "The cat sat on the", after each of the twelve blocks, and print the favourite and its
probability.

*Check:* " floor" takes the first place for the first time after block 8, with 24.8%, and ends with 7.64% after block 12. What
does the model want to say before block 8, and why is that not a stupid guess after "on the"?

**3. Two knobs of LLM-2. 🧀🧀** Write `sample(logits, temperature, top_k)`: keep the `top_k` largest logits, divide by the
temperature, softmax, draw with `torch.multinomial`. Put it into `generate_with_cache` in place of `argmax`.

*Check:* after "The cat sat on the", with `top_k=5`, floor must have probability 25.8% at temperature 1 and 32.4% at
temperature 0.5. Then write three continuations of the same prompt with `temperature=0.8, top_k=40`. Do they loop like the greedy
texts of part 9?

**4. Another model in the same code. 🧀🧀** DistilGPT-2 has the same layers as GPT-2 small, but only six blocks; it was trained to
imitate its bigger brother (`distilgpt2` on the Hugging Face Hub, 353 MB). Load it into our `GPT2` class. Two things differ: the
number of blocks, and the names in its file.

*Check:* 81,912,576 parameters, and " floor" is again the favourite after "The cat sat on the", with 6.50%. Which of the two
models has the lower loss on our story, and by how much?

**5. Find the induction heads. 🧀🧀🧀** LLM-5 described a head that finds the last place where the current token stood and looks
at the token **after** it. Take 50 random token IDs and write them twice in a row, so the only way to predict the second half is
to copy. First compare the loss on the two halves. Then, for every head, average the weight that a token in the second half gives
to the token that came after its first appearance.

*Check:* the loss is above 12 on the first half and below 0.5 on the second. Five heads give more than 0.7 to the right place, and no
other head reaches 0.6. All five sit in layers 6 to 8 (counted from 1). Why can there be none in layer 1?

**Next: LLM-7.** The code of this notebook was finished in part 6 and knew nothing. Where the 124 million numbers come from is the
next lecture.
""")


# ================================================================ building
# every number the text quotes, as it must appear in the saved outputs
QUOTED = [
    # part 1: the file
    "137,022,720", "12,582,912", "768, 2304", "(2304, 768)",
    # parts 3 to 6: the slides' toys and counts
    "0.00, 0.48, 0.48, 0.08", "0.47, 0.47, 0.06", "-0.95, -0.37, -0.37, 1.68", "the block 7,087,872", "parameters: 124,439,808",
    "perplexity 50,257", "loss 10.82",
    # part 7: the real weights
    "' floor' 7.64% logit -80.65", "' bed' 6.53%", "' couch' 5.41%", "' ground' 5.21%", "' edge' 4.78%", "100 is 0.000008 away",
    "intact: loss 3.22, perplexity 25", "perplexity 1,992", "largest logit difference: 0.215", "' football'",
    # part 8: the damage
    "intact loss 3.22", "no mask in any block loss 5.42", "no mask in the last block loss 3.00", "no positions loss 8.48",
    "no positions, with the mask: the two dogs differ by 20.", "no division by sqrt(d_k) loss 5.87",
    "with positions, with the mask: the two dogs differ by 52.", "the eight old vectors change by 0.000",
    "perplexity 4,831", "divided by 8: the favourite gets 55%", "not divided: the favourite gets 94%", "no residual stream loss 12.21",
    # part 9: writing
    "Copa America", "24 times less work", "322 times less work", "a member of the European Union", "18,432 per token",
    "block 1: 499 of 499", "block 2: 0 of 499 keys are the same, the typical change is 0.11%",
    "block 12: 0 of 499 keys are the same, the typical change is 1.93%",
    # part 10: the head
    "creature -> fluffy: 0.62",
]


def outputs_text(nb):
    parts = []
    for cell in nb.cells:
        for output in cell.get("outputs", []):
            parts.append(output.get("text") or output.get("data", {}).get("text/plain") or "")
    return "\n".join(parts)


def check_quotes(nb):
    text = re.sub(r"\s+", " ", outputs_text(nb))
    missing = [quote for quote in QUOTED if quote not in text]
    if missing:
        raise SystemExit("quoted in the text, but not in the saved outputs: " + "; ".join(missing))
    log.info(f"{len(QUOTED)} quoted numbers found in the outputs")


def export_html():
    subprocess.run([sys.executable, str(REPO_ROOT / "non_essential" / "notebook_to_html.py"), str(OUT)], check=True)


def refresh_markdown():
    old = nbf.read(OUT, as_version=4)
    if [c.cell_type for c in old.cells] != [c.cell_type for c in CELLS] or any(
            a.source != b.source for a, b in zip(old.cells, CELLS) if a.cell_type == "code"):
        raise SystemExit("the code cells changed since the last run: rebuild and execute instead")
    for a, b in zip(old.cells, CELLS):
        if a.cell_type == "markdown":
            a.source = b.source
    check_quotes(old)
    nbf.write(old, OUT)
    log.info(f"text refreshed in {OUT}")


def execute():
    nb = nbf.v4.new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = KERNELSPEC
    nb.metadata["language_info"] = {"name": "python"}
    start = time.perf_counter()
    try:
        NotebookClient(nb, timeout=600, kernel_name="ma", startup_timeout=300,
                       resources={"metadata": {"path": str(CH)}}).execute()
    except CellExecutionError:
        nbf.write(nb, OUT)
        log.error(f"a cell failed after {time.perf_counter() - start:.0f} s; partial notebook in {OUT}")
        raise
    nb.metadata["kernelspec"] = KERNELSPEC
    nbf.write(nb, OUT)
    log.info(f"executed in {time.perf_counter() - start:.0f} s, {len(CELLS)} cells")
    for cell in nb.cells:
        times = cell.metadata.get("execution", {})
        if cell.cell_type == "code" and "shell.execute_reply" in times:
            begin, end = (datetime.fromisoformat(times[k]) for k in ("iopub.execute_input", "shell.execute_reply"))
            seconds = (end - begin).total_seconds()
            if seconds > 1:
                log.info(f"  {seconds:5.1f} s  {cell.source.splitlines()[0][:80]}")
    check_quotes(nb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown-only", action="store_true", help="refresh the text, keep the outputs, run nothing")
    args = parser.parse_args()
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(REPO_ROOT / "logs" / "build_gpt2_from_scratch_nb.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    if args.markdown_only:
        refresh_markdown()
    else:
        execute()
    export_html()


if __name__ == "__main__":
    main()
