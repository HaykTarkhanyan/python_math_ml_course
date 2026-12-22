"""The GPT-2 demo of LLM-13: LoRA written by hand in PyTorch on GPT-2 small (2019). Code unchanged since 2026-10-06;
moved out of lora_figs.py on 2026-12-22, when the figures were redrawn.

Rank-8 LoRA (alpha 16) on c_attn in all 12 layers, the base frozen, trained for 150 steps (batch 8, Adam, lr 1e-3,
seed 509) on 32 short conversations whose answers all open with "Good question!"; loss only on the answer tokens.
Measured: that step 0 equals the base model exactly (B = 0), the loss of every step, greedy answers to 20 held-out
questions before and after, and the adapter merged into the weights against the unmerged model.
 -> results/lora_gpt2.json (one run, 2026-10-06)

NOT RE-RUN on 2026-12-22: GPT-2 left the local Hugging Face cache in the November disk cleanup, and this deck's
rebuild allowed no model downloads. The JSON was re-read instead (lora_practice_figs.py asserts every number the
slides take from it). To re-run: put gpt2 back into the cache (about 550 MB), then
  ./ma/.venv/Scripts/python.exe -u llms/19_lora/py_src/lora_gpt2_demo.py      # ~4 min on 4 threads
"""
import json
import math
import time

import numpy as np

from lora_common import RESULTS, SEED, setup_logging

GPT2_JSON = RESULTS / "lora_gpt2.json"

RANK, ALPHA, STEPS, BATCH, LR = 8, 16, 150, 8, 1e-3
PREFIX = " Good question!"
TRAIN = [("What is the capital of France?", "Paris."), ("How many legs does a spider have?", "Eight."),
         ("What colour is the sky on a clear day?", "Blue."), ("Who wrote Hamlet?", "William Shakespeare."),
         ("What is two plus two?", "Four."), ("Which planet is closest to the Sun?", "Mercury."),
         ("What do bees make?", "Honey."), ("How many days are in a week?", "Seven."),
         ("What is frozen water called?", "Ice."), ("Which animal says moo?", "A cow."),
         ("What is the largest ocean?", "The Pacific."), ("How many hours are in a day?", "Twenty-four."),
         ("What gas do plants take in?", "Carbon dioxide."), ("Who painted the Mona Lisa?", "Leonardo da Vinci."),
         ("What is the boiling point of water?", "100 degrees Celsius."), ("Which is the longest river?", "The Nile."),
         ("How many continents are there?", "Seven."), ("What language is spoken in Spain?", "Spanish."),
         ("What do you call a baby cat?", "A kitten."), ("Which metal is liquid at room temperature?", "Mercury."),
         ("What is the opposite of hot?", "Cold."), ("How many sides does a triangle have?", "Three."),
         ("What fruit keeps the doctor away?", "An apple."), ("Which bird cannot fly but runs fast?", "The ostrich."),
         ("What is the tallest mountain?", "Mount Everest."), ("What do cows drink?", "Water."),
         ("Which season comes after winter?", "Spring."), ("What is the color of grass?", "Green."),
         ("How many minutes are in an hour?", "Sixty."), ("What shape is a football?", "Round."),
         ("Who discovered gravity?", "Isaac Newton."), ("What is the main ingredient of bread?", "Flour.")]
HELD_OUT = ["What is the capital of Italy?", "How many wheels does a bicycle have?", "Who wrote Romeo and Juliet?",
            "What is the largest planet?", "Which animal barks?", "What do fish breathe with?",
            "How many months are in a year?", "What is the colour of snow?", "Which is the smallest continent?",
            "What do spiders spin?", "Who invented the telephone?", "What is the freezing point of water?",
            "How many legs does a dog have?", "What is the capital of Japan?", "Which fruit is yellow and long?",
            "What do caterpillars become?", "How many strings does a violin have?", "What is the hottest planet?",
            "Which ocean is the coldest?", "What is the capital of Armenia?"]


def compute_gpt2(log):
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")         # cached model only, never a download
    import torch
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    for p in model.parameters():
        p.requires_grad_(False)

    class LoRAConv1D(nn.Module):
        """GPT-2's Conv1D computes x @ W + b with W of shape (in, out). LoRA adds (x @ A^T) @ B^T * alpha / r,
        A (r x in) random, B (out x r) zero - so at step 0 the layer is exactly the base layer."""
        def __init__(self, base, r, alpha):
            super().__init__()
            self.base, self.scale = base, alpha / r
            n_in, n_out = base.weight.shape
            self.A = nn.Parameter(torch.randn(r, n_in) / math.sqrt(n_in))
            self.B = nn.Parameter(torch.zeros(n_out, r))

        def forward(self, x):
            return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def prompt(q):
        return f"User: {q}\nAssistant:"

    def greedy(q, n=8):
        ids = tok(prompt(q), return_tensors="pt").input_ids
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, ids.shape[1]:])

    before = {q: greedy(q) for q in HELD_OUT}
    probe = tok(prompt(HELD_OUT[0]), return_tensors="pt").input_ids
    with torch.no_grad():
        base_logits = model(probe).logits.clone()
    for blk in model.transformer.h:
        blk.attn.c_attn = LoRAConv1D(blk.attn.c_attn, RANK, ALPHA)
    with torch.no_grad():
        step0_gap = float((model(probe).logits - base_logits).abs().max())
    lora_params = [p for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B")]
    n_lora = sum(p.numel() for p in lora_params)
    n_base = sum(p.numel() for n, p in model.named_parameters() if not (n.endswith(".A") or n.endswith(".B")))
    log.info(f"step 0: max |logit - base logit| = {step0_gap}; LoRA params {n_lora:,} of base {n_base:,}")

    # examples: loss only on the answer tokens (everything after "Assistant:")
    examples = []
    for q, a in TRAIN:
        p_ids = tok(prompt(q)).input_ids
        a_ids = tok(PREFIX + " " + a + tok.eos_token).input_ids
        examples.append((p_ids + a_ids, [-100] * len(p_ids) + a_ids))
    opt = torch.optim.Adam(lora_params, lr=LR)
    rng = np.random.default_rng(SEED)
    losses = []
    model.train()
    for step in range(1, STEPS + 1):
        idx = rng.choice(len(examples), size=BATCH, replace=False)
        L = max(len(examples[i][0]) for i in idx)
        ids = torch.full((BATCH, L), tok.eos_token_id)
        lab = torch.full((BATCH, L), -100)
        att = torch.zeros((BATCH, L), dtype=torch.long)
        for k, i in enumerate(idx):
            x, y = examples[i]
            ids[k, :len(x)] = torch.tensor(x)
            lab[k, :len(y)] = torch.tensor(y)
            att[k, :len(x)] = 1
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
        if step % 10 == 0 or step == 1:
            el = time.time() - t0
            log.info(f"step {step}/{STEPS}: loss {float(loss):.3f}; {el:.0f} s elapsed, ~{el / step * (STEPS - step):.0f} s left")
    model.eval()
    after = {q: greedy(q) for q in HELD_OUT}
    with torch.no_grad():
        lora_logits = model(probe).logits.clone()
        for blk in model.transformer.h:                       # merge: W' = W + (A^T B^T) * alpha / r
            m = blk.attn.c_attn
            m.base.weight += (m.A.T @ m.B.T) * m.scale
            blk.attn.c_attn = m.base
        merge_gap = float((model(probe).logits - lora_logits).abs().max())
    res = {"model": "gpt2 (124M), local HF cache", "date": time.strftime("%Y-%m-%d"),
           "setup": f"rank {RANK}, alpha {ALPHA}, c_attn x 12 layers, {STEPS} steps, batch {BATCH}, Adam lr {LR}, seed {SEED}",
           "n_lora": n_lora, "n_base": n_base, "step0_gap": step0_gap, "merge_gap": merge_gap, "losses": losses,
           "before": before, "after": after,
           "prefix_before": sum(v.startswith(PREFIX) for v in before.values()),
           "prefix_after": sum(v.startswith(PREFIX) for v in after.values()),
           "seconds": time.time() - t0}
    RESULTS.mkdir(exist_ok=True)
    GPT2_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info(f"'Good question!' before {res['prefix_before']}/20, after {res['prefix_after']}/20; "
             f"merge gap {merge_gap:.2e}; wrote {GPT2_JSON.name} in {res['seconds']:.0f} s")
    log.info(f"after, e.g.: {list(after.items())[:3]}; Armenia: {after[HELD_OUT[-1]]!r}")


if __name__ == "__main__":
    compute_gpt2(setup_logging("lora_gpt2_demo"))
