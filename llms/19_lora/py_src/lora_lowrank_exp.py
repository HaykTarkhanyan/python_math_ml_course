"""LLM-13's small CPU experiment: is a real fine-tuning update low rank, and does low rank keep its effect?

Model: multilingual-e5-small (2023; 118M parameters, already in the local Hugging Face cache, never downloaded
here). Task: the lecture's running example turned into search, because that is what this model does: the query is
an Armenian sentence typed in Latin letters, the right passage is the same sentence in Armenian script.
Data: sentences of the local Armenian Wikipedia sample (llms/01_tokenization/data), romanized with the letter
table YerevaNN published in 2016 (results/translit_hy_yerevann2016.json). Train and test come from different parts
of the file, and no test sentence occurs in training.

  --time    one training step of each kind, timed (nothing saved)
  --full    every weight matrix of the 12 blocks trained (72 matrices, 21.2M weights; embeddings frozen):
            recall@1 before and after on the task and on two control searches it was never trained on
            (Armenian script only, English); then the update dW of every matrix is cut to its top r
            directions (SVD) and the task is scored again          -> results/lora_lowrank_full.json
  --lora R  the same data, order and number of steps, but only a rank-R LoRA on the same 72 matrices is trained
                                                                  -> results/lora_lowrank_lora_rR.json
One seed (509) per run; learning rates fixed beforehand (full 1e-4, LoRA ten times that), not tuned.

Run (repo root; 2 threads, below-normal priority, one at a time, in the background):
  ./ma/.venv/Scripts/python.exe -u llms/19_lora/py_src/lora_lowrank_exp.py --full      # see "seconds" in the JSON
  ./ma/.venv/Scripts/python.exe -u llms/19_lora/py_src/lora_lowrank_exp.py --lora 8
"""
import ctypes
import json
import logging
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"            # cached model only, never a download
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np

HERE = Path(__file__).resolve()
CH, ROOT = HERE.parents[1], HERE.parents[3]
RESULTS, LOGS = CH / "results", ROOT / "logs"
DATA = ROOT / "llms" / "01_tokenization" / "data"
TABLE = RESULTS / "translit_hy_yerevann2016.json"
MODEL = "intfloat/multilingual-e5-small"

SEED, STEPS, BATCH, TEMP = 509, 40, 12, 0.01
LR = {"full": 1e-4, "lora": 1e-3}
ALPHA_OVER_R = 2.0
N_TEST, N_CONTROL, MAX_LEN = 150, 80, 48
CUT_RANKS = [1, 4, 16, 64]


def setup_logging():
    LOGS.mkdir(exist_ok=True)
    lg = logging.getLogger("lora_lowrank_exp")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(LOGS / "lora_lowrank_exp.log", encoding="utf-8")):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


# ---------------------------------------------------------------- data
def romanize(text, table, rng):
    out, i = [], 0
    while i < len(text):
        two = text[i:i + 2]
        key = two if two in table else text[i]
        if key in table:
            opts = list(table[key].items())
            p = np.array([v for _, v in opts], dtype=float)
            out.append(opts[rng.choice(len(opts), p=p / p.sum())][0])
        else:
            out.append(text[i])
        i += len(key)
    return "".join(out)


def sentences(path, ok, lo, hi):
    """Paragraphs as lists of clean sentences, in file order."""
    paras = []
    for para in path.read_text(encoding="utf-8").split("\n"):
        ss = [s.strip() for s in re.split(r"[։:]|(?<=[a-z])\.\s", para)]
        paras.append([s for s in ss if ok(s) and lo <= len(s) <= hi])
    return [p for p in paras if p]


def make_data():
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)

    def ok_hy(s):
        return re.fullmatch(r"[Ա-Ֆ][ա-և]+(?:,? [Ա-Ֆա-և]+){2,8}", s) is not None

    def ok_en(s):
        return re.fullmatch(r"[A-Z][a-z]+(?:,? [A-Za-z]+){3,11}", s) is not None

    hy = sentences(DATA / "hy_wiki_20000000.txt", ok_hy, 18, 60)
    en = sentences(DATA / "en_wiki_5000000.txt", ok_en, 18, 70)
    cut, cut2 = int(0.6 * len(hy)), int(0.8 * len(hy))
    pool_train = sorted({s for p in hy[:cut] for s in p if len(s) <= 42})
    train_set = set(pool_train)
    pool_test = sorted({s for p in hy[cut:cut2] for s in p if len(s) <= 42} - train_set)
    tr = [pool_train[i] for i in rng.choice(len(pool_train), STEPS * BATCH, replace=False)]
    te = [pool_test[i] for i in rng.choice(len(pool_test), N_TEST, replace=False)]

    def neighbours(paras):
        pairs = [(p[0], p[1]) for p in paras if len(p) >= 2 and p[0] != p[1]]
        return [pairs[i] for i in rng.choice(len(pairs), N_CONTROL, replace=False)]

    return {"train": [(romanize(s, table, rng), s) for s in tr],
            "test": [(romanize(s, table, rng), s) for s in te],
            "control_hy": neighbours(hy[cut2:]), "control_en": neighbours(en)}


# ---------------------------------------------------------------- model
def load():
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, dtype=torch.float32).eval()      # eval: no dropout, so runs differ in
    for p in model.parameters():                                              # one thing only: what is trained
        p.requires_grad_(False)
    return torch, tok, model


def linears(torch, model):
    return {n: m for n, m in model.encoder.named_modules() if isinstance(m, torch.nn.Linear)}


def embed(torch, tok, model, texts):
    b = tok(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    h = model(**b).last_hidden_state
    m = b["attention_mask"][..., None].float()
    return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1)


def ranks(torch, tok, model, pairs):
    """1 = the right passage came first, among all passages of the set."""
    with torch.no_grad():
        q = torch.cat([embed(torch, tok, model, ["query: " + a for a, _ in pairs[i:i + 25]])
                       for i in range(0, len(pairs), 25)])
        d = torch.cat([embed(torch, tok, model, ["passage: " + b for _, b in pairs[i:i + 25]])
                       for i in range(0, len(pairs), 25)])
        s = q @ d.T
        return (s > s.diagonal()[:, None]).sum(1).add(1).tolist()


def recall1(r):
    return sum(x == 1 for x in r) / len(r)


def step_loss(torch, tok, model, batch):
    q = embed(torch, tok, model, ["query: " + a for a, _ in batch])
    d = embed(torch, tok, model, ["passage: " + b for _, b in batch])
    return torch.nn.functional.cross_entropy(q @ d.T / TEMP, torch.arange(len(batch)))


def add_lora(torch, model, r):
    from torch import nn

    class LoRA(nn.Module):
        """base(x) + (alpha/r) B A x, with A (r x in) random and B (out x r) zero."""
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
            self.B = nn.Parameter(torch.zeros(base.out_features, r))

        def forward(self, x):
            return self.base(x) + ALPHA_OVER_R * (x @ self.A.T @ self.B.T)

    out = []
    for name in list(linears(torch, model)):
        parent = model.encoder.get_submodule(name.rsplit(".", 1)[0])
        layer = LoRA(getattr(parent, name.rsplit(".", 1)[1]))
        setattr(parent, name.rsplit(".", 1)[1], layer)
        out += [layer.A, layer.B]
    return out


def train(torch, tok, model, params, lr, data, log, steps=STEPS):
    opt = torch.optim.Adam(params, lr=lr)
    losses, t0 = [], time.time()
    for k in range(steps):
        loss = step_loss(torch, tok, model, data["train"][k * BATCH:(k + 1) * BATCH])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if k % 5 == 4 or k == 0:
            el = time.time() - t0
            log.info(f"step {k + 1}/{steps}: loss {losses[-1]:.3f}; {el:.0f} s elapsed, "
                     f"~{el / (k + 1) * (steps - k - 1):.0f} s left")
    return losses, time.time() - t0


def score_all(torch, tok, model, data, log, label):
    r = {k: ranks(torch, tok, model, data[k]) for k in ("test", "control_hy", "control_en")}
    log.info(f"{label}: recall@1 " + ", ".join(f"{k} {recall1(v):.3f}" for k, v in r.items()))
    return r


def save(name, res, log):
    (RESULTS / name).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info(f"wrote {name} in {res['seconds']:.0f} s")


def main():
    log = setup_logging()
    if sys.platform == "win32":                # below-normal priority: the user's own jobs come first
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    data = make_data()
    log.info(f"train {len(data['train'])}, test {len(data['test'])}; e.g. {data['train'][0]} | {data['test'][0]}")
    log.info(f"controls e.g. {data['control_hy'][0]} | {data['control_en'][0]}")
    if "--data" in sys.argv:
        return
    t_load = time.time()
    torch, tok, model = load()
    log.info(f"model loaded in {time.time() - t_load:.0f} s")
    t0 = time.time()
    mats = linears(torch, model)
    n_full = sum(m.weight.numel() for m in mats.values())
    info = {"model": MODEL, "date": time.strftime("%Y-%m-%d"), "seed": SEED, "steps": STEPS, "batch": BATCH,
            "temperature": TEMP, "threads": 2, "n_matrices": len(mats), "n_weights_in_them": n_full,
            "n_model": sum(p.numel() for p in model.parameters()),
            "examples": {k: v[:5] for k, v in data.items()}}

    if "--time" in sys.argv:
        for m in mats.values():
            m.weight.requires_grad_(True)
        train(torch, tok, model, [m.weight for m in mats.values()], LR["full"], data, log, steps=2)
        log.info(f"{len(mats)} matrices, {n_full:,} weights of {info['n_model']:,}")
        return

    before = score_all(torch, tok, model, data, log, "before")
    if "--full" in sys.argv:
        w0 = {n: m.weight.detach().clone() for n, m in mats.items()}
        for m in mats.values():
            m.weight.requires_grad_(True)
        losses, sec = train(torch, tok, model, [m.weight for m in mats.values()], LR["full"], data, log)
        for m in mats.values():
            m.weight.requires_grad_(False)
        after = score_all(torch, tok, model, data, log, "full, after")
        res = {**info, "kind": "full", "lr": LR["full"], "n_trained": n_full, "losses": losses,
               "train_seconds": sec, "ranks_before": before, "ranks_after": after, "seconds": time.time() - t0,
               "cpu_seconds": time.process_time()}
        save("lora_lowrank_full.json", res, log)                  # saved before the second half, which can fail alone
        svd = {n: torch.linalg.svd(m.weight - w0[n], full_matrices=False) for n, m in mats.items()}
        res["singular_values"] = {n: [round(float(x), 6) for x in s[1]] for n, s in svd.items()}
        res["ranks_cut"] = {}
        for r in CUT_RANKS:
            for n, m in mats.items():
                U, S, Vh = svd[n]
                m.weight.copy_(w0[n] + (U[:, :r] * S[:r]) @ Vh[:r])
            res["ranks_cut"][r] = ranks(torch, tok, model, data["test"])
            log.info(f"dW cut to rank {r}: recall@1 {recall1(res['ranks_cut'][r]):.3f}")
        res["seconds"], res["cpu_seconds"] = time.time() - t0, time.process_time()
        save("lora_lowrank_full.json", res, log)
    elif "--lora" in sys.argv:
        r = int(sys.argv[sys.argv.index("--lora") + 1])
        params = add_lora(torch, model, r)
        losses, sec = train(torch, tok, model, params, LR["lora"], data, log)
        after = score_all(torch, tok, model, data, log, f"LoRA rank {r}, after")
        save(f"lora_lowrank_lora_r{r}.json",
             {**info, "kind": "lora", "r": r, "alpha_over_r": ALPHA_OVER_R, "lr": LR["lora"],
              "n_trained": sum(p.numel() for p in params), "losses": losses, "train_seconds": sec,
              "ranks_before": before, "ranks_after": after, "seconds": time.time() - t0,
               "cpu_seconds": time.process_time()}, log)
    else:
        raise SystemExit("say --time, --full or --lora R")


if __name__ == "__main__":
    main()
