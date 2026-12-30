"""Reference numbers for the homework and the remarks of xx_tiny_world_model_solution.ipynb.

It runs the code cells of the notebook itself (from build_tiny_world_model_nb.py, up to the first push results), so the model,
the tables and the planner are the same, and then changes one thing at a time. Everything called "practice" uses other tables
than the 100 of the notebook: the settings of the planner were chosen on practice tables.

Run with the project venv (6 to 10 min on one CPU core, one training is ~1 min):
    ./ma/.venv/Scripts/python.exe ml/ch16_jepa/py_src/twm_homework.py
Writes results/twm_homework.json, which the notebook builder reads. Run this one first, then the builder.
"""
import json
import logging
import os
import sys
import time

import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from sklearn.metrics import r2_score

import build_tiny_world_model_nb as builder

LAST_CELL = "push_runs = {"               # the notebook is executed up to the cell that starts like this
log = logging.getLogger("twm_homework")


def setup_logging():
    logs = builder.REPO_ROOT / "logs"
    logs.mkdir(exist_ok=True)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(logs / "twm_homework.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        log.addHandler(handler)


def run_notebook():
    """Execute the notebook's code cells in one namespace, without drawing. Returns the namespace."""
    go.Figure.show = lambda self, *args, **kwargs: None
    os.chdir(builder.CH)
    notebook = {"__name__": "notebook"}
    for cell in builder.CELLS:
        if cell.cell_type != "code":
            continue
        exec(compile(cell.source, cell.source.splitlines()[0][:50], "exec"), notebook)
        if cell.source.startswith(LAST_CELL):
            return notebook
    raise RuntimeError(f"no cell starts with {LAST_CELL!r}")


def sigreg(vectors, directions=64):
    """Task 5: from many random directions the vectors should look like a bell curve (Maes et al., 2026, equation 2 and appendix A)."""
    # 1. random directions of length 1
    u = F.normalize(torch.randn(vectors.shape[1], directions), dim=0)
    seen = vectors @ u                                                        # (vectors, directions)

    # 2. the waves: the mean of cos and sin at 17 values of t
    t = torch.linspace(0.2, 4, 17)
    waves = seen[:, :, None] * t
    cosine, sine = waves.cos().mean(dim=0), waves.sin().mean(dim=0)           # (directions, 17)

    # 3. the distance to the bell curve
    bell = torch.exp(-t ** 2 / 2)
    difference = ((cosine - bell) ** 2 + sine ** 2) * bell
    return torch.trapezoid(difference, t).mean() * len(vectors)


def main():
    setup_logging()
    start = time.perf_counter()
    nb = run_notebook()
    log.info(f"notebook executed up to the push results, {time.perf_counter() - start:.0f} s")
    solve, wilson, with_model, push, reach = (nb[name] for name in ("solve", "wilson", "with_model", "push", "reach"))
    homework, preparation = {}, {}

    def score(name, task=push, **options):
        planner = options.pop("planner", None) or with_model()
        result = wilson(solve(task, planner, **options)["solved"])
        log.info(f"{name:<44} {result['solved']:>3} of {result['n']}  ({result['low']:.0%} to {result['high']:.0%})  "
                 f"{time.perf_counter() - start:.0f} s elapsed")
        return result

    def use(run):
        nb["encoder"], nb["predictor"] = run["encoder"], run["predictor"]
        nb["probe"], r2 = nb["ask"](run["encoder"])
        log.info(f"    R2 pusher {r2['pusher']:.3f}, block {r2['block']:.3f}, prediction error {np.mean(run['history'][-100:]):.4f}")
        return r2

    # ---------------------------------------------------------------- the planner, on practice tables
    practice = nb["push_tasks"](60, np.random.default_rng([nb["SEED"], 99]))
    preparation["with_way"] = score("practice: end + 0.3 way", practice)["share"]
    nb["WAY"] = 0.0
    preparation["end_only"] = score("practice: end only", practice)["share"]
    nb["WAY"] = 0.3
    preparation["pusher_counts"] = {
        str(weight): score(f"practice: perfect, the pusher counts {weight}", practice, planner=nb["with_perfect_imagination"](pusher_counts=weight))["share"]
        for weight in (1.0, 0.3, 0.1)}

    # ---------------------------------------------------------------- tasks 1 and 2: the planner
    homework["look"] = {str(k): score(f"task 1: look every {k}", look_every=k) for k in (1, 4, 8)}
    homework["candidates"] = {}
    for candidates in (20, 50, 300):
        nb["CANDIDATES"], nb["ELITE"] = candidates, candidates // 10
        homework["candidates"][str(candidates)] = score(f"task 2: {candidates} candidates")
    nb["CANDIDATES"], nb["ELITE"] = 100, 10

    # ---------------------------------------------------------------- task 4: only the block counts
    def block_only(goal_photo):
        def planner(pusher, block, task, rng, rest_of_plan):
            now = torch.tensor(nb["encode"](nb["encoder"], nb["photo"](pusher, block)))
            goal_vectors = nb["encode"](nb["encoder"], goal_photo(task["goal_pusher"], task["goal_block"]))
            goal = nb["positions_from"](goal_vectors)[:, 2:]

            def cost_of(lists):
                n_tables, n_lists, n_moves, _ = lists.shape
                moves = torch.tensor(lists, dtype=torch.float32).flatten(0, 1)
                imagined = nb["positions_from"](nb["imagine"](now.repeat_interleave(n_lists, dim=0), moves))[:, :, 2:]
                distances = ((imagined - np.repeat(goal, n_lists, axis=0)[:, None]) ** 2).sum(axis=2)
                return nb["total_cost"](distances).reshape(n_tables, n_lists)

            return nb["plan"](cost_of, len(pusher), nb["PLAN_AHEAD"], rng, rest_of_plan)
        return planner

    def pusher_in_a_corner(goal_pusher, goal_block):
        return nb["photo"](np.where(goal_block > 0.5, nb["PUSHER"], 1 - nb["PUSHER"]), goal_block)

    homework["block_only"] = {
        "normal": score("task 4: only the block counts", planner=block_only(nb["photo"])),
        "corner": score("task 4: ... with the pusher in a corner", planner=block_only(pusher_in_a_corner)),
    }

    def staged_photo(pusher, block, task, rng, rest_of_plan):
        '''Read both places of the block with the probe, put a pusher behind it, take our own goal photo.'''
        photo_now = nb["photo"](pusher, block)
        block_now = nb["positions_from"](nb["encode"](nb["encoder"], photo_now))[:, 2:]
        block_goal = nb["positions_from"](nb["encode"](nb["encoder"], pusher_in_a_corner(task["goal_pusher"], task["goal_block"])))[:, 2:]
        back = (block_now - block_goal) / np.linalg.norm(block_now - block_goal, axis=1, keepdims=True)
        behind = np.clip(block_goal + (nb["PUSHER"] + nb["BLOCK"]) * back, nb["PUSHER"], 1 - nb["PUSHER"])
        cost_of = nb["cost_in_the_head"](photo_now, nb["photo"](behind, block_goal))
        return nb["plan"](cost_of, len(pusher), nb["PLAN_AHEAD"], rng, rest_of_plan)

    homework["staged"] = score("task 4: our own goal photo", planner=staged_photo)

    # ---------------------------------------------------------------- other trainings
    use(nb["first_try"])
    preparation["first_try"] = {"push": score("first try (two terms)"), "reach": score("first try, reach", reach)}

    preparation["other_seeds"] = {}
    for seed in (510, 511):
        r2 = use(nb["train"](ask_for_the_action=True, seed=seed))
        preparation["other_seeds"][str(seed)] = {**r2, "push": score(f"training seed {seed}")}

    # task 5
    old_spread_term = nb["spread_term"]
    log.info(f"sigreg of a bell curve: {sigreg(torch.randn(300, 8)):.2f}, of a collapse: {sigreg(torch.zeros(300, 8)):.0f}")
    nb["spread_term"] = lambda vectors: 0.02 * sigreg(vectors)
    r2 = use(nb["train"](ask_for_the_action=True))
    homework["sigreg"] = {**r2, "push": score("task 5: SIGReg")}
    nb["spread_term"] = old_spread_term

    # task 3
    nb["positions"], nb["actions"] = nb["play"](nb["TABLES"], nb["MOVES"], curiosity=0.0)
    nb["pictures"] = nb["photos_of"](nb["positions"])
    run = nb["train"](ask_for_the_action=True)
    r2 = use(run)
    homework["lazy"] = {"pushes": nb["share_of_pushes"](nb["positions"]), **r2, "error": float(np.mean(run["history"][-100:])), "push": score("task 3: lazy player"),
                        "reach": score("task 3: lazy player, reach", reach)}

    # ---------------------------------------------------------------- grey photos, two terms: what the first encoder of all learned
    def grey_input(pictures):
        colours = colour_input(pictures).unflatten(-1, (-1, 3))
        return colours.mean(dim=-1, keepdim=True).expand(*colours.shape).flatten(-2)

    nb["positions"], nb["actions"] = nb["play"](nb["TABLES"], nb["MOVES"], curiosity=0.5)
    nb["pictures"] = nb["photos_of"](nb["positions"])
    colour_input, nb["as_input"] = nb["as_input"], grey_input
    r2 = use(nb["train"](ask_for_the_action=False))
    nb["as_input"] = colour_input
    brightness = [float((colour - nb["TABLE_COLOUR"]).mean()) for colour in (nb["PUSHER_COLOUR"], nb["BLOCK_COLOUR"])]
    weight = [brightness[0] * nb["PUSHER"] ** 2, brightness[1] * nb["BLOCK"] ** 2]

    def centre(positions):
        return ((weight[0] * positions[..., :2] + weight[1] * positions[..., 2:]) / sum(weight)).reshape(-1, 2)

    one_point = nb["fit_probe"](centre(nb["positions"]), nb["positions"])
    truth = nb["test_positions"].reshape(-1, 4)
    centre_r2 = r2_score(truth, one_point.predict(centre(nb["test_positions"])), multioutput="raw_values")
    preparation["grey"] = {**r2, "centre_pusher": float(centre_r2[:2].mean()), "centre_block": float(centre_r2[2:].mean())}
    log.info(f"grey photos: {preparation['grey']}")

    out = builder.CH / "results" / "twm_homework.json"
    out.write_text(json.dumps({"about": "written by py_src/twm_homework.py", "homework": homework, "preparation": preparation}, indent=1), encoding="utf-8")
    log.info(f"wrote {out}, {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
