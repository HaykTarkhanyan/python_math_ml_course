"""L49: the two simulated toys of the deck. Writes results/l49_toys.json, which the figures and the slides read.

1. pid:  a 1 kg cart on a rail with a steady push against it (a slope). P alone, P + D, P + I + D.
2. dream: a cart must stop at 1.00 m, a wall stands at 1.10 m, and its friction is unknown. A controller (two gains) is tuned by
   trial and error (a) in ONE simulator with exactly friction 4, (b) over 30 random frictions. Both are then tested on 200 "real"
   frictions that neither tuning run contained.

Run from the repo root:  ./ma/.venv/Scripts/python.exe ml/ch21_physical_ai/py_src/l49_toys.py
Runtime: about 90 s on this laptop (measured 2026-12-30).
"""
import json
import time

import numpy as np

from l49_common import RESULTS, SEED, setup_logging

log = setup_logging("l49_toys")


# ------------------------------------------------------------------ 1. P, D, I on a cart with a slope
def pid_run(kp, ki, kd, push=-2.0, mass=1.0, goal=1.0, dt=0.01, seconds=8.0):
    """Force = kp * error + ki * accumulated error - kd * speed; the slope pushes with `push` newtons all the time."""
    x = v = acc = 0.0
    xs = []
    for _ in range(int(round(seconds / dt))):
        xs.append(x)
        e = goal - x
        acc += e * dt
        u = kp * e + ki * acc - kd * v
        v += (u + push) / mass * dt
        x += v * dt
    return np.array(xs)


# ------------------------------------------------------------------ 2. one exact simulator or many random ones
DT, DELAY, T_MAX = 0.01, 8, 5.0             # 10 ms steps, commands arrive 80 ms late, a trial lasts 5 s
GOAL, WALL, TOL, U_MAX = 1.0, 1.10, 0.02, 10.0
EXACT, LOW, HIGH = 4.0, 1.0, 7.0            # friction force = - b * speed; b in N per (m/s)


def drive(kp, kd, b):
    """Cart runs for every (gains, friction) pair of the broadcast arrays. Returns seconds to settle (5 = failed) and crash flags."""
    kp, kd, b = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (kp, kd, b)))
    x, v = np.zeros(kp.shape), np.zeros(kp.shape)
    crashed = np.zeros(kp.shape, dtype=bool)
    last_out = np.zeros(kp.shape)
    queue = [np.zeros(kp.shape) for _ in range(DELAY)]
    n = int(round(T_MAX / DT))
    for i in range(n):
        queue.append(np.clip(kp * (GOAL - x) - kd * v, -U_MAX, U_MAX))
        u = queue.pop(0)
        v = np.where(crashed, 0.0, v + (u - b * v) * DT)
        x = np.where(crashed, x, x + v * DT)
        crashed |= x >= WALL
        last_out = np.where(np.abs(x - GOAL) > TOL, (i + 1) * DT, last_out)
    settle = np.where(crashed, T_MAX, np.minimum(last_out, T_MAX))
    return settle, crashed


def path(kp, kd, b):
    """One run, positions over time, for drawing."""
    x = v = 0.0
    queue, xs = [0.0] * DELAY, []
    for _ in range(int(round(T_MAX / DT))):
        xs.append(x)
        queue.append(float(np.clip(kp * (GOAL - x) - kd * v, -U_MAX, U_MAX)))
        u = queue.pop(0)
        v += (u - b * v) * DT
        x += v * DT
        if x >= WALL:
            xs.append(WALL)
            break
    return xs


def dream(rng):
    n_try = 3000
    kp, kd = rng.uniform(0.5, 40, n_try), rng.uniform(0, 12, n_try)          # the same 3,000 tries for both
    train_b = rng.uniform(LOW, HIGH, 30)
    real_b = rng.uniform(LOW, HIGH, 200)
    if set(real_b) & set(train_b) or EXACT in real_b:
        raise ValueError("a real friction was seen during tuning")
    t_exact, _ = drive(kp, kd, EXACT)
    t_many, _ = drive(kp[:, None], kd[:, None], train_b[None, :])
    i, j = int(np.argmin(t_exact)), int(np.argmin(t_many.mean(1)))
    out = {"tries": n_try, "train_frictions": 30, "real_frictions": 200, "exact_friction": EXACT, "range": [LOW, HIGH],
           "goal": GOAL, "wall": WALL, "delay_s": DELAY * DT, "u_max": U_MAX}
    grid = np.round(np.arange(0.25, 9.01, 0.05), 2)
    for name, k in (("one", i), ("many", j)):
        s_real, c_real = drive(kp[k], kd[k], real_b)
        s_grid, c_grid = drive(kp[k], kd[k], grid)
        ok = ~c_real & (s_real < T_MAX)
        out[name] = {"kp": round(float(kp[k]), 2), "kd": round(float(kd[k]), 2),
                     "sim_time_at_exact": round(float(drive(kp[k], kd[k], EXACT)[0]), 2),
                     "real_crashes": int(c_real.sum()), "real_not_settled": int((~c_real & (s_real >= T_MAX)).sum()),
                     "real_ok": int(ok.sum()), "real_time_when_ok": round(float(s_real[ok].mean()), 2),
                     "crash_below": round(float(grid[c_grid].max()), 2) if c_grid.any() else None,
                     "grid_b": grid.tolist(), "grid_time": np.round(s_grid, 2).tolist(), "grid_crash": c_grid.tolist(),
                     "path_exact": np.round(path(kp[k], kd[k], EXACT), 4).tolist(),
                     "path_low": np.round(path(kp[k], kd[k], 1.5), 4).tolist()}
        log.info(f"{name}: " + str({a: v for a, v in out[name].items() if not a.startswith(("grid", "path"))}))
    return out


if __name__ == "__main__":
    t0 = time.time()
    res = {"seed": SEED, "pid": {}}
    for name, gains in {"P": (4.0, 0.0, 0.0), "PD": (4.0, 0.0, 3.0), "PID": (4.0, 2.5, 3.0)}.items():
        xs = pid_run(*gains)
        res["pid"][name] = {"gains": gains, "x": np.round(xs, 4).tolist(), "end": round(float(xs[-1]), 3),
                            "max": round(float(xs.max()), 3)}
        log.info(f"pid {name}: end {xs[-1]:.3f}, max {xs.max():.3f}")
    res["dream"] = dream(np.random.default_rng(SEED))
    res["dream_other_seeds"] = []                            # is the picture an accident of the seed?
    for s in (1, 2, 3, 4):
        r = dream(np.random.default_rng(s))
        res["dream_other_seeds"].append({"seed": s, "one": r["one"]["real_crashes"], "many": r["many"]["real_crashes"]})
    log.info(f"crashes of 200, other seeds: {res['dream_other_seeds']}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "l49_toys.json").write_text(json.dumps(res), encoding="utf-8")
    log.info(f"done in {time.time() - t0:.1f} s")
