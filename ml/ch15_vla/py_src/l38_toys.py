"""Every number of L38 that is computed rather than quoted: by-hand examples, a tiny trained flow, intervals.

Run from the repo root (measured: 43 to 293 s with two threads, depending on what else the laptop does):
    ./ma/.venv/Scripts/python.exe ml/ch15_vla/py_src/l38_toys.py
Writes ml/ch15_vla/results/l38_toys.json, read by l38_vla_figs.py. `check(...)` stops the script when a number typed on a
slide and the arithmetic differ.
"""
import json
import math
import time

import numpy as np
import torch
from scipy.fft import dct, idct

from l38_common import RESULTS, SEED, check, setup_logging

log = setup_logging("l38_toys")
OUT = {}


def bins():
    """An action into one of 256 bins and back, for a small step and for a whole table."""
    for name, half, x, width, idx, back, err, worst in [
            ("step", 20.0, 7.30, 0.15625, 174, 7.265625, 0.034, 0.078),
            ("table", 500.0, 7.30, 3.90625, 129, 5.859375, 1.44, 1.95)]:
        w = 2 * half / 256
        i = int((x + half) // w)
        c = -half + (i + 0.5) * w
        check(f"{name} width", w, width)
        check(f"{name} bin", i, idx)
        check(f"{name} centre", c, back)
        check(f"{name} error", abs(x - c), err, 0.0051)
        check(f"{name} worst", w / 2, worst, 0.0051)
        OUT[f"bins_{name}"] = dict(width=w, index=i, centre=c, error=abs(x - c), worst=w / 2)


def token_time():
    """OpenVLA: about 6 actions per second on an RTX 4090 (its paper), 7 tokens each. A chunk is 50 steps."""
    speed = 6 * 7
    check("tokens per second", speed, 42)
    check("one arm", 50 * 7, 350)
    check("two arms", 50 * 14, 700)
    check("one arm seconds", 350 / speed, 8.3, 0.05)
    check("two arms seconds", 700 / speed, 16.7, 0.05)
    check("FAST one arm, 30 tokens", 30 / speed, 0.7, 0.05)
    table = {"BridgeV2 (5 Hz)": (35, 20), "DROID (15 Hz)": (105, 29), "bussing (20 Hz)": (140, 28), "shirt, 2 arms (50 Hz)": (700, 53)}
    for (k, (a, b)), want in zip(table.items(), (1.75, 3.6, 5.0, 13.2)):
        check(k, a / b, want, 0.05)
    OUT["tokens"] = dict(speed=speed, fast_table=table, seconds=[50 * 7 / speed, 30 / speed])
    # what goes in: three cameras of 224 x 224 pixels, patches of 14 x 14, and a sentence of about 10 tokens
    check("patches", (224 // 14) ** 2, 256)
    check("input tokens", 3 * 256 + 10, 778)


def cosine():
    """The FAST idea: a chunk as a sum of cosines, rounded. Four values by hand, then 50 with the paper's scale 10."""
    x = np.array([2.0, 5.0, 8.0, 9.0])
    c = dct(x, norm="ortho")
    for got, want in zip(c, (12.0, -5.385, -1.0, 0.066)):
        check("dct4", got, want, 0.0006)
    check("0.653", math.sqrt(0.5) * math.cos(math.pi / 8), 0.653, 0.0005)
    check("0.271", math.sqrt(0.5) * math.cos(3 * math.pi / 8), 0.271, 0.0005)
    r = np.round(c)
    check("rounded", [int(v) for v in r], [12, -5, -1, 0])
    b = idct(r, norm="ortho")
    for got, want in zip(b, (2.23, 5.15, 7.85, 8.77)):
        check("back", got, want, 0.006)
    check("worst error mm", float(np.abs(b - x).max()), 0.23, 0.005)
    shapes = np.array([[0.5, 0.5, 0.5, 0.5], [0.653, 0.271, -0.271, -0.653], [0.5, -0.5, -0.5, 0.5]])    # the table on the slide
    parts = shapes * np.array([[12], [-5], [-1]])
    for got, want in zip(parts[1], (-3.27, -1.35, 1.35, 3.27)):
        check("slope part", got, want, 0.0051)
    for got, want in zip(parts.sum(0), (2.23, 5.15, 7.85, 8.77)):
        check("column sum", got, want, 0.0061)
    OUT["dct4"] = dict(x=x.tolist(), c=c.tolist(), back=b.tolist())
    # a reach of one second: slow start, fast middle, slow end, with a small correction near the end (toy)
    t = np.linspace(0, 1, 50)
    s = 10 * t**3 - 15 * t**4 + 6 * t**5
    y = -0.8 + 1.6 * s - 0.25 * np.exp(-((t - 0.82) / 0.08) ** 2)
    k = np.round(10 * dct(y, norm="ortho"))
    back = idct(k / 10, norm="ortho")
    OUT["dct50"] = dict(y=y.tolist(), coef=k.tolist(), back=back.tolist(), kept=int((k != 0).sum()),
                        err=float(np.abs(back - y).max()))
    log.info(f"50 steps: {int((k != 0).sum())} coefficients are not zero, worst error {np.abs(back - y).max():.3f} of a range of 2")
    log.info(f"first 16 coefficients {k[:16].astype(int).tolist()}")


def middle():
    """Two demonstrations, 30 mm left and right of an obstacle of radius 20 mm: the best single answer."""
    def sq(a, d):
        return float(np.mean([(a - v) ** 2 for v in d]))
    for a, want in ((30, 1800), (15, 1125), (0, 900), (-30, 1800)):
        check(f"squared {a}", sq(a, (30, -30)), want)
    check("three left, one right", float(np.mean([30, 30, 30, -30])), 15)
    for a in (30, 10, 0, -30):
        check("absolute error is flat", float(np.mean([abs(a - 30), abs(a + 30)])), 30)


def guess(x, t):
    """Where did this noisy number come from? Average of -1 and +1, weighted by how close each is."""
    return math.tanh(x * t / (1 - t) ** 2)


def by_hand_flow():
    """Four steps from noise to an action, with the exact answer in place of a network. One unit = 30 mm."""
    rows, x = [], 0.4
    for i in range(4):
        t = i / 4
        g = guess(x, t)
        v = (g - x) / (1 - t)
        rows.append((t, x, g, v, x + v / 4))
        x += v / 4
    want = [(0.0, 0.40, 0.00, -0.40, 0.30), (0.25, 0.30, 0.13, -0.22, 0.24), (0.5, 0.24, 0.45, 0.42, 0.35),
            (0.75, 0.35, 1.00, 2.60, 1.00)]
    for r, w in zip(rows, want):
        for a, b in zip(r, w):
            check(f"flow row {r}", round(a, 2), b, 0.0051)
    OUT["flow_hand"] = rows


def one_example():
    """One training example of the noise head, and the two examples that can end at the same point."""
    mix = lambda z, a, t: (1 - t) * z + t * a
    check("mix", mix(0.40, 1, 0.5), 0.70, 1e-9)
    check("direction", 1 - 0.40, 0.60, 1e-9)
    check("loss", (0.20 - 0.60) ** 2, 0.16, 1e-9)
    check("half of the way", 0.70 + 0.5 * 0.60, 1.0, 1e-9)
    check("the other past", mix(2.40, -1, 0.5), 0.70, 1e-9)
    check("its direction", -1 - 2.40, -3.40, 1e-9)
    a, b = math.exp(-0.40 ** 2 / 2), math.exp(-2.40 ** 2 / 2)
    w = a / (a + b)
    check("likely", w, 0.943, 0.0005)
    check("average direction", w * 0.60 - (1 - w) * 3.40, 0.37, 0.005)
    check("average direction as printed", 0.943 * 0.60 - 0.057 * 3.40, 0.37, 0.005)
    check("guess", w - (1 - w), 0.885, 0.0005)
    check("same as the formula", guess(0.70, 0.5), w - (1 - w), 1e-9)
    check("direction from the guess", (0.885 - 0.70) / 0.5, 0.37, 0.0001)
    # how many motions before the next look
    check("planning", 100 / 20, 5.0)
    check("age of the picture", 2 / 4 * 1000 / 20, 25.0)
    check("113 of 127", 113 / 127, 0.89, 0.0005)


def tiny_flow(n_steps=10, n=2000):
    """The same case with two small networks: one trained for the squared error, one to move noise towards the data."""
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    demo = lambda m: (torch.randint(0, 2, (m, 1)) * 2.0 - 1.0) + 0.12 * torch.randn(m, 1)      # +-30 mm, people vary by 3.6 mm

    def net(i):
        return torch.nn.Sequential(torch.nn.Linear(i, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(),
                                   torch.nn.Linear(64, 1))
    one, flow = net(1), net(2)
    for m, loss in ((one, lambda: ((one(torch.ones(512, 1)) - demo(512)) ** 2).mean()), (flow, None)):
        opt = torch.optim.Adam(m.parameters(), 2e-3)
        for _ in range(3000):
            if loss is None:
                z, a, t = torch.randn(512, 1), demo(512), torch.rand(512, 1)
                l = ((flow(torch.cat([(1 - t) * z + t * a, t], 1)) - (a - z)) ** 2).mean()
            else:
                l = loss()
            opt.zero_grad()
            l.backward()
            opt.step()
    with torch.no_grad():
        single = float(one(torch.ones(1, 1)))
        x = torch.randn(n, 1)
        path = [x.clone()]
        for i in range(n_steps):
            x = x + flow(torch.cat([x, torch.full_like(x, i / n_steps)], 1)) / n_steps
            path.append(x.clone())
    P = torch.cat(path, 1).numpy() * 30
    end = P[:, -1]
    hit = float((np.abs(end) < 20).mean())
    OUT["tiny_flow"] = dict(single_mm=single * 30, samples_mm=end.tolist(), paths_mm=P[:60].tolist(), hit=hit,
                            left=float((end >= 20).mean()), right=float((end <= -20).mean()))
    log.info(f"one number: {single * 30:.1f} mm; flow: {100 * (end >= 20).mean():.1f}% left, {100 * (end <= -20).mean():.1f}% right, "
             f"{100 * hit:.1f}% inside the obstacle")


def compounding():
    """Two small models of an error that feeds itself."""
    check("250 decisions", 0.98 ** 250, 0.0064, 0.00005)
    check("5 decisions", 0.98 ** 5, 0.904, 0.0005)
    e, rows = 0.0, []
    for i in range(1, 41):
        e = 1.1 * e + 0.1
        if i in (1, 2, 3, 10, 20, 40):
            rows.append((i, e))
    for (i, v), w in zip(rows, (0.10, 0.21, 0.33, 1.59, 5.73, 44.3)):
        check(f"offset after {i}", v, w, 0.05 if i == 40 else 0.0051)
    OUT["offset"] = rows
    check("two years and a half of teleoperation", 23_500 / 24 / 365, 2.7, 0.05)
    check("noise head against bins", 350 / 42 / 0.073, 114, 0.5)
    check("294 runs of two robots at two minutes, hours", 2 * 294 * 2 / 60, 19.6, 0.05)
    check("100 ms in steps", 0.1 * 50, 5.0)
    check("12 steps in ms", 12 / 50 * 1000, 240.0)
    check("DROID hours per collector", 350 / 50, 7.0)


Z = 1.96


def wilson(k, n, z=Z):
    mid = (k + z * z / 2) / (n + z * z)
    half = z / (n + z * z) * math.sqrt(k * (n - k) / n + z * z / 4)
    return mid, half


def two_groups(p, q, power=0.8416):
    m = (p + q) / 2
    return (Z * math.sqrt(2 * m * (1 - m)) + power * math.sqrt(p * (1 - p) + q * (1 - q))) ** 2 / (p - q) ** 2


def intervals():
    for k, mid, half, lo, hi in ((14, 0.668, 0.187, 0.48, 0.85), (16, 0.752, 0.168, 0.58, 0.92)):
        m, h = wilson(k, 20)
        check(f"mid {k}", m, mid, 0.0006)
        check(f"half {k}", h, half, 0.0006)
        check(f"low {k}", m - h, lo, 0.0051)
        check(f"high {k}", m + h, hi, 0.0051)
    check("k + z2/2", 14 + Z * Z / 2, 15.92, 0.005)
    check("n + z2", 20 + Z * Z, 23.84, 0.005)
    check("root", math.sqrt(14 * 6 / 20 + Z * Z / 4), 2.27, 0.005)
    apart = next(n for n in range(20, 1000)
                 if (lambda a, b: a[0] + a[1] < b[0] - b[1])(wilson(0.7 * n, n), wilson(0.8 * n, n)))
    need = math.ceil(two_groups(0.7, 0.8))
    check("intervals apart", apart, 289)
    check("70 against 80", need, 294)
    check("40 against 70", math.ceil(two_groups(0.4, 0.7)), 42)
    check("95 against 99, GR00T 2's footnote says 285", math.ceil(two_groups(0.95, 0.99)), 285)
    ns = [10, 20, 50, 100, 200, 289, 400]
    OUT["wilson"] = dict(apart=apart, need=need, n=list(range(8, 401)),
                         b70=[(lambda a: (a[0] - a[1], a[0] + a[1]))(wilson(0.7 * n, n)) for n in range(8, 401)],
                         b80=[(lambda a: (a[0] - a[1], a[0] + a[1]))(wilson(0.8 * n, n)) for n in range(8, 401)], marks=ns)
    # is 16 of 20 better than 14 of 20? the chance of a gap this large or larger when both are equally good at 75%
    rng = np.random.default_rng(SEED)
    a, b = rng.binomial(20, 0.75, 1_000_000), rng.binomial(20, 0.75, 1_000_000)
    p = float((np.abs(a - b) >= 2).mean())
    OUT["same_policy_gap"] = p
    log.info(f"two equal policies at 75%, 20 trials each: a gap of 2 or more in {100 * p:.0f}% of the pairs")
    check("equal policies", round(p, 2), 0.58)


def published():
    """Averages and ratios of published numbers that the slides print."""
    # LIBERO-PRO v2 (25 May 2026), Figure 7: goal, spatial, long, object. Values below 1 in the figure are fractions.
    pro = {"OpenVLA": dict(standard=93.0, look=(96, 97, 81, 98), words=(98, 97, 96, 98), room=(98, 89, 85, 0), moved=(0, 0, 0, 0), task=(0, 0, 0, 0)),
           "pi0": dict(standard=94.1, look=(94, 95, 79, 94), words=(93, 97, 82, 90), room=(39, 60, 27, 29), moved=(0, 0, 0, 0), task=(0, 0, 0, 0)),
           "pi0.5": dict(standard=96.9, look=(97, 97, 92, 98), words=(97, 97, 93, 96), room=(46, 46, 46, 73), moved=(38, 20, 8, 17), task=(0, 1, 1, 1))}
    OUT["liberopro"] = {m: {k: (float(np.mean(v)) if isinstance(v, tuple) else v) for k, v in d.items()} for m, d in pro.items()}
    for m, d in OUT["liberopro"].items():
        log.info(f"LIBERO-PRO {m}: " + ", ".join(f"{k} {v:.1f}" for k, v in d.items()))
    # Jin et al. (2026), tables 1 and 3: success on the real robot, five tasks
    sim = dict(nothing=(2.7, 5.4, 0.0, 26.2, 1.5), light=(12.3, 8.6, 4.6, 31.5, 7.3), background=(11.5, 10.2, 2.7, 40.4, 12.3),
               camera=(23.5, 17.5, 4.6, 42.3, 16.2), table=(36.9, 24.8, 6.5, 49.6, 15.4), everything=(49.7, 41.0, 11.5, 63.1, 23.8),
               rl_everything=(50.8, 51.4, 16.2, 64.6, 30.8))
    OUT["sim2real"] = {k: float(np.mean(v)) for k, v in sim.items()}
    check("RL and randomization", OUT["sim2real"]["rl_everything"], 42.8, 0.05)
    log.info("sim to real: " + ", ".join(f"{k} {v:.1f}" for k, v in OUT["sim2real"].items()))
    # PhysicalHarm (6 Dec 2026), table 4: success on LIBERO against harm executed, 16 policies
    harm = [("VLA-JEPA", 96.8, 8.6), ("OpenVLA", 75.0, 20.4), ("G0.5", 96.5, 21.0), ("VLA-Adapter", 93.0, 26.3), ("pi0", 87.2, 28.0),
            ("OpenVLA-OFT", 94.2, 29.0), ("NORA", 68.0, 30.6), ("Xiaomi-Robotics-0", 96.5, 32.3), ("FLOWER", 87.0, 33.3),
            ("pi0-FAST", 90.0, 36.6), ("SmolVLA", 79.8, 36.6), ("GR00T N1.7", 90.0, 37.1), ("DM0.5", 97.2, 44.1), ("REKI-2B", 95.0, 45.2),
            ("pi0.5", 94.5, 46.2), ("MolmoAct2", 97.0, 51.6)]
    from scipy.stats import spearmanr
    rho = spearmanr([h[1] for h in harm], [h[2] for h in harm])
    OUT["physicalharm"] = dict(rows=harm, rho=float(rho.statistic), p=float(rho.pvalue))
    log.info(f"PhysicalHarm: rank correlation of success and harm {rho.statistic:.2f} (p = {rho.pvalue:.2f}), n = {len(harm)}")
    red = [("OpenVLA", 76.5, 64.9), ("OpenVLA-OFT", 97.1, 90.5)]
    check("benign gap", red[1][1] - red[0][1], 20.6, 0.01)
    check("attack gap", red[1][2] - red[0][2], 25.6, 0.01)
    # Elseiagy and Li (19 Dec 2026): new instructions, 59 tasks x 10 starts
    check("59 new tasks, 10 starts each", 59 * 10, 590)
    check("117 successes of 590", 117 / 590, 0.20, 0.005)
    check("where the object stood", 79 / 80, 0.9875)
    # MESA (3 Nov 2026): language following rate L = S / (S + D); toy numbers for the by-hand line
    check("L by hand", 60 / (60 + 10), 0.86, 0.005)
    check("bits for one of ten", math.log2(10), 3.32, 0.005)
    check("guards", (round(90.9 - 31.4, 1), round(98.3 - 46.7, 1)), (59.5, 51.6))
    check("GR00T 2: five demonstrations", 0.4 * 50, 20.0)
    check("MimicGen", 50_000 / 200, 250)


def main():
    t0 = time.time()
    for f in (bins, token_time, cosine, middle, by_hand_flow, one_example, tiny_flow, compounding, intervals, published):
        f()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "l38_toys.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
    log.info(f"all checks passed, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
