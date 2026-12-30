"""The small experiments of L50 (world models you can watch). Everything here is a toy made to show a mechanism.

    ./ma/.venv/Scripts/python.exe ml/ch21_physical_ai/py_src/l50_toys.py            # all parts, ~9 min (of it ball ~7 min) on this laptop while four other jobs ran, 30 Dec 2026
    ./ma/.venv/Scripts/python.exe ml/ch21_physical_ai/py_src/l50_toys.py ball       # one part: luck denoise buttons ball squeeze

Writes results/l50_toys.json (the figures and the slide numbers are derived from it by l50_figs.py).

luck     20 actions that all work half of the time; a planner picks the one that looks best in a log of n tries each
denoise  a ball on the tip of a roof falls left or right; the exact best "cleaner" for that toy, used in one go and in 8 steps
buttons  a player with 5 hidden keys; k-means on "what changed between two frames" finds the keys without labels
ball     a ball in a box; a small network learns one step ahead from noisy data and is then fed its own predictions
squeeze  16x16 pictures of a ball compressed to 2 numbers and rebuilt, by PCA and by a small network
"""
import json
import sys
import time

import numpy as np

from l50_common import RESULTS, SEED, setup_logging

log = setup_logging("l50_toys")
OUT = RESULTS / "l50_toys.json"


def rnd(a, d=4):
    return np.round(np.asarray(a, dtype=float), d).tolist()


# ---------------------------------------------------------------- luck
def luck():
    rng = np.random.default_rng(SEED)
    k, reps, ns = 20, 20_000, [1, 3, 10, 30, 100, 300]
    promise = [float((rng.binomial(n, 0.5, size=(reps, k)) / n).max(axis=1).mean()) for n in ns]
    return {"actions": k, "repeats": reps, "true_success": 0.5, "tries_each": ns, "promise_of_best": rnd(promise)}


# ---------------------------------------------------------------- denoise
def ball_image(x, y, size=24, r=2.1, roof=True):
    yy, xx = np.mgrid[0:size, 0:size]
    img = 1 / (1 + np.exp((np.hypot(xx - x, yy - y) - r) * 3))
    if roof:                                                   # a small roof in the middle of the floor
        img = np.maximum(img, 0.45 * ((np.abs(xx - (size - 1) / 2) <= (yy - 15)) & (yy >= 15)))
    return img


def best_guess(x_t, t, data):
    """The average of all possible clean pictures, weighted by how well each explains x_t = (1 - t) noise + t picture (exact for this toy).

    t is the share of the PICTURE, the same convention as L38: 0 is pure noise, 1 is done."""
    d = ((x_t[:, None, :] - t * data[None]) ** 2).sum(-1) / (2 * (1 - t) ** 2)
    w = np.exp(-(d - d.min(axis=1, keepdims=True)))
    w /= w.sum(axis=1, keepdims=True)
    return w @ data


def clean_up(x, data, steps):
    noisy, guess = [x.copy()], []
    for i in range(steps):
        t = i / steps
        g = best_guess(x, t, data)
        direction = (g - x) / (1 - t)
        x = x + direction / steps                              # the same as 1/(steps left) of the way to the guess
        noisy.append(x.copy())
        guess.append(g)
    return noisy, guess


def denoise():
    rng = np.random.default_rng(SEED)
    futures = [ball_image(c + rng.normal(0, 0.5), 15 + rng.normal(0, 0.5)) for c in (4.5, 18.5) for _ in range(20)]
    data = np.stack(futures).reshape(40, -1)
    past = [ball_image(11.5, y) for y in (2.5, 6.5, 10.5)]
    steps, starts = 8, 1000
    x0 = rng.normal(size=(starts, data.shape[1]))
    noisy, guess = clean_up(x0, data, steps)
    left_mask = np.zeros((24, 24), bool)
    left_mask[:, :9] = True
    right_mask = left_mask[:, ::-1]
    end = noisy[-1].reshape(-1, 24, 24)
    lb, rb = end[:, left_mask].sum(1), end[:, right_mask].sum(1)
    left = lb > rb
    share = np.maximum(lb, rb) / (lb + rb)                     # 1 = the ball is on one side only, 0.5 = half on both
    one_go = guess[0]                                          # cleaned in one go from pure noise
    err = lambda a: np.sqrt(((a[:, None] - data[None]) ** 2).mean(-1)).min(1)   # distance to the nearest true future
    i_l, i_r = int(np.flatnonzero(left)[0]), int(np.flatnonzero(~left)[0])
    pick = lambda i: {"noisy": [rnd(n[i], 3) for n in noisy], "guess": [rnd(g[i], 3) for g in guess]}
    # the same with one number, exactly the table of L38: left is +1, right is -1
    hand = {}
    for start in (0.4, -0.4):
        x, rows, two = start, [], np.array([[-1.0], [1.0]])
        for i in range(4):
            t = i / 4
            g = float(best_guess(np.array([[x]]), t, two)[0, 0])
            direction = (g - x) / (1 - t)
            nx = x + 0.25 * direction
            rows.append([t, x, g, direction, nx])
            x = nx
        hand[str(start)] = rnd(rows)
    return {"size": 24, "steps": steps, "starts": starts, "past": [rnd(p.ravel(), 3) for p in past],
            "real_left": rnd(data[0], 3), "real_right": rnd(data[20], 3), "average": rnd(data.mean(0), 3),
            "share_left": float(left.mean()), "one_side_only_median": float(np.median(share)),
            "one_side_only_min": float(share.min()),
            "distance_one_go": float(np.median(err(one_go))), "distance_steps": float(np.median(err(noisy[-1]))),
            "run_left": pick(i_l), "run_right": pick(i_r), "by_hand": hand,
            "eight_ends": [rnd(noisy[-1][i], 3) for i in range(8)]}


# ---------------------------------------------------------------- buttons
def buttons():
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(SEED)
    keys = np.array([[2, 0], [-2, 0], [0, 3], [0, -1], [0, 0]], float)
    names = ["right", "left", "jump", "duck", "nothing"]
    true = rng.integers(0, 5, 2000)
    change = keys[true] + rng.normal(0, 0.35, (2000, 2))        # what a viewer sees between two frames; the key is hidden
    km = KMeans(5, n_init=10, random_state=SEED).fit(change)
    table = np.zeros((5, 5), int)
    np.add.at(table, (km.labels_, true), 1)
    r, c = linear_sum_assignment(-table)
    agree = table[r, c].sum() / len(true)
    # name the codes with a few labelled steps, then read all the others
    named = []
    for n in (5, 10, 20, 50):
        acc = []
        for _ in range(500):
            idx = rng.choice(2000, n, replace=False)
            votes = np.zeros((5, 5), int)
            np.add.at(votes, (km.labels_[idx], true[idx]), 1)
            name = np.where(votes.sum(1) > 0, votes.argmax(1), -1)
            rest = np.setdiff1d(np.arange(2000), idx)
            acc.append((name[km.labels_[rest]] == true[rest]).mean())
        named.append(float(np.mean(acc)))
    show = rng.choice(2000, 300, replace=False)
    return {"steps": 2000, "keys": dict(zip(names, keys.tolist())), "names": names, "centres": rnd(km.cluster_centers_, 3),
            "code_to_key": {int(a): names[b] for a, b in zip(r, c)}, "agreement": float(agree),
            "labelled": [5, 10, 20, 50], "accuracy_after_naming": rnd(named),
            "points": rnd(change[show], 3), "codes": km.labels_[show].tolist()}


# ---------------------------------------------------------------- ball
G, DT = 1.0, 0.05


def step(s):
    """The real world, exact: gravity, and walls that give the ball back with the same speed. s = x, y, vx, vy (y up)."""
    x, y, vx, vy = s.T
    x2 = x + vx * DT
    vx2 = np.where((x2 < 0) | (x2 > 1), -vx, vx)
    x2 = np.where(x2 < 0, -x2, np.where(x2 > 1, 2 - x2, x2))
    y2, vy2 = y + vy * DT - G * DT ** 2 / 2, vy - G * DT
    floor, ceil = y2 < 0, y2 > 1
    # time until the wall is hit, the speed there, and a free flight for the rest of the step: energy stays exactly the same
    t_f = np.where(floor, (vy + np.sqrt(np.maximum(vy ** 2 + 2 * G * y, 0))) / G, 0)
    t_c = np.where(ceil, (vy - np.sqrt(np.maximum(vy ** 2 - 2 * G * (1 - y), 0))) / G, 0)
    for hit, t, wall in ((floor, t_f, 0.0), (ceil, t_c, 1.0)):
        v, rest = -(vy - G * t), DT - t
        y2 = np.where(hit, wall + v * rest - G * rest ** 2 / 2, y2)
        vy2 = np.where(hit, v - G * rest, vy2)
    return np.stack([x2, y2, vx2, vy2], 1)


def starts(rng, n):
    return np.stack([rng.uniform(0.05, 0.95, n), rng.uniform(0.3, 0.9, n), rng.uniform(-0.6, 0.6, n), rng.uniform(-0.5, 0.5, n)], 1)


def energy(s):
    return G * s[..., 1] + 0.5 * (s[..., 2] ** 2 + s[..., 3] ** 2)


def ball():
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    s = starts(rng, 400)
    traj = [s]
    for _ in range(100):
        traj.append(step(traj[-1]))
    traj = np.stack(traj)                                       # 101 x 400 x 4
    noise = 0.005
    seen = traj + rng.normal(0, noise, traj.shape)
    X = torch.tensor(seen[:-1].reshape(-1, 4), dtype=torch.float32)
    Y = torch.tensor(seen[1:].reshape(-1, 4), dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(4, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 4))
    epochs, bs, t0 = 60, 256, time.time()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        tot = 0.0
        for i in range(0, len(X), bs):
            j = perm[i:i + bs]
            loss = ((net(X[j]) + X[j] - Y[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        sched.step()
        if ep % 10 == 9:
            log.info(f"ball: epoch {ep + 1}/{epochs}, loss {tot / len(X):.6f}, {time.time() - t0:.0f}s")
    with torch.no_grad():
        model = lambda a: (net(torch.tensor(a, dtype=torch.float32)) + torch.tensor(a, dtype=torch.float32)).numpy().astype(float)
        T, n = 200, 500
        real = [starts(rng, n)]
        for _ in range(T):
            real.append(step(real[-1]))
        real = np.stack(real)
        dream, fed, single = [real[0]], [real[0]], [np.zeros(n)]
        for t in range(1, T + 1):
            dream.append(model(dream[-1]))
            fed.append(model(real[t - 1] if (t - 1) % 10 == 0 else fed[-1]))     # a real picture every 10 steps
            single.append(np.hypot(*(model(real[t - 1]) - real[t])[:, :2].T))    # always one step from the real state
    dream, fed, single = np.stack(dream), np.stack(fed), np.stack(single)
    dist = lambda a: np.hypot(a[..., 0] - real[..., 0], a[..., 1] - real[..., 1])
    e_dream, e_fed = dist(dream), dist(fed)
    p1, p2 = rng.uniform(0, 1, (2, 200_000, 2))
    chance = float(np.median(np.hypot(*(p1 - p2).T)))
    med = np.median(e_dream, axis=1)
    typical = int(np.argsort(np.abs(e_dream[60] - med[60]) + np.abs(e_dream[100] - med[100]) + np.abs(e_dream[30] - med[30]))[0])
    en_real, en_dream = energy(real), energy(dream)
    drift = float(np.abs(en_real / en_real[0] - 1).max())
    if drift > 1e-6:
        raise ValueError(f"the real ball changes its energy by {drift:.2e}")
    # does a single dreamed step look possible? how far the dreamed ball is from where real physics would take the dreamed state
    legal = np.stack([np.hypot(*(step(dream[t]) - dream[t + 1])[:, :2].T) for t in range(T)])
    return {"box": 1.0, "dt": DT, "train_steps": len(X), "noise": noise, "weights": sum(p.numel() for p in net.parameters()),
            "test_balls": n, "horizon": T, "median_error": rnd(med), "p10": rnd(np.percentile(e_dream, 10, axis=1)),
            "p90": rnd(np.percentile(e_dream, 90, axis=1)), "median_error_reset10": rnd(np.median(e_fed, axis=1)),
            "median_single": rnd(np.median(single, axis=1), 5), "one_step_median": float(np.median(single[1:])),
            "one_step_mean": float(single[1:].mean()), "reset10_overall_median": float(np.median(e_fed[1:])),
            "reset10_max_median": float(np.median(e_fed, axis=1).max()),
            "random_place_error": chance, "legal_step_median": float(np.median(legal)),
            "legal_step_median_late": float(np.median(legal[100:])),
            "energy_change_median_pct": {str(t): float(np.median(np.abs(en_dream[t] / en_real[t] - 1)) * 100) for t in (10, 50, 100, 200)},
            "outside_box_share": float(((dream[..., 0] < -0.02) | (dream[..., 0] > 1.02) | (dream[..., 1] < -0.02) | (dream[..., 1] > 1.02)).any(0).mean()),
            "example_real": rnd(real[:, typical]), "example_dream": rnd(dream[:, typical]), "example_error": rnd(e_dream[:, typical])}


# ---------------------------------------------------------------- squeeze
def squeeze():
    import torch
    from sklearn.decomposition import PCA
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    size = 16
    yy, xx = np.mgrid[0:size, 0:size]
    mk = lambda ps: np.stack([(1 / (1 + np.exp((np.hypot(xx - x, yy - y) - 2.6) * 1.6))).ravel() for x, y in ps]).astype(np.float32)
    data, held = mk(rng.uniform(2.5, 12.5, (3000, 2))), mk(rng.uniform(2.5, 12.5, (500, 2)))
    shown = mk(np.array([[4, 4], [11.5, 6], [7.5, 11.5]], float))
    pca = PCA(2, random_state=SEED).fit(data)
    X, lin, act = torch.tensor(data), torch.nn.Linear, torch.nn.Tanh
    enc = torch.nn.Sequential(lin(size * size, 64), act(), lin(64, 2))
    dec = torch.nn.Sequential(lin(2, 64), act(), lin(64, 128), act(), lin(128, size * size))
    epochs, t0 = 24, time.time()
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 100):
            b = X[perm[i:i + 100]]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(dec(enc(b)), b)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 6 == 5:
            log.info(f"squeeze: epoch {ep + 1}/{epochs}, loss {loss.item():.4f}, {time.time() - t0:.0f}s")
    with torch.no_grad():
        code = enc(torch.tensor(shown)).numpy()
        rebuild = lambda a: torch.sigmoid(dec(enc(torch.tensor(a)))).numpy()
        net_shown, net_held = rebuild(shown), rebuild(held)
    pca_rebuild = lambda a: pca.inverse_transform(pca.transform(a))
    var = held.var(axis=0).mean()
    return {"size": size, "numbers_in": size * size, "numbers_code": 2, "pictures": 3000, "original": [rnd(a, 3) for a in shown],
            "pca": [rnd(a, 3) for a in pca_rebuild(shown)], "net": [rnd(a, 3) for a in net_shown], "code": rnd(code, 2),
            "explained_pca": float(1 - ((pca_rebuild(held) - held) ** 2).mean() / var),
            "explained_net": float(1 - ((net_held - held) ** 2).mean() / var)}


if __name__ == "__main__":
    t0 = time.time()
    parts = {"luck": luck, "denoise": denoise, "buttons": buttons, "ball": ball, "squeeze": squeeze}
    want = sys.argv[1:] or list(parts)
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for name in want:
        t1 = time.time()
        res[name] = parts[name]()
        short = {k: v for k, v in res[name].items() if not isinstance(v, (list, dict)) or len(str(v)) < 260}
        log.info(f"{name} ({time.time() - t1:.1f}s): {json.dumps(short)}")
        OUT.write_text(json.dumps(res), encoding="utf-8")
    log.info(f"done in {time.time() - t0:.0f}s -> {OUT}")
