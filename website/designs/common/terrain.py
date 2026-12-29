"""The country the trail runs through: one hill per lesson, as high as its videos are long in minutes."""
import math

import contourpy
import numpy as np
from craft import SEED, path


def country(lessons, at, width, height, step, spread=1.0, rolling=26):
    """Heights on a grid, the grid, and the tops of the hills (x, y, minutes)."""
    rng = np.random.default_rng(SEED)
    ys, xs = np.mgrid[0:height + 1:step, 0:width + 1:step].astype(float)
    field, tops = np.zeros_like(xs), []
    for i, (x, (px, py)) in enumerate(zip(lessons, at)):
        a, b = at[max(i - 1, 0)], at[min(i + 1, len(at) - 1)]
        length, side, minutes = math.dist(a, b), 1 if i % 2 else -1, x.seconds / 60
        away = (26 + 1.25 * minutes ** .5 + rng.uniform(0, 9)) * spread
        qx = float(np.clip(px - (b[1] - a[1]) / length * side * away, 46, width - 46))
        qy = float(np.clip(py + (b[0] - a[0]) / length * side * away, 46, height - 46))
        wide = (13 + 1.15 * minutes ** .5) * spread
        field += minutes * np.exp(-((xs - qx) ** 2 * rng.uniform(.7, 1.3) + (ys - qy) ** 2) / (2 * wide ** 2))
        tops.append((qx, qy, round(minutes)))
    for _ in range(rolling):
        cx, cy, s = rng.uniform(0, width), rng.uniform(0, height), rng.uniform(60, 130) * spread
        field += rng.uniform(14, 46) * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * s ** 2))
    return field, xs, ys, tops


def flat_edge(field, xs, ys, width, height, margin=14, soft=26):
    edge = np.minimum.reduce([xs, width - xs, ys, height - ys])
    return field * np.clip((edge - margin) / soft, 0, 1)


def lines(field, xs, ys, levels, every=2):
    """One path per level, every line closed (the field is zero at the edge)."""
    made = contourpy.contour_generator(xs, ys, field)
    return ["".join(path([tuple(p) for p in line[::every]], close=True) for line in made.lines(level) if len(line) > 7) for level in levels]


def name_spots(parts, place, width, letter, tall):
    """Where the name of each part goes: near its own stops, off the trail, clear of the other names. {part id: (x, y)}"""
    every = [(p, part["id"]) for part in parts for p in (place[x.url] for x in part["lessons"])]
    out, taken = {}, []
    for part in parts:
        mine = [p for p, i in every if i == part["id"]]
        mx, my, half = sum(p[0] for p in mine) / len(mine), sum(p[1] for p in mine) / len(mine), len(part["short"]) * letter / 2
        best = None
        for x in range(int(half) + 20, int(width - half) - 20, 10):
            for y in range(60, int(max(p[1] for p, _ in every)) + 60, 10):
                gap = lambda q: math.hypot(max(abs(q[0] - x) - half, 0), max(abs(q[1] - (y - tall * .35)) - tall / 2, 0))  # noqa: E731, B023
                near = sorted((gap(p), i) for p, i in every)[:6]
                if near[0][0] < 20 or any(abs(x - a) < half + b and abs(y - c) < tall * 1.4 for a, b, c in taken):
                    continue
                cost = math.hypot(x - mx, y - my) + 60 * sum(i != part["id"] for _, i in near)
                if best is None or cost < best[0]:
                    best = (cost, x, y)
        out[part["id"]] = best[1:]
        taken.append((best[1], half + 16, best[2]))
    return out


def height_at(field, step, x, y):
    rows, columns = field.shape
    v, u = min(max(y / step, 0), rows - 1.001), min(max(x / step, 0), columns - 1.001)
    i, j = int(v), int(u)
    a, b = v - i, u - j                                                  # between the four points of the grid
    return float((1 - a) * ((1 - b) * field[i, j] + b * field[i, j + 1]) + a * ((1 - b) * field[i + 1, j] + b * field[i + 1, j + 1]))
