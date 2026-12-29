"""Seeds of a pomegranate: cells that fill a shape evenly, with round corners."""
import math

import numpy as np
from scipy.spatial import Voronoi


def clip(cell, inside):
    """The part of a polygon on the inner side of a line (Sutherland-Hodgman); inside(p) is positive there."""
    out = []
    for a, b in zip(cell, [*cell[1:], cell[0]]):
        fa, fb = inside(a), inside(b)
        if fa >= 0:
            out.append(a)
        if fa * fb < 0:
            t = fa / (fa - fb)
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def centre(cell):
    x, y = np.array([p[0] for p in cell]), np.array([p[1] for p in cell])
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    return ((x + np.roll(x, -1)) @ cross / (3 * cross.sum()), (y + np.roll(y, -1)) @ cross / (3 * cross.sum()))


def area(cell):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(cell, [*cell[1:], cell[0]])) / 2)


def rim(n=40):
    """The unit circle as sides of a polygon."""
    return [lambda p, r=(math.cos(a), math.sin(a)): 1 - (p[0] * r[0] + p[1] * r[1]) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def chamber(start, end, gap=.045, core=.13):
    middle = (start + end) / 2
    return [lambda p: p[0] * -math.sin(start) + p[1] * math.cos(start) - gap, lambda p: p[0] * math.sin(end) - p[1] * math.cos(end) - gap,
            lambda p: p[0] * math.cos(middle) + p[1] * math.sin(middle) - core, *rim()]


def fill(points, sides, rounds=60):
    """Voronoi cells of the points inside the sides, the points moved to the middle of their cells `rounds` times (Lloyd)."""
    points, far = np.array(points, dtype=float), np.array([(9, 0), (-9, 0), (0, 9), (0, -9)])
    for k in range(max(rounds, 1)):
        shape, cells = Voronoi(np.vstack([points, far])), []
        for i in range(len(points)):
            cell = [tuple(shape.vertices[v]) for v in shape.regions[shape.point_region[i]]]
            for side in sides:
                cell = clip(cell, side)
            cells.append(cell)
        if rounds:
            points = np.array([centre(c) for c in cells])
    return points, cells


def seed_shape(cell, middle, shrink=.8):
    p = [((x - middle[0]) * shrink + middle[0], (y - middle[1]) * shrink + middle[1]) for x, y in cell]
    half = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(p, [*p[1:], p[0]])]
    return f"M{half[-1][0]:.1f} {half[-1][1]:.1f}" + "".join(f"Q{c[0]:.1f} {c[1]:.1f} {h[0]:.1f} {h[1]:.1f}" for c, h in zip(p, half)) + "Z"


def drop(cx, cy, r, turn=0.0):
    """One loose seed, its tip up, turned by `turn` radians."""
    def at(x, y):
        return f"{cx + (x * math.cos(turn) - y * math.sin(turn)) * r:.1f} {cy + (x * math.sin(turn) + y * math.cos(turn)) * r:.1f}"
    return f"M{at(0, -1.35)}C{at(1.1, -.7)} {at(1.15, 1.1)} {at(0, 1.2)}S{at(-1.1, -.7)} {at(0, -1.35)}Z"


def leaf(x, y, angle, length, width):
    """A lance-shaped leaf that starts at a point: its outline, and its midrib with the veins."""
    c, s = math.cos(angle), math.sin(angle)

    def at(u, v):
        return f"{x + u * c - v * s:.1f} {y + u * s + v * c:.1f}"
    veins = "".join(f"M{at(length * t, 0)}L{at(length * (t + .13), side * width * .78 * math.sin(math.pi * (t + .13)) ** .8)}" for t in (.18, .32, .46, .6, .74) for side in (-1, 1))
    return f"M{at(0, 0)}C{at(length * .25, -width * 1.15)} {at(length * .75, -width * 1.05)} {at(length, 0)}C{at(length * .75, width * 1.05)} {at(length * .25, width * 1.15)} {at(0, 0)}Z", f"M{at(0, 0)}L{at(length * .97, 0)}{veins}"


def crown(cx, y, w, h, points=5, up=True):
    """The calyx: a short neck and a ring of points."""
    sign = -1 if up else 1
    d = f"M{cx - w * .5:.1f} {y:.1f}C{cx - w * .42:.1f} {y + sign * h * .4:.1f} {cx - w * .62:.1f} {y + sign * h * .62:.1f} {cx - w * .78:.1f} {y + sign * h:.1f}"
    for k in range(points - 1):
        a, b = -w * .78 + 1.56 * w * (k + .5) / (points - 1), -w * .78 + 1.56 * w * (k + 1) / (points - 1)
        tall = h * (1 + .16 * math.sin(math.pi * (k + 1) / (points - 1)))
        d += f"L{cx + a:.1f} {y + sign * h * .55:.1f}L{cx + b:.1f} {y + sign * tall:.1f}"
    return d + f"C{cx + w * .62:.1f} {y + sign * h * .62:.1f} {cx + w * .42:.1f} {y + sign * h * .4:.1f} {cx + w * .5:.1f} {y:.1f}Z"


def chambers(parts, rng, cx, cy, rx, ry, start):
    """The seeds of a cut fruit whose chambers are the parts: (part, lesson, cell, middle) in the order of the course, and the angles."""
    total = sum(len(p["lessons"]) for p in parts)
    angle, out, walls = start, [], []
    for part in parts:
        n = len(part["lessons"])
        room = 2 * math.pi * (n + 1.6) / (total + 1.6 * len(parts))
        middle, half = angle + room / 2, room / 2
        first = [(math.cos(a) * r, math.sin(a) * r) for a, r in ((middle + half * rng.uniform(-.8, .8), rng.uniform(.3, .9)) for _ in range(n))]
        points, cells = fill(first, chamber(angle, angle + room))
        around = sorted(range(n), key=lambda k: (round(math.hypot(*points[k]) * 3.4), math.atan2(points[k][1] * math.cos(-middle) + points[k][0] * math.sin(-middle), points[k][0] * math.cos(-middle) - points[k][1] * math.sin(-middle))))
        out += [(part, x, [(cx + a * rx, cy + b * ry) for a, b in cells[k]], (cx + points[k][0] * rx, cy + points[k][1] * ry)) for x, k in zip(part["lessons"], around)]
        walls.append((part, middle))
        angle += room
    return out, walls
