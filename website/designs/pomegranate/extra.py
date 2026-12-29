"""A pomegranate cut open. Its five chambers are the parts of the course, its seeds the lessons; a finished one ripens."""
import math

import numpy as np
from craft import SEED, links, main_lessons, stop
from scipy.spatial import Voronoi

W, H, CX, CY, RX, RY = 900, 860, 450, 470, 348, 330
COLOURS = {"python": "#b3123a", "libraries": "#a31561", "math": "#8f1024", "ml": "#c43a22", "llms": "#a34b0f", "future": "#8a7468", "misc": "#8a7468"}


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


def seeds(count, start, end, rng):
    """`count` cells that fill a chamber evenly: Voronoi cells, moved to their centres 60 times (Lloyd)."""
    middle, half = (start + end) / 2, (end - start) / 2
    rim = [(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)]
    sides = [lambda p: p[0] * -math.sin(start) + p[1] * math.cos(start) - .045, lambda p: p[0] * math.sin(end) - p[1] * math.cos(end) - .045,
             lambda p: p[0] * math.cos(middle) + p[1] * math.sin(middle) - .13] + [lambda p, r=r: 1 - (p[0] * r[0] + p[1] * r[1]) for r in rim]
    points = np.array([(math.cos(a) * r, math.sin(a) * r) for a, r in ((middle + half * rng.uniform(-.8, .8), rng.uniform(.3, .9)) for _ in range(count))])
    for _ in range(60):
        far = np.array([(9, 0), (-9, 0), (0, 9), (0, -9)])
        shape = Voronoi(np.vstack([points, far]))
        cells = []
        for k in range(count):
            cell = [tuple(shape.vertices[v]) for v in shape.regions[shape.point_region[k]]]
            for side in sides:
                cell = clip(cell, side)
            cells.append(cell)
        points = np.array([centre(c) for c in cells])
    return points, cells


def seed_shape(cell, middle, shrink=.8):
    """A cell with round corners, a little smaller than its room."""
    p = [((x - middle[0]) * shrink + middle[0], (y - middle[1]) * shrink + middle[1]) for x, y in cell]
    half = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(p, [*p[1:], p[0]])]
    return f"M{half[-1][0]:.1f} {half[-1][1]:.1f}" + "".join(f"Q{c[0]:.1f} {c[1]:.1f} {h[0]:.1f} {h[1]:.1f}" for c, h in zip(p, half)) + "Z"


def data(site):
    lessons, rng = main_lessons(site), np.random.default_rng(SEED)
    art, stops, labels = "", [], ""
    angle = -math.pi / 2 + .06
    for part in site.parts:
        if part.get("planned"):
            continue
        room = 2 * math.pi * (len(part["lessons"]) + 1.6) / (len(lessons) + 8)
        points, cells = seeds(len(part["lessons"]), angle, angle + room, rng)
        around = sorted(range(len(points)), key=lambda k: (round(math.hypot(*points[k]) * 3.4), math.atan2(points[k][1], points[k][0])))
        for x, k in zip(part["lessons"], around):
            cell = [(CX + a * RX, CY + b * RY) for a, b in cells[k]]
            m = (CX + points[k][0] * RX, CY + points[k][1] * RY)
            r = math.sqrt(abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(cell, [*cell[1:], cell[0]])) / 2) / math.pi)
            art += (f'<g class="peak stop" data-url="{x.url}" style="--s:{.55 + .45 * min(x.seconds / 60 / 360, 1):.2f}"><path class="seed" d="{seed_shape(cell, m)}"/>'
                    f'<path class="shine" d="M{m[0] - r * .38:.1f} {m[1] - r * .1:.1f}q{r * .1:.1f}-{r * .36:.1f} {r * .42:.1f}-{r * .36:.1f}"/></g>')
            stops.append(stop(x, *m, r * .7))
        middle = angle + room / 2
        lx, ly = CX + math.cos(middle) * (RX + 62), CY + math.sin(middle) * (RY + 58)
        if math.sin(middle) < -.8 and abs(lx - CX) < 190:                      # beside the crown, not on it
            lx, ly = CX + math.copysign(168, math.cos(middle)), CY - RY - 46
        side = "end" if math.cos(middle) < -.05 else "start" if math.cos(middle) > .05 else "middle"
        labels += f'<text style="--c:{COLOURS[part["id"]]}" text-anchor="{side}" x="{lx:.0f}" y="{ly + 5:.0f}">{part["short"]}</text>'
        angle += room
    crown = f'M{CX - 74} {CY - RY - 22}C{CX - 62} {CY - RY - 62} {CX - 92} {CY - RY - 86} {CX - 104} {CY - RY - 112}L{CX - 56} {CY - RY - 88}L{CX - 38} {CY - RY - 128}L{CX} {CY - RY - 92}L{CX + 38} {CY - RY - 128}L{CX + 56} {CY - RY - 88}L{CX + 104} {CY - RY - 112}C{CX + 92} {CY - RY - 86} {CX + 62} {CY - RY - 62} {CX + 74} {CY - RY - 22}z'
    svg = (f'<svg class="art" viewBox="-150 0 {W + 330} {H + 30}" aria-hidden="true"><path class="crown" d="{crown}"/><ellipse class="rind" cx="{CX}" cy="{CY}" rx="{RX + 36}" ry="{RY + 34}"/><ellipse class="pith" cx="{CX}" cy="{CY}" rx="{RX + 17}" ry="{RY + 15}"/>'
           f'{art}<g class="chambers">{labels}</g><g class="you"><circle r="21"/></g></svg>')

    def draw(x, i, n, current):
        step = min(1190 / n, 70)
        cx, r = 600 - n * step / 2 + step * (i + .5), step * .42
        turn = 14 * math.sin(i * 2.3)
        shape = f"M{cx:.1f} {50 - r * 1.35:.1f}C{cx + r * 1.1:.1f} {50 - r * .7:.1f} {cx + r * 1.15:.1f} {50 + r * 1.1:.1f} {cx:.1f} {50 + r * 1.2:.1f}S{cx - r * 1.1:.1f} {50 - r * .7:.1f} {cx:.1f} {50 - r * 1.35:.1f}z"
        ring = f'<circle class="ring" cx="{cx:.1f}" cy="50" r="{r * 1.65:.1f}"/>' if current else ""
        return f'<g class="stop{" now" if current else ""}" data-url="{x.url}" style="--s:1" transform="rotate({turn:.0f} {cx:.0f} 50)"><path class="seed" d="{shape}"/><path class="shine" d="M{cx - r * .4:.1f} 50q0-{r * .5:.1f} {r * .35:.1f}-{r * .6:.1f}"/></g>{ring}'

    order = {x.url: i for i, x in enumerate(lessons)}
    return {"art": svg, "stops": sorted(stops, key=lambda s: order[s["u"]]), "strips": links(site, draw, 1200, 100), "colours": COLOURS, "words": {
        "title": "Նուռ", "head": "Մի նուռ՝ լի դասերով", "unit": "հատիկ",
        "note": "Ամեն հատիկը մեկ դաս է, ամեն խուցը՝ դասընթացի մի մաս։ Ավարտած դասերի հատիկները հասունանում են։"}}
