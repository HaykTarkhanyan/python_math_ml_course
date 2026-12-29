"""What the branches share: a fruit with its lessons as seeds, wood that gets thinner, leaves, blossoms, the strip above a lesson."""
import math

from craft import links, path, spline, stop
from fruit import area, crown, drop, fill, leaf, rim, seed_shape

COLOURS = {"python": "#b3123a", "libraries": "#9c1a63", "math": "#8f1024", "ml": "#bf3a20", "llms": "#a34b0f", "future": "#c8431f", "misc": "#8a7468"}


def size(part, scale=13.2):
    """As big as its hours, but never too small for its seeds."""
    return max(scale * (part["seconds"] / 3600) ** .5, 11.5 * len(part["lessons"]) ** .5 + 14)


def fruit(part, cx, cy, r, rng):
    """A hanging fruit, cut open. The seeds are read like a text, row by row. Gives its SVG and the stops."""
    n, inner, stops = len(part["lessons"]), r * .8, []
    points, cells = fill([(math.cos(a) * q, math.sin(a) * q) for a, q in zip(rng.uniform(0, 6.28, n), rng.uniform(.1, .9, n))], rim())
    row = math.ceil(n / max(round(n ** .5), 1))
    byline = sorted(range(n), key=lambda k: points[k][1])
    order = [k for i in range(0, n, row) for k in sorted(byline[i:i + row], key=lambda k: points[k][0])]
    seeds = ""
    for x, k in zip(part["lessons"], order):
        cell, m = [(cx + a * inner, cy + b * inner) for a, b in cells[k]], (cx + points[k][0] * inner, cy + points[k][1] * inner)
        q = math.sqrt(area(cell) / math.pi)
        seeds += (f'<g class="peak stop" data-url="{x.url}"><path class="aril" d="{seed_shape(cell, m, .87)}"/><path class="shine" d="M{m[0] - q * .44:.1f} {m[1] - q * .1:.1f}q{q * .1:.1f}-{q * .4:.1f} {q * .48:.1f}-{q * .42:.1f}"/>'
                  f'<text class="no" x="{m[0]:.1f}" y="{m[1] + q * .3:.1f}" font-size="{q * .72:.1f}">{x.number}</text></g>')
        stops.append(stop(x, *m, q * .7))
    svg = (f'<g class="fruit" data-part="{part["id"]}"><path class="crown" d="{crown(cx, cy + r - 5, r * .5, r * .34, 6, up=False)}"/><circle class="skin" cx="{cx}" cy="{cy}" r="{r:.1f}"/>'
           f'<path class="gloss" d="M{cx - r * .82:.1f} {cy - r * .36:.1f}A{r * .895:.1f} {r * .895:.1f} 0 0 1 {cx - r * .36:.1f} {cy - r * .82:.1f}"/><circle class="flesh" cx="{cx}" cy="{cy}" r="{inner + r * .075:.1f}"/>{seeds}</g>')
    return svg, stops


def label(part, cx, y):
    return f'<g class="label" data-part="{part["id"]}"><text x="{cx}" y="{y:.0f}">{part["short"]}</text><text class="hours" x="{cx}" y="{y + 22:.0f}">{len(part["lessons"])} դաս, {round(part["seconds"] / 3600)} ժամ</text></g>'


def limb(points, start, end):
    """Wood along a curve, `start` wide at its foot and `end` wide at its tip."""
    curve, left, right = spline(points, 14), [], []
    for i, p in enumerate(curve):
        a, b = curve[max(i - 1, 0)], curve[min(i + 1, len(curve) - 1)]
        long = math.dist(a, b) or 1
        w = (start + (end - start) * i / (len(curve) - 1)) / 2
        nx, ny = -(b[1] - a[1]) / long * w, (b[0] - a[0]) / long * w
        left.append((p[0] + nx, p[1] + ny))
        right.append((p[0] - nx, p[1] - ny))
    return path(left + right[::-1], close=True)


def leaves(spots):
    """spots: (x, y, angle, length, width, kind)"""
    out = ""
    for x, y, a, long, wide, kind in spots:
        d, veins = leaf(x, y, a, long, wide)
        out += f'<path class="leaf {kind}" d="{d}"/><path class="vein" d="{veins}"/>'
    return out


def blossom(x, cx, cy, turn=0.0, r=10):
    petals = "".join(f'<path class="petal" d="{drop(cx + math.cos(a) * r * 1.1, cy + math.sin(a) * r * 1.1, r, a + math.pi / 2)}"/>' for a in (k * 2 * math.pi / 5 + turn for k in range(5)))
    return f'<g class="blossom peak stop" data-url="{x.url}">{petals}<circle class="heart" cx="{cx:.1f}" cy="{cy:.1f}" r="{r * .6:.1f}"/></g>'


def strips(site):
    def draw(x, i, n, current):
        step = min(1190 / n, 74)
        cx, r, y = 600 - n * step / 2 + step * (i + .5), step * .36, 60 + 7 * math.sin(i * 1.7)
        ring = f'<circle class="ring" cx="{cx:.1f}" cy="{y:.1f}" r="{r * 1.8:.1f}"/>' if current else ""
        return f'<path class="stem thin" d="M{cx:.1f} 14V{y - r:.1f}"/><g class="stop" data-url="{x.url}"><path class="aril" d="{drop(cx, y, r)}"/><path class="shine" d="M{cx - r * .42:.1f} {y:.1f}q0-{r * .55:.1f} {r * .36:.1f}-{r * .66:.1f}"/></g>{ring}'
    return links(site, draw, 1200, 104, lambda x: '<path class="wood-line" d="M-20 12Q300 2 600 13T1220 9"/>')
