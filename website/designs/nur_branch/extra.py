"""The branch: every part is a fruit of its own, as big as its hours, and what may come later is still in blossom."""
import math

import numpy as np
from craft import SEED, links, path, spline, stop
from fruit import area, crown, drop, fill, leaf, rim, seed_shape

W, H = 1560, 800
COLOURS = {"python": "#b3123a", "libraries": "#9c1a63", "math": "#8f1024", "ml": "#bf3a20", "llms": "#a34b0f", "future": "#c8431f", "misc": "#8a7468"}
HANG = {"python": (215, 372), "libraries": (490, 505), "math": (770, 392), "ml": (1055, 520), "llms": (1250, 330)}
BRANCH = [(-30, 150), (150, 112), (340, 150), (560, 118), (780, 84), (980, 122), (1180, 96), (1360, 128), (1590, 92)]


def data(site):
    rng = np.random.default_rng(SEED)
    wood = spline(BRANCH)
    on = lambda x: min(wood, key=lambda p: abs(p[0] - x))  # noqa: E731
    art, stops, leaves = "", [], ""
    for part in site.parts:
        if part["id"] not in HANG:
            continue
        n, (cx, cy) = len(part["lessons"]), HANG[part["id"]]
        r = 13.2 * (part["seconds"] / 3600) ** .5
        r = max(r, 11.5 * n ** .5 + 14)                                  # a small part still needs room for its seeds
        points, cells = fill([(math.cos(a) * q, math.sin(a) * q) for a, q in zip(rng.uniform(0, 6.28, n), rng.uniform(.1, .9, n))], rim())
        rows = max(round(n ** .5), 1)                                     # the seeds are read like a text: row by row
        byline = sorted(range(n), key=lambda k: points[k][1])
        order = [k for row in range(0, n, max(math.ceil(n / rows), 1)) for k in sorted(byline[row:row + math.ceil(n / rows)], key=lambda k: points[k][0])]
        bx, by = on(cx)
        seeds, inner = "", r * .8
        for x, k in zip(part["lessons"], order):
            cell = [(cx + a * inner, cy + b * inner) for a, b in cells[k]]
            m = (cx + points[k][0] * inner, cy + points[k][1] * inner)
            q = math.sqrt(area(cell) / math.pi)
            seeds += f'<g class="peak stop" data-url="{x.url}"><path class="aril" d="{seed_shape(cell, m, .85)}"/><path class="shine" d="M{m[0] - q * .4:.1f} {m[1] - q * .1:.1f}q{q * .1:.1f}-{q * .36:.1f} {q * .44:.1f}-{q * .38:.1f}"/></g>'
            stops.append(stop(x, *m, q * .7))
        for side in (-1, 1):
            d, veins = leaf(bx, by, math.pi / 2 - side * (1.0 + rng.uniform(-.15, .15)), 88 + rng.uniform(-12, 20), 15)
            leaves += f'<path class="leaf" d="{d}"/><path class="vein" d="{veins}"/>'
        art += (f'<g class="fruit" data-part="{part["id"]}"><path class="stem" d="M{bx:.0f} {by:.0f}Q{(bx + cx) / 2 + 12:.0f} {(by + cy - r) / 2:.0f} {cx} {cy - r - 2:.0f}"/><path class="crown" d="{crown(cx, cy + r - 5, r * .5, r * .34, 6, up=False)}"/>'
                f'<circle class="skin" cx="{cx}" cy="{cy}" r="{r:.0f}"/><path class="gloss" d="M{cx - r * .82:.0f} {cy - r * .3:.0f}A{r * .88:.0f} {r * .88:.0f} 0 0 1 {cx - r * .3:.0f} {cy - r * .82:.0f}"/><circle class="flesh" cx="{cx}" cy="{cy}" r="{inner + r * .075:.0f}"/>{seeds}'
                f'<text x="{cx}" y="{cy + r * 1.32 + 32:.0f}">{part["short"]}</text><text class="hours" x="{cx}" y="{cy + r * 1.32 + 54:.0f}">{n} դաս, {round(part["seconds"] / 3600)} ժամ</text></g>')
    for x in range(40, 1540, 62):
        bx, by = on(x)
        d, veins = leaf(bx, by, rng.choice((-1, 1)) * rng.uniform(.5, 1.15) - (.0 if x < 1400 else .3), rng.uniform(52, 84), rng.uniform(9, 13))
        leaves += f'<path class="leaf" d="{d}"/><path class="vein" d="{veins}"/>'
    # What is planned hangs as blossoms at the young end of the branch.
    planned = next(p for p in site.parts if p["id"] == "future")
    blossoms = ""
    twigs = math.ceil(len(planned["lessons"]) / 4)
    for t in range(twigs):
        tx, ty = on(1352 + t * 190 / max(twigs, 2))
        hang = [(tx + 9 * math.sin(k * .8 + t), ty + k * 24) for k in range(11 - t % 2)]
        blossoms += f'<path class="stem thin" d="{path(spline(hang))}"/>'
        for i, x in enumerate(planned["lessons"][t * 4:t * 4 + 4]):
            side = 1 if (i + t) % 2 else -1
            sx, sy = hang[2 * i + 2]
            bx, by = (sx + side * 17, sy + 13) if i < 3 else (hang[-1][0], hang[-1][1] + 6)
            d, veins = leaf(sx, sy, math.pi / 2 + side * 1.05, 34, 7)     # a small leaf across from every blossom
            petals = "".join(f'<path class="petal" d="{drop(bx + math.cos(a) * 11, by + math.sin(a) * 11, 10, a + math.pi / 2)}"/>' for a in (k * 2 * math.pi / 5 + i for k in range(5)))
            blossoms += f'<path class="leaf" d="{d}"/><path class="stem thin" d="M{sx:.0f} {sy:.0f}L{bx:.0f} {by:.0f}"/><g class="blossom" data-url="{x.url}">{petals}<circle class="heart" cx="{bx:.0f}" cy="{by:.0f}" r="6"/></g>'
            stops.append(stop(x, bx, by, 17))
    svg = (f'<svg class="art" viewBox="0 20 {W} {H - 20}" aria-hidden="true"><path class="wood" d="{path(wood)}"/><path class="wood-light" d="{path([(a, b - 4) for a, b in wood])}"/>{blossoms}{leaves}{art}'
           f'<text class="soon" x="1430" y="446">{planned["name"]}</text></svg>')
    order = {x.url: i for i, x in enumerate(site.lessons)}
    marks = svg.count('class="blossom"')
    svg = svg.replace('class="blossom"', 'class="blossom peak stop"') if marks else svg

    def draw(x, i, n, current):
        step = min(1190 / n, 74)
        cx, r = 600 - n * step / 2 + step * (i + .5), step * .36
        y = 60 + 7 * math.sin(i * 1.7)
        ring = f'<circle class="ring" cx="{cx:.1f}" cy="{y:.1f}" r="{r * 1.8:.1f}"/>' if current else ""
        return f'<path class="stem thin" d="M{cx:.1f} 14V{y - r:.1f}"/><g class="stop" data-url="{x.url}"><path class="aril" d="{drop(cx, y, r)}"/><path class="shine" d="M{cx - r * .42:.1f} {y:.1f}q0-{r * .55:.1f} {r * .36:.1f}-{r * .66:.1f}"/></g>{ring}'

    return {"art": svg, "stops": sorted(stops, key=lambda s: order[s["u"]]), "strips": links(site, draw, 1200, 104, lambda x: '<path class="wood" d="M-20 12Q300 2 600 13T1220 9"/>'), "colours": COLOURS, "words": {
        "title": "Ճյուղ", "head": "Հինգ նուռ մեկ ճյուղի վրա", "unit": "հատիկ",
        "note": "Ամեն նուռը դասընթացի մի մաս է, ամեն հատիկը՝ մեկ դաս։ Ինչ դեռ միայն պլաններում է, ծաղկում է ճյուղի ծայրին։"}}
