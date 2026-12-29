"""The branch, second edition: a fruit comes close when one clicks it, its seeds carry the numbers, and its lessons stand beside it."""
import math

import numpy as np
from branch import COLOURS, blossom, fruit, label, leaves, limb, size, strips
from craft import SEED, path, spline, stop

HANG = {"python": (215, 372), "libraries": (490, 505), "math": (770, 392), "ml": (1055, 520), "llms": (1250, 330)}
BRANCH = [(-700, 190), (-350, 120), (-30, 150), (150, 112), (340, 150), (560, 118), (780, 84), (980, 122), (1180, 96), (1360, 128), (1590, 92), (1900, 130), (2300, 80)]


def data(site):
    rng = np.random.default_rng(SEED)
    wood = spline(BRANCH)
    on = lambda x: min(wood, key=lambda p: abs(p[0] - x))  # noqa: E731
    art, stops, spots, regions = "", [], [], {"*": [0, 66, 1560, 726]}
    for part in site.parts:
        if part["id"] not in HANG:
            continue
        (cx, cy), r = HANG[part["id"]], size(part)
        bx, by = on(cx)
        svg, mine = fruit(part, cx, cy, r, rng)
        stops += mine
        art += f'<g class="hang"><path class="stem" d="M{bx:.0f} {by:.0f}Q{(bx + cx) / 2 + 12:.0f} {(by + cy - r) / 2:.0f} {cx} {cy - r - 2:.0f}"/>{svg}{label(part, cx, cy + r * 1.32 + 32)}</g>'
        spots += [(bx, by, math.pi / 2 - side * (1.0 + rng.uniform(-.15, .15)), 88 + rng.uniform(-12, 20), 15, "") for side in (-1, 1)]
        regions[part["id"]] = [round(v) for v in (cx - r * 1.06, cy - r * 1.12, r * 2.12, r * 2.52)]
    spots += [(*on(x), rng.choice((-1, 1)) * rng.uniform(.5, 1.15), rng.uniform(52, 84), rng.uniform(9, 13), rng.choice(("", "young"))) for x in range(-650, 2250, 58)]
    planned = next(p for p in site.parts if p["id"] == "future")
    blossoms, twigs = "", math.ceil(len(planned["lessons"]) / 4)
    for t in range(twigs):
        tx, ty = on(1352 + t * 190 / max(twigs, 2))
        hang = [(tx + 9 * math.sin(k * .8 + t), ty + k * 24) for k in range(11 - t % 2)]
        blossoms += f'<path class="stem thin" d="{path(spline(hang))}"/>'
        for i, x in enumerate(planned["lessons"][t * 4:t * 4 + 4]):
            side = 1 if (i + t) % 2 else -1
            sx, sy = hang[2 * i + 2]
            bx, by = (sx + side * 17, sy + 13) if i < 3 else (hang[-1][0], hang[-1][1] + 6)
            blossoms += leaves([(sx, sy, math.pi / 2 + side * 1.05, 34, 7, "young")]) + f'<path class="stem thin" d="M{sx:.0f} {sy:.0f}L{bx:.0f} {by:.0f}"/>{blossom(x, bx, by, i)}'
            stops.append(stop(x, bx, by, 17))
    regions["future"] = [1325, 90, 240, 370]
    svg = (f'<svg class="art far" viewBox="0 20 1560 780" aria-hidden="true">{leaves(spots[::3])}<path class="wood" d="{limb(BRANCH, 24, 11)}"/><path class="wood-light" d="{path([(a, b - 5) for a, b in wood])}"/><g data-part="future">{blossoms}<text class="soon" x="1440" y="446">{planned["name"]}</text></g>'
           f'{leaves([s for k, s in enumerate(spots) if k % 3])}{art}</svg>')
    order = {x.url: i for i, x in enumerate(site.lessons)}
    return {"art": svg, "stops": sorted(stops, key=lambda s: order[s["u"]]), "regions": regions, "look": {"side": "top", "names": False, "flight": True, "reach": 120}, "strips": strips(site), "colours": COLOURS, "words": {
        "title": "Ճյուղ", "head": "Հինգ նուռ մեկ ճյուղի վրա", "whole": "Ամբողջ ճյուղը", "unit": "հատիկ", "note": "Սեղմեք նռան վրա՝ դասերը տեսնելու համար։"}}
