"""The tree: the whole pomegranate tree fills the screen. One climbs it from Python at the bottom to the LLMs at the top, where it still blossoms."""
import math

import numpy as np
from branch import COLOURS, blossom, fruit, label, leaves, limb, size, strips
from craft import SEED, path, spline, stop

HANG = {"python": (165, 640), "libraries": (290, 275), "math": (808, 630), "ml": (722, 262), "llms": (512, 214)}
BOUGHS = {"python": ([(500, 660), (400, 566), (280, 494), (60, 482)], 25, 6), "math": ([(504, 630), (610, 524), (740, 456), (960, 448)], 27, 6), "libraries": ([(500, 552), (430, 382), (350, 226), (200, 158)], 22, 5),
          "ml": ([(502, 548), (572, 372), (640, 200), (850, 138)], 22, 5), "llms": ([(500, 556), (452, 410), (438, 250), (484, 112), (640, 44), (930, 30)], 20, 4)}
TRUNK = [(496, 930), (490, 800), (508, 670), (500, 536)]


def data(site):
    rng = np.random.default_rng(SEED)
    art, stops, behind, front, wood, regions = "", [], [], [], "", {"*": [10, -40, 980, 960]}
    for name, (points, a, b) in BOUGHS.items():
        wood += f'<path class="wood" d="{limb(points, a, b)}"/>'
        curve = spline(points, 14)
        for k in range(int(len(curve) * .3), len(curve), 1):                # leaves on the outer two thirds of every bough
            x, y = curve[k]
            behind.append((x + rng.normal(0, 9), y + rng.normal(0, 7), rng.uniform(0, 2 * math.pi), rng.uniform(44, 74), rng.uniform(8, 12), rng.choice(("deep", "deep", ""))))
            if k % 3 == 0:
                front.append((x, y, rng.uniform(-math.pi, 0) if k % 2 else rng.uniform(0, 2 * math.pi), rng.uniform(38, 62), rng.uniform(7, 11), rng.choice(("", "young"))))
    for part in site.parts:
        if part["id"] not in HANG:
            continue
        (cx, cy), r = HANG[part["id"]], size(part)
        curve = spline(BOUGHS[part["id"]][0])
        bx, by = min(curve[len(curve) // 2:], key=lambda p: abs(p[0] - cx))
        svg, mine = fruit(part, cx, cy, r, rng)
        stops += mine
        art += f'<g class="hang"><path class="stem" d="M{bx:.0f} {by:.0f}Q{(bx + cx) / 2 + 8:.0f} {(by + cy - r) / 2:.0f} {cx} {cy - r - 2:.0f}"/>{svg}{label(part, cx, cy + r * 1.32 + 30)}</g>'
        front += [(bx, by, math.pi / 2 - side * (1.0 + rng.uniform(-.2, .2)), 70 + rng.uniform(-10, 14), 13, "") for side in (-1, 1)]
        regions[part["id"]] = [round(v) for v in (cx - r * 1.06, cy - r * 1.12, r * 2.12, r * 2.52)]
    planned = next(p for p in site.parts if p["id"] == "future")
    top, blossoms, n = spline(BOUGHS["llms"][0]), "", len(planned["lessons"])
    for i, x in enumerate(planned["lessons"]):
        bx = 610 + i * 320 / max(n - 1, 1)
        sx, sy = min(top, key=lambda p: abs(p[0] - bx) + (9999 if p[1] > 130 else 0))
        by = sy + (-30 - 8 * math.sin(i * 2) if i % 2 else 27 + 6 * math.sin(i * 3))
        blossoms += f'<path class="stem thin" d="M{sx:.0f} {sy:.0f}L{bx:.0f} {by:.0f}"/>{blossom(x, bx, by, i * .7)}'
        stops.append(stop(x, bx, by, 17))
    regions["future"] = [580, -40, 390, 160]
    canopy = "".join(f'<circle cx="{x}" cy="{y}" r="{r * 1.35:.0f}" fill="url(#shade)"/>' for x, y, r in ((190, 470, 150), (330, 330, 165), (300, 160, 130), (480, 220, 175), (500, 60, 110), (690, 130, 150), (820, 60, 120), (690, 330, 165), (820, 450, 160), (900, 180, 110), (110, 330, 90)))
    grass = "".join(f"M{x:.0f} {900 + 4 * math.sin(x / 90):.0f}q{rng.uniform(-5, 5):.0f}-{rng.uniform(9, 17):.0f} {rng.uniform(-8, 8):.0f}-{rng.uniform(18, 30):.0f}" for x in rng.uniform(-900, 1900, 330))
    fallen = "".join(f'<path class="petal" d="M{x:.0f} {y:.0f}q8-7 15 0q-7 7-15 0z"/>' for x, y in zip(rng.uniform(560, 960, 9), rng.uniform(912, 938, 9)))
    svg = (f'<svg class="art far" viewBox="0 0 1000 900" aria-hidden="true"><defs><radialGradient id="glow"><stop offset="0" stop-color="var(--glow)"/><stop offset="1" stop-color="var(--glow)" stop-opacity="0"/></radialGradient><radialGradient id="shade"><stop offset="0" stop-color="var(--crown-shade)" stop-opacity=".62"/><stop offset=".55" stop-color="var(--crown-shade)" stop-opacity=".4"/><stop offset="1" stop-color="var(--crown-shade)" stop-opacity="0"/></radialGradient>'
           '<radialGradient id="peel" cx=".34" cy=".26" r=".95"><stop offset="0" stop-color="#ef6a55"/><stop offset=".5" stop-color="#c8213b"/><stop offset="1" stop-color="#7f0d26"/></radialGradient>'
           '<radialGradient id="ruby" cx=".36" cy=".28" r=".85"><stop offset="0" stop-color="#ff5a6e"/><stop offset=".42" stop-color="#c8102e"/><stop offset="1" stop-color="#6d0519"/></radialGradient>'
           '<radialGradient id="raw" cx=".36" cy=".28" r=".9"><stop offset="0" stop-color="#fff"/><stop offset=".5" stop-color="#fad6d3"/><stop offset="1" stop-color="#eaa9a8"/></radialGradient></defs>'
           f'<circle cx="560" cy="330" r="760" fill="url(#glow)"/><path class="ground" d="M-3000 905Q-600 905 0 900T1000 902T4000 905V4000H-3000Z"/><path class="grass" d="{grass}"/>{fallen}<g class="canopy">{canopy}</g>{leaves(behind)}'
           f'<path class="wood" d="M446 936Q484 902 480 846L516 846Q524 904 572 936Z"/><path class="wood" d="{limb(TRUNK, 56, 32)}"/>{wood}{leaves(front)}<g data-part="future">{blossoms}<text class="soon" x="872" y="112">{planned["name"]}</text></g>{art}</svg>')
    order = {x.url: i for i, x in enumerate(site.lessons)}
    return {"art": svg, "stops": sorted(stops, key=lambda s: order[s["u"]]), "regions": regions, "look": {"side": "left", "names": False, "flight": True, "reach": 120}, "strips": strips(site), "colours": COLOURS, "words": {
        "title": "Նռնենի", "head": "Մեկ ծառ, հինգ նուռ", "whole": "Ամբողջ ծառը", "unit": "հատիկ", "note": "Ամեն նուռը դասընթացի մի մաս է, ամեն հատիկը՝ մեկ դաս։ Վերևի ծաղիկները թեմաներ են, որոնք գուցե լինեն ապագայում։"}}
