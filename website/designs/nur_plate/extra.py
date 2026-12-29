"""The botanical plate: an engraving with a cut fruit whose seeds carry the numbers of the lessons, a whole fruit, a leaf and a blossom."""
import math

import numpy as np
from craft import SEED, links, stop
from fruit import area, chambers, crown, drop, leaf, seed_shape

W, H, CX, CY, RX, RY = 1560, 900, 780, 500, 318, 304
COLOURS = {"python": "#8e1f33", "libraries": "#7c2b56", "math": "#7a1a26", "ml": "#9a3b22", "llms": "#85520f", "future": "#6c6f66", "misc": "#6c6f66"}


def data(site):
    rng = np.random.default_rng(SEED)
    parts = [p for p in site.parts if not p.get("planned")]
    seeds, walls = chambers(parts, rng, CX, CY, RX, RY, -math.pi / 2 + .06)
    art, stops = "", []
    for _, x, cell, m in seeds:
        r = math.sqrt(area(cell) / math.pi)
        art += f'<g class="peak stop" data-url="{x.url}"><path class="aril" d="{seed_shape(cell, m, .9)}"/><text class="no" x="{m[0]:.1f}" y="{m[1] + 4.6:.1f}">{x.number}</text></g>'
        stops.append(stop(x, *m, r * .72))
    ticks = "".join(f'<path d="M{CX + math.cos(a) * (RX + 17):.1f} {CY + math.sin(a) * (RY + 16):.1f}L{CX + math.cos(a + .02) * (RX + 17 + s):.1f} {CY + math.sin(a + .02) * (RY + 16 + s):.1f}"/>'
                    for a, s in ((k * 2 * math.pi / 330, 7 + 8 * (.5 + .5 * math.sin(k * .7)) * (1 if math.cos(k * 2 * math.pi / 330 - .7) > 0 else .55)) for k in range(330)))
    # Captions with a line to their chamber, on the side where the chamber is.
    notes, side_count = "", {-1: 0, 1: 0}
    places = {}
    for part, middle in walls:
        places[part["id"]] = (1 if math.cos(middle) > 0 else -1, math.sin(middle), middle)
    for letter, (part, middle) in zip("abcdefgh", walls):
        side, _, _ = places[part["id"]]
        mates = sorted((p for p in places if places[p][0] == side), key=lambda p: places[p][1])
        slot = mates.index(part["id"])
        top, room = (400, 320) if side > 0 else (215, 330)               # the twig is above on the right, the whole fruit below on the left
        ty = top + slot * room / max(len(mates) - 1, 1)
        tx = CX + side * 432
        ex, ey = CX + math.cos(middle) * RX * .97, CY + math.sin(middle) * RY * .97
        notes += (f'<path class="lead" d="M{ex:.0f} {ey:.0f}L{CX + side * 402:.0f} {ty:.0f}H{tx - side * 8:.0f}"/><g class="caption" text-anchor="{"start" if side > 0 else "end"}"><text x="{tx}" y="{ty - 2:.0f}"><tspan class="letter">{letter}.</tspan> {part["short"]}</text>'
                  f'<text class="small" x="{tx}" y="{ty + 20:.0f}">{len(part["lessons"])} դաս, {round(part["seconds"] / 3600)} ժամ</text></g>')
        side_count[side] += 1
    # Fig. 2: the whole fruit, drawn with meridians and shading strokes on the dark side.
    fx, fy, fr = 158, 728, 92
    fruit = f'<path class="ink fillred" d="{crown(fx, fy - fr + 5, 50, 45, 5)}"/><circle class="ink fillred" cx="{fx}" cy="{fy}" r="{fr}"/>'
    fruit += "".join(f'<path class="fine" d="M{fx} {fy - fr}A{abs(math.sin(k)) * fr:.1f} {fr} 0 0 {1 if k > 0 else 0} {fx} {fy + fr}"/>' for k in (-1.25, -.95, -.62, -.28, .1, .4, .66, .88, 1.05, 1.18, 1.3, 1.4))
    fruit += "".join(f'<path class="fine" d="M{fx + math.cos(a) * fr * .985:.1f} {fy + math.sin(a) * fr * .985:.1f}L{fx + math.cos(a) * fr * d:.1f} {fy + math.sin(a) * fr * d:.1f}"/>' for a, d in ((k * .035 - .55, .72 + .1 * math.sin(k * 1.9)) for k in range(60)))
    # Fig. 3: the twig with leaves and a blossom.
    twig = '<path class="ink twig" d="M1240 118C1300 190 1330 260 1390 292M1330 226C1360 200 1392 184 1424 178"/>'
    for x, y, a, size in ((1252, 134, 2.5, 96), (1284, 176, .1, 104), (1312, 214, 2.2, 98), (1344, 256, 1.5, 92), (1288, 180, -1.2, 78), (1392, 294, .75, 88)):
        d, veins = leaf(x, y, a, size, size * .17)
        twig += f'<path class="ink fillgreen" d="{d}"/><path class="fine" d="{veins}"/>'
    twig += "".join(f'<path class="ink fillorange" d="{drop(1430 + math.cos(a) * 17, 172 + math.sin(a) * 17, 15, a + math.pi / 2)}"/>' for a in (k * 2 * math.pi / 6 for k in range(6))) + '<circle class="ink fillgold" cx="1430" cy="172" r="8"/>'
    twig += "".join(f'<path class="fine" d="M1430 172l{math.cos(a) * 17:.1f} {math.sin(a) * 17:.1f}"/>' for a in (k * .42 for k in range(15)))
    twig = f'<g transform="translate(72 0)">{twig}</g>'
    svg = (f'<svg class="art" viewBox="0 60 {W} {H - 70}" aria-hidden="true"><rect class="plate-mark" x="14" y="74" width="{W - 28}" height="{H - 98}"/>{fruit}<text class="fig" x="{fx}" y="{fy + fr + 34}">Նկ. 2</text>{twig}<text class="fig" x="1492" y="262">Նկ. 3</text>'
           f'<path class="ink fillred" d="{crown(CX, CY - RY - 14, 124, 92, 6)}"/><ellipse class="ink fillskin" cx="{CX}" cy="{CY}" rx="{RX + 34}" ry="{RY + 32}"/><g class="fine">{ticks}</g><ellipse class="ink fillflesh" cx="{CX}" cy="{CY}" rx="{RX + 13}" ry="{RY + 12}"/>'
           f'{art}{notes}<text class="fig" x="{CX}" y="{CY + RY + 70}">Նկ. 1. Punica granatum discens</text><g class="you"><circle r="23"/></g></svg>')

    def draw(x, i, n, current):
        step = min(1190 / n, 74)
        cx, r = 600 - n * step / 2 + step * (i + .5), step * .4
        ring = f'<circle class="ring" cx="{cx:.1f}" cy="50" r="{r * 1.6:.1f}"/>' if current else ""
        return f'<g class="stop" data-url="{x.url}"><path class="aril" d="{drop(cx, 48, r)}"/><text class="no" x="{cx:.1f}" y="55">{x.number}</text></g>{ring}'

    order = {x.url: i for i, x in enumerate(site.lessons)}
    return {"art": svg, "stops": sorted(stops, key=lambda s: order[s["u"]]), "strips": links(site, draw, 1200, 100), "colours": COLOURS, "words": {
        "title": "Բուսաբանական աղյուսակ", "head": "Մի նուռ՝ լի դասերով", "unit": "հատիկ",
        "note": "Հատիկի վրա դասի համարն է։ Ավարտած դասերի հատիկները գունավորվում են։ Լատիներեն անունը կատակ է՝ «սովորող նռնենի»։"}}
