"""The miniature: the seeds stand on a golden-angle spiral, so the course reads from the middle outwards and a new lesson goes on the rim.
Lapis, vermilion, gold and green are the colours of the Armenian manuscripts."""
import math

import numpy as np
from craft import links, main_lessons, stop
from fruit import area, crown, drop, fill, leaf, rim, seed_shape

W, H, CX, CY, R = 1000, 1000, 500, 535, 332
GOLDEN = math.pi * (3 - math.sqrt(5))
COLOURS = {"python": "#b3261e", "libraries": "#1f4fa0", "math": "#8a6a12", "ml": "#2f6b45", "llms": "#8c2f6b", "future": "#7a7566", "misc": "#7a7566"}


def data(site):
    lessons = main_lessons(site)
    n = len(lessons)
    spots = [(.965 * math.sqrt((k + .55) / n) * math.cos(k * GOLDEN - 1.2), .965 * math.sqrt((k + .55) / n) * math.sin(k * GOLDEN - 1.2)) for k in range(n)]
    points, cells = fill(spots, rim(64), rounds=0)
    art, stops = "", []
    for x, p, cell in zip(lessons, points, cells):
        m = (CX + p[0] * R, CY + p[1] * R)
        cell = [(CX + a * R, CY + b * R) for a, b in cell]
        q = math.sqrt(area(cell) / math.pi)
        art += (f'<g class="peak stop {x.part["id"]}" data-url="{x.url}"><path class="aril" d="{seed_shape(cell, m, .9)}"/><path class="inside" d="{drop(*m, q * .4, math.atan2(p[1], p[0]) + math.pi / 2)}"/></g>')
        stops.append(stop(x, *m, q * .72))
    # A gold thread runs through the seeds in the order of the lessons, up to where the reader is.
    ring, dots = "", ""
    for k in range(36):
        a = k * 2 * math.pi / 36
        d, veins = leaf(CX + math.cos(a) * (R + 40), CY + math.sin(a) * (R + 40), a + (.5 if k % 2 else -.5), 46, 9)
        ring += f'<path class="{"leaf" if k % 2 else "leaf red"}" d="{d}"/><path class="vein" d="{veins}"/>'
        dots += f'<circle cx="{CX + math.cos(a + .087) * (R + 34):.1f}" cy="{CY + math.sin(a + .087) * (R + 34):.1f}" r="4.200"/>'
    corners = ""
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        ox, oy = 500 + sx * 452, 500 + sy * 452
        for t in range(5):
            a = math.atan2(-sy, -sx) + (t - 2) * .36
            d, veins = leaf(ox, oy, a, 120 - abs(t - 2) * 22, 15)
            corners += f'<path class="{"leaf" if t % 2 else "leaf red"}" d="{d}"/><path class="vein" d="{veins}"/>'
        corners += f'<circle class="gold" cx="{ox}" cy="{oy}" r="15"/>'
    braid = "".join(f'<path d="M{34 + k * 23.3:.1f} 26q11.600 -16 23.300 0t0 0M{34 + k * 23.3:.1f} 26q11.600 16 23.300 0"/><path d="M{34 + k * 23.3:.1f} 974q11.600 -16 23.300 0M{34 + k * 23.3:.1f} 974q11.600 16 23.300 0"/>'
                    f'<path d="M26 {34 + k * 23.3:.1f}q-16 11.600 0 23.300M26 {34 + k * 23.3:.1f}q16 11.600 0 23.300"/><path d="M974 {34 + k * 23.3:.1f}q-16 11.600 0 23.300M974 {34 + k * 23.3:.1f}q16 11.600 0 23.300"/>' for k in range(40))
    svg = (f'<svg class="art" viewBox="0 0 {W} {H}" aria-hidden="true"><rect class="lapis" width="{W}" height="{H}"/><rect class="frame" x="10" y="10" width="980" height="980"/><g class="braid">{braid}</g><rect class="frame thin" x="44" y="44" width="912" height="912"/>{corners}'
           f'<path class="gold crown" d="{crown(CX, CY - R - 62, 150, 92, 6)}"/><circle class="gold" cx="{CX}" cy="{CY}" r="{R + 86}"/><circle class="lapis" cx="{CX}" cy="{CY}" r="{R + 81}"/>{ring}<g class="gold">{dots}</g>'
           f'<circle class="vermilion" cx="{CX}" cy="{CY}" r="{R + 27}"/><circle class="gold" cx="{CX}" cy="{CY}" r="{R + 14}"/><circle class="ivory" cx="{CX}" cy="{CY}" r="{R + 9}"/>{art}<g class="you"><circle r="25"/></g></svg>')

    def draw(x, i, count, current):
        step = min(1190 / count, 70)
        cx, r = 600 - count * step / 2 + step * (i + .5), step * .38
        ring = f'<circle class="ring" cx="{cx:.1f}" cy="50" r="{r * 1.75:.1f}"/>' if current else ""
        return f'<g class="stop {x.part["id"]}" data-url="{x.url}"><path class="aril" d="{drop(cx, 50, r)}"/><path class="inside" d="{drop(cx, 52, r * .42)}"/></g>{ring}'

    return {"art": svg, "stops": stops, "strips": links(site, draw, 1200, 100, lambda x: '<path class="edge" d="M0 4H1200M0 96H1200"/>'), "colours": COLOURS, "words": {
        "title": "Մանրանկար", "head": "Մի նուռ՝ լի դասերով", "unit": "հատիկ",
        "note": "Դասերն սկսվում են մեջտեղից և պարույրով գնում դեպի եզրը։ Ամեն նոր դասն ավելանում է եզրին, և նուռը մեծանում է։"}}
