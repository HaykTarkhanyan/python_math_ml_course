"""Fruit and list: the cut fruit stays on the screen while the lessons scroll past it, and each knows about the other."""
import math

import numpy as np
from craft import SEED, links, stop
from fruit import area, chambers, crown, drop, seed_shape

W, H, CX, CY, RX, RY = 860, 900, 430, 500, 352, 336
COLOURS = {"python": "#b3123a", "libraries": "#9c1a63", "math": "#8f1024", "ml": "#bf3a20", "llms": "#a34b0f", "future": "#8a7468", "misc": "#8a7468"}


def data(site):
    rng = np.random.default_rng(SEED)
    parts = [p for p in site.parts if not p.get("planned")]
    seeds, walls = chambers(parts, rng, CX, CY, RX, RY, -math.pi / 2 + .06)
    art, stops = "", []
    for _, x, cell, m in seeds:
        r = math.sqrt(area(cell) / math.pi)
        out = math.atan2(m[1] - CY, m[0] - CX) + math.pi / 2
        art += (f'<g class="peak stop" data-url="{x.url}"><path class="aril" d="{seed_shape(cell, m, .86)}"/><path class="kernel" d="{drop(*m, r * .36, out)}"/>'
                f'<path class="shine" d="M{m[0] - r * .42:.1f} {m[1] - r * .08:.1f}q{r * .08:.1f}-{r * .4:.1f} {r * .46:.1f}-{r * .42:.1f}"/></g>')
        stops.append(stop(x, *m, r * .7))
    skin = "".join(f'<circle cx="{CX + math.cos(a) * (RX + d):.0f}" cy="{CY + math.sin(a) * (RY + d):.0f}" r="{s:.1f}"/>' for a, d, s in zip(rng.uniform(0, 2 * math.pi, 130), rng.uniform(22, 40, 130), rng.uniform(.7, 2.2, 130)))
    membranes = "".join(f'<path d="M{CX} {CY}Q{CX + math.cos(a + .05) * RX * .55:.0f} {CY + math.sin(a + .05) * RY * .55:.0f} {CX + math.cos(a) * RX:.0f} {CY + math.sin(a) * RY:.0f}"/>'
                        for a in _walls(walls, parts))
    stamens = "".join(f'<path d="M{CX + k * 9} {CY - RY - 40}q{k * 2} -34 {k * 5} -{58 - abs(k) * 5}"/>' for k in range(-4, 5))
    labels = ""
    for part, middle in walls:
        lx, ly = CX + math.cos(middle) * (RX + 58), CY + math.sin(middle) * (RY + 58)
        if math.sin(middle) < -.8 and abs(lx - CX) < 190:
            lx, ly = CX + math.copysign(160, math.cos(middle)), CY - RY - 54
        side = "end" if math.cos(middle) < -.05 else "start"
        labels += f'<text data-label="{part["id"]}" style="--c:{COLOURS[part["id"]]}" text-anchor="{side}" x="{lx:.0f}" y="{ly + 6:.0f}">{part["short"]}</text>'
    svg = (f'<svg class="art" viewBox="-150 0 {W + 330} {H + 20}" aria-hidden="true"><defs>'
           '<radialGradient id="ruby" cx=".36" cy=".28" r=".85"><stop offset="0" stop-color="#ff5a6e"/><stop offset=".42" stop-color="#c8102e"/><stop offset="1" stop-color="#6d0519"/></radialGradient>'
           '<radialGradient id="raw" cx=".36" cy=".28" r=".9"><stop offset="0" stop-color="#fff"/><stop offset=".5" stop-color="#fad6d3"/><stop offset="1" stop-color="#eaa9a8"/></radialGradient>'
           '<radialGradient id="skin" cx=".34" cy=".26" r=".9"><stop offset="0" stop-color="#ee5a4f"/><stop offset=".55" stop-color="#c3203a"/><stop offset="1" stop-color="#7d0c24"/></radialGradient>'
           '<radialGradient id="flesh" cx=".5" cy=".5" r=".55"><stop offset="0" stop-color="#fff7e0"/><stop offset=".85" stop-color="#ffedc4"/><stop offset="1" stop-color="#f3cd97"/></radialGradient></defs>'
           f'<path class="crown" d="{crown(CX, CY - RY - 22, 150, 104, 6)}"/><g class="stamens">{stamens}</g><ellipse class="skin" cx="{CX}" cy="{CY}" rx="{RX + 44}" ry="{RY + 42}"/><g class="freckles">{skin}</g>'
           f'<ellipse class="flesh" cx="{CX}" cy="{CY}" rx="{RX + 18}" ry="{RY + 16}"/><g class="membranes">{membranes}</g>{art}<g class="chambers">{labels}</g></svg>')

    def draw(x, i, n, current):
        step = min(1190 / n, 72)
        cx, r = 600 - n * step / 2 + step * (i + .5), step * .4
        ring = f'<circle class="ring" cx="{cx:.1f}" cy="50" r="{r * 1.7:.1f}"/>' if current else ""
        return f'<g class="stop{" now" if current else ""}" data-url="{x.url}"><path class="aril" d="{drop(cx, 50, r, .22 * math.sin(i * 2.3))}"/><path class="shine" d="M{cx - r * .42:.1f} 50q0-{r * .55:.1f} {r * .36:.1f}-{r * .66:.1f}"/></g>{ring}'

    paint = ('<defs><radialGradient id="ruby" cx=".36" cy=".28" r=".85"><stop offset="0" stop-color="#ff5a6e"/><stop offset=".42" stop-color="#c8102e"/><stop offset="1" stop-color="#6d0519"/></radialGradient>'
             '<radialGradient id="raw" cx=".36" cy=".28" r=".9"><stop offset="0" stop-color="#fff"/><stop offset=".5" stop-color="#fad6d3"/><stop offset="1" stop-color="#eaa9a8"/></radialGradient></defs>')
    order = {x.url: i for i, x in enumerate(site.lessons)}
    return {"art": svg, "stops": sorted(stops, key=lambda s: order[s["u"]]), "strips": links(site, draw, 1200, 100, lambda x: paint), "colours": COLOURS, "words": {
        "title": "Նուռ և ցանկ", "head": "Մի նուռ՝ լի դասերով", "unit": "հատիկ", "note": "Ամեն հատիկը մեկ դաս է։ Նշեք դասն ավարտված, և հատիկը կհասունանա։"}}


def _walls(walls, parts):
    """The angles between the chambers."""
    total, angle = sum(len(p["lessons"]) for p in parts), -math.pi / 2 + .06
    for part in parts:
        yield angle
        angle += 2 * math.pi * (len(part["lessons"]) + 1.6) / (total + 1.6 * len(parts))
