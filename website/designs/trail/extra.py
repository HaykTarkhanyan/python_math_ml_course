"""A topographic map of the course. Next to the trail stands one hill per lesson, as high as its videos are long in minutes."""
import math
from pathlib import Path

import contourpy
import numpy as np
from craft import SEED, main_lessons, path, spline, spread, stop

W, H, STEP = 1400, 720, 5
TRAIL = [(80, 610), (190, 530), (300, 600), (430, 530), (400, 395), (250, 360), (150, 245), (270, 135), (430, 165), (560, 270), (640, 420), (700, 570),
         (850, 615), (980, 525), (930, 385), (800, 290), (830, 150), (980, 95), (1120, 170), (1130, 320), (1200, 450), (1320, 385), (1310, 225), (1235, 105)]
COLOURS = {"python": "#1f5fa8", "libraries": "#6a4a9c", "math": "#a8324f", "ml": "#c8501e", "llms": "#a87400", "future": "#6f7f78", "misc": "#6f7f78"}
NAMES = {"python": (205, 680), "libraries": (335, 262), "math": (905, 470), "ml": (985, 215), "llms": (1218, 300)}


def data(site):
    lessons = main_lessons(site)
    rng = np.random.default_rng(SEED)
    at = spread(spline(TRAIL), len(lessons))
    ys, xs = np.mgrid[0:H + 1:STEP, 0:W + 1:STEP].astype(float)
    field, tops = np.zeros_like(xs), []
    for i, (x, (px, py)) in enumerate(zip(lessons, at)):
        a, b = at[max(i - 1, 0)], at[min(i + 1, len(at) - 1)]
        length = math.dist(a, b)
        side = 1 if i % 2 else -1
        nx, ny = -(b[1] - a[1]) / length * side, (b[0] - a[0]) / length * side
        minutes = x.seconds / 60
        away = 26 + 1.25 * minutes ** .5 + rng.uniform(0, 9)
        qx, qy = float(np.clip(px + nx * away, 46, W - 46)), float(np.clip(py + ny * away, 46, H - 46))
        width = 13 + 1.15 * minutes ** .5
        field += minutes * np.exp(-((xs - qx) ** 2 * rng.uniform(.7, 1.3) + (ys - qy) ** 2) / (2 * width ** 2))
        tops.append((qx, qy, round(minutes)))
    # Rolling country between the hills, and nothing at the edge, so that every line closes.
    for _ in range(26):
        cx, cy, s = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(60, 130)
        field += rng.uniform(14, 46) * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * s ** 2))
    lake = ((xs - 1035) / 74) ** 2 + ((ys - 640) / 40) ** 2 + .35 * np.sin(xs / 17) * np.cos(ys / 13)
    field *= np.clip(lake - .9, 0, 1)
    edge = np.minimum.reduce([xs, W - xs, ys, H - ys])
    field *= np.clip((edge - 14) / 26, 0, 1)
    contours = contourpy.contour_generator(xs, ys, field)
    layers, levels = "", [18, 45, 80, 120, 165, 215, 270, 330, 400, 480, 570]
    for k, level in enumerate(levels):
        shape = "".join(path([tuple(p) for p in line[::2]], close=True) for line in contours.lines(level) if len(line) > 7)
        layers += f'<path class="h{k}" d="{shape}"/>'
    shore = "".join(path([tuple(p) for p in line[::2]], close=True) for line in contourpy.contour_generator(xs, ys, -lake).lines(-1.0) if len(line) > 20)
    grid = "".join(f'<path d="M{x} 14V{H - 14}"/>' for x in range(200, W, 200)) + "".join(f'<path d="M14 {y}H{W - 14}"/>' for y in range(160, H, 180))
    marks = "".join(f'<text x="{x}" y="11">{"ԱԲԳԴԵԶԷ"[k]}</text>' for k, x in enumerate(range(100, W, 200))) + "".join(f'<text x="7" y="{y}">{k + 1}</text>' for k, y in enumerate(range(74, H, 180)))
    heights = "".join(f'<path d="M{x:.0f} {y - 5:.0f}l4.500 8h-9z"/><text x="{x + 7:.0f}" y="{y + 4:.0f}">{m}</text>' for x, y, m in tops if m > 210)
    names = "".join(f'<text x="{NAMES[p["id"]][0]}" y="{NAMES[p["id"]][1]}">{p["short"]}</text>' for p in site.parts if p["id"] in NAMES)
    style = """<style>.h0{fill:#dfe9cd}.h1{fill:#e8ebc4}.h2{fill:#f1e8b4}.h3{fill:#f0d99a}.h4{fill:#ebc682}.h5{fill:#e2b06d}.h6{fill:#d5985b}.h7{fill:#c5814d}.h8{fill:#b06c42}.h9{fill:#fff}.h10{fill:#fff}
.hills path{stroke:#9a6236;stroke-width:.8;fill-rule:evenodd}.lake{fill:#a9d3e6;stroke:#3c87ad;stroke-width:1.4}.grid path{stroke:#4a7f98;stroke-width:.5;opacity:.45;fill:none}.marks text{font:700 10px sans-serif;fill:#38503f;text-anchor:middle}
.heights path{fill:#4a2f1b}.heights text{font:600 11px sans-serif;fill:#4a2f1b}.water{font:italic 600 15px serif;fill:#1f6488}.frame{fill:none;stroke:#26382c}</style>"""
    base = (f'<rect width="{W}" height="{H}" fill="#cfe0bb"/><g class="hills">{layers}</g><path class="lake" d="{shore}"/><g class="grid">{grid}</g>'
            f'<g class="heights">{heights}</g>')
    Path(__file__).with_name("map.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">{style}{base}<path d="{path(at)}" fill="none" stroke="#fff" stroke-width="5"/>'
                                                   f'<path d="{path(at)}" fill="none" stroke="#d90012" stroke-width="2.600" stroke-dasharray="7 4"/></svg>', encoding="utf-8")
    stops = [stop(x, *p, 6) for x, p in zip(lessons, at)]
    dots = "".join(f'<circle class="peak stop" data-url="{x.url}" cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="5"/>' for x, p in zip(lessons, at))
    line = path(at)
    art = (f'<svg class="art" viewBox="0 0 {W} {H}" aria-hidden="true">{style}{base}<rect class="frame" x="14" y="14" width="{W - 28}" height="{H - 28}" stroke-width="1"/>'
           f'<rect class="frame" x="1.500" y="1.500" width="{W - 3}" height="{H - 3}" stroke-width="3"/><g class="marks">{marks}</g><text class="water" x="990" y="645">Տվյալների լիճ</text>'
           f'<g class="regions">{names}</g><path class="under" d="{line}"/><path class="trail" d="{line}"/><path class="walked" pathLength="1" d="{line}"/>{dots}'
           f'<g class="flag" transform="translate({at[-1][0]:.0f} {at[-1][1]:.0f})"><path d="M0 0V-34"/><path class="cloth" d="M0-34l22 7-22 8z"/></g>'
           f'<g class="you"><circle r="15"/><circle r="6.500"/></g></svg>')
    where = {x.url: p for x, p in zip(lessons, at)}
    strips = {}
    for x in site.lessons:
        px, py = where.get(x.url, at[-1])
        vx, vy = px - 450, py - 56
        near = "".join(f'<a href="{x.up()}{y.url}" tabindex="-1"><title>{y.number} {y.name}</title><circle class="{"now" if y is x else "peak way-point"}" data-url="{y.url}" cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="{9 if y is x else 5}"/></a>'
                       for y, q in zip(lessons, at) if vx < q[0] < vx + 900 and vy < q[1] < vy + 125)
        strips[x.url] = f'<svg viewBox="{vx:.0f} {vy:.0f} 900 125" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><image href="{x.up()}_ui/design/map.svg" width="{W}" height="{H}"/>{near}</svg>'
    return {"art": art, "stops": stops, "strips": strips, "colours": COLOURS, "words": {
        "title": "Արահետ", "head": "Արահետ դեպի LLM-ներ", "unit": "կանգառ",
        "note": "Ամեն կանգառը մեկ դաս է։ Կողքի բլրի վրա գրված թիվը դրա տեսադասերի րոպեներն են, և որքան երկար է դասը, այնքան բարձր է բլուրը։"}}
