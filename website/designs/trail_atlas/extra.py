"""The atlas: the map is the first screen. A part can be opened, and then the names of its lessons stand on the map."""
import html
from pathlib import Path

from craft import main_lessons, path, spline, spread, stop
from terrain import country, flat_edge, lines, name_spots

W, H, STEP = 1600, 900, 5
TRAIL = [(520, 800), (610, 700), (720, 780), (840, 700), (820, 545), (700, 500), (610, 360), (700, 190), (850, 215), (950, 350), (1010, 540), (1050, 735),
         (1170, 800), (1290, 690), (1250, 510), (1150, 390), (1175, 205), (1300, 110), (1430, 190), (1440, 380), (1470, 560), (1552, 480), (1545, 270), (1490, 100)]
COLOURS = {"python": "#1f5fa8", "libraries": "#6a4a9c", "math": "#a8324f", "ml": "#c8501e", "llms": "#a87400", "future": "#6f7f78", "misc": "#6f7f78"}
STYLE = ("<style>.h0{fill:#dfe9cd}.h1{fill:#e8ebc4}.h2{fill:#f1e8b4}.h3{fill:#f0d99a}.h4{fill:#ebc682}.h5{fill:#e2b06d}.h6{fill:#d5985b}.h7{fill:#c5814d}.h8{fill:#b06c42}.h9,.h10{fill:#fff}"
         ".hills path{stroke:#9a6236;stroke-width:.7;fill-rule:evenodd}.grid path{stroke:#4a7f98;stroke-width:.5;opacity:.4;fill:none}.heights path{fill:#4a2f1b}.heights text{font:600 10.500px sans-serif;fill:#4a2f1b}</style>")


def data(site):
    lessons = main_lessons(site)
    at = spread(spline(TRAIL), len(lessons))
    field, xs, ys, tops = country(lessons, at, W, H, STEP)
    field = flat_edge(field, xs, ys, W, H, 4, 30)
    layers = "".join(f'<path class="h{k}" d="{d}"/>' for k, d in enumerate(lines(field, xs, ys, [18, 45, 80, 120, 165, 215, 270, 330, 400, 480, 570])))
    grid = "".join(f'<path d="M{x} 0V{H}"/>' for x in range(200, W, 200)) + "".join(f'<path d="M0 {y}H{W}"/>' for y in range(180, H, 180))
    heights = "".join(f'<path d="M{x:.0f} {y - 5:.0f}l4.500 8h-9z"/><text x="{x + 7:.0f}" y="{y + 4:.0f}">{m}</text>' for x, y, m in tops if m > 210)
    base = f'<rect x="-900" y="-900" width="{W + 1800}" height="{H + 1800}" fill="#cfe0bb"/><g class="hills">{layers}</g><g class="grid">{grid}</g><g class="heights">{heights}</g>'
    line = path(at)
    Path(__file__).with_name("map.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">{STYLE}{base}<path d="{line}" fill="none" stroke="#fff" stroke-width="5"/>'
                                                   f'<path d="{line}" fill="none" stroke="#d90012" stroke-width="2.600" stroke-dasharray="7 4"/></svg>', encoding="utf-8")
    place = {x.url: p for x, p in zip(lessons, at)}
    dots = "".join(f'<circle class="peak stop" data-url="{x.url}" cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="4.600"/>' for x, p in zip(lessons, at))
    names, regions = "", {}
    parts = [p for p in site.parts if not p.get("planned") and p["id"] != "misc"]
    spots = name_spots(parts, place, W, 25, 27)
    for part in parts:
        mine = [place[x.url] for x in part["lessons"]]
        x0, x1, y0, y1 = min(p[0] for p in mine), max(p[0] for p in mine), min(p[1] for p in mine), max(p[1] for p in mine)
        regions[part["id"]] = [round(v) for v in (x0 - 62, y0 - 40, x1 - x0 + 124, y1 - y0 + 80)]
        names += f'<text x="{spots[part["id"]][0]}" y="{spots[part["id"]][1]}">{part["short"]}</text>'
    art = (f'<svg class="art" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMid slice" aria-hidden="true">{STYLE}{base}<g class="regions">{names}</g><path class="under" d="{line}"/><path class="trail" d="{line}"/>'
           f'<path class="walked" pathLength="1" d="{line}"/>{dots}<g class="you"><circle r="13"/><circle r="6"/></g></svg>')
    strips = {}
    for x in site.lessons:
        px, py = place.get(x.url, at[-1])
        near = "".join(f'<a href="{x.up()}{y.url}" tabindex="-1"><title>{html.escape(y.title)}</title><circle class="{"now" if y is x else "peak way-point"}" data-url="{y.url}" cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="{9 if y is x else 5}"/></a>'
                       for y, q in zip(lessons, at) if abs(q[0] - px) < 460 and abs(q[1] - py) < 75)
        strips[x.url] = f'<svg viewBox="{px - 450:.0f} {py - 56:.0f} 900 125" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><image href="{x.up()}_ui/design/map.svg" width="{W}" height="{H}"/>{near}</svg>'
    return {"art": art, "stops": [stop(x, *p, 6) for x, p in zip(lessons, at)], "strips": strips, "colours": COLOURS, "regions": regions,
            "words": {"title": "Ատլաս", "head": "Արահետ դեպի LLM-ներ", "unit": "կանգառ", "note": ""}}
