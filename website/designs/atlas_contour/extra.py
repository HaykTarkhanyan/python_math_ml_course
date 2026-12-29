"""Atlas, second edition: the contour map as the menu. An open part shows its lessons on the map and as a list with ticks."""
from pathlib import Path

from atlas import YOU, dots, lands, main_parts, names, rectangles, strips
from craft import main_lessons, path, spline, spread, stop
from terrain import country, flat_edge, lines, name_spots

W, H, STEP = 1600, 900, 5
TRAIL = [(520, 800), (610, 700), (720, 780), (840, 700), (820, 545), (700, 500), (610, 360), (700, 190), (850, 215), (950, 350), (1010, 540), (1050, 735),
         (1170, 800), (1290, 690), (1250, 510), (1150, 390), (1175, 205), (1300, 110), (1430, 190), (1440, 380), (1470, 560), (1552, 480), (1545, 270), (1490, 100)]
COLOURS = {"python": "#1f5fa8", "libraries": "#6a4a9c", "math": "#a8324f", "ml": "#c8501e", "llms": "#97690a", "future": "#6f7f78", "misc": "#6f7f78"}
STYLE = ("<style>.h0{fill:#dfe9cd}.h1{fill:#e8ebc4}.h2{fill:#f1e8b4}.h3{fill:#f0d99a}.h4{fill:#ebc682}.h5{fill:#e2b06d}.h6{fill:#d5985b}.h7{fill:#c5814d}.h8{fill:#b06c42}.h9,.h10{fill:#fff}"
         ".hills path{stroke:#9a6236;stroke-width:.7;fill-rule:evenodd}.grid path{stroke:#4a7f98;stroke-width:.5;opacity:.4;fill:none}.heights path{fill:#4a2f1b}.heights text{font:600 10.500px sans-serif;fill:#4a2f1b}</style>")


def data(site):
    lessons, parts = main_lessons(site), main_parts(site)
    at = spread(spline(TRAIL), len(lessons))
    place, line = {x.url: p for x, p in zip(lessons, at)}, path(at)
    field, xs, ys, tops = country(lessons, at, W, H, STEP)
    field = flat_edge(field, xs, ys, W, H, 4, 30)
    layers = "".join(f'<path class="h{k}" d="{d}"/>' for k, d in enumerate(lines(field, xs, ys, [18, 45, 80, 120, 165, 215, 270, 330, 400, 480, 570])))
    grid = "".join(f'<path d="M{x} -900V{H + 900}"/>' for x in range(-800, W + 900, 200)) + "".join(f'<path d="M-900 {y}H{W + 900}"/>' for y in range(-720, H + 900, 180))
    heights = "".join(f'<path d="M{x:.0f} {y - 5:.0f}l4.500 8h-9z"/><text x="{x + 7:.0f}" y="{y + 4:.0f}">{m}</text>' for x, y, m in tops if m > 210)
    base = f'<rect x="-2000" y="-2000" width="{W + 4000}" height="{H + 4000}" fill="#cfe0bb"/><g class="hills">{layers}</g><g class="grid">{grid}</g><g class="heights">{heights}</g>'
    Path(__file__).with_name("map.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">{STYLE}{base}<path d="{line}" fill="none" stroke="#fff" stroke-width="5"/>'
                                                   f'<path d="{line}" fill="none" stroke="#d90012" stroke-width="2.600" stroke-dasharray="7 4"/></svg>', encoding="utf-8")
    art = (f'<svg class="art far" viewBox="0 0 {W} {H}" aria-hidden="true">{STYLE}{base}<g class="lands">{lands(parts, place, COLOURS)}</g><g class="regions">{names(parts, name_spots(parts, place, W, 25, 27))}</g>'
           f'<path class="under" d="{line}"/><path class="trail" d="{line}"/><path class="walked" pathLength="1" d="{line}"/>{dots(lessons, at)}{YOU}</svg>')
    return {"art": art, "stops": [stop(x, *p, 6) for x, p in zip(lessons, at)], "regions": rectangles(parts, place), "look": {"side": "left", "names": True, "flight": False, "reach": 110}, "colours": COLOURS,
            "strips": strips(site, lessons, at, lambda up: f'<image href="{up}map.svg" width="{W}" height="{H}"/>'),
            "words": {"title": "Ատլաս", "head": "Արահետ դեպի LLM-ներ", "whole": "Ամբողջ քարտեզը", "unit": "կանգառ", "note": "Ընտրեք մասը, և քարտեզը կմոտենա։ Բլրի վրա գրված թիվը տեսադասերի րոպեներն են։"}}
