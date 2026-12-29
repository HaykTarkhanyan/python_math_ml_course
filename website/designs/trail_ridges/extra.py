"""Ridges: the country seen from the side, one line behind the other, the trail running over and behind the hills. Every finished lesson gets a flag."""
import numpy as np
from craft import links, main_lessons, spline, spread, stop
from terrain import country, height_at

W, D, STEP, ROW = 1500, 900, 4, 12                       # width, depth of the country, grid, distance of the lines
TILT, UP, SKY = .60, .30, 205                           # how flat one looks at it, how high a minute is, room above the last line
TRAIL = [(90, 800), (220, 700), (360, 790), (500, 690), (450, 540), (300, 470), (190, 330), (320, 190), (500, 230), (640, 370), (740, 560), (820, 740),
         (980, 800), (1110, 680), (1040, 500), (900, 390), (930, 210), (1080, 120), (1220, 220), (1230, 420), (1300, 590), (1420, 510), (1410, 300), (1330, 130)]
COLOURS = {"python": "#2b6cb0", "libraries": "#6a4a9c", "math": "#a8324f", "ml": "#c8501e", "llms": "#97690a", "future": "#6f7f78", "misc": "#6f7f78"}


def data(site):
    lessons = main_lessons(site)
    at = spread(spline(TRAIL), len(lessons))
    field, xs, _, _ = country(lessons, at, W, D, STEP, spread=1.1, rolling=34)
    field *= np.clip(np.minimum(xs, W - xs) / 60, 0, 1)
    seen = lambda x, y: SKY + y * TILT - height_at(field, STEP, x, y) * UP  # noqa: E731
    fine = spread(spline(TRAIL, 40), 1400)
    stops, layers = [], ""
    waiting = {}
    for x, (px, py) in zip(lessons, at):
        waiting.setdefault(int(py // ROW), []).append((x, px, py))
    for row in range(0, D // ROW + 1):
        y = row * ROW
        heights = field[min(y // STEP, field.shape[0] - 1)][::2]
        top = "".join(f"L{i * STEP * 2} {-h * UP:.1f}" for i, h in enumerate(heights))
        layers += f'<g transform="translate(0 {SKY + y * TILT:.1f})"><path class="ridge" style="--k:{row}" d="M-20 60L-20 0{top}L{W + 20} 0L{W + 20} 60"/></g>'
        piece, before = "", None                                             # the bit of trail between this line and the next one
        for k, (px, py) in enumerate(fine):
            if y <= py < y + ROW:
                piece += f"{'L' if before == k - 1 else 'M'}{px:.1f} {seen(px, py):.1f}"
                before = k
        if piece:
            layers += f'<path class="under" d="{piece}"/><path class="trail" d="{piece}"/>'
        for x, px, py in waiting.get(row, []):
            sy = seen(px, py)
            layers += (f'<g class="peak stop" data-url="{x.url}"><path class="pole" d="M{px:.1f} {sy:.1f}v-27"/><path class="cloth" d="M{px:.1f} {sy - 27:.1f}l17 5.500-17 6z"/><circle cx="{px:.1f}" cy="{sy:.1f}" r="4.600"/></g>')
            stops.append(stop(x, px, sy, 6))
    order = {x.url: i for i, x in enumerate(lessons)}
    stops.sort(key=lambda s: order[s["u"]])
    names = ""
    for part in site.parts:
        if not part.get("planned"):
            mine = [s for s in stops if s["u"] in {x.url for x in part["lessons"]}]
            left = min(mine, key=lambda s: s["y"])
            names += f'<g class="board-name" style="--c:{COLOURS[part["id"]]}" transform="translate({left["x"]} {left["y"] - 12})"><path d="M0 0v-54"/><rect x="-{8 + 5.6 * len(part["short"]):.0f}" y="-78" width="{16 + 11.2 * len(part["short"]):.0f}" height="26" rx="2"/><text y="-60">{part["short"]}</text></g>'
    svg = (f'<svg class="art" viewBox="0 0 {W} {SKY + D * TILT + 26:.0f}" aria-hidden="true"><defs><linearGradient id="alt" gradientUnits="userSpaceOnUse" x1="0" y1="10" x2="0" y2="-190"><stop offset="0" stop-color="var(--low)"/><stop offset=".35" stop-color="var(--mid)"/><stop offset="1" stop-color="var(--high)"/></linearGradient></defs>'
           f'{layers}{names}<g class="you"><circle r="14"/><circle r="6"/></g></svg>')
    longest = max(x.seconds for x in lessons)

    def draw(x, i, n, current):
        step = 1160 / n
        cx, h = 20 + step * (i + .5), 14 + 62 * x.seconds / longest
        hill = f"M{cx - step * .95:.1f} 104C{cx - step * .4:.1f} 104 {cx - step * .32:.1f} {104 - h:.1f} {cx:.1f} {104 - h:.1f}S{cx + step * .4:.1f} 104 {cx + step * .95:.1f} 104"
        mark = f'<circle class="now" cx="{cx:.1f}" cy="{104 - h:.1f}" r="8"/>' if current else f'<circle cx="{cx:.1f}" cy="{104 - h:.1f}" r="4.600"/>'
        return f'<path class="ridge" d="{hill}"/><g class="stop" data-url="{x.url}"><path class="pole" d="M{cx:.1f} {104 - h:.1f}v-19"/><path class="cloth" d="M{cx:.1f} {85 - h:.1f}l11 4-11 4z"/>{mark}</g>'

    return {"art": svg, "stops": stops, "strips": links(site, draw, 1200, 112), "colours": COLOURS, "words": {
        "title": "Լեռնաշղթաներ", "head": "Արահետ դեպի LLM-ներ", "unit": "կանգառ",
        "note": "Ամեն կանգառը մեկ դաս է։ Որքան երկար են տեսադասերը, այնքան բարձր է բլուրը, իսկ ավարտած դասերի վրա դրոշ կա։"}}
