"""Relief atlas: the same country in light and shadow, with the atlas as its menu. By day and by moonlight."""
from pathlib import Path

import numpy as np
from atlas import YOU, dots, lands, main_parts, names, rectangles, strips
from craft import SEED, main_lessons, path, spline, spread, stop
from PIL import Image
from terrain import country, name_spots

LEFT, TOP, W, H = 200, 200, 2100, 1300                   # the picture reaches further than the trail, so that nothing ends when one flies close
TRAIL = [(520, 800), (610, 700), (720, 780), (840, 700), (820, 545), (700, 500), (610, 360), (700, 190), (850, 215), (950, 350), (1010, 540), (1050, 735),
         (1170, 800), (1290, 690), (1250, 510), (1150, 390), (1175, 205), (1300, 110), (1430, 190), (1440, 380), (1470, 560), (1552, 480), (1545, 270), (1490, 100)]
COLOURS = {"python": "#2b6cb0", "libraries": "#6a4a9c", "math": "#a8324f", "ml": "#c8501e", "llms": "#97690a", "future": "#6f7f78", "misc": "#6f7f78"}
DAY = [(0, "#b4cfb4"), (40, "#c3d6ab"), (90, "#d7dda6"), (150, "#e8dba4"), (230, "#eec79a"), (320, "#e9b596"), (430, "#f3dccb"), (560, "#ffffff")]
NIGHT = [(0, "#1f3852"), (40, "#25425d"), (90, "#2f516a"), (150, "#3d5d76"), (230, "#566d8c"), (320, "#7683a6"), (430, "#a9b1d0"), (560, "#eef0ff")]
VALLEY, RISE = 34, .085


def tint(field, scale):
    stops, colours = np.array([s for s, _ in scale], dtype=float), np.array([[int(c[k:k + 2], 16) for k in (1, 3, 5)] for _, c in scale], dtype=float)
    return np.stack([np.interp(field, stops, colours[:, k]) for k in range(3)], axis=-1)


def rock(shape, rng):
    """Ridged noise in six sizes, from 0 to 1: the crests and gullies the hills are made of."""
    total, weight, size = np.zeros(shape, dtype=np.float32), 0, 116
    for k in range(6):
        small = rng.uniform(0, 1, (shape[0] // size + 3, shape[1] // size + 3)).astype(np.float32)
        big = np.asarray(Image.fromarray(small).resize((small.shape[1] * size, small.shape[0] * size), Image.Resampling.BICUBIC))[:shape[0], :shape[1]]
        total += np.clip(1 - np.abs(2 * big - 1), 0, 1) ** 1.6 * .56 ** k
        weight, size = weight + .56 ** k, max(size // 2, 3)
    return total / weight


def paint(field, scale, name):
    dy, dx = np.gradient(field)
    dx, dy = dx * RISE, dy * RISE
    light = (dx * .58 + dy * .58 + .82) / np.sqrt(dx ** 2 + dy ** 2 + 1)            # from the north-west and a little from above
    shade = np.clip(light + .18, .5, 1.26)[..., None]
    picture = tint(field, scale)
    picture = np.where(shade > 1, picture + (255 - picture) * (shade - 1) * 1.5, picture * shade)
    Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).save(Path(__file__).with_name(name), quality=80, method=4)


def data(site):
    lessons, parts = main_lessons(site), main_parts(site)
    at = spread(spline(TRAIL), len(lessons))
    field, xs, ys, tops = country(lessons, [(x + LEFT, y + TOP) for x, y in at], W, H, 1, spread=1.08, rolling=46)
    crags = rock(field.shape, np.random.default_rng(SEED))
    field = field * (.5 + .85 * crags) + 95 * crags - 22
    edge = np.clip(np.minimum.reduce([xs, W - xs, ys, H - ys]) / 170, 0, 1)
    field = VALLEY + (field - VALLEY) * edge ** 1.5                                  # flat at the edge, where the plain colour goes on
    paint(field, DAY, "day.webp")
    paint(field, NIGHT, "night.webp")
    plain = {n: "#" + "".join(f"{round(v):02x}" for v in tint(np.array([float(VALLEY)]), s)[0]) for n, s in (("day", DAY), ("night", NIGHT))}
    picture = lambda up: "".join(f'<g class="{n}"><rect x="-2600" y="-2600" width="7000" height="6000" fill="{plain[n]}"/><image href="{up}{n}.webp" x="{-LEFT}" y="{-TOP}" width="{W}" height="{H}"/></g>' for n in ("day", "night"))  # noqa: E731
    place, line = {x.url: p for x, p in zip(lessons, at)}, path(at)
    heights = "".join(f'<path d="M{x - LEFT:.0f} {y - TOP - 5:.0f}l4.500 8h-9z"/><text x="{x - LEFT + 7:.0f}" y="{y - TOP + 4:.0f}">{m}</text>' for x, y, m in tops if m > 300)
    way = f'<path class="under" d="{line}"/><path class="trail" d="{line}"/>'
    art = (f'<svg class="art far" viewBox="0 0 1600 900" aria-hidden="true">{picture("_ui/design/")}<g class="heights">{heights}</g><g class="lands">{lands(parts, place, COLOURS)}</g><g class="regions">{names(parts, name_spots(parts, place, 1600, 25, 27))}</g>'
           f'{way}<path class="walked" pathLength="1" d="{line}"/>{dots(lessons, at)}{YOU}</svg>')
    return {"art": art, "stops": [stop(x, *p, 6) for x, p in zip(lessons, at)], "regions": rectangles(parts, place), "look": {"side": "left", "names": True, "flight": False, "reach": 110}, "colours": COLOURS,
            "strips": strips(site, lessons, at, picture, way),
            "words": {"title": "Ռելիեֆային ատլաս", "head": "Արահետ դեպի LLM-ներ", "whole": "Ամբողջ քարտեզը", "unit": "կանգառ", "note": "Ընտրեք մասը, և քարտեզը կմոտենա։ Որքան երկար են տեսադասերը, այնքան բարձր է բլուրը։"}}
