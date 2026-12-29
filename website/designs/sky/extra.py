"""A star chart. Every part of the course is a constellation in its own shape, and a longer lesson is a brighter star."""
import math

from craft import dice, links, path, spline, spread, stop

W, H = 1400, 760
SNAKE = [(70, 640), (140, 545), (235, 585), (300, 668), (405, 655), (440, 555), (375, 470), (275, 420), (265, 325), (350, 268), (438, 300)]
BOOK = [(560, 96), (625, 78), (690, 106), (755, 78), (820, 96), (820, 246), (755, 228), (690, 260), (625, 228), (560, 246),
        (588, 134), (662, 146), (588, 184), (662, 196), (718, 146), (792, 134), (718, 196), (792, 184)]
BOOK_LINES = [(i, (i + 1) % 10) for i in range(10)] + [(2, 7), (10, 11), (12, 13), (14, 15), (16, 17)]
BUBBLE = [(1090, 540), (1290, 540), (1290, 652), (1175, 652), (1112, 712), (1090, 540)]
COLOURS = {"python": "#7fd1a6", "libraries": "#9db8ff", "math": "#ff9db0", "ml": "#ffb072", "llms": "#ffd873", "future": "#8fa0c8", "misc": "#8fa0c8"}
NAMES = {"python": ("Օձ", 205, 505), "libraries": ("Գիրք", 690, 296), "math": ("Պի", 815, 700), "ml": ("Նեյրոնային ցանց", 1190, 384), "llms": ("Խոսք", 1195, 604)}


def shapes(sizes):
    bar = spread(spline([(600, 420), (650, 372), (760, 378), (880, 372), (1000, 358)]), 11)
    left = spread(spline([(735, 377), (728, 460), (700, 560), (655, 650)]), 11)[1:]
    right = spread(spline([(888, 372), (880, 460), (884, 560), (912, 628), (965, 630)]), 11)[1:]
    pi = [*bar, *left, *right]
    nearest = lambda p: min(range(11), key=lambda i: math.dist(bar[i], p))  # noqa: E731
    pi_lines = [(i, i + 1) for i in range(10)] + [(nearest(left[0]), 11)] + [(i, i + 1) for i in range(11, 20)] + [(nearest(right[0]), 21)] + [(i, i + 1) for i in range(21, 30)]
    net, layers = [], []
    for column, count in enumerate((4, 5, 4)):
        layers.append(range(len(net), len(net) + count))
        net += [(1065 + column * 125, 225 + (row - (count - 1) / 2) * 62) for row in range(count)]
    net_lines = [(a, b) for one, two in zip(layers, layers[1:]) for a in one for b in two]
    snake = spread(spline(SNAKE), 18)
    # The only part that still grows: its stars go around the bubble, first the corners, then the space between them.
    talk = sizes["llms"]
    bubble = BUBBLE[:5] if talk == 5 else spread(BUBBLE, talk + 1)[:-1]
    return {"python": (snake, [(i, i + 1) for i in range(17)]), "libraries": (BOOK, BOOK_LINES), "math": (pi, pi_lines), "ml": (net, net_lines), "llms": (bubble, [(i, (i + 1) % talk) for i in range(talk)])}


def star(x, y, r):
    ray = r * 2.7
    spikes = f'<path class="ray" d="M{x - ray:.1f} {y:.1f}H{x + ray:.1f}M{x:.1f} {y - ray:.1f}V{y + ray:.1f}"/>' if r > 4.6 else ""
    return f'{spikes}<circle class="halo" cx="{x:.1f}" cy="{y:.1f}" r="{r * 2.2:.1f}"/><circle class="core" cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/>'


def data(site):
    rng, forms = dice(), shapes({p["id"]: len(p["lessons"]) for p in site.parts})
    longest = max(x.seconds for x in site.lessons)
    size = lambda x: 2.4 + 5.2 * (x.seconds / longest) ** .6  # noqa: E731
    dust = "".join(f'<circle cx="{rng.uniform(0, W):.0f}" cy="{rng.uniform(0, H):.0f}" r="{rng.choice((.6, .8, 1.1, 1.5))}"/>' for _ in range(230))
    way = "".join(f'<circle cx="{(t := rng.uniform(-100, 1500)):.0f}" cy="{760 - t * .52 + rng.gauss(0, 62):.0f}" r="{rng.choice((.5, .7, .9))}"/>' for _ in range(900))
    grid = "".join(f'<circle cx="700" cy="1750" r="{r}"/>' for r in range(1080, 1800, 120)) + "".join(
        f'<path d="M{700 + 1000 * math.sin(a):.0f} {1750 - 1000 * math.cos(a):.0f}L{700 + 1950 * math.sin(a):.0f} {1750 - 1950 * math.cos(a):.0f}"/>' for a in (k * .13 for k in range(-6, 7)))
    body = path(spline(SNAKE))
    art, stops, home = "", [], {}
    for part in site.parts:
        if part["id"] not in forms:
            continue
        points, lines = forms[part["id"]]
        assert len(points) == len(part["lessons"]), part["id"]
        art += f'<g class="figure" style="--c:{COLOURS[part["id"]]}">'
        if part["id"] == "python":
            art += f'<path class="body" d="{body}"/><path class="tongue" d="M452 303l22 5m0 0l9-6m-9 6l7 9"/>'
        art += "".join(f'<path class="link" pathLength="1" d="M{points[a][0]:.1f} {points[a][1]:.1f}L{points[b][0]:.1f} {points[b][1]:.1f}"/>' for a, b in lines)
        for x, p in zip(part["lessons"], points):
            art += f'<g class="peak stop" data-url="{x.url}">{star(*p, size(x))}</g>'
            stops.append(stop(x, *p, size(x) + 4))
        name, nx, ny = NAMES[part["id"]]
        art += f'<text class="name" x="{nx}" y="{ny}">{name}</text><text class="sub" x="{nx}" y="{ny + 20}">{part["short"]}</text></g>'
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        home[part["id"]] = (points, lines, (min(xs) - 40, min(ys) - 30, max(xs) - min(xs) + 80, max(ys) - min(ys) + 60))
    svg = (f'<svg class="art" viewBox="0 0 {W} {H}" aria-hidden="true"><g class="grid">{grid}</g><g class="way-milky">{way}</g><g class="dust">{dust}</g>{art}'
           f'<g class="you"><circle r="19"/><path d="M0-27v-9M0 27v9M-27 0h-9M27 0h9"/></g></svg>')

    def draw(x, i, n, current):
        cx, r = 60 + (1080 * i / (n - 1) if n > 1 else 540), size(x) * 1.25
        cy = 52 + 21 * math.sin(i * 1.9) + 9 * math.sin(i * .7)
        join = ""
        if i:
            px = 60 + 1080 * (i - 1) / (n - 1)
            join = f'<path class="link" d="M{px:.0f} {52 + 21 * math.sin((i - 1) * 1.9) + 9 * math.sin((i - 1) * .7):.0f}L{cx:.0f} {cy:.0f}"/>'
        return f'{join}<g class="stop{" now" if current else ""}" data-url="{x.url}">{star(cx, cy, r)}{f"<circle class=ring cx={cx:.0f} cy={cy:.0f} r=17 />" if current else ""}</g>'

    strips = links(site, draw, 1200, 104)
    return {"art": svg, "stops": stops, "strips": strips, "colours": COLOURS, "words": {
        "title": "Աստղային քարտեզ", "head": "Հինգ համաստեղություն", "unit": "աստղ",
        "note": "Ամեն աստղը մեկ դաս է, և որքան երկար են դրա տեսադասերը, այնքան պայծառ է այն։ Ավարտած դասերը ոսկեգույն են։"}}
