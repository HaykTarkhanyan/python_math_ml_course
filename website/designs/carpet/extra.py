"""A carpet with 17 motifs in a row, one per lesson: 85 lessons are 5 rows, and the next one starts a sixth on the loom. Python has the S-shaped dragon of the old Armenian carpets, Libraries a box,
Math the eight-pointed star, Machine Learning a tree, and the language models a bird that talks."""
from craft import links, main_lessons, stop

K, CELL, EDGE = 5.6, 13, 9                      # size of a knot, knots per motif with its gap, knots of the border
DRAGON = ["..aaaaaaa..", ".aabbbbbaa.", ".ab.....ba.", ".ab.c......", ".aabbb.....", "..aaabbaaa.", ".....bbbaa.", "......c.ba.", ".ab.....ba.", ".aabbbbbaa.", "..aaaaaaa.."]
BIRD = ["..aaaa.....", ".aabaaa....", "ccaaaaa..c.", "c..aaaa.aa.", "...aaaaaaa.", "...abbbbaa.", "...aabbbba.", "....aabbb..", ".....aaa...", "....c..c...", "...cc..cc.."]
WOOL = {"madder": "#8f1d22", "indigo": "#1d2f63", "apricot": "#e39a2d", "ivory": "#f2e8d2", "green": "#3d6650", "walnut": "#4a2a1e", "rose": "#cf6a5c"}
FIELDS = ("madder", "indigo")
SETS = [("ivory", "apricot", "green"), ("apricot", "ivory", "rose"), ("ivory", "rose", "apricot"), ("rose", "ivory", "apricot"), ("apricot", "green", "ivory")]
COLOURS = {"python": "#3d6650", "libraries": "#1d2f63", "math": "#8f1d22", "ml": "#b8571f", "llms": "#a8700f", "future": "#7a6a5c", "misc": "#7a6a5c"}


def knot(part, x, y, big):
    """The colour letter of a knot of a motif; x and y run from -5 to 5."""
    a, b = abs(x), abs(y)
    if part == "python":
        return DRAGON[y + 5][x + 5]
    if part == "llms":
        return BIRD[y + 5][x + 5]
    if part == "libraries":
        ring = a + b
        return {5: "a", 4: "b", 2: "c", 1: "a", 0: "b"}.get(ring, "a" if ring == 3 and big else "c" if a == b == 4 else ".")
    if part == "math":
        inside = lambda s: a + b <= s or max(a, b) <= s - 2  # noqa: E731
        return "c" if a + b <= 1 else "b" if inside(3) else "a" if inside(5) else "c" if (a, b) in ((5, 5), (5, 4), (4, 5)) and big else "."
    if y == 5:
        return "a" if a <= 2 else "."
    if a == 0:
        return "a"
    if any(b0 <= y + a <= b0 for b0 in (3, 0, -2)) and a <= (4 if y > -2 else 3):
        return "b"
    return "c" if (a, y) in ((5, -3), (5, -1), (4, -5)) and big else "."


def runs(cells):
    """Knots of one colour as one path, neighbours in a row joined."""
    out, cells = "", sorted(cells, key=lambda c: (c[1], c[0]))
    k = 0
    while k < len(cells):
        x, y = cells[k]
        n = 1
        while k + n < len(cells) and cells[k + n] == (x + n, y):
            n += 1
        out += f"M{x} {y}h{n}v1h-{n}z"
        k += n
    return out


def motif(x, i):
    groups, big = {"f": [(u, v) for u in range(CELL) for v in range(CELL)]}, x.seconds > 3 * 3600
    for v in range(-5, 6):
        for u in range(-5, 6):
            letter = knot(x.part["id"], u, v, big)
            if letter != ".":
                groups.setdefault(letter, []).append((u + 6, v + 6))
    colours = dict(zip("abc", SETS[i % len(SETS)]), f=FIELDS[(i % 17 + i // 17) % 2])
    return "".join(f'<path fill="{WOOL[colours[g]]}" d="{runs(cells)}"/>' for g, cells in groups.items())


def border(columns, rows):
    paint = {}
    for v in range(rows):
        for u in range(columns):
            d = min(u, v, columns - 1 - u, rows - 1 - v)
            if d >= EDGE:
                continue
            along = u if min(v, rows - 1 - v) == d else v
            wave = abs(along % 12 - 6)
            colour = "walnut" if d in (0, 8) else "ivory" if d in (1, 7) else "apricot" if wave == d - 1 or wave == d + 1 else "madder" if wave < d else "indigo"
            paint.setdefault("rose" if d == 4 and along % 12 == 0 else "ivory" if d == 4 and along % 12 == 6 else colour, []).append((u, v))
    return "".join(f'<path fill="{WOOL[c]}" d="{runs(cells)}"/>' for c, cells in paint.items())


def data(site):
    lessons = main_lessons(site)
    lines = -(-len(lessons) // 17)
    columns, rows = 17 * CELL + 2 * EDGE, lines * CELL + 2 * EDGE
    field, stops, motifs = "", [], {}
    for i, x in enumerate(lessons):
        u, v = EDGE + i % 17 * CELL, EDGE + i // 17 * CELL
        motifs[x.url] = motif(x, i)
        field += f'<g class="peak stop" data-url="{x.url}" transform="translate({u} {v})">{motifs[x.url]}<rect class="hold" width="{CELL}" height="{CELL}"/></g>'
        stops.append(stop(x, (u + CELL / 2) * K + 40, (v + CELL / 2) * K + 8, CELL * K / 2 - 6))
    for i in range(len(lessons), lines * 17):                                  # not woven yet: only the threads
        field += f'<rect x="{EDGE + i % 17 * CELL}" y="{EDGE + i // 17 * CELL}" width="{CELL}" height="{CELL}" fill="{WOOL["ivory"]}"/>'
    fringe = "".join(f'<path d="M{40 if side < 0 else 40 + columns * K:.1f} {8 + (v + .5) * K:.1f}q{side * 18} {(v % 3 - 1) * 2} {side * (32 + v * 7 % 6)} {(v % 5 - 2)}"/>' for side in (-1, 1) for v in range(rows))
    w, h = columns * K + 80, rows * K + 16
    svg = (f'<svg class="art" viewBox="0 0 {w:.0f} {h:.0f}" aria-hidden="true"><defs><pattern id="wool" width="1" height="1" patternUnits="userSpaceOnUse"><path d="M0 1L.5 .35L1 1" fill="none" stroke="#000" stroke-width=".16" opacity=".26"/></pattern></defs>'
           f'<g class="fringe">{fringe}</g><g transform="translate(40 8) scale({K})" shape-rendering="crispEdges">{border(columns, rows)}{field}<rect width="{columns}" height="{rows}" fill="url(#wool)" shape-rendering="auto" pointer-events="none"/></g>'
           f'<g class="you"><rect x="-{CELL * K / 2}" y="-{CELL * K / 2}" width="{CELL * K}" height="{CELL * K}"/></g></svg>')
    plain = {x.url: motif(x, i) for i, x in enumerate(site.lessons) if x.url not in motifs and x.part["id"] in ("python", "libraries", "math", "ml", "llms")}
    motifs |= plain

    def draw(x, i, n, current):
        size = min(1200 / n, 96)
        px = 600 - n * size / 2 + i * size
        inner = motifs.get(x.url) or f'<rect width="{CELL}" height="{CELL}" fill="#cbbba3"/>'
        return f'<g class="stop{" now" if current else ""}" data-url="{x.url}" transform="translate({px:.1f} {50 - size / 2:.1f}) scale({size / CELL:.3f})" shape-rendering="crispEdges">{inner}<rect class="hold" width="{CELL}" height="{CELL}"/></g>'

    return {"art": svg, "stops": stops, "strips": links(site, draw, 1200, 100), "colours": COLOURS, "words": {
        "title": "Գորգ", "head": "Գործեք ձեր գորգը", "unit": "նախշ",
        "note": "Ամեն նախշը մեկ դաս է՝ վիշապ, տուփ, աստղ, ծառ և խոսող թռչուն։ Երբ ավարտեք առաջին դասը, գորգը կգունաթափվի, և կսկսեք գործել ձերը։"}}
