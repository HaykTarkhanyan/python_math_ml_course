"""The map: each part of the course is a line, each lesson a station at an equal distance along it.

Libraries and Math meet where Machine Learning starts, because one needs both of them there.
"""
import math

LINES = {
    "python": [(50, 96), (400, 96), (500, 196)],
    "libraries": [(500, 196), (580, 196), (660, 116), (850, 116), (930, 196), (930, 300)],
    "math": [(50, 470), (250, 470), (330, 390), (530, 390), (610, 470), (760, 470), (930, 300)],
    "ml": [(930, 300), (1100, 300), (1190, 390), (1190, 430)],
    "llms": [(1190, 430), (1190, 450), (1130, 510), (960, 510)],
    "future": [(960, 510), (700, 510)],
}
# Names of the districts along the Math line: first lesson, name, where the text goes.
DISTRICTS = [(0, "Գծային հանրահաշիվ", -8, 30), (6, "Մաթանալիզ", 18, 22), (9, "Օպտիմիզացիա", 0, -18), (17, "Հավանականություն", 18, -8),
             (21, "Վիճակագրություն", 0, 30), (28, "Ինֆորմացիայի տեսություն", 18, 20)]


def along(points, distance):
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        step = math.hypot(x1 - x0, y1 - y0)
        if distance <= step + 1e-6:
            return x0 + (x1 - x0) * distance / step, y0 + (y1 - y0) * distance / step
        distance -= step
    return points[-1]


def smooth(points, r=26):
    path = f"M{points[0][0]} {points[0][1]}"
    for a, b, c in zip(points, points[1:], points[2:]):
        before, after = math.dist(a, b), math.dist(b, c)
        ra, rc = min(r, before / 2), min(r, after / 2)
        p = (b[0] + (a[0] - b[0]) * ra / before, b[1] + (a[1] - b[1]) * ra / before)
        q = (b[0] + (c[0] - b[0]) * rc / after, b[1] + (c[1] - b[1]) * rc / after)
        path += f"L{p[0]:.1f} {p[1]:.1f}Q{b[0]} {b[1]} {q[0]:.1f} {q[1]:.1f}"
    return path + f"L{points[-1][0]} {points[-1][1]}"


def data(site):
    lines = []
    for part in site.parts:
        points = LINES.get(part["id"])
        if points is None:
            continue
        length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
        n, stations = len(part["lessons"]), []
        # The first and the last station keep off the ends, where the lines change.
        for i, x in enumerate(part["lessons"]):
            px, py = along(points, length * (i + (.5 if part["id"] in ("python", "math") else .9)) / (n + (.0 if part["id"] in ("python", "math") else .4)))
            stations.append({"lesson": x, "x": round(px, 1), "y": round(py, 1)})
        lines.append({"part": part, "path": smooth(points), "stations": stations})
    math_line = next(line for line in lines if line["part"]["id"] == "math")
    districts = [{"name": name, "x": math_line["stations"][i]["x"] + dx, "y": math_line["stations"][i]["y"] + dy} for i, name, dx, dy in DISTRICTS]
    return {"lines": lines, "districts": districts, "changes": [(500, 196), (930, 300), (1190, 430)]}
