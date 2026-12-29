"""The long branch: it grows down the page, and every fruit hangs beside its own lessons. No other list is needed, on a phone neither."""
import math

import numpy as np
from branch import COLOURS, blossom, fruit, leaves, size, strips
from craft import SEED

LINE = [((50, 0), (50, 14), (57, 14), (57, 32)), ((57, 32), (57, 52), (43, 48), (43, 70)), ((43, 70), (43, 88), (50, 86), (50, 100))]


def along(t):
    """Where the branch is at a share t of its section, in percent, and which way it runs."""
    a, b, c, d = LINE[min(int(t * 3), 2)]
    u = t * 3 - min(int(t * 3), 2)
    return tuple((1 - u) ** 3 * a[i] + 3 * (1 - u) ** 2 * u * b[i] + 3 * (1 - u) * u * u * c[i] + u ** 3 * d[i] for i in (0, 1))


def data(site):
    rng, pictures, sprigs = np.random.default_rng(SEED), {}, {}
    for part in [{"id": "intro", "lessons": []}, *site.parts]:
        n = len(part["lessons"])
        sprigs[part["id"]] = [(*(round(v, 2) for v in along((k + .5) / (5 + n // 2))), round(math.degrees((1 if k % 2 else -1) * rng.uniform(.5, 1.0) + (0 if k % 2 else math.pi)) + 25 * (1 if k % 2 else -1)), round(rng.uniform(.75, 1.15), 2)) for k in range(5 + n // 2)]
        if part["id"] in ("misc", "intro"):
            continue
        if part.get("planned"):
            marks = "".join(blossom(x, 95 + (i % 4) * 66 + 14 * math.sin(i * 2.3), 88 + (i // 4) * 62 + 12 * math.cos(i * 1.9), i, 13) for i, x in enumerate(part["lessons"]))
            twigs = "".join(f"M190 10Q{190 + (i % 4 - 1.5) * 40:.0f} 60 {95 + (i % 4) * 66 + 14 * math.sin(i * 2.3):.0f} {88 + (i // 4) * 62 + 12 * math.cos(i * 1.9):.0f}" for i in range(n))
            pictures[part["id"]] = f'<svg class="art" style="--w:380" viewBox="0 0 380 {90 + math.ceil(n / 4) * 62 + 20}" aria-hidden="true"><path class="stem thin" d="{twigs}"/><path class="stem twig-right" d="M190 12Q300 4 400 8L900 8"/><path class="stem twig-left" d="M190 12Q80 4-20 8L-520 8"/>{marks}</svg>'
            continue
        r = size(part) * 1.28
        w, h = 2 * r + 60, 2.42 * r + 62
        svg, _ = fruit(part, round(w / 2, 1), round(r + 58, 1), r, rng)
        reach = 700
        pictures[part["id"]] = (f'<svg class="art" style="--w:{w:.0f}" viewBox="0 0 {w:.0f} {h:.0f}" aria-hidden="true"><path class="stem" d="M{w / 2:.0f} {60}Q{w / 2:.0f} 30 {w / 2:.0f} 22"/>'
                                f'<path class="stem twig-right" d="M{w / 2:.0f} 24Q{w / 2 + 40:.0f} 4 {w / 2 + 120:.0f} 8L{w / 2 + reach} 8"/><path class="stem twig-left" d="M{w / 2:.0f} 24Q{w / 2 - 40:.0f} 4 {w / 2 - 120:.0f} 8L{w / 2 - reach} 8"/>'
                                f'{leaves([(w / 2, 22, .42, 74, 13, ""), (w / 2, 22, math.pi - .42, 74, 13, "young"), (w / 2 + 6, 20, -.5, 46, 9, "young"), (w / 2 - 6, 20, math.pi + .5, 46, 9, "")])}{svg}</svg>')
    line = "M50 0" + "".join("C" + " ".join(f"{x} {y}" for x, y in piece[1:]) for piece in LINE)
    one = leaves([(0, 0, 0, 62, 11, "")])
    return {"art": "", "stops": [], "pictures": pictures, "sprigs": sprigs, "line": line, "leaf": one, "strips": strips(site), "colours": COLOURS, "words": {
        "title": "Երկար ճյուղ", "head": "Հինգ նուռ մեկ ճյուղի վրա", "unit": "հատիկ", "note": "Ամեն նուռը դասընթացի մի մաս է, ամեն հատիկը՝ մեկ դաս։ Նշեք դասն ավարտված, և հատիկը կհասունանա։"}}
