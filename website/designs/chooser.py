"""One standalone page that shows all designs side by side, from the screenshots in .playwright-mcp/ (d_<name>_<view>.jpeg, k_<name>.jpeg for the dark theme).

    ./ma/.venv/Scripts/python.exe website/designs/chooser.py        # writes website/_designs/designs.html, ~5 s
"""
import base64
import html
import io
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SHOTS = ROOT / ".playwright-mcp"
OUT = ROOT / "website/_designs/designs.html"

DESIGNS = [
    ("T1", "trail_atlas", "Atlas", "The whole first screen is the map, and its legend is the menu.",
     "Click a part in the legend and the map flies there and writes the lesson names next to the stops. Click again, press Esc or use the yellow button, and you see the whole country again. "
     "The dark theme has its own night map.",
     "Overview: all five parts at once, any of them one click away.", "On a phone the map comes after the legend, and in Mathematics not every name fits."),
    ("T2", "trail_relief", "Relief", "The same country in 3D, like the wall map in a geography classroom.",
     "Real shading: the hills are lit from the north-west, with ridges and gullies, green valleys and white tops. The dark theme is the same landscape by moonlight.",
     "The most beautiful picture of a landscape, day and night.", "Mostly a picture: to find a lesson you use the list below it."),
    ("T3", "trail_ridges", "Ridges", "The country from the side, drawn only with lines.",
     "The trail runs over the hills and disappears behind them. Every finished lesson gets a red flag, and yellow signs name the parts.",
     "The most modern look, and the strongest dark theme.", "Stops behind a high hill are hidden, for example some of the first Python lessons."),
    ("T4", "trail_long", "Long trail", "The page is the map: you scroll along the trail, past every lesson.",
     "There is no separate list any more. Names, lengths and ticks stand on the trail, photos of Armenia beside it, and each part begins with a sign. The part you have walked is a solid red line, "
     "and the button 'Դեպի իմ կանգառը' brings you to your stop. After the last LLM lesson the trail goes on into the fog, to the topics that may come later.",
     "Order and progress, and the best one on a phone.", "A long page, so for a far lesson you use the menu or the search."),
    ("P1", "nur_list", "Fruit and list", "The fruit stays on the screen while you scroll the lessons.",
     "Point at a lesson and its seed lights up. Tick it, and a seed flies from the list into the fruit and turns ruby. The name of the part you are reading lights up as well.",
     "Use: picture and list work together. Ticking a lesson feels good.", "The quietest home page of the eight."),
    ("P2", "nur_branch", "Branch", "Five fruits on one branch, one for each part.",
     "A fruit is as big as the hours of its part, so Mathematics is the biggest. The twelve topics that may come later are still blossoms. The fruits swing a little.",
     "Says at once that the course has five parts, and how big they are.", "On a phone you have to swipe along the branch."),
    ("P3", "nur_miniature", "Miniature", "A page from an old Armenian manuscript.",
     "Lapis blue, vermilion and gold. The seeds stand on a spiral, like in a sunflower: lesson 1 is in the middle and the newest one at the rim, so the ripe part grows outwards and new lessons get their place at the edge. "
     "The colour inside a seed says which part it belongs to.",
     "The most Armenian one, and it shows the order, which the first pomegranate did not.", "Ornate: it sets a festive tone for the whole site."),
    ("P4", "nur_plate", "Botanical plate", "An engraving from an old botany book.",
     "The lesson numbers are written in the seeds, and the parts are captions a to e with thin lines. Finished lessons get coloured in, as if by hand. The Latin name under it, Punica granatum discens, is a joke: the learning pomegranate.",
     "You can find a lesson by its number right in the picture.", "On a phone only a part of the plate is visible at a time."),
    ("T0", "trail", "Trail map, the first version", "For comparison: the one you liked.", "", "", ""),
    ("P0", "pomegranate", "Pomegranate, the first version", "For comparison: the one you liked.", "", "", ""),
]
FIRST = ("trail", "pomegranate")
EXTRA = {"trail_atlas": ("a_math", "After a click on Mathematics:")}


def picture(name, view, width):
    file = {"dark": f"k_{name}", "open": EXTRA.get(name, ("",))[0]}.get(view, f"d_{name}_{view}")
    image = Image.open(SHOTS / f"{file}.jpeg").convert("RGB")
    image = image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def section(letter, name, title, idea, text, good, risk):
    link = f"http://127.0.0.1:8792/{name}/index.html"
    show = lambda view, width, what: f'<img src="{picture(name, view, width)}" alt="{title}: {what}">'  # noqa: E731
    more = "" if name in FIRST else f"""<p>{html.escape(text)}</p>
<ul><li><b>Best at:</b> {html.escape(good)}</li><li><b>Risk:</b> {html.escape(risk)}</li></ul>"""
    opened = f'<p class="cap">{EXTRA[name][1]}</p>{show("open", 1120, "one part opened")}' if name in EXTRA else ""
    rest = "" if name in FIRST else f"""{opened}<p class="cap">In the dark:</p>{show("dark", 1120, "dark theme")}
<p class="cap">A lesson, and the home page on a phone:</p><div class="pair">{show("lesson", 900, "a lesson")}{show("phone", 300, "home page on a phone")}</div>"""
    return f"""
<details open id="{name}"><summary><h2>{letter}. {title}</h2></summary>
<p class="idea">{idea}</p>{more}
<p><a class="open" href="{link}" target="_blank">Open {title} and click around</a></p>
<p class="cap">After 24 finished lessons:</p>{show("list", 1120, "home page with progress")}{rest}
</details>"""


def main():
    rows = "".join(f'<tr><td>{d[0]}</td><td><a href="#{d[1]}">{d[2]}</a></td><td>{html.escape(d[3])}</td><td>{html.escape(d[5])}</td></tr>' for d in DESIGNS if d[1] not in FIRST)
    toc = "".join(f'<a href="#{d[1]}">{d[0]}. {d[2]}</a>' for d in DESIGNS)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Third round: four trails, four pomegranates</title>
<style>
body {{ margin: 0; font: 17px/1.6 system-ui, sans-serif; color: #1b2430; background: #fff; }}
nav {{ position: fixed; top: 0; left: 0; bottom: 0; width: 13.5rem; padding: 1.6rem 1.2rem; box-sizing: border-box; background: #f2f4f6; overflow-y: auto; }}
nav a {{ display: block; padding: .35rem .6rem; color: #41505f; text-decoration: none; border-left: 3px solid transparent; }} nav a.on {{ color: #1b2430; font-weight: 600; border-color: #d90012; }}
main {{ max-width: 71rem; margin-left: 13.5rem; padding: 1.6rem 2.4rem 5rem; }}
h1 {{ font-size: 2rem; margin: 0 0 .4rem; }} h2 {{ display: inline; font-size: 1.55rem; }} summary {{ cursor: pointer; padding: 1rem 0 .3rem; }} details {{ border-top: 1px solid #dbe0e6; margin-top: 1.6rem; scroll-margin-top: .5rem; }}
.idea {{ font-size: 1.15rem; margin: .3rem 0 .8rem; }} img {{ display: block; max-width: 100%; height: auto; border: 1px solid #cfd6de; }} .cap {{ margin: 1rem 0 .3rem; color: #56626f; }} .pair {{ display: grid; grid-template-columns: 900fr 270fr; gap: 1rem; align-items: start; margin-top: 1rem; }}
.open {{ display: inline-block; padding: .5rem 1rem; background: #1b2430; color: #fff; border-radius: 5px; text-decoration: none; }}
table {{ border-collapse: collapse; width: 100%; table-layout: fixed; }} td, th {{ padding: .5rem .7rem .5rem 0; border-bottom: 1px solid #dbe0e6; text-align: left; vertical-align: top; }} col.a {{ width: 2rem; }} col.b {{ width: 10rem; }}
@media (max-width: 60rem) {{ nav {{ position: static; width: auto; }} main {{ margin: 0; padding: 1rem; }} .pair {{ grid-template-columns: 1fr; }} }}
</style></head><body>
<nav><a href="#top">All of them</a>{toc}</nav>
<main id="top"><h1>Third round: four trails, four pomegranates</h1>
<p>Different versions of the two you liked. Each one is a working site with all 98 lessons, search, dark theme, progress, problems and videos. Every picture is computed from the lessons, so it grows when you add some. The two first versions are at the end for comparison.</p>
<table><colgroup><col class="a"><col class="b"><col><col></colgroup><tr><th></th><th>Design</th><th>Idea</th><th>Best at</th></tr>{rows}</table>
{"".join(section(*d) for d in DESIGNS)}
</main>
<script>
const links = [...document.querySelectorAll("nav a")], places = links.map((a) => document.querySelector(a.hash));
const mark = () => {{ let k = 0; places.forEach((p, i) => {{ if (p.getBoundingClientRect().top < 140) k = i; }}); links.forEach((a, i) => a.classList.toggle("on", i === k)); }};
addEventListener("scroll", mark, {{ passive: true }}); mark();
</script></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
