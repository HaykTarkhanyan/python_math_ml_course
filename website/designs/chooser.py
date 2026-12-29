"""One standalone page that shows all designs side by side, from the screenshots in .playwright-mcp/d_<name>_<view>.jpeg.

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
    ("G", "trail", "Trail map", "Mountains and Metro in one: a hiking map of the course.",
     "A real topographic map with contour lines. Next to the trail stands one hill per lesson, as high as its videos are long, with the minutes written on it as on "
     "real maps. The trail behind you turns solid red. Every lesson page opens on its own piece of the map, with yellow signposts to the previous and the next lesson. "
     "The lake is called Data Lake.",
     "The two you liked, joined. Contour lines are also what your optimization lectures draw.", "The busiest picture of all; it needs a big screen to shine."),
    ("H", "sky", "Star chart", "Five constellations, each in the shape of its part.",
     "Python's 18 lessons are a snake with a tongue. Libraries are an open book, Math is the letter pi, and Machine Learning's 13 lessons are exactly a 4-5-4 neural "
     "network. Longer lessons are brighter stars, and finished ones turn gold. New LLM lessons add stars to the speech bubble.",
     "The shapes say what each part is about. Calm, and easy on the eyes at night.", "The least Armenian of the six, and the order inside the network is harder to follow."),
    ("J", "carpet", "Carpet", "An Armenian carpet that you weave lesson by lesson.",
     "17 motifs in a row, so today's 85 lessons are exactly five rows, and the next lesson starts a sixth one. Python is the S-shaped dragon of old Armenian carpets, "
     "Libraries a box, Math the eight-pointed star, Machine Learning a tree. The talking birds of the LLMs came out as ducks, which programmers will understand. "
     "After the first finished lesson the carpet goes pale, and the student weaves it back.",
     "Nobody else can have this site. Progress looks beautiful, and one wants to finish it.", "The knotted letters are playful in long titles; a normal font for lesson titles would fix that."),
    ("K", "cheese", "Cheese", "Your cheese joke, taken seriously.",
     "The course is a slab of cheese and every lesson is a hole, bigger when its videos are longer. A mouse sits in the hole where you stopped, and it moves its ears. "
     "Finished lessons are eaten through. Party flags mark the parts. On a lesson page the slice above the title shows where you are.",
     "Your humour. Students will send each other screenshots.", "Very yellow, and a serious visitor may take the course less seriously."),
    ("L", "city", "City", "Yerevan in pink tuff, under Ararat.",
     "Every lesson is a house, taller when its videos are longer, on three hills: Python and Libraries in front, Math in the middle, ML and LLM on top, with the TV "
     "tower. Finishing a lesson switches on the lights in its house. In the dark theme it is evening, and the lights glow.",
     "Closest to what works in Mountains, but warmer and with more to look at. The best dark theme.", "The houses are small on a phone."),
    ("M", "pomegranate", "Pomegranate", "One fruit, five chambers, a seed for every lesson.",
     "The chambers are the parts of the course. Seeds are pale at first and ripen to ruby as lessons get finished. Everything around the fruit is quiet and white.",
     "The simplest picture: one glance, one symbol. Fits on a phone as a whole.", "Seeds do not show the order, so the map helps less with finding the next lesson."),
    ("B", "metro", "Metro map", "From the first round, you said not bad.",
     "Parts are lines, lessons are stations, and lines meet where you need both.", "Order, and knowing where you are.", "More a diagram than a picture."),
    ("F", "mountains", "Mountains", "From the first round, you said not bad. No terrain on the photos any more.",
     "One peak per lesson, as high as its videos are long, with snow on the finished ones.", "A strong first impression.", "Beautiful at the top of the home page, but it has no idea of its own for the lesson pages."),
]
FIRST_ROUND = ("metro", "mountains")


def picture(name, view, width):
    image = Image.open(SHOTS / f"d_{name}_{view}.jpeg").convert("RGB")
    image = image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def section(letter, name, title, idea, text, good, risk):
    link = f"http://127.0.0.1:8792/{name}/index.html"
    return f"""
<details open id="{name}"><summary><h2>{letter}. {title}</h2></summary>
<p class="idea">{idea}</p>
<p><a class="open" href="{link}" target="_blank">Open {title} and click around</a></p>
<img src="{picture(name, 'home', 1120)}" alt="{title}: home page">
{"" if name in FIRST_ROUND else f'<p class="cap">After 24 finished lessons:</p><img src="{picture(name, "list", 1120)}" alt="{title}: home page with progress">'}
<div class="pair"><img src="{picture(name, 'lesson', 900)}" alt="{title}: a lesson"><img src="{picture(name, 'phone', 300)}" alt="{title}: home page on a phone"></div>
<p>{html.escape(text)}</p>
<ul><li><b>Best at:</b> {html.escape(good)}</li><li><b>Risk:</b> {html.escape(risk)}</li></ul>
</details>"""


def main():
    rows = "".join(f'<tr><td>{d[0]}</td><td><a href="#{d[1]}">{d[2]}</a></td><td>{html.escape(d[3])}</td><td>{html.escape(d[5])}</td></tr>' for d in DESIGNS)
    toc = "".join(f'<a href="#{d[1]}">{d[0]}. {d[2]}</a>' for d in DESIGNS)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Second round: designs for the course website</title>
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
<main id="top"><h1>Second round: designs for the course website</h1>
<p>Six new ones, then the two from the first round you did not mind. All hold the same 98 lessons with search, dark theme, progress, problems and videos. Hover over anything in the pictures on the working sites: every hole, star, house and motif is a lesson. Every picture grows when you add lessons.</p>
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
