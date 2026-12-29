"""Compares every built page with the page the live (Quarto) site serves: words, section ids, links, problems, pictures.

    ./ma/.venv/Scripts/python.exe website/tools/compare_with_live.py [--address URL]

~40 s, only reads. Writes logs/website_compare.json. Meant for the move away from Quarto: once the live site is
this one, it compares the site with itself.
"""
import argparse
import collections
import hashlib
import json
import logging
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, unquote

import lxml.html
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "website/_site"
(ROOT / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / "logs/website_compare.log", encoding="utf-8")])
log = logging.getLogger("compare")

JUNK = ("script", "style", "annotation", "math", "button", "svg", "nav")


def words(node):
    node = lxml.html.fromstring(lxml.html.tostring(node, encoding="unicode"))
    for bad in node.xpath("|".join(f".//{t}" for t in JUNK) + "|.//span[contains(@class,'math')]|.//span[contains(@class,'katex')]"
                          "|.//*[contains(@class,'plot') or contains(@class,'plotly')]|.//*[contains(@class,'widget-subarea')]"):
        if bad.getparent() is None:                       # already gone together with its parent
            continue
        if bad.tail:
            bad.clear(keep_tail=True)
        else:
            bad.getparent().remove(bad)
    text = " ".join(node.itertext())
    return collections.Counter(re.findall(r"[^\W_]+", re.sub("[🧀🎁]", " ", text).lower()))


def facts(tree, content):
    links = {unquote(a.get("href")).split("#")[0].rstrip("/") for a in content.xpath(".//a[@href]") if a.get("href").startswith("http")}
    return {
        "words": words(content),
        "ids": {unquote(i) for i in content.xpath(".//section/@id|.//*[self::h1 or self::h2 or self::h3 or self::h4 or self::h5 or self::h6 or self::details or self::aside]/@id")},
        "links": {x for x in links if "flagcounter" not in x},
        "problems": len(content.xpath(".//section[@data-level]|.//*[self::h1 or self::h2 or self::h3 or self::h4][@data-difficulty]")),
        "pictures": len([i for i in content.xpath(".//img/@src") if not re.search("flagcounter|ytimg|colab-badge", i)]),
        "order": [i for i in content.xpath(".//section/@id|.//*[self::h1 or self::h2 or self::h3 or self::h4 or self::h5 or self::h6 or self::details or self::aside]/@id")],
        "tex": [re.sub(r"\s+", "", re.sub(r"^\\[(\[]|\\[)\]]$", "", t.strip())) for t in
                [x.text_content() for x in content.xpath(".//annotation[@encoding='application/x-tex']|.//span[contains(@class,'math inline') or contains(@class,'math display')]")]],
        "formulas": len(content.xpath(".//span[contains(@class,'math inline') or contains(@class,'math display')]|.//span[@class='math' or @class='math-block']")),
    }


def fetch(address, url):
    """A page of the live site, kept for a day so that a second comparison takes seconds."""
    kept = ROOT / "website/.cache/live" / hashlib.sha1(address.encode()).hexdigest()[:8] / url.replace("/", "__")
    if not kept.exists() or time.time() - kept.stat().st_mtime > 86400:
        with urllib.request.urlopen(address + quote(url), timeout=30) as answer:
            page = answer.read()
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_bytes(page)
    return kept


def compare(kept, url):
    old_tree = lxml.html.fromstring(kept.read_text(encoding="utf-8"))
    new_tree = lxml.html.fromstring((OUT / url).read_text(encoding="utf-8"))
    old = facts(old_tree, old_tree.get_element_by_id("quarto-document-content"))
    new_page = new_tree.xpath("//body")[0]
    for extra in new_page.xpath("./footer|./header|.//nav|.//details[@class='toc-small']|./dialog"):
        extra.getparent().remove(extra)
    new = facts(new_tree, new_page)
    lost = old["words"] - new["words"]
    return {"page": url, "words": sum(old["words"].values()), "lost": sum(lost.values()), "lost_words": lost.most_common(14),
            "tex": [a for a, b in zip(old["tex"], new["tex"]) if a != b][:3] if len(old["tex"]) == len(new["tex"]) else ["other number"],
            "moved": [i for i in dict.fromkeys(map(unquote, old["order"])) if i in new["ids"]] != [i for i in dict.fromkeys(map(unquote, new["order"])) if i in old["ids"]],
            "ids": sorted(old["ids"] - new["ids"])[:12], "links": sorted(old["links"] - new["links"]),
            **{k: [old[k], new[k]] for k in ("problems", "pictures", "formulas")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--address", default="https://hayktarkhanyan.github.io/python_math_ml_course/")
    address = parser.parse_args().address
    sys.stdout.reconfigure(encoding="utf-8")
    start = time.time()
    config = yaml.safe_load((ROOT / "_quarto.yml").read_text(encoding="utf-8"))
    urls = [str(Path(c["file"]).with_suffix(".html").as_posix()) for p in config["book"]["chapters"] if isinstance(p, dict) for c in p["chapters"]]
    with ThreadPoolExecutor(8) as pool:
        pages = list(pool.map(lambda u: fetch(address, u), urls))
    log.info(f"{len(pages)} live pages read, {time.time() - start:.0f} s")
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(compare, pages, urls))
    (ROOT / "logs/website_compare.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        differs = [k for k in ("problems", "formulas") if r[k][0] != r[k][1]]
        if r["tex"] or r["moved"]:
            log.info(f"{r['page']}: FORMULAS {r['tex']} ORDER CHANGED {r['moved']}")
        if r["lost"] or r["ids"] or r["links"] or differs or r["pictures"][0] > r["pictures"][1] + 1:
            log.info(f"{r['page']}: lost {r['lost']}/{r['words']} {r['lost_words'][:9]} ids {r['ids'][:4]} links {r['links'][:3]} "
                     + " ".join(f"{k} {r[k]}" for k in ("problems", "pictures", "formulas")))
    total = sum(r["words"] for r in rows)
    log.info(f"{len(rows)} pages, {total} words on the live site, {sum(r['lost'] for r in rows)} not on the new one; "
             f"{sum(len(r['links']) for r in rows)} links missing; problems {sum(r['problems'][0] for r in rows)} -> {sum(r['problems'][1] for r in rows)}; "
             f"formulas {sum(r['formulas'][0] for r in rows)} -> {sum(r['formulas'][1] for r in rows)}; {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
