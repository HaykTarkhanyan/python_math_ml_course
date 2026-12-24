"""Check every reference in the .bib files against the DOI registry, and that every page cites what it lists.

    python -I medical_ai/tools/check_refs.py [--site FOLDER] [02 P3 ...]        # ~0.3 s per new reference, 6 at a time; answers are cached

For each entry with a DOI (arXiv papers use 10.48550/arXiv.<id>) it asks doi.org for the registered record and compares title,
year and every author named in the entry. Entries without a DOI need a url, which must answer. Also reports [@keys] that have no entry and
entries that are never cited. The cache is medical_ai/tools/refs_cache.json (committed, so a rerun takes a second).
"""
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

def take_site(args):
    """Remove "--site FOLDER" from the arguments and return the folder (default: medical_ai)."""
    if "--site" in args:
        i = args.index("--site")
        folder = Path(args[i + 1]).resolve()
        del args[i:i + 2]
        if not (folder / "src").is_dir():
            sys.exit(f"--site {folder}: there is no src folder in it")
        return folder
    return Path(__file__).resolve().parents[1]


ARGS = sys.argv[1:]
ROOT = take_site(ARGS)
CACHE = Path(__file__).resolve().parent / "refs_cache.json"
AGENT = {"User-Agent": "reference-checker/1.0"}


def entries(path):
    """Minimal BibTeX reader: @type{key, field = {value}, ...} with balanced braces."""
    text, out = path.read_text(encoding="utf-8"), []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        depth, i = 1, m.end()
        while depth and i < len(text):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        body, fields = text[m.end():i - 1], {}
        for f in re.finditer(r"(\w+)\s*=\s*", body):
            j = f.end()
            if j < len(body) and body[j] == "{":
                d, k = 1, j + 1
                while d and k < len(body):
                    d += {"{": 1, "}": -1}.get(body[k], 0)
                    k += 1
                fields.setdefault(f.group(1).lower(), body[j + 1:k - 1])
            else:
                fields.setdefault(f.group(1).lower(), re.split(r"[,\n]", body[j:])[0].strip().strip('"'))
        out.append((m.group(2), fields))
    return out


def plain(s):
    s = re.sub(r"<[^>]+>|\\[a-zA-Z]+|\\.|[{}'\u2019\u02bc`]", "", s or "")  # M{\"o}ller -> Moller, O'Neill -> ONeill
    s = unicodedata.normalize("NFKD", s.replace("ß", "ss")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def fetch(url, accept):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={**AGENT, "Accept": accept}), timeout=25) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(4 * (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def look_up(fields):
    if "doi" in fields:
        doi = fields["doi"].replace("\\_", "_").strip()
        try:
            d = json.loads(fetch("https://doi.org/" + urllib.parse.quote(doi, safe="/:;()."), "application/vnd.citationstyles.csl+json"))
        except urllib.error.HTTPError as e:
            return {"error": f"doi.org answers {e.code} for {doi}"}
        year = ((d.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        authors = [[a.get("family") or a.get("literal") or a.get("name") or "", a.get("given") or ""] for a in d.get("author") or []]
        title = d.get("title")
        return {"title": title[0] if isinstance(title, list) else title, "year": year, "people": authors[:120]}
    if "url" in fields:
        try:
            fetch(fields["url"], "*/*")
            return {"url_ok": True}
        except urllib.error.HTTPError as e:
            return {"url_ok": e.code in (401, 403, 405, 406, 418, 429), "error": f"{fields['url']} answers {e.code}"}
    return {"error": "no doi and no url"}


def compare(fields, rec):
    if "title" not in rec:
        return [] if rec.get("url_ok") else [rec["error"]]
    bad = []
    a, b = plain(fields.get("title")), plain(rec["title"])
    if not (SequenceMatcher(None, a, b).ratio() > 0.85 or (b and (a.startswith(b) or b.startswith(a)))):
        bad.append(f"title differs: registered as \"{rec['title']}\"")
    if rec["year"] and fields.get("year") and abs(int(rec["year"]) - int(re.sub(r"\D", "", fields["year"])[:4])) > 1:
        bad.append(f"year {fields['year']}, registered {rec['year']}")
    # Every author named in the .bib must be in the registered list, with the same initial. "and others" is fine.
    def fold(name):  # Rueckert = Rückert, "Wells III" = Wells
        return re.sub(r" (jr|sr|ii|iii|iv)$", "", re.sub(r"([aou])e", r"\1", plain(name)))
    people = [(fold(f), plain(g)) for f, g in rec["people"] if plain(f)]
    named = [a.strip() for a in re.split(r"\s+and\s+", re.sub(r"\s+", " ", fields.get("author", ""))) if a.strip() and a.strip() != "others" and not a.strip().startswith("{")]
    if len(people) == 1 and len(named) > 1:  # some publishers register only one author (old JAMA papers): that one must be named in the entry
        if not any(people[0][0].split()[-1] in fold(who) for who in named):
            bad.append(f"the only registered author, {people[0][0]}, is not in the entry")
        return bad
    for who in named if people else []:
        family, given = (fold(who.split(",", 1)[0]), plain(who.split(",", 1)[1])) if "," in who else (fold(who).split()[-1], " ".join(plain(who).split()[:-1]))
        same = [g for f, g in people if family in (f, f.split()[-1], f"{f} {g}", f"{g} {f}") or f in family.split() or f.endswith(" " + family) or family.endswith(" " + f)]
        if not same:
            bad.append(f"author '{who}' is not among the registered authors ({', '.join(f for f, _ in people[:6])}{', ...' if len(people) > 6 else ''})")
        elif given and any(same) and not any(g[:1] == given[:1] for g in same if g):
            bad.append(f"author '{who}': registered first name {', '.join(sorted(set(g for g in same if g)))}")
    return bad


def main():
    wanted, start = ARGS, time.time()
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    bibs = [b for b in sorted((ROOT / "src").glob("*/*.bib")) if not wanted or any(b.stem.startswith(w) for w in wanted)]
    jobs, problems, total = {}, 0, 0
    for bib in bibs:
        for _, f in entries(bib):
            k = f.get("doi", f.get("url", "")).lower()
            if k and (k not in cache or ("title" in cache[k] and "people" not in cache[k])):  # old answers without all authors are asked again
                jobs[k] = f
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {k: pool.submit(look_up, f) for k, f in jobs.items()}
        for k, job in futures.items():
            try:
                rec = job.result()
            except Exception as e:  # reported below as a problem of this entry, never passed over
                rec = {"error": f"lookup failed: {type(e).__name__}: {e}"}
            if "error" not in rec or rec.get("url_ok"):
                cache[k] = rec
            else:
                cache.pop(k, None)  # an old answer without all authors must not hide the failed lookup
                jobs[k]["_error"] = rec
    for bib in bibs:
        md = bib.with_suffix(".md").read_text(encoding="utf-8")
        cited = set(re.findall(r"(?<![\w.])-?@([A-Za-z][\w:-]*[A-Za-z0-9])", md))
        listed = entries(bib)
        keys = [k for k, _ in listed]
        bad = [f"@{k} is cited but not in the .bib" for k in sorted(cited - set(keys)) if re.search(r"\d{4}", k)]
        bad += [f"{k} is listed but never cited" for k in keys if k not in cited]
        for k, f in listed:
            total += 1
            rec = cache.get(f.get("doi", f.get("url", "")).lower()) or f.get("_error") or next((j["_error"] for q, j in jobs.items() if q == f.get("doi", f.get("url", "")).lower() and "_error" in j), {"error": "not looked up"})
            bad += [f"{k}: {b}" for b in compare(f, rec)]
        problems += len(bad)
        print(("FAIL " if bad else "ok   ") + f"{bib.stem}: {len(listed)} references")
        for b in bad:
            print("       " + b)
    CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    print(f"{total} references in {len(bibs)} files, {problems} problems, {time.time() - start:.0f} s")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
