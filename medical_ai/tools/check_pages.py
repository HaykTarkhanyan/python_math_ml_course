"""Check the built pages in a real (headless) browser.

    python medical_ai/tools/check_pages.py [--site FOLDER] [--shots FOLDER] [02 P3 ...]        # ~2 s per page plus ~5 s to start

Uses the system Python (the ma environment has no Playwright) and the newest headless
Chromium found on this machine. For every page:
no external loads, no dashes or curly quotes, no dead internal links, no console errors, every demo draws something, every
control changes the picture without an error, no text sticking out of or overlapping in an SVG, no sideways scrolling at
390 and 1400 px. --shots saves one picture per demo and one of the page top, to look at by eye.
"""
import asyncio
import ctypes
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import psutil
from playwright.async_api import async_playwright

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
if sys.platform == "win32":  # low priority, inherited by pandoc and the browser: other work on this PC goes first
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
ROOT = take_site(ARGS)
LEFTOVERS = Path(tempfile.gettempdir()) / "medical_ai_check_profiles.txt"
BAD = re.compile("[\u2013\u2014\u2018\u2019\u201c\u201d]|&[mn]dash;|&[lr][sd]quo;")

SVG_PROBLEMS = """() => {
  const bad = [];
  for (const svg of document.querySelectorAll('main svg')) {
    const box = svg.getBoundingClientRect();
    if (!box.width) continue;
    const where = (svg.closest('.demo') || svg.closest('details.sec') || {}).id || '?';
    const t = Array.from(svg.querySelectorAll('text')).filter(e => e.textContent.trim()).map(e => [e.textContent, e.getBoundingClientRect()]);
    for (const [s, r] of t) if (r.left < box.left - 2 || r.right > box.right + 2 || r.top < box.top - 2 || r.bottom > box.bottom + 2) bad.push(`#${where}: text "${s}" sticks out of the drawing`);
    for (let i = 0; i < t.length; i++) for (let j = i + 1; j < t.length; j++) {
      const a = t[i][1], b = t[j][1], w = Math.min(a.right, b.right) - Math.max(a.left, b.left), hh = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (w > 3 && hh > 5) bad.push(`#${where}: texts "${t[i][0]}" and "${t[j][0]}" overlap`);
    }
  }
  return Array.from(new Set(bad)).slice(0, 25);
}"""

# Moves every control of a demo to a few positions; reports controls that change nothing and problems at each position.
EXERCISE = """async (id) => {
  const root = document.getElementById(id), out = root.querySelector('.out') || root, bad = [];
  const snap = () => out.innerHTML + Array.from(out.querySelectorAll('canvas')).map(c => c.toDataURL().length + c.toDataURL().slice(-400, -300)).join();
  if (!out.querySelector('svg, canvas, table, p')) bad.push(`#${id}: draws nothing`);
  for (const el of root.querySelectorAll('.controls input, .controls select, .controls button')) {
    const name = el.getAttribute('aria-label') || el.textContent || (el.parentElement && el.parentElement.textContent), before = snap();
    let changed = false;
    if (el.type === 'range') {
      const start = el.value;
      for (const f of [0, 0.35, 0.7, 1]) { el.value = +el.min + f * (el.max - el.min); el.dispatchEvent(new Event('input')); changed = changed || snap() !== before; if (/NaN|undefined|Infinity/.test(out.textContent)) bad.push(`#${id}: "${name}" at ${el.value} prints NaN, undefined or Infinity`); }
      el.value = start; el.dispatchEvent(new Event('input'));
    } else if (el.tagName === 'SELECT') {
      const start = el.value;
      for (const o of el.options) { el.value = o.value; el.dispatchEvent(new Event('change')); changed = changed || snap() !== before; if (/NaN|undefined|Infinity/.test(out.textContent)) bad.push(`#${id}: "${name}" = ${o.value} prints NaN, undefined or Infinity`); }
      el.value = start; el.dispatchEvent(new Event('change'));
    } else { el.click(); changed = snap() !== before; if (el.type === 'checkbox') el.click(); }
    if (!changed) bad.push(`#${id}: control "${name.trim()}" changes nothing`);
  }
  return bad;
}"""


async def check(browser, page_file, shots):
    raw = page_file.read_text(encoding="utf-8")
    bad = [f"dash or curly quote: ...{raw[max(0, m.start() - 30):m.end() + 20]!r}" for m in list(BAD.finditer(raw))[:5]]
    bad += [f"external load: {m.group(0)[:90]}" for m in re.finditer(r"<(?!a\b)[a-z][^>]*\b(?:src|href|data)\s*=\s*[\"'](?:https?:)?//[^>]*>", raw)]
    ids = set(re.findall(r'\bid="([^"]+)"', raw))
    bad += [f"dead link to #{t}" for t in set(re.findall(r'href="#([^"]+)"', raw)) - ids]
    for link in set(re.findall(r'href="((?!https?:|#|mailto:|data:)[^"#]+)', raw)):
        if not (page_file.parent / link).exists():
            bad.append(f"link to a page that does not exist: {link}")
    if page_file.stat().st_size > 10e6:
        bad.append("page is over 10 MB")

    page = await browser.new_page(viewport={"width": 1400, "height": 900})
    page.on("console", lambda m: bad.append(f"console {m.type}: {m.text[:200]}") if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: bad.append(f"script error: {str(e)[:200]}"))
    await page.goto(page_file.as_uri())
    demos = await page.eval_on_selector_all(".demo", "els => els.map(e => e.id)")
    bad += await page.evaluate(SVG_PROBLEMS)
    if shots:
        await page.screenshot(path=shots / f"{page_file.stem}__top.png")
        for name in demos:
            await page.locator(f"#{name}").screenshot(path=shots / f"{page_file.stem}__{name}.png")
    for name in demos:
        bad += await page.evaluate(EXERCISE, name)
    for width in (1400, 390):
        await page.set_viewport_size({"width": width, "height": 900})
        extra = await page.evaluate("() => document.documentElement.scrollWidth - innerWidth")
        if extra > 1:
            wide = await page.evaluate("""() => Array.from(document.querySelectorAll('main *')).filter(e => e.getBoundingClientRect().right > innerWidth + 1 && !e.closest('.table, pre, math'))
              .slice(0, 4).map(e => e.tagName + '.' + (e.className.baseVal ?? e.className) + ' ' + (e.textContent || '').trim().slice(0, 40))""")
            bad.append(f"scrolls sideways by {extra}px at {width}px wide: {wide}")
    await page.close()
    return page_file, len(demos), list(dict.fromkeys(bad))


def removed(folder):
    try:
        shutil.rmtree(folder)
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False


def remove_leftovers():
    """Delete the temporary profiles that earlier runs of this script could not delete (only those are listed in the file)."""
    if LEFTOVERS.exists():
        left = [f for f in LEFTOVERS.read_text(encoding="utf-8").splitlines() if f and not removed(f)]
        LEFTOVERS.write_text("".join(f + "\n" for f in left), encoding="utf-8")


def stop_browser(code):
    """End this script and the browser it started. A normal browser.close() took 45-60 s on this machine, the checks 2 s a page.
    Only our own child processes are ended, and only the temporary profile they were using is deleted."""
    children = psutil.Process().children(recursive=True)
    profiles = set()
    for c in children:
        try:
            profiles |= {a.split("=", 1)[1] for a in c.cmdline() if a.startswith("--user-data-dir=")}
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass  # a helper that is already exiting; the other browser processes name the same profile
    for c in children:
        try:
            c.kill()
        except psutil.NoSuchProcess:
            pass  # it ended together with its parent
    psutil.wait_procs(children, timeout=5)
    for folder in profiles:
        if "playwright" in Path(folder).name and Path(folder).parent == Path(tempfile.gettempdir()) and not removed(folder):
            with LEFTOVERS.open("a", encoding="utf-8") as f:  # Windows still holds a file: the next run removes the folder
                f.write(folder + "\n")
    os._exit(code)


def headless_browser():
    """The newest headless Chromium that Playwright has downloaded."""
    found = sorted(Path.home().glob("AppData/Local/ms-playwright/chromium_headless_shell-*/*/*headless*shell.exe"), key=lambda f: int(f.parts[-3].split("-")[1]))
    if not found:
        raise FileNotFoundError("no headless Chromium under ~/AppData/Local/ms-playwright: run 'python -m playwright install chromium-headless-shell'")
    return found[-1]


async def main():
    args = ARGS
    shots = None
    if "--shots" in args:
        i = args.index("--shots")
        shots = Path(args[i + 1])
        shots.mkdir(parents=True, exist_ok=True)
        del args[i:i + 2]
    files = [ROOT / "index.html"] if (ROOT / "index.html").exists() else []
    for group in sorted({p.parent.name for p in (ROOT / "src").glob("*/*.md")}):
        files += sorted((ROOT / group).glob("*.html"))
    files = [f for f in files if not args or any(f.stem.startswith(a) for a in args)]
    if not files:
        print("no page matches", args)
        return 2
    remove_leftovers()
    start, failed = time.time(), 0
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=str(headless_browser()))
        gate = asyncio.Semaphore(1)

        async def one(f):
            async with gate:
                return await check(browser, f, shots)
        for job in asyncio.as_completed([one(f) for f in files]):
            f, n, bad = await job
            failed += bool(bad)
            print(("FAIL " if bad else "ok   ") + f"{f.relative_to(ROOT).as_posix()} ({n} demos, {f.stat().st_size / 1024:.0f} KB)", flush=True)
            for b in bad:
                print("       " + b, flush=True)
        print(f"{len(files) - failed} of {len(files)} pages pass, {time.time() - start:.0f} s", flush=True)
        stop_browser(1 if failed else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
