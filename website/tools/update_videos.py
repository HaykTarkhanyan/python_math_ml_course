"""Refresh website/data/videos.json: id, title and length of every video on the Metric Academy channel.

The site shows the lengths next to the videos, adds them up per lesson, and draws the mountains from them.
Run it after publishing a video (needs yt-dlp on PATH, no login, no key). Takes ~15 s.

    ./ma/.venv/Scripts/python.exe website/tools/update_videos.py
"""
import json
import logging
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "website/data/videos.json"
CHANNEL = "https://www.youtube.com/@MetricAcademy/videos"

(ROOT / "logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / "logs/update_videos.log", encoding="utf-8")],
)
log = logging.getLogger("update_videos")


def main():
    start = time.time()
    # JSON lines and not --print: on Windows --print writes the console's code page and loses Armenian titles.
    run = subprocess.run(["yt-dlp", "--flat-playlist", "--dump-json", CHANNEL], capture_output=True, check=True)
    rows = [json.loads(line) for line in run.stdout.decode("utf-8").splitlines() if line.strip()]
    videos = {r["id"]: {"title": r["title"], "seconds": int(r["duration"])} for r in rows if r.get("duration")}
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    if len(videos) < 0.9 * len(old):
        raise RuntimeError(f"YouTube returned {len(videos)} videos, the file has {len(old)}: not overwriting it")
    OUT.write_text(json.dumps(videos, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info(f"{len(videos)} videos ({len(set(videos) - set(old))} new) in {time.time() - start:.0f} s -> {OUT.name}")


if __name__ == "__main__":
    main()
