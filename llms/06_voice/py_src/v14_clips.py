"""Pick and download the Armenian test clips for video 14: 40 short FLEURS recordings with Metric's corrected
references (Q96: no recordings of our own). The choice is fixed here, by rule and seed, before any model has
transcribed anything: one recording per sentence, at most 9 seconds (a question to a voice agent is short), 40
sentences drawn with seed 509.

Source: Hugging Face dataset Metric-AI/open-asr-leaderboard-multilingual-datasets, config fleurs_hy, test split (932
recordings of 557 sentences), read through the dataset viewer so nobody downloads the 693 MB parquet file.

Writes data/fleurs/NN.wav (16 kHz mono, converted from 32-bit float to 16-bit) and data/clips.json. Free, ~1-2 min.
Run:  ./ma/.venv/Scripts/python.exe llms/06_voice/py_src/v14_clips.py
"""
import io
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import requests
from rapidfuzz import fuzz
from scipy.io import wavfile

HERE = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(REPO / "logs" / "v14_clips.log", encoding="utf-8")])
log = logging.getLogger("v14_clips")

DATASET, CONFIG = "Metric-AI/open-asr-leaderboard-multilingual-datasets", "fleurs_hy"
ROWS = 932
N_CLIPS, MAX_SECONDS, SEED = 40, 9.0, 509
# a number or a Latin term is right as digits, as letters or as words: (another form, the form used for scoring), after
# marks and capitals are removed. Written from the reference texts on 2026-12-22, before any model had heard a clip;
# «փիհաշ» was added after the first model (NVIDIA's) wrote it, before any other model was run.
SAME_THING = {
    "f02": [["վեց", "6"]],
    "f03": [["17", "տասնյոթ"]],
    "f11": [["9", "ինը"], ["ինն", "ինը"]],
    "f15": [[form, "m16"] for form in ("էմ տասնվեց", "մ տասնվեց", "էմ 16", "մ 16", "m 16", "էմ16", "մ16")],
    "f22": [[form, "ph"] for form in ("փիհաշ", "փի հաշ", "փի էյչ", "փի էչ", "պե հաշ", "պէ հաշ", "պհ", "փհ", "պ հ", "p h")],
    "f31": [["2", "երկու"]],
    "f35": [["2", "երկու"]],
}


def plain(text: str) -> str:
    return re.sub(r"[^\w ]", "", text).lower().replace("և", "եւ")


def rows(offset: int, length: int) -> list[dict]:
    url = "https://datasets-server.huggingface.co/rows"
    params = {"dataset": DATASET, "config": CONFIG, "split": "test", "offset": offset, "length": length}
    for attempt in range(1, 7):
        r = requests.get(url, params=params, timeout=60)
        if r.ok:
            return r.json()["rows"]
        log.warning(f"rows {offset}: HTTP {r.status_code}, attempt {attempt}")
        time.sleep(5 * attempt)
    raise RuntimeError(f"the dataset viewer refused rows {offset}")


def main():
    # 1. the whole table, text and durations only
    table = []
    for offset in range(0, ROWS, 100):
        table += [{"row": r["row_idx"], "file": r["row"]["file_name"], "seconds": r["row"]["duration"],
                   "text": r["row"]["text"]} for r in rows(offset, 100)]
        time.sleep(1.5)
    assert len(table) == ROWS, len(table)

    # 2. the rule: short recordings, one per sentence, seeded. Metric corrected the references recording by recording, so
    #    two readings of one sentence can differ by a letter or a mark: texts at least 85% alike are one sentence
    groups = []
    for r in sorted((r for r in table if r["seconds"] <= MAX_SECONDS), key=lambda r: r["row"]):
        for group in groups:
            if fuzz.ratio(plain(r["text"]), plain(group[0]["text"])) >= 85:
                group.append(r)
                break
        else:
            groups.append([r])
    rng = np.random.default_rng(SEED)
    picked = [groups[i] for i in rng.choice(len(groups), size=N_CLIPS, replace=False)]
    picked = [group[rng.integers(len(group))] for group in picked]
    log.info(f"{len(groups)} sentences have a recording of at most {MAX_SECONDS} s; picked {len(picked)}")

    # 3. download
    clips = []
    for n, r in enumerate(picked, 1):
        src = rows(r["row"], 1)[0]["row"]["audio"][0]["src"]
        raw = requests.get(src, timeout=60)
        raw.raise_for_status()
        rate, sound = wavfile.read(io.BytesIO(raw.content))          # the dataset stores 32-bit float
        assert rate == 16000 and sound.ndim == 1 and sound.dtype == np.float32, (rate, sound.shape, sound.dtype)
        assert np.abs(sound).max() <= 1.0, "would clip in 16 bits"
        seconds = len(sound) / rate
        name = f"fleurs/{n:02d}.wav"
        wavfile.write(HERE / "data" / name, rate, np.round(sound * 32767).astype(np.int16))
        clips.append({"id": f"f{n:02d}", "wav": name, "seconds": round(seconds, 2), "text": r["text"],
                      "fleurs_file": r["file"], "row": r["row"], "same_thing": SAME_THING.get(f"f{n:02d}", [])})
        log.info(f"{n}/{N_CLIPS} {name} {seconds:.1f} s")
        time.sleep(1)
    out = {"source": f"https://huggingface.co/datasets/{DATASET} ({CONFIG}, test)", "seed": SEED,
           "rule": f"one recording per sentence, at most {MAX_SECONDS} s, {N_CLIPS} sentences drawn with seed {SEED} "
                   "before any transcript was made", "eligible_sentences": len(groups), "clips": clips}
    (HERE / "data" / "clips.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    total, words = sum(c["seconds"] for c in clips), sum(len(c["text"].split()) for c in clips)
    log.info(f"done: {total:.0f} s, {words} words")


if __name__ == "__main__":
    main()
