"""The numbers of deck 12, from results/*.json into 12_voice_numbers.tex (one \\newcommand each), so that no measured number
is typed into the deck by hand. A number that is not measured yet becomes a red TBD. Free, ~2 s.
Run:  ./ma/.venv/Scripts/python.exe llms/05_voice/py_src/v12_numbers.py
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import voice_lib as V  # noqa: E402
import v12_figs as F  # noqa: E402

log = logging.getLogger("v12_figs")
CLIPS = json.loads((V.DATA / "clips.json").read_text(encoding="utf-8"))["clips"]


def middle(values):
    values = sorted(values)
    return values[len(values) // 2]


def money(x):
    return rf"\${x:.4f}" if x < 0.01 else rf"\${x:.3f}"


def rate(get, clips):
    pairs = [(V.word_errors(V.normalize(c["text"], c["same_thing"]), V.normalize(get(c["id"]), c["same_thing"])),
              len(V.normalize(c["text"], c["same_thing"]))) for c in clips]
    return f"{V.error_rate(pairs) * 100:.1f}\\%"


def numbers():
    out = {}
    calls = [json.loads(line) for line in V.LEDGER.read_text(encoding="utf-8").splitlines()]
    cascade = F.load("v12_cascade.json")["runs"]
    ok = [r for r in cascade if "tool_error" not in r]
    short = [r for r in ok if r["kind"] == "short_first"]
    rt = [r for r in F.load("v12_realtime.json")["runs"] if not {"error", "tool_error", "incomplete"} & set(r)]
    gemini, gpt = [[r for r in rt if name in r["model"]] for name in ("gemini", "gpt")]
    if short:
        out["costCascade"] = money(np.mean([r["cost"] for r in short]))
        speaking = sum(sum(p["seconds"] for p in r["spoken"]) * 25 * 9e-6 for r in short) / len(short)
        ears = np.mean([c["cost"] for c in calls if c["kind"] == "hear"])
        out["costMouth"], out["costEars"] = money(speaking), money(ears)
        out["costModel"] = money(np.mean([r["cost"] for r in short]) - speaking - ears)
        tools = [r["times"]["tool_done"] - r["times"]["tool_asked"] for r in ok if r["question"] == "ararat"]
        two = [r["times"]["tool_done"] - r["times"]["tool_asked"] for r in ok if r["question"] == "warmer"]
        out["toolOne"], out["toolTwo"] = f"{min(tools):.1f} to {max(tools):.0f} s", f"{min(two):.1f} to {max(two):.0f} s"
        out["fillerSeconds"] = f"{middle([r['times']['tool_asked'] + F.WAIT for r in ok if 'tool_asked' in r['times']]):.1f} s"
        out["cascadeTalk"] = f"{middle([r['audio_seconds'] for r in short if r['question'] == 'ararat']):.1f} s"
    lite = [r for r in ok if r["kind"] == "short_first_lite"]
    if lite:
        out["costLite"] = money(np.mean([r["cost"] for r in lite]))
    out["costGemini"], out["costGPT"] = money(np.mean([r["cost"] for r in gemini])), money(np.mean([r["cost"] for r in gpt]))
    out["geminiTalk"] = f"{middle([r['audio_seconds'] for r in gemini if r['question'] == 'ararat']):.1f} s"
    asked = [r for r in F.load("v12_realtime.json")["runs"] if "gemini" in r["model"] and r["question"] != "sky"
             and "error" not in r]
    first = sum(r["times"]["first_sound"] < r["times"]["tool_asked"] for r in asked)
    out["geminiFiller"] = f"{first} of {len(asked)}"
    failures = sum("tool_error" in r for r in cascade) + sum("tool_error" in r for r in F.load("v12_realtime.json")["runs"]) + 1
    out["toolFailures"] = "once" if failures == 1 else "twice" if failures == 2 else f"{failures} times"   # +1: a crashed probe
    whisper = F.load("v12_stt_providers.json")["runs"]["whisper_v3_together"]["clips"]
    if len(whisper) == len(CLIPS):
        out["whisperTogether"] = rate(lambda i: whisper[i]["text"], CLIPS).replace(".0", "")
        out["whisperEmpty"] = f"{sum(not r['text'].strip() for r in whisper.values())} of 40"
    tts, stt = F.load("v12_tts.json"), F.load("v12_stt.json")["runs"]
    some = [c for c in CLIPS if c["id"] in tts["sentences"]]
    out["ttsNvidia"] = rate(lambda i: tts["sentences"][i]["nvidia"], some)
    out["ttsScribe"] = rate(lambda i: tts["sentences"][i]["scribe_v2"]["text"], some)
    out["peopleNvidia"] = rate(lambda i: stt["nvidia"]["clips"][i]["text"], some)
    out["peopleScribe"] = rate(lambda i: stt["scribe_v2"]["clips"][i]["text"], some)
    ear = V.RESULTS / "v12_for_the_ear.json"
    if ear.exists():
        e = json.loads(ear.read_text(encoding="utf-8"))
        for name in ("written", "voice"):
            out[f"{name}Chars"], out[f"{name}Seconds"] = str(len(e[name])), f"about {len(e[name]) / 14:.0f}"
    out["totalSpent"] = f"{V.spent():.2f}"
    return out


WANTED = ["writtenChars", "writtenSeconds", "voiceChars", "voiceSeconds", "toolOne", "toolTwo", "fillerSeconds", "geminiFiller",
          "toolFailures", "costCascade", "costLite", "costGemini", "costGPT", "cascadeTalk", "geminiTalk", "whisperTogether",
          "whisperEmpty", "ttsNvidia", "ttsScribe", "peopleNvidia", "peopleScribe", "costEars", "costModel", "costMouth",
          "totalSpent"]

if __name__ == "__main__":
    got = numbers()
    lines = ["% written by py_src/v12_numbers.py from results/*.json: do not edit"]
    for name in WANTED:
        lines.append(rf"\newcommand{{\{name}}}{{{got.get(name, chr(92) + 'TBD')}}}")
        log.info(f"{name}: {got.get(name, 'TBD')}")
    (V.HERE / "12_voice_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
