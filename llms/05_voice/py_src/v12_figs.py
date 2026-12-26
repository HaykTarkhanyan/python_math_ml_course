"""Figures for deck 12 (voice in and out). Every number is read from results/*.json, written by v12_local.py (free) and
v12_runs.py (paid, once); nothing is typed in by hand. Figures marked IDEA are drawings, not measurements. Armenian text is drawn in the figures, because pdflatex does not
typeset it, in DejaVu Sans, which covers the Armenian block.

  01 REAL  cold open: one spoken question, the first version, and the silence before the answer
  02 REAL  the first version: where the seconds go, three questions
  03 REAL  the voice makes you wait for the whole text: delay against length
  04 REAL  the same questions, four versions
  05 REAL  voice activity: one clip and its curve
  06 REAL  how long to wait: sentences cut off against seconds added
  07 REAL  the bot hears itself: false interruptions against echo loudness (simulated microphone)
  08 REAL  the splitter on Armenian and English text
  09 REAL  word error rate by hand
  10 REAL  7 recognizers on 40 sentences, strict and normalized, with intervals
  11 REAL  what a model writes when it hears nothing
  12 REAL  "2 ... 20": what the voice said in five takes
  13 REAL  cascade against speech-to-speech: every run
  14 REAL  one heard sentence, three scores
  15 REAL  what sound is: our question, three zoom levels
  16 IDEA  inside the two new boxes: sound to text, text to sound
  17 IDEA  the whole loop, with the detector and the interruption
  18 REAL  Armenian with English terms: ten clips of our own lectures (interview_prep/speech_test)
  20 REAL  what a long live conversation costs, turn by turn (19 is a screenshot of the project's page)
  21 REAL  PCM and WAV: numbers and label of one of our own files
  22 IDEA  the whole answer first: round numbers (1 s to write, 2 s to make, 4 s to hear a sentence)
  23 IDEA  the same work sentence by sentence

Run (~15 s): ./ma/.venv/Scripts/python.exe llms/05_voice/py_src/v12_figs.py [01 05 ...]
"""
import json
import logging
import sys
import textwrap
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import voice_lib as V  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(REPO / "logs" / "v12_figs.log", encoding="utf-8")])
log = logging.getLogger("v12_figs")

RED, BLUE, ORANGE = "#D90012", "#0033A0", "#F2A800"
GREEN, GREY, LIGHT = "#2E8B57", "#8a8a8a", "#e9e9e9"
STAGE = {"wait": ("waiting to be sure you finished (a setting)", LIGHT), "ears": ("speech to text", BLUE),
         "model": ("the model", ORANGE), "tool": ("the weather tool", GREEN), "voice": ("text to speech", RED)}
FIG = V.HERE / "fig"
WAIT = 0.5
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 140,
})
QUESTION = {"sky": "why is the sky blue?\n(no tool)", "ararat": "will Ararat be visible\ntomorrow? (one call)",
            "warmer": "Yerevan or Gyumri,\nwarmer now? (two calls)"}
NAMES = {"scribe_v2": "ElevenLabs Scribe v2", "gemini_3_flash": "Gemini 3 Flash", "mai_transcribe": "MAI-Transcribe 2.5",
         "nvidia": "NVIDIA FastConformer (this laptop)", "gpt_transcribe": "GPT Transcribe", "nova_3": "Deepgram Nova-3",
         "whisper_v3": "Whisper large-v3 (Together)"}


def load(name):
    return json.loads((V.RESULTS / name).read_text(encoding="utf-8"))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f"{name}.pdf"
    for attempt in range(1, 6):
        try:
            fig.savefig(out, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
            break
        except OSError as e:
            if e.errno != 22 or attempt == 5:
                raise
            time.sleep(1)
    plt.close(fig)
    log.info(f"wrote {out.name}")


def cascade_runs(kind, question=None):
    return [r for r in load("v12_cascade.json")["runs"] if r["kind"] == kind and ("tool_error" not in r or "--partial" in sys.argv)
            and (question is None or r["question"] == question)]


def without_tool(run):
    """Seconds to the first sound that are ours: the weather service took 2 to 9 s, and no version changes that."""
    t = run["times"]
    return WAIT + t["first_sound"] - (t["tool_done"] - t["tool_asked"] if "tool_asked" in t else 0)


def middle(runs):
    """The run in the middle, tool time left out: a real run, not an average of stages."""
    return sorted(runs, key=without_tool)[len(runs) // 2]


def stages(run):
    t = run["times"]
    ready = t.get("first_sentence", t.get("answered"))
    out = [("wait", WAIT), ("ears", t["heard"])]
    if "tool_asked" in t:
        out += [("model", t["tool_asked"] - t["heard"]), ("tool", t["tool_done"] - t["tool_asked"]),
                ("model", ready - t["tool_done"])]
    else:
        out += [("model", ready - t["heard"])]
    return out + [("voice", t["first_sound"] - ready)]


def bar(ax, y, run, height=0.62, tool=True, numbers=True):
    x = 0
    for name, seconds in stages(run):
        if name == "tool" and not tool:
            continue
        ax.barh(y, seconds, left=x, height=height, color=STAGE[name][1], edgecolor="white", linewidth=0.5)
        if numbers and seconds >= 0.42:
            ax.text(x + seconds / 2, y, f"{seconds:.1f}", ha="center", va="center", fontsize=6.6,
                    color="black" if name in ("wait", "model") else "white")
        x += seconds
    return x


def stage_legend(ax, **kw):
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in STAGE.values()], [n for n, _ in STAGE.values()],
              frameon=False, ncol=3, handlelength=1.1, columnspacing=1.2, **kw)


def fig01():
    q = json.loads((V.DATA / "questions.json").read_text(encoding="utf-8"))["questions"]["ararat"]
    run = cascade_runs("one_after_another", "ararat")[0]      # our first run: its sound was kept
    question, _ = V.read_wav(V.DATA / q["wav"])
    answer, _ = V.read_wav(V.DATA / "answers" / "one_after_another_ararat.wav")
    gap = run["times"]["first_sound"] + WAIT
    fig, ax = plt.subplots(figsize=(5.5, 1.35))
    start = len(question) / 16000
    for sound, at, color in ((question, 0, BLUE), (answer, start + gap, RED)):
        x = np.arange(0, len(sound), 40) / 16000 + at
        ax.plot(x, sound[::40] / 32768, color=color, lw=0.5)
    end = start + gap + len(answer) / 16000
    ax.axvspan(start, start + gap, color=LIGHT)
    ax.text(start + gap / 2, 0, f"{gap:.1f} s of silence", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(0, 1.02, "the user", ha="left", color=BLUE)
    ax.text((start + gap + end) / 2, 1.02, "the assistant", ha="center", color=RED)
    ax.set(ylim=(-0.75, 1.25), xlim=(0, end), yticks=[], xlabel="seconds")
    ax.spines["left"].set_visible(False)
    ax.set_title(q["text"], fontsize=9, loc="left", color=BLUE)
    save(fig, "v12_01_coldopen")


def fig02():
    fig, ax = plt.subplots(figsize=(5.5, 1.75))
    for y, q in enumerate(QUESTION):
        runs = cascade_runs("one_after_another", q)
        total = bar(ax, y, middle(runs))
        all_ = [r["times"]["first_sound"] + WAIT for r in runs]
        ax.text(total + 0.15, y, f"{total:.1f} s", va="center", fontweight="bold")
        ax.text(total + 0.15, y + 0.3, f"{min(all_):.1f} to {max(all_):.1f}", va="center", fontsize=6.5, color=GREY)
    ax.set_yticks(range(3), QUESTION.values())
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="seconds from the end of the question to the first sound of the answer")
    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    stage_legend(ax, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    save(fig, "v12_02_first_version")


def fig03():
    calls = [json.loads(line) for line in V.LEDGER.read_text(encoding="utf-8").splitlines()]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for model, label, color in (("google/gemini-3.8-flash-tts", "Gemini 3.8 Flash TTS (our voice)", RED),
                                ("google/gemini-3.8-flash-lite-tts", "Flash-Lite TTS, same voice", ORANGE)):
        pts = np.array([(c["characters"], c.get("first") or c["seconds"]) for c in calls      # the first calls logged only the end
                        if c["kind"] in ("speak", "speak_probe") and c["model"] == model])
        slope, base = np.polyfit(*pts.T, 1)
        x = np.array([pts[:, 0].min(), pts[:, 0].max()])
        ax.scatter(*pts.T, s=9, color=color, alpha=0.6, linewidths=0, label=f"{label}, {len(pts)} calls")
        ax.plot(x, base + slope * x, color=color, lw=1)
        log.info(f"{model}: {base:.2f} s + {slope * 100:.2f} s per 100 characters, n={len(pts)}")
    ax.set(xlabel="characters in the request", ylabel="seconds until the first sound", ylim=(0, None))
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    save(fig, "v12_03_voice_delay")


VERSIONS = {"one_after_another": "one after another", "streamed": "streamed", "short_first": "+ short first sentence",
            "short_first_lite": "+ the faster voice model"}


def fig04():
    fig, ax = plt.subplots(figsize=(5.5, 2.2))
    y, ticks = 0, []
    for q in QUESTION:
        ax.text(0, y - 0.55, QUESTION[q].replace("\n", " "), fontsize=7.2, fontweight="bold", ha="left", va="bottom")
        for kind, label in VERSIONS.items():
            runs = cascade_runs(kind, q)
            total = bar(ax, y, middle(runs), height=0.8, tool=False, numbers=False)
            ax.text(total + 0.1, y, f"{total:.1f} s", va="center", fontweight="bold", fontsize=7)
            all_ = sorted(without_tool(r) for r in runs)
            log.info(f"{q} {kind}: middle {total:.2f}, range {all_[0]:.2f} to {all_[-1]:.2f}, n={len(runs)}")
            ticks.append((y, label))
            y += 1
        y += 1.6
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="seconds to the first sound, middle run, the weather tool's own time left out")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=STAGE[k][1]) for k in ("wait", "ears", "model", "voice")],
              ["waiting (a setting)", "speech to text", "the model", "text to speech"], frameon=False, ncol=4, handlelength=1.1,
              columnspacing=1.2, loc="lower center", bbox_to_anchor=(0.38, 1.0))
    save(fig, "v12_04_versions")


def fig05():
    clips = {c["id"]: c for c in json.loads((V.DATA / "clips.json").read_text(encoding="utf-8"))["clips"]}
    vad = load("v12_vad.json")
    name = max(vad["pauses_ms"], key=lambda k: max(vad["pauses_ms"][k], default=0))      # the clip with the longest pause
    sound, _ = V.read_wav(V.DATA / clips[name]["wav"])
    curve = np.array(vad["curves"][name])
    fig, (a, b) = plt.subplots(2, 1, figsize=(5.5, 2.0), sharex=True, gridspec_kw={"height_ratios": [1, 1.1]})
    a.plot(np.arange(0, len(sound), 40) / 16000, sound[::40] / 32768, color=BLUE, lw=0.5)
    a.set(yticks=[], ylabel="sound")
    a.spines["left"].set_visible(False)
    x = np.arange(len(curve)) * 0.032
    b.step(x, curve, where="post", color=RED, lw=1)
    b.fill_between(x, 0, 1, where=curve < 0.5, step="post", color=LIGHT)
    b.axhline(0.5, color=GREY, lw=0.6, ls="--")
    b.set(ylabel="speech?", yticks=[0, 0.5, 1], xlabel=f"seconds; grey = no speech; the longest pause inside the sentence "
                                                      f"is {max(vad['pauses_ms'][name])} ms")
    log.info(f"clip {name}")
    save(fig, "v12_05_vad")


def fig06():
    sweep = load("v12_vad.json")["sweep"]
    fig, ax = plt.subplots(figsize=(3.6, 2.0))
    x = [s["wait_ms"] for s in sweep]
    bars = ax.bar(range(len(x)), [s["cut_off"] for s in sweep], color=RED, width=0.6)
    ax.bar_label(bars, fontsize=7)
    ax.set_xticks(range(len(x)), x)
    ax.set(xlabel="how long a silence ends the turn (ms),\nadded to every single answer", ylabel="of 40 sentences,\ncut off in the middle",
           ylim=(0, 8))
    save(fig, "v12_06_wait")


def fig07():
    runs = load("v12_bargein.json")["runs"]
    levels = [None, -40, -30, -20, -10]
    fig, ax = plt.subplots(figsize=(4.4, 1.6))
    for i, (threshold, color) in enumerate(((0.5, BLUE), (0.9, ORANGE))):
        y = [sum(r["false"] for r in runs if r["echo_db"] == lv and r["threshold"] == threshold) for lv in levels]
        bars = ax.bar(np.arange(5) + (i - 0.5) * 0.36, y, width=0.34, color=color,
                      label=f"detector threshold {threshold}")
        ax.bar_label(bars, fontsize=7)
    ax.set_xticks(range(5), ["headphones\n(no echo)", "echo 100x\nquieter", "32x", "10x", "3x\nquieter"])
    ax.set(ylabel="false interruptions\nin 20 answers", ylim=(0, 24), yticks=[0, 10, 20],
           xlabel="the bot's own voice in the microphone, compared with the user's")
    ax.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    save(fig, "v12_07_echo")


def fig08():
    lk = load("v12_livekit_splitter.json")
    fig, ax = plt.subplots(figsize=(5.5, 1.6))
    ax.axis("off")
    hy, en = lk["texts"]["armenian"], lk["texts"]["english"]
    for y, text, color in ((0.86, en, GREY), (0.60, hy, BLUE)):
        ax.text(0, y, text, fontsize=8, color=color, transform=ax.transAxes)
    ax.text(0, 0.36, "sentences found (3 are there):", fontsize=7.5, transform=ax.transAxes, fontweight="bold")
    for i, (name, found) in enumerate(lk["found"].items()):
        label = {"ours": "ours, with «։» added"}.get(name, name)
        ax.text(0.0, 0.20 - i * 0.16, label, fontsize=7.5, transform=ax.transAxes)
        ax.text(0.42, 0.20 - i * 0.16, f"English {found['english']}", fontsize=7.5, transform=ax.transAxes)
        ax.text(0.60, 0.20 - i * 0.16, f"Armenian {found['armenian']}", fontsize=7.5, transform=ax.transAxes,
                color=RED if found["armenian"] < 3 else GREEN, fontweight="bold")
    save(fig, "v12_08_splitter")


REFERENCE, HEARD = "Վաղը ժամը քանիսի՞ն է դասը։", "Վաղը ժամը քանիսին է դաս։"


def fig09():
    fig, ax = plt.subplots(figsize=(5.4, 1.75))
    ax.axis("off")
    ref, heard = V.tidy(REFERENCE), V.tidy(HEARD)
    loose_ref, loose_heard = V.normalize(REFERENCE), V.normalize(HEARD)
    for j, (r, h, lr, lh) in enumerate(zip(ref, heard, loose_ref, loose_heard)):
        x = (0.255, 0.355, 0.50, 0.615, 0.715)[j]
        strict_ok, loose_ok = r == h, lr == lh
        for y, text, color in ((0.88, r, "black"), (0.66, h, "black" if strict_ok else RED)):
            ax.text(x, y, text, ha="center", fontsize=9.5, color=color, transform=ax.transAxes)
        for y, ok in ((0.38, strict_ok), (0.14, loose_ok)):
            ax.text(x, y, "ok" if ok else "wrong", ha="center", fontsize=8, color=GREEN if ok else RED,
                    fontweight="normal" if ok else "bold", transform=ax.transAxes)
    s, n = V.word_errors(ref, heard), V.word_errors(loose_ref, loose_heard)
    for y, text in ((0.88, "said"), (0.66, "heard"), (0.38, "marks count"), (0.14, "marks removed")):
        ax.text(0, y, text, fontsize=8, color=GREY, transform=ax.transAxes)
    for y, e in ((0.38, s), (0.14, n)):
        ax.text(1.0, y, f"{e} of {len(ref)} = {e / len(ref):.0%}", ha="right", fontsize=8.5, fontweight="bold",
                transform=ax.transAxes)
    save(fig, "v12_09_wer_by_hand")


def scores():
    clips = json.loads((V.DATA / "clips.json").read_text(encoding="utf-8"))["clips"]
    runs = dict(load("v12_stt.json")["runs"])
    runs["whisper_v3"] = load("v12_stt_providers.json")["runs"]["whisper_v3_together"]
    out = {}
    for name in NAMES:
        got = runs[name]["clips"]
        assert len(got) == len(clips) or "--partial" in sys.argv, (name, len(got))
        clips = [c for c in clips if c["id"] in got] if "--partial" in sys.argv else clips
        strict = [(V.word_errors(V.tidy(c["text"]), V.tidy(got[c["id"]]["text"])), len(V.tidy(c["text"]))) for c in clips]
        loose = [(V.word_errors(V.normalize(c["text"], c["same_thing"]), V.normalize(got[c["id"]]["text"], c["same_thing"])),
                  len(V.normalize(c["text"], c["same_thing"]))) for c in clips]
        out[name] = {"strict": V.error_rate(strict), "loose": V.error_rate(loose), "interval": V.interval(loose),
                     "pairs": loose}
    return out


def fig10():
    s = scores()
    order = sorted(s, key=lambda k: s[k]["loose"])
    fig, ax = plt.subplots(figsize=(5.4, 2.25))
    for y, name in enumerate(order):
        r = s[name]
        lo, hi = r["interval"]
        ax.plot([lo * 100, hi * 100], [y, y], color=BLUE, lw=2.2, alpha=0.35, solid_capstyle="round")
        ax.plot(r["loose"] * 100, y, "o", color=BLUE, ms=5)
        ax.plot(r["strict"] * 100, y, "o", mfc="white", mec=GREY, ms=4.5)
        right = max(hi, r["strict"]) * 100
        ax.text(right + 1, y, f"{r['loose']:.1%}  (strict {r['strict']:.0%})", va="center", fontsize=7)
        log.info(f"{name}: strict {r['strict']:.3f} loose {r['loose']:.3f} [{lo:.3f}, {hi:.3f}]")
    ax.set_yticks(range(len(order)), [NAMES[k] for k in order])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="wrong words in 100; blue: marks and capitals removed, 95% interval; white: strict", xlim=(0, None))
    ax.set_xlim(0, ax.get_xlim()[1] * 1.22)
    save(fig, "v12_10_wer")


def fig11():
    runs = load("v12_silence.json")["runs"]
    fig, ax = plt.subplots(figsize=(5.5, 1.9))
    ax.axis("off")
    y = 1.0
    for kind, label in (("silence", "10 s of silence"), ("hum", "10 s of electrical hum")):
        text = runs["gemini_3_flash"][kind]
        lines = textwrap.wrap(text[:text.index("։", 90) + 1] if "։" in text[90:] else text, 82)[:4]
        ax.text(0, y, label, fontsize=7.5, color=GREY, transform=ax.transAxes, va="top")
        ax.text(0, y - 0.11, "\n".join(lines), fontsize=8, color=RED, transform=ax.transAxes, va="top", linespacing=1.3)
        y -= 0.17 + 0.13 * len(lines)
    save(fig, "v12_11_silence")


def fig12():
    from v12_runs import TWO_TWENTY
    takes = load("v12_tts.json")["two_twenty"]
    fig, ax = plt.subplots(figsize=(5.5, 1.7))
    ax.axis("off")
    y = 1.0
    for form, label in (("digits", "written with digits"), ("words", "written with words")):
        ax.text(0, y, label, fontsize=7.5, color=GREY, transform=ax.transAxes, va="top")
        ax.text(0, y - 0.13, TWO_TWENTY[form], fontsize=8.5, color=BLUE, transform=ax.transAxes, va="top")
        mine = [t for t in takes if t["form"] == form]
        for i, (ears, name) in enumerate((("nvidia", "NVIDIA's model"), ("scribe_v2", "Scribe v2"))):
            heard = [t["nvidia"] if ears == "nvidia" else t["scribe_v2"]["text"] for t in mine]
            wrong = sum(first_number(h) == 20 for h in heard)
            right = sum(first_number(h) == 2 for h in heard)
            other = len(heard) - right - wrong
            ax.text(0.02, y - 0.28 - i * 0.12, f"{name} heard \"two\" in {right} of {len(heard)} takes, \"twenty\" in {wrong}"
                    + (f", something else in {other}" if other else ""),
                    fontsize=7.5, transform=ax.transAxes, va="top", color=RED if wrong else GREEN)
        y -= 0.56
    save(fig, "v12_12_two_twenty")


def first_number(text):
    words = V.normalize(text)
    i = next((k for k, w in enumerate(words) if w.startswith("մոդել")), None)
    if not i:
        return None
    return {"2": 2, "երկու": 2, "20": 20, "քսան": 20}.get(words[i - 1])


def fig13():
    rt = [r for r in load("v12_realtime.json")["runs"] if not {"error", "tool_error", "incomplete"} & set(r)]
    fig, ax = plt.subplots(figsize=(5.4, 1.55))
    rows = [("cascade, our voice", [(r["question"], r["times"]["first_sound"] + WAIT) for r in cascade_runs("short_first")], RED),
            ("cascade, faster voice", [(r["question"], r["times"]["first_sound"] + WAIT) for r in cascade_runs("short_first_lite")], ORANGE),
            ("Gemini Live 1", [(r["question"], r["times"]["first_sound"]) for r in rt if "gemini" in r["model"]], BLUE),
            ("GPT-Realtime 2.1", [(r["question"], r["times"]["first_sound"]) for r in rt if "gpt" in r["model"]], GREEN)]
    marks = {"sky": "o", "ararat": "s", "warmer": "^"}
    for y, (name, pts, color) in enumerate(rows):
        for q, x in pts:
            if x > 18:                                    # one slow weather answer would squeeze everything else
                ax.text(17.9, y + 0.2, f"one run: {x:.0f} s", ha="right", va="center", fontsize=6.5, color=color)
                continue
            ax.plot(x, y + {"sky": -0.2, "ararat": 0, "warmer": 0.2}[q], marks[q], color=color, ms=4, alpha=0.75, mew=0)
    for q, m in marks.items():
        ax.plot([], [], m, color=GREY, ms=4, label={"sky": "no tool", "ararat": "one call", "warmer": "two calls"}[q])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="seconds from the end of the question to the first sound; every run", xlim=(0, 18))
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    save(fig, "v12_13_realtime")


def fig14():
    clips = json.loads((V.DATA / "clips.json").read_text(encoding="utf-8"))["clips"]
    runs = load("v12_stt.json")["runs"]
    c = next(c for c in clips if c["id"] == "f14")
    heard = runs["nvidia"]["clips"]["f14"]["text"]
    raw = V.word_errors(c["text"].split(), heard.split())
    strict = V.word_errors(V.tidy(c["text"]), V.tidy(heard))
    a, b = V.normalize(c["text"]), V.normalize(heard)
    n = len(a)
    fig, ax = plt.subplots(figsize=(5.5, 1.7))
    ax.axis("off")
    wrap = lambda s: "\n".join(textwrap.wrap(s, 74))  # noqa: E731
    ax.text(0, 1.0, "reference", fontsize=7.5, color=GREY, transform=ax.transAxes, va="top")
    ax.text(0.14, 1.0, wrap(c["text"]), fontsize=8.5, transform=ax.transAxes, va="top")
    ax.text(0, 0.70, "heard", fontsize=7.5, color=GREY, transform=ax.transAxes, va="top")
    ax.text(0.14, 0.70, wrap(heard), fontsize=8.5, transform=ax.transAxes, va="top", color=BLUE)
    for i, (label, e) in enumerate((("letter by letter as typed", raw), ("one form of the full stop", strict),
                                    ("no marks, no capitals, one «և»", V.word_errors(a, b)))):
        ax.text(0.14, 0.38 - i * 0.15, label, fontsize=8, transform=ax.transAxes, va="top")
        ax.text(0.62, 0.38 - i * 0.15, f"{e} of {n} words wrong", fontsize=8, transform=ax.transAxes, va="top",
                fontweight="bold", color=RED if e > 1 else GREEN)
    save(fig, "v12_14_three_scores")


def fig15():
    q = json.loads((V.DATA / "questions.json").read_text(encoding="utf-8"))["questions"]["ararat"]
    sound, rate = V.read_wav(V.DATA / q["wav"])
    middle_ = int(np.argmax(np.abs(sound[8000:24000]))) + 8000
    parts = [(0, len(sound), f"the whole question: {len(sound) / rate:.1f} s"), (middle_ - 320, middle_ + 320, "40 ms of it"),
             (middle_ - 16, middle_ + 16, "2 ms of it: 32 numbers")]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.5), gridspec_kw={"wspace": 0.12})
    for k, (ax, (a, b, title)) in enumerate(zip(axes, parts)):
        x = np.arange(a, b)
        ax.plot(x, sound[a:b], color=BLUE, lw=(0.4, 0.9, 0.7)[k], marker="o" if k == 2 else None, ms=2.6)
        ax.set(xlim=(a, b), xticks=[], yticks=[])
        ax.set_title(title, fontsize=7.5)
        ax.spines[:].set_visible(True)
        ax.spines[:].set_color("#bbbbbb")
        if k < 2:                                                      # the red window is the next picture
            ax.axvspan(parts[k + 1][0], max(parts[k + 1][1], parts[k + 1][0] + (b - a) // 90), color=RED, alpha=0.45, lw=0)
    axes[0].set_xlabel(f"{len(sound):,} numbers", fontsize=7.5)
    axes[2].set_xlabel(", ".join(str(v) for v in sound[middle_ - 16:middle_ - 12]) + ", ...", fontsize=7.5)
    log.info(f"{len(sound)} samples, {2 * len(sound) / 1000:.0f} KB")
    save(fig, "v12_15_sound")


def box(ax, x, y, w, h, text, color, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=color + "22", ec=color, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", **{"fontsize": 7.5, **kw})


def arrow(ax, a, b, color="#444444", **kw):
    ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.0, "shrinkA": 0, "shrinkB": 0, **kw})


def fig16():
    q = json.loads((V.DATA / "questions.json").read_text(encoding="utf-8"))["questions"]["ararat"]
    sound, _ = V.read_wav(V.DATA / q["wav"])
    wave_ = sound[::60] / np.abs(sound).max()
    fig, ax = plt.subplots(figsize=(5.5, 2.15))
    ax.set(xlim=(0, 11.4), ylim=(0, 4.3))
    ax.axis("off")

    def picture(x, y, w):                                              # sound, cut into short pieces
        ax.plot(np.linspace(x, x + w, len(wave_)), y + 0.42 * wave_, color=BLUE, lw=0.4)
        for cut in np.linspace(x, x + w, 11):
            ax.plot([cut, cut], [y - 0.5, y + 0.5], color="#bbbbbb", lw=0.6)

    for y, name, model, color in ((3.3, "speech to text", "a model that\nwrites text", BLUE), (1.0, "text to speech", "a model that\nwrites sound", RED)):
        ax.text(0, y + 0.72, name, fontsize=8, fontweight="bold", color=color)
        box(ax, 4.0, y - 0.55, 2.2, 1.1, model, color)
        arrow(ax, (3.2, y), (3.95, y))
        arrow(ax, (6.25, y), (7.0, y))
        ax.annotate("", (4.5, y - 0.56), (5.7, y - 0.56), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.9, "connectionstyle": "arc3,rad=-0.55"})
        ax.text(5.1, y - 1.12, "one piece after another", fontsize=6.3, color=color, ha="center")
    picture(0.1, 3.3, 3.0)
    picture(7.3, 1.0, 3.0)
    for y, x0, words in ((3.3, 7.1, ("Վաղն", "առավոտյան", "...")), (1.0, 0.1, ("Այո,", "կերևա։"))):
        x = x0
        for word in words:
            w = 0.3 + 0.19 * len(word)
            box(ax, x, y - 0.25, w, 0.5, word, ORANGE)
            x += w + 0.12
    for k in range(10):                                                # the sound tokens under the finished sound
        ax.text(7.45 + k * 0.3, 0.32, "▪", fontsize=7, color=RED, ha="center")
    ax.text(8.8, 0.0, "25 sound tokens a second", fontsize=6.3, color=RED, ha="center", va="center")
    save(fig, "v12_16_inside")


def fig17():
    fig, ax = plt.subplots(figsize=(5.5, 2.35))
    ax.set(xlim=(0, 11), ylim=(0, 4.7))
    ax.axis("off")
    top = [("microphone", "32 ms blocks,\nalways on", GREY), ("detector", "is anyone\nspeaking?", GREEN), ("speech to text", "after 500 ms\nof silence", BLUE), ("the agent", "and its tools", ORANGE)]
    bottom = [("loudspeaker", "plays what\nis waiting", GREY), ("text to speech", "one sentence\nat a time", RED), ("sentences", "cut at ։ : . ? !", ORANGE)]
    for k, (name, note, color) in enumerate(top):
        x = 0.05 + k * 2.8
        box(ax, x, 3.15, 2.4, 0.75, name, color)
        ax.text(x + 1.2, 2.98, note, fontsize=6.3, color="#555555", ha="center", va="top")
        if k:
            arrow(ax, (x - 0.38, 3.52), (x - 0.03, 3.52))
    for k, (name, note, color) in enumerate(bottom):
        x = 0.05 + k * 4.2
        box(ax, x, 0.75, 2.4, 0.75, name, color)
        ax.text(x + 1.2, 0.6, note, fontsize=6.3, color="#555555", ha="center", va="top")
        if k:
            arrow(ax, (x - 0.03, 1.12), (x - 1.77, 1.12))
    arrow(ax, (9.6, 2.35), (9.6, 1.55))
    ax.annotate("", (2.2, 1.56), (3.8, 2.35), arrowprops={"arrowstyle": "-|>", "color": "#D90012", "lw": 1.3, "ls": "--"})
    ax.annotate("", (5.3, 1.56), (4.3, 2.35), arrowprops={"arrowstyle": "-|>", "color": "#D90012", "lw": 1.3, "ls": "--"})
    ax.text(5.35, 2.05, "the user speaks while the bot\nis talking: stop all of this", fontsize=6.4, color=RED, fontweight="bold", va="center")
    ax.text(0.05, 4.2, "the user's turn", fontsize=7.5, color=GREY)
    ax.text(0.05, 1.68, "the bot's turn", fontsize=7.5, color=GREY)
    save(fig, "v12_17_loop")


def fig18():
    data = json.loads((V.HERE.parent / "interview_prep" / "speech_test" / "results" / "terms.json").read_text(encoding="utf-8"))["terms"]
    names = {"scribe_v2": "Scribe v2", "gemini_3_flash": "Gemini 3 Flash", "mai_transcribe": "MAI 2.5", "nvidia_laptop": "NVIDIA, laptop"}
    shown = ["split", "train, test", "Optuna", "exploration exploitation", "dataset", "Adjusted Rand Index"]
    fig, ax = plt.subplots(figsize=(5.6, 2.15))
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(-0.7, len(shown) + 1.5))
    xs = (0.24, 0.43, 0.64, 0.82)
    short = {"exploration exploitation": "in English", "exploration-exploitation": "in English", "Adjusted Rand Index": "in English", "էքստորոշեն էքստոյթթեշն": "էքստորոշեն..."}
    for x, name in zip(xs, names.values()):
        ax.text(x, len(shown) + 0.75, name, fontsize=7.3, fontweight="bold")
    ax.text(0, len(shown) + 0.75, "said", fontsize=7.3, fontweight="bold")
    for k, term in enumerate(shown):
        y, row = len(shown) - 0.2 - k, next(t for t in data if t["term"] == term)
        ax.plot([0, 1], [y + 0.62] * 2, color="#cccccc", lw=0.5)
        ax.text(0, y, term.replace("exploration exploitation", "exploration\nexploitation").replace("Adjusted Rand Index", "Adjusted\nRand Index"), fontsize=6.6, va="center")
        for x, name in zip(xs, names):
            wrote, heard = row[name]["wrote"], row[name]["heard"]
            ax.text(x, y, short.get(wrote, wrote), fontsize=6.8, va="center", color="black" if heard else RED, fontweight="normal" if heard else "bold")
    ax.plot([0, 1], [0.42] * 2, color="black", lw=0.7)
    ax.text(0, -0.2, "heard, of 9 terms", fontsize=7.3, fontweight="bold", va="center")
    for x, name in zip(xs, names):
        ax.text(x, -0.2, sum(t[name]["heard"] for t in data), fontsize=8, fontweight="bold", va="center")
    save(fig, "v12_18_own_speech")


def fig20():
    call = load("v12_live_cost.json")
    dollars = [spent for _, spent in call["turns"]]
    n, end = len(dollars), call["interview_ends_after_turn"]
    x = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    ax.axvspan(0, end, color=LIGHT, lw=0)
    ax.plot(x, dollars, color=RED, lw=1.8)
    ax.plot(x, x * dollars[0], color=GREY, lw=1.2, ls="--")
    ax.annotate(f"${dollars[-1]:.2f}", (n, dollars[-1]), (-4, 0), textcoords="offset points", ha="right", va="center", color=RED, weight="bold")
    ax.annotate(f"${dollars[end - 1]:.2f}", (end, dollars[end - 1]), (4, -7), textcoords="offset points", color=RED, weight="bold")
    ax.text(n, 0.30, "if every turn cost\nas much as the first", ha="right", va="top", color="#555555", fontsize=6.5)
    ax.text(end / 2, 1.25, "interview", rotation=90, ha="center", va="top", fontsize=6.5, color="#555555")
    ax.text(end + 4, 1.25, "only goodbyes", ha="left", va="top", fontsize=6.5, color="#555555")
    ax.set(xlabel="turns of the interviewer", ylabel="dollars so far", xlim=(0, n + 1), ylim=(0, 1.3))
    save(fig, "v12_20_live_cost")


def fig21():
    q = json.loads((V.DATA / "questions.json").read_text(encoding="utf-8"))["questions"]["ararat"]
    file = (V.DATA / q["wav"]).read_bytes()
    channels, rate, bits = (int.from_bytes(file[a:b], "little") for a, b in ((22, 24), (24, 28), (34, 36)))
    sound, _ = V.read_wav(V.DATA / q["wav"])
    start = int(np.argmax(np.abs(sound[8000:24000]))) + 8000 - 16           # the same numbers as on the right of figure 15
    numbers = [f"{x:,}" for x in sound[start:start + 5]] + ["..."]
    fig, ax = plt.subplots(figsize=(5.6, 1.35))
    ax.axis("off")
    ax.set(xlim=(0, 14), ylim=(0, 3.1))

    def row(y, x0, name):
        ax.text(0, y + 0.45, name, fontsize=10, fontweight="bold", va="center")
        for k, number in enumerate(numbers):
            x = x0 + k * 1.3
            ax.add_patch(FancyBboxPatch((x, y), 1.2, 0.9, boxstyle="round,pad=0,rounding_size=0.12", fc="#dbe4f7", ec=BLUE, lw=0.7))
            ax.text(x + 0.6, y + 0.45, number, ha="center", va="center", fontsize=6.1)

    row(1.95, 6.2, "PCM")
    row(0.35, 6.2, "WAV")
    ax.add_patch(FancyBboxPatch((1.4, 0.35), 4.65, 0.9, boxstyle="round,pad=0,rounding_size=0.12", fc="#fdebc4", ec=ORANGE, lw=1.0))
    ax.text(3.72, 0.8, f"{channels} channel, {rate:,} a second,\n{bits} bits (2 bytes) each", ha="center", va="center", fontsize=6.6)
    ax.text(3.72, 0.02, "the label: 44 bytes", ha="center", va="center", fontsize=6.5, color="#555555")
    ax.text(10.1, 0.02, f"the sound: {len(sound):,} numbers, {2 * len(sound):,} bytes", ha="center", va="center", fontsize=6.5, color="#555555")
    save(fig, "v12_21_pcm_wav")


WRITE, MAKE, HEAR, SENTENCES = 1, 2, 4, 3       # seconds for one sentence, and how many: round numbers for figures 22 and 23


def timeline(rows, first_sound, name):
    """rows: what each of the three does, as the start of every sentence and its length."""
    colors = (RED, BLUE, ORANGE)
    fig, ax = plt.subplots(figsize=(5.7, 1.4))
    for y, (label, starts, length) in zip((2, 1, 0), rows):
        for k, start in enumerate(starts):
            ax.barh(y, length, left=start, height=0.62, color=colors[k], alpha=0.85, ec="white", lw=1.2)
            ax.text(start + length / 2, y, str(k + 1), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax.text(-0.3, y, label, ha="right", va="center", fontsize=7.5)
    ax.axvline(first_sound, color="#333333", lw=1, ls="--")
    ax.text(first_sound, 2.52, f"first sound: {first_sound} s", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    end = SENTENCES * (WRITE + MAKE + HEAR)
    ax.set(xlim=(0, end + 0.2), ylim=(-0.45, 2.5), yticks=[], xticks=range(0, end + 1, 1 if end < 15 else 3), xlabel="seconds since the question was understood")
    ax.spines["left"].set_visible(False)
    save(fig, name)


def fig22():
    writes = [k * WRITE for k in range(SENTENCES)]
    makes = [SENTENCES * WRITE + k * MAKE for k in range(SENTENCES)]
    first = SENTENCES * (WRITE + MAKE)
    hears = [first + k * HEAR for k in range(SENTENCES)]
    timeline([("the model writes", writes, WRITE), ("the voice makes sound", makes, MAKE), ("the user hears", hears, HEAR)], first, "v12_22_whole_first")


def fig23():
    writes, makes, hears = [], [], []
    for k in range(SENTENCES):
        writes.append(k * WRITE)
        makes.append(max(writes[k] + WRITE, makes[-1] + MAKE if makes else 0))        # when it is written and the voice is free
        hears.append(max(makes[k] + MAKE, hears[-1] + HEAR if hears else 0))          # when it is made and the one before has been heard
    timeline([("the model writes", writes, WRITE), ("the voice makes sound", makes, MAKE), ("the user hears", hears, HEAR)], hears[0], "v12_23_by_sentence")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    figures = {k[3:]: f for k, f in globals().items() if k.startswith("fig") and k[3:].isdigit()}
    for number in [a for a in sys.argv[1:] if a.isdigit()] or figures:
        figures[number]()
