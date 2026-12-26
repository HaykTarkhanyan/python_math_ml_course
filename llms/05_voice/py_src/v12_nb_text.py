"""The cells of 12_voice_solution.ipynb: text and code, in order. build_voice_nb.py turns them into the notebook.
Numbers in the text come from results/*.json of 2026-12-22 and are printed by a cell next to them."""


def write(md, code, show):
    # ==================================================================================== intro
    md(r"""
# Voice in and out

*Video 12. Worked demo; slides: `12_voice.pdf`.*

In video 05 we wrote an agent: a model, a tool and a loop. Today it gets ears and a mouth, in Armenian. The first version works
in ten minutes and feels broken. Most of the session is about why, and what to do about it.

1. **Sound** (A): what a clip is for a program.
2. **The first cascade** (B): speech to text, the loop, text to speech.
3. **Where the seconds go** (C), and **streaming** (D).
4. **Whose turn is it?** (E): noticing that somebody speaks, and that they have finished.
5. **Barge-in** (F): letting the user interrupt, and the bot that interrupts itself.
6. **One model instead of three** (G): speech to speech.
7. **Can it hear Armenian?** (H) and **can it speak it?** (I): numbers, with their uncertainty.

> **Running it.** Every part works on recorded clips. Cells marked **LIVE** use your microphone and speakers: wear
> headphones. The repeated paid measurements were made once, on 22 December 2026 in Yerevan, by `py_src/v12_runs.py`, and the
> notebook reads their results; the few calls it makes itself cost about 3 cents. Your times will differ: they depend on
> the network, the hour and the providers.

> **The spoken questions are synthetic.** A text-to-speech voice reads them. That is fine for timing, and useless for measuring
> how well a model hears people, so part H uses recordings of people.
""")
    md("## 0. Setup")
    code(r"""
# ~10 s
import asyncio
import json
import os
import re
import sys
import time
import queue
import threading
import warnings
from collections import deque, defaultdict
from datetime import date

import numpy as np
import plotly.graph_objects as go
from IPython.display import Audio, Markdown, display
from rapidfuzz.distance import Levenshtein

import voice_lib                       # reading and writing WAV files, resampling, the cost ledger
from voice_lib import DATA, RESULTS, WEATHER_TOOL, log_call, read_wav, resample, spent, wav_bytes

warnings.filterwarnings("ignore", category=FutureWarning)
client = voice_lib.connect()           # the OpenRouter client of video 04, with the openai SDK; no other key today
at_start = spent()

EARS = "elevenlabs/scribe-v2"                  # speech to text
LLM = "deepseek/deepseek-v4.1-flash"           # the model in the loop: part C says why
VOICE_MODEL = "google/gemini-3.8-flash-tts"    # text to speech
VOICE = "Sadaltager"
NO_THINKING = {"reasoning": {"effort": "none"}}   # thinking is silence


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))["questions"]
for name, q in questions.items():
    print(f"{name:8} {q['seconds']:>4} s  {q['text']}")
""")

    # ==================================================================================== A
    md(r"""
---
## A. Sound is a list of numbers

16,000 numbers a second, each the position of the microphone's membrane at that moment.

> **Work it out before you run.** The question below takes 2.3 seconds. How many numbers is that? At two bytes each, how many kilobytes?
""")
    code(r"""
question, rate = read_wav(DATA / questions["ararat"]["wav"])
print("samples:", len(question), "| per second:", rate, "| seconds:", round(len(question) / rate, 2))
print("ten of them:", question[8000:8010])

fig = go.Figure(go.Scatter(x=np.arange(0, len(question), 20) / rate, y=question[::20], line=dict(color="#0033A0", width=1)))
fig.update_layout(height=220, margin=dict(l=10, r=10, t=30, b=10), title=questions["ararat"]["text"], xaxis_title="seconds")
fig.show()
Audio(question, rate=rate)
""")
    md(r"""
**LIVE.** Record yourself for five seconds. `sounddevice` talks to the microphone of the computer where Python runs, so this
works in a local notebook and not on Colab.
""")
    code(r"""
# LIVE, 5 s: speak after you run it
import sounddevice as sd

print("microphone:", sd.query_devices(kind="input")["name"])
mine = sd.rec(5 * 16000, samplerate=16000, channels=1, dtype="int16")
sd.wait()
mine = mine[:, 0]
Audio(mine, rate=16000)
""", live=True)

    # ==================================================================================== B
    md(r"""
---
## B. The first cascade

**Call 1: ears.** The clip goes up as a WAV file, text comes back.
""")
    code(r"""
# ~1 s, $0.0002
reply = client.audio.transcriptions.create(
    model=EARS,
    file=("clip.wav", wav_bytes(question, 16000)),
    language="hy",
)
print("sent:    ", questions["ararat"]["text"])
print("heard:   ", reply.text)
print("usage:   ", {k: v for k, v in reply.model_dump()["usage"].items() if v is not None})
log_call("hear", EARS, reply.model_dump()["usage"]["cost"])
""")
    md(r"""
**Call 2: the loop.** This is `agent()` from video 05. Two things changed: the recorder is gone, and the system prompt has
new rules, because this answer will be heard, not read.
""")
    show("run_tool", "system_prompt", before=r'''
VOICE_RULES = ("Your answer is read aloud by a voice. Answer in Armenian, in one or two short sentences. "
               "No lists, no markdown, no links. Write numbers and units as Armenian words, "
               "and English words in Armenian letters.")
''')
    show("agent")
    code(r"""
# ~4 s, $0.0002
answer = agent(reply.text, note=lambda event, value: print(f"   {event}: {value}"))
""")
    md(r"""
Without the voice rules the same loop writes for a screen. Read the next answer aloud and you will hear the problem.
""")
    code(r"""
# ~4 s, $0.0003
written = agent(reply.text, rules="Answer in Armenian.")
print(written)
print(f"\n{len(written)} characters against {len(answer)}; at about 14 characters a second, "
      f"{len(written) / 14:.0f} s of speech against {len(answer) / 14:.0f} s")
_ = (RESULTS / "v12_for_the_ear.json").write_text(json.dumps({"written": written, "voice": answer}, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
""")
    md(r"""
**Call 3: the mouth.** Text goes up, raw sound comes back: 24,000 numbers a second.
""")
    show("speak")
    code(r"""
# ~3 s, $0.002
t0 = time.perf_counter()
arrived = []
sound = b""
for piece in speak(answer):
    sound += piece
    arrived.append((time.perf_counter() - t0, len(sound) / 48000))
print(f"first piece after {arrived[0][0]:.2f} s; all {arrived[-1][1]:.1f} s of sound after {arrived[-1][0]:.2f} s")
Audio(np.frombuffer(sound, dtype=np.int16), rate=24000)
""")
    md(r"""
Look at the two times. We asked for a stream and got one, but almost nothing happens until the end: through OpenRouter this
voice **makes the whole clip first and then sends it**. Remember this for part D.

---
## C. Where the seconds go

The simplest version first: every stage waits for the one before it. `turn_in_order` puts the three calls together, and a stopwatch
writes down when each thing happened.

> **Predict before you run.** Ears, model, tool, mouth: which one will take the longest? Write your order down. The answer is in the
> second cell after this one, and five runs of it a little later.
""")
    show("hear", "Stopwatch", "note_tools", "turn_in_order")
    code(r"""
# ~8 s, $0.003
turn, sound = turn_in_order(question)
print("heard:", turn["heard"])
print("said: ", turn["said"])
for what, seconds in turn["times"].items():
    print(f"   {seconds:6.2f} s  {what}")
Audio(np.frombuffer(sound, dtype=np.int16), rate=24000)
""")
    md(r"""
**Read what it heard, every time.** This is a turn from an earlier execution of this notebook, with the same clip:
""")
    code(r"""
bad = load("v12_misheard.json")
print("asked:", bad["asked"])
print("heard:", bad["heard"])
print("said: ", bad["said"])
""")
    md(r"""
"Will it be visible" became "did it eat", "tomorrow" became "early", and the bot answered about **today**, without any doubt in its voice.
The same clip was heard correctly in all 22 timed runs. A cascade at least leaves the transcript, so you can find out.

One run proves nothing: the network has moods. The table below is five runs of three questions. We add **0.5 s** to every
time: before any of this starts, the program has to be sure that you have finished talking (part E).
""")
    code(r"""
runs = [r for r in load("v12_cascade.json")["runs"] if "tool_error" not in r]
WAIT = 0.5


def total(r):
    return r["times"]["first_sound"] + WAIT


def without_tool(r):
    # the weather service took 2 to 14 seconds on that day, and no version of ours changes that
    t = r["times"]
    return total(r) - (t["tool_done"] - t["tool_asked"] if "tool_asked" in t else 0)


def runs_of(kind, name):
    return sorted((r for r in runs if r["kind"] == kind and r["question"] == name), key=without_tool)


def table(kinds):
    rows = ["| version | " + " | ".join(QUESTION_NAMES.values()) + " |", "|---|" + "---|" * len(QUESTION_NAMES)]
    for kind, label in kinds.items():
        cells = []
        for name in QUESTION_NAMES:
            mine = runs_of(kind, name)
            ours = [without_tool(r) for r in mine]
            cell = f"**{ours[len(ours) // 2]:.1f} s** ({ours[0]:.1f} to {ours[-1]:.1f})"
            if name != "sky":
                cell += f"; with the tool {np.median([total(r) for r in mine]):.1f} s"
            cells.append(cell)
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    display(Markdown("Seconds from the end of the question to the first sound, **the weather tool's own time left out**: "
                     "middle run (fastest to slowest):\n\n" + "\n".join(rows)))


QUESTION_NAMES = {"sky": "no tool", "ararat": "one call", "warmer": "two calls"}
table({"one_after_another": "one after another"})
""")
    code(r"""
def stages(run):
    # how long each stage of one run took
    t = run["times"]
    ready = t.get("first_sentence", t.get("answered"))
    out = [("waiting", WAIT), ("speech to text", t["heard"])]
    if "tool_asked" in t:
        out += [("model", t["tool_asked"] - t["heard"]), ("tool", t["tool_done"] - t["tool_asked"]), ("model", ready - t["tool_done"])]
    else:
        out += [("model", ready - t["heard"])]
    return out + [("text to speech", t["first_sound"] - ready)]


COLORS = {"waiting": "#cccccc", "speech to text": "#0033A0", "model": "#F2A800", "tool": "#2E8B57", "text to speech": "#D90012"}


def waterfall(kinds):
    fig, seen = go.Figure(), set()
    for name in QUESTION_NAMES:
        for kind, label in kinds.items():
            mine = runs_of(kind, name)
            for stage, seconds in stages(mine[len(mine) // 2]):
                fig.add_bar(y=[[QUESTION_NAMES[name]], [label]], x=[seconds], orientation="h", marker_color=COLORS[stage],
                            name=stage, legendgroup=stage, showlegend=stage not in seen, text=f"{seconds:.1f}",
                            hovertemplate=f"{stage}: %{{x:.2f}} s<extra></extra>")
                seen.add(stage)
    fig.update_layout(barmode="stack", height=120 + 34 * len(kinds) * 3, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis_title="seconds to the first sound (the middle run)", legend=dict(orientation="h", y=1.15))
    fig.update_yaxes(autorange="reversed")
    fig.show()


waterfall({"one_after_another": "one after another"})
""")
    md(r"""
In the run of 22 December the plain question took about 7.5 s, and almost 5 of them were the **voice**. The language model, most
people's first guess, needed about 1.5 s. The **weather service** is a lottery: between 1.6 and 10 seconds for one city. We cannot fix
it from here, so the tables from now on leave its time out.

**The model in the loop.** Video 05 used GPT-4o mini. For Armenian speech we need short, correct Armenian and a fast first word,
so three models answered the same five questions once each:
""")
    code(r"""
by_model = defaultdict(dict)
for r in load("v12_llm.json")["runs"]:
    by_model[r["model"]][r["question"]] = r
for model, answers in by_model.items():
    quick = np.median([answers[q]["first_word"] for q in ("sky", "gradient", "second_city")])
    print(f"\n{model}: first word after {quick:.2f} s without a tool, ${sum(r['cost'] for r in answers.values()) / 5:.5f} an answer")
    for q in ("gradient", "warmer"):
        print("  ", answers[q]["answer"])
""")
    md(r"""
DeepSeek V4.1 Flash starts as fast as GPT-4o mini, costs a third of Gemini 3 Flash, and is the only one whose definition of a gradient is
right (GPT-4o mini forgets the direction, Gemini wanders off to colours). Five questions, one run each: enough to choose a model for
today, not enough to rank them. Its weak spot showed up later: in 12 of 70 spoken answers it put a question mark into a statement, and the
voice reads that as a question. And in 6 of the 66 timed answers it wrote «zero» in Arabic script, in the middle of an Armenian sentence.
Gemini 3 Flash is the one to try if that bothers you.

---
## D. Streaming

The loop again, but the answer leaves it in pieces, while the model is still writing.
""")
    show("agent_stream")
    code(r"""
# ~2 s, $0.0001: the pieces as they come
t0 = time.perf_counter()
for piece in agent_stream("Ինչո՞ւ է երկինքը կապույտ։"):
    print(f"[{time.perf_counter() - t0:.2f}]{piece}", end="")
""")
    md(r"""
A voice cannot read half a word, so we collect the pieces into **sentences** and send each one as soon as it is complete.

> **Predict before you run.** Below the function, an English and an Armenian text of two sentences each are split. First with `. ! ?`, as
> every tutorial does. How many sentences will that find in the Armenian text?
""")
    show("sentences", before='LATIN_ENDS, ARMENIAN_ENDS = ".!?", "։:.!?"')
    code(r"""
def in_pieces(text, size=4):
    return (text[i:i + size] for i in range(0, len(text), size))


english = "Yes, it will. There are almost no low clouds."
armenian = "Այո, կերևա։ Ցածր ամպեր գրեթե չկան։"
for text in (english, armenian):
    print("looking for . ! ?    :", list(sentences(in_pieces(text), LATIN_ENDS)))
    print("looking for ։ as well:", list(sentences(in_pieces(text), ARMENIAN_ENDS)), "\n")
""")
    md(r"""
With the usual marks the Armenian answer is **one** sentence, so nothing is sent until the model has finished, and streaming
gains nothing. No error, no warning. This is not only our toy: the two sentence splitters that come with LiveKit Agents, the
framework at the end of this session, do the same.
""")
    code(r"""
check = load("v12_livekit_splitter.json")
print("LiveKit Agents", check["livekit_agents"], "| sentences in each text:", check["true_sentences"])
for name, found in check["found"].items():
    print(f"   {name:30} English {found['english']}   Armenian {found['armenian']}")
""")
    md(r"""
The last piece: ask for the sound of every sentence as soon as the sentence exists, and play the sounds in order.
""")
    show("take", "speak_ahead", before="VOICES_AT_ONCE = 1      # OpenRouter refused two voice requests at once with $2.50 on the account\n"
                                     "FREE_VOICE = threading.Semaphore(VOICES_AT_ONCE)")
    md(r"""
Now the whole turn again. Compare it with `turn_in_order`: the same steps, but nothing waits for the end of the step before it.
""")
    show("hole", "turn_streamed")
    code(r"""
SHORT_FIRST = VOICE_RULES + " Begin with a complete sentence of four to eight words, then add one more short sentence."

# ~6 s, $0.003
turn, sound = turn_streamed(question, rules=SHORT_FIRST)
print("said:", turn["said"])
for what, seconds in turn["times"].items():
    print(f"   {seconds:6.2f} s  {what}")
print("sentences ready at", [p["ready"] for p in turn["spoken"]], "| silence inside the answer:", turn["hole"], "s")
Audio(np.frombuffer(sound, dtype=np.int16), rate=24000)
""")
    md(r"""
All versions, each changing one thing.

> **Predict before you run.** One after another, the question without a tool took 7.5 s. What is left when we stream? And when the first
> sentence is short as well?
""")
    code(r"""
VERSIONS = {"one_after_another": "one after another", "streamed": "streamed", "short_first": "+ short first sentence",
            "short_first_latin": "same, but splitting on . ! ?", "short_first_lite": "+ the faster voice model"}
table(VERSIONS)
waterfall(VERSIONS)
holes = {label: [r["hole"] for r in runs if r["kind"] == kind and "hole" in r] for kind, label in VERSIONS.items()}
for label, h in holes.items():
    if h:
        print(f"{label:30} silence inside the answer: middle {np.median(h):.1f} s, longest {max(h):.1f} s")
""")
    md(r"""
What each step bought on 22 December, for the question without a tool: 7.5 s one after another, 7.0 s streamed, 4.7 s with a short first
sentence, 2.8 s with the faster voice model.

- **Streaming alone gains little here.** The model writes fast; the voice still waits for the whole first sentence.
- **A short first sentence** costs one line in the prompt. It has a price: if it is too short, it ends before the second one is ready and
  the listener hears a hole (0.7 s at worst here), and the model sometimes fills it by repeating the question.
- **Splitting on the wrong marks** throws most of that away: 1.1 to 1.6 s in the middle run of each question.
- **The faster voice model** really streams, so its delay does not grow with the text. It has a voice with the same name. Is it as good?
  Listen to both:
""")
    code(r"""
print("Gemini 3.8 Flash TTS (the voice of today):")
display(Audio(str(DATA / "answers" / "voice_flash.mp3")))
print("Gemini 3.8 Flash-Lite TTS (starts after about 0.6 s, two thirds of the price):")
display(Audio(str(DATA / "answers" / "voice_flash_lite.mp3")))
""")
    md(r"""
---
## E. Whose turn is it?

A **voice activity detector** (VAD) gives one number for every 32 ms: how much this sounds like speech. Silero's is a small
network that runs here, on the CPU.
""")
    show("speech_curve", "pauses", before="VAD_CHUNK = 512                 # samples: 32 ms at 16 kHz")
    code(r"""
# ~5 s
from silero_vad import load_silero_vad

vad = load_silero_vad()
clips = json.loads((DATA / "clips.json").read_text(encoding="utf-8"))["clips"]
clip = next(c for c in clips if c["id"] == "f27")
speech, _ = read_wav(DATA / clip["wav"])
curve = speech_curve(speech, vad)
print("pauses inside the sentence, ms:", pauses(curve))

fig = go.Figure()
fig.add_scatter(x=np.arange(0, len(speech), 40) / 16000, y=speech[::40] / 32768, name="sound", line=dict(color="#0033A0", width=1))
fig.add_scatter(x=np.arange(len(curve)) * 0.032, y=curve, name="speech?", line=dict(color="#D90012", width=2, shape="hv"))
fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), title=clip["text"], xaxis_title="seconds")
fig.show()
Audio(speech, rate=16000)
""")
    md(r"""
How long must a silence be before we decide that the turn is over? Too short, and we cut people off in the middle of a
sentence. Too long, and we add that wait to **every** answer.

> **Predict before you run.** 40 sentences, read aloud. How many of them does a wait of 200 ms cut off in the middle? And 500 ms?
""")
    code(r"""
for s in load("v12_vad.json")["sweep"]:
    print(f"wait {s['wait_ms']:>5} ms: {s['cut_off']} of {s['of']} sentences cut off, {s['wait_ms'] / 1000:.1f} s added to every answer")
""")
    md(r"""
These are people **reading** a sentence they can see. Somebody who is thinking while they talk stops for much longer, so the real
numbers are worse: try it live in part F by stopping in the middle of a sentence. We use 500 ms, the value in OpenAI's own
example.

---
## F. Barge-in

People interrupt. When the user starts talking, four things must stop: the **sound** that is playing, the sound that is
**waiting**, the **work** still running behind it, and the **history**: the model must believe it said only what was heard.
""")
    show("Speaker")
    show("microphone", "answer_aloud", "converse", before="LETTERS_PER_SECOND = 14.6      # our voice: the middle of 142 answers")
    md(r"""
**LIVE.** A conversation of one minute. Wear headphones. Things to try: interrupt a long answer; stop in the middle of a
sentence and see whether it waits; ask «ի՞նչ ասացիր» after interrupting.
""")
    code(r"""
# LIVE, 60 s, about 2 cents
speaker = Speaker()
history = converse(microphone(60), speaker)
speaker.finish()
""", live=True)
    md(r"""
**Why headphones?** Without them the microphone hears the bot too. We simulated that: a quiet room, the bot's voice coming back
later, quieter and blurred, and a user who starts to talk after three seconds. Twenty pairs of clips for each loudness.
""")
    code(r"""
runs_b = load("v12_bargein.json")["runs"]
print("the bot's echo, against the user's voice | the bot interrupted itself, of 20")
for level in (None, -40, -30, -20, -10):
    counts = [sum(r["false"] for r in runs_b if r["echo_db"] == level and r["threshold"] == t) for t in (0.5, 0.9)]
    label = "headphones, no echo" if level is None else f"{10 ** (-level / 20):.0f} times quieter"
    print(f"   {label:22} detector at 0.5: {counts[0]:2}    detector at 0.9: {counts[1]:2}")
""")
    md(r"""
A stricter detector hardly helps, because the echo **is** speech. The fix is to remove the echo: headphones, or the echo
cancellation that browsers and phones apply to a call, which knows what the loudspeaker is playing and subtracts it. That is one
reason why real voice agents live in a browser or on a phone line.

---
## G. One model instead of three

A **speech-to-speech** model takes sound and returns sound. One connection stays open, events travel both ways, and the
model itself decides when you have finished. The tool is the same function. First what we tell it at the start:
""")
    show("realtime_session", "realtime_cost", before='REALTIME, REALTIME_PRICES = voice_lib.REALTIME, voice_lib.REALTIME_PRICES')
    md(r"""
Then our side of the line: ten times a second we send a tenth of a second of sound, and we keep sending when nobody speaks. The rest is
a log of what happened when. Skim it.
""")
    show("OpenLine", before="import base64\nimport itertools")
    md(r"""
**Read this one carefully.** `on_event` is the list of everything the model can tell us, and what we do about it: a piece of its voice, a
request for a tool, "I have finished", what it heard, an error.
""")
    show("RealtimeTurn")
    md(r"""
And one question from start to end: open the line, say what the model has to know, talk and listen at the same time.
""")
    show("realtime_turn")
    code(r"""
# ~15 s, $0.005; the times count from the end of the question
turn, sound = await realtime_turn(question, "google/gemini-live-1", show=lambda when, kind: print(f"   {when}  {kind}"))
print("\nheard:", turn.get("heard"), "\ntools:", turn["tools"], "\ntimes:", turn["times"])
Audio(np.frombuffer(sound, dtype=np.int16), rate=24000)
""")
    code(r"""
rt = [r for r in load("v12_realtime.json")["runs"] if not {"error", "tool_error", "incomplete"} & set(r)]
rows = ["| | " + " | ".join(QUESTION_NAMES.values()) + " | one answer costs |", "|---|---|---|---|---|"]


def cell(values):
    values = sorted(values)
    return f"**{values[len(values) // 2]:.1f} s** ({values[0]:.1f} to {values[-1]:.1f})" if len(values) > 1 else f"**{values[0]:.1f} s** (1 run)"


for kind, label in (("short_first", "cascade, our voice"), ("short_first_lite", "cascade, faster voice")):
    cost = np.mean([r["cost"] for r in runs if r["kind"] == kind])
    rows.append(f"| {label} | " + " | ".join(cell([total(r) for r in runs_of(kind, q)]) for q in QUESTION_NAMES) + f" | ${cost:.4f} |")
for model in ("google/gemini-live-1", "openai/gpt-realtime-2.1"):
    mine = [r for r in rt if r["model"] == model]
    rows.append(f"| {model} | " + " | ".join(cell([r["times"]["first_sound"] for r in mine if r["question"] == q]) for q in QUESTION_NAMES)
                + f" | ${np.mean([r['cost'] for r in mine]):.4f} |")
display(Markdown("Seconds to the first sound:\n\n" + "\n".join(rows)))
""")
    code(r"""
print("what each one said about Ararat (its sound, written down by a recognizer):\n")
for model in ("google/gemini-live-1", "openai/gpt-realtime-2.1"):
    r = next(r for r in rt if r["model"] == model and r["question"] == "ararat")
    print(model, "|", r["tools"], f"| {r['audio_seconds']} s\n  ", r["heard_by_nvidia"], "\n")
for name in ("gemini-live-1_ararat", "gpt-realtime-2_1_ararat"):
    print(name)
    display(Audio(str(DATA / "answers" / f"{name}.mp3")))
""")
    md(r"""
Without a tool, Gemini Live starts talking after 1.1 s in all five runs: sooner than any of our cascades. With a tool everybody waits for
the same weather service. GPT-Realtime's quick first sound there is "one moment", not the answer; it also asked for the weather **now**
instead of tomorrow, and talked for 21 seconds after being told to use one or two sentences. That is one session per question: it shows
what can happen, not how often.

**Look at the `tools` line of the run above.** If it is empty, the model did not ask for the weather and talked about it anyway. On 22 December
Gemini Live asked in all 12 runs; on 26 December it did not in 2 of 5, and one of those answers was the opposite of the checked ones: cloudy,
probably not visible (`results/v12_realtime_no_tool.json`). The voice sounds equally sure. Only the log tells you, so let your code check it.

What you give up: you cannot choose the voice you like, and when it mishears, the first sign is a strange answer. The endpoint is an alpha,
so this part of the notebook may break first.

Two things show up only in a longer conversation, when we built the live interviewer of our project (`llms/interview_prep/app`):

- **The model does not keep a plan.** It skipped a question, and it said goodbye without the feedback it had been told to give. So the plan is
  ordinary code (`plan.py`), and the model gets one step at a time from it, through a tool.
- **Every turn is billed with the whole conversation before it.** The first turn cost 0.6 cents. Later, a goodbye of two words cost 1.0 to 1.3
  cents, more than a real answer at the start (`results/v12_live_cost.json`).

---
## H. Can it hear Armenian?

Every vendor lists Armenian. The question is how well, and the unit is the **word error rate**: the fewest wrong,
missing and invented words that explain the difference (the edit distance, counted in words), divided by the number of words that were said.

> **Do it by hand first.** Said: «Վաղը ժամը քանիսի՞ն է դասը։» Heard: «Վաղը ժամը քանիսին է դաս։» Five words. How many are wrong if the marks
> count? And if they do not?
""")
    show("tidy", "normalize", "word_errors", before=r'''
HYPHENS = re.compile(r"[-֊‐‑–]")
MARKS = re.compile(r"[՞՛՜՝`։:․.,;!?«»\"“”„()\[\]…]")
''')
    code(r"""
said, heard = "Վաղը ժամը քանիսի՞ն է դասը։", "Վաղը ժամը քանիսին է դաս։"
for label, clean in (("marks count", tidy), ("marks removed", normalize)):
    a, b = clean(said), clean(heard)
    print(f"{label:14} {a}\n{'':14} {b}\n{'':14} {word_errors(a, b)} of {len(a)} words wrong: {word_errors(a, b) / len(a):.0%}\n")
""")
    md(r"""
The same transcript scores 40% or 20%. In Armenian the question mark sits **inside** the word, so one missed mark is one wrong
word. Before you compare two error rates, ask how each was cleaned.

**The test.** 40 sentences read by people, from FLEURS (Google, 2022), with the reference texts corrected by Metric. The clips were
drawn with seed 509 **before** any model heard them. A warning that belongs next to every number below: FLEURS is public, and
several of these models may have trained on it or on its sister recordings, so this is a friendly exam.
""")
    show("error_rate", "interval", "gap_interval", before="SEED = 509")
    code(r"""
hosted = load("v12_stt.json")["runs"]
together = load("v12_stt_providers.json")["runs"]["whisper_v3_together"]
systems = {"ElevenLabs Scribe v2": hosted["scribe_v2"], "Gemini 3 Flash": hosted["gemini_3_flash"],
           "MAI-Transcribe 2.5": hosted["mai_transcribe"], "NVIDIA FastConformer, this laptop": hosted["nvidia"],
           "GPT Transcribe": hosted["gpt_transcribe"], "Deepgram Nova-3": hosted["nova_3"],
           "Whisper large-v3 (served by Together)": together}


def pairs(run, clean="normalized"):
    out = []
    for c in clips:
        a, b = (normalize(c["text"], c["same_thing"]), normalize(run["clips"][c["id"]]["text"], c["same_thing"])) \
            if clean == "normalized" else (tidy(c["text"]), tidy(run["clips"][c["id"]]["text"]))
        out.append((word_errors(a, b), len(a)))
    return out


rows = ["| | wrong words | 95% interval | strict | perfect sentences | $ per hour of speech |", "|---|---|---|---|---|---|"]
hours = sum(c["seconds"] for c in clips) / 3600
for name, run in sorted(systems.items(), key=lambda s: error_rate(pairs(s[1]))):
    p, (low, high) = pairs(run), interval(pairs(run))
    rows.append(f"| {name} | **{error_rate(p):.1%}** | {low:.1%} to {high:.1%} | {error_rate(pairs(run, 'strict')):.0%} | "
                f"{sum(e == 0 for e, n in p)} of 40 | {sum(r['cost'] for r in run['clips'].values()) / hours:.2f} |")
display(Markdown("\n".join(rows)))
""")
    md(r"""
Which differences are real? Two models heard the same sentences, so we resample the sentences and look at the **gap**.

> **Decide before you run.** Look at the table above and pick one pair of models that you would call different, and one pair that you would
> call level.
""")
    code(r"""
for a, b in (("Gemini 3 Flash", "ElevenLabs Scribe v2"), ("NVIDIA FastConformer, this laptop", "ElevenLabs Scribe v2"),
             ("GPT Transcribe", "NVIDIA FastConformer, this laptop"), ("Deepgram Nova-3", "GPT Transcribe")):
    low, high = gap_interval(pairs(systems[a]), pairs(systems[b]))
    verdict = "a real gap" if low > 0 or high < 0 else "cannot tell"
    print(f"{a} minus {b}: {error_rate(pairs(systems[a])) - error_rate(pairs(systems[b])):+.1%}  [{low:+.1%}, {high:+.1%}]  {verdict}")
""")
    md(r"""
Three services are level at about 97 words of 100. The free model on this laptop makes about twice their errors, and still gets 95 of 100.
The top three have reached the **floor of the answer key**: in clip f02 all three hear «կարող է» where the reference says «կարող էր», and in
f10 all three write «միկրոարտահայտությունների» as one word where the reference has two.

Whisper and Nova-3 look terrible. Before we believe that:
""")
    code(r"""
first_try = hosted["whisper_v3"]                       # the provider OpenRouter picked by itself
for label, run in (("the provider we were given", first_try), ("the same model, served by Together", together)):
    empty = sum(not r["text"].strip() for r in run["clips"].values())
    print(f"Whisper large-v3, {label}: {error_rate(pairs(run)):.0%} wrong words, {empty} of 40 transcripts empty")

print("\nDeepgram Nova-3 loses the end of long sentences:")
for i in ("f08", "f22"):
    c = next(c for c in clips if c["id"] == i)
    print("   said: ", c["text"], "\n   heard:", hosted["nova_3"]["clips"][i]["text"])
""")
    md(r"""
**Open the failures before you blame the model.** Whisper's first score was so bad that we looked: half of the transcripts were
empty. The same open model served by another company reads the same clips. Nova-3 does something else: it stops before the
end. A second of silence after the clip did not help, and we do not know the reason.

**And now give them nothing to hear.** Ten seconds of silence, of faint hiss, of electrical hum.

> **Predict before you run.** What should a recognizer answer here? And what will a chat model answer that was asked to write down speech?
""")
    code(r"""
names = {"scribe_v2": "Scribe v2", "gemini_3_flash": "Gemini 3 Flash", "mai_transcribe": "MAI-Transcribe 2.5", "nvidia": "NVIDIA",
         "gpt_transcribe": "GPT Transcribe", "nova_3": "Nova-3", "whisper_v3": "Whisper large-v3"}
for key, heard in load("v12_silence.json")["runs"].items():
    print(names[key])
    for kind, text in heard.items():
        print(f"   {kind:8} {text!r}" if len(text) < 90 else f"   {kind:8} {text}")
""")
    md(r"""
Gemini 3 Flash, level with the best a moment ago, writes a paragraph about Armenian cuisine for ten seconds of silence, and an
Independence Day speech for an electrical hum. It is a chat model that was asked to write, so it writes. The voice activity detector of
part E is the cure: no speech, no request.

---
## I. Can it speak Armenian?

There is no published comparison of Armenian voices that we could find. Two things can be measured cheaply.

**The round trip.** The voice reads 20 of our sentences, a recognizer writes them down, and we count the errors. The same
recognizer also heard **people** read the same sentences, so its own mistakes are the floor.
""")
    code(r"""
tts = load("v12_tts.json")
ids = [c for c in clips if c["id"] in tts["sentences"]]
for label, by_voice, by_people in (
        ("NVIDIA's model listens", lambda i: tts["sentences"][i]["nvidia"], lambda i: hosted["nvidia"]["clips"][i]["text"]),
        ("Scribe v2 listens", lambda i: tts["sentences"][i]["scribe_v2"]["text"], lambda i: hosted["scribe_v2"]["clips"][i]["text"])):
    both = [[(word_errors(normalize(c["text"], c["same_thing"]), normalize(get(c["id"]), c["same_thing"])),
              len(normalize(c["text"]))) for c in ids] for get in (by_voice, by_people)]
    print(f"{label}: {error_rate(both[0]):.1%} wrong when the voice reads, {error_rate(both[1]):.1%} when people read ({len(ids)} sentences)")
characters, seconds = sum(len(c["text"]) for c in ids), sum(tts["sentences"][c["id"]]["seconds"] for c in ids)
print(f"speed: {characters / seconds:.1f} characters a second, {characters / seconds * 60:.0f} a minute")
""")
    md(r"""
**One known mistake.** In a real video this voice read «2 մոդել» as «քսան մոդել», because a 20 followed in the same sentence.
That changes a fact, and no listener can notice it. Was it bad luck?

> **Predict before you run.** We asked for the sentence five more times with the digit and five times with the word. How often does the voice
> say "twenty models" in each case?
""")
    code(r"""
for form in ("digits", "words"):
    takes = [t for t in tts["two_twenty"] if t["form"] == form]
    print(takes[0]["text"])
    for t in takes:
        print("   heard:", t["scribe_v2"]["text"])
Audio(str(DATA / "answers" / "two_twenty_digits_0.mp3"))
""")
    md(r"""
Five takes with the digit: "twenty models" every time, and both recognizers agree. Five takes with the word: "two", every time. So it is not
bad luck, and the fix is free: write small numbers as words. The voice rules in part B already ask for that.

---
## What it cost, and what comes next
""")
    code(r"""
print(f"this run of the notebook: ${spent() - at_start:.3f}")
print(f"everything for video 12:  ${spent():.2f}")
""")
    md(r"""
**A framework.** `livekit_bot/bot.py` is the same agent in LiveKit Agents: the same ears, model, tool and voice in about 40 lines,
because the framework brings the microphone, the turn-taking and barge-in. We still had to give it an Armenian sentence
splitter. Run it in a terminal, with headphones, no server needed:

    uv run --project llms/05_voice/livekit_bot python llms/05_voice/livekit_bot/bot.py console

**Homework.** Record ten sentences of your own, the kind you would really say to an assistant: a question, a date, a name, an
English word. Write down what you said. Run two recognizers on them, one of them NVIDIA's model, which is free and runs on your
computer (`local_ears()` in `py_src/v12_local.py`). Report both error rates with their intervals, show the three worst
sentences, and write one honest paragraph: is the difference real?

**Next: vision and documents (video 13).** A scan is one more thing a computer has to read before it can answer. The same count, on
letters instead of words, will score it.
""")
