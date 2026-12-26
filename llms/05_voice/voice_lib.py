"""Shared code of video 12 (voice in and out): the notebook, py_src/v12_runs.py and py_src/v12_figs.py use it.

The functions are the lesson, so students must see them: py_src/build_voice_nb.py copies their source from this file
into the notebook's cells (inspect.getsource). One source, no drift between what is shown and what was measured.

Everything paid goes through OpenRouter with the openai SDK (DECISIONS #110). Every paid call is written to
results/v12_calls.jsonl, and nothing is called once the ledger reaches CAP dollars.
Keys come from the repository's .env (python-dotenv), never printed.
"""
import asyncio
import base64
import io
import itertools
import json
import os
import queue
import re
import sys
import threading
import time
import wave
from collections import deque
from datetime import date, datetime
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA, RESULTS = HERE / "data", HERE / "results"
LEDGER = RESULTS / "v12_calls.jsonl"
CAP = 1.00                                     # dollars for all of video 12 (Aik, 2026-12-22)
SEED = 509

EARS = "elevenlabs/scribe-v2"                  # speech to text (Q91)
VOICE_MODEL, VOICE = "google/gemini-3.8-flash-tts", "Sadaltager"   # text to speech, no style prompt (Q92, Aik's ear)
LLM = "deepseek/deepseek-v4.1-flash"           # the model in the loop: best of 3 in results/v12_llm.json
NO_THINKING = {"reasoning": {"effort": "none"}}   # thinking is silence
client = None                                  # connect() fills it


def connect():
    """The OpenRouter client of video 04; also puts the tools of video 05 on the path."""
    global client
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(REPO / ".env")
    base = os.environ.get("V12_BASE_URL", "https://openrouter.ai/api/v1")     # a local fake server in the dry run
    client = OpenAI(base_url=base, api_key=os.environ["OPENROUTER_API_KEY"], timeout=60, max_retries=1)
    return client


# ------------------------------------------------------------------------------------------------ money
def spent(ledger=None) -> float:
    ledger = Path(ledger or LEDGER)
    if not ledger.exists():
        return 0.0
    return sum(json.loads(line)["cost"] for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip())


WRITING = threading.Lock()


def log_call(kind: str, model: str, cost: float, **facts):
    """One line per paid call. Refuses to continue when the money is gone."""
    if cost is None:
        raise RuntimeError(f"{kind} {model}: the reply carries no cost")
    line = {"time": datetime.now().isoformat(timespec="seconds"), "kind": kind, "model": model, "cost": cost, **facts}
    with WRITING, Path(LEDGER).open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    if spent() >= CAP:
        raise SystemExit(f"stopped: the ledger is at ${spent():.4f}, the cap is ${CAP:.2f}")


# ------------------------------------------------------------------------------------------------ sound
def read_wav(path):
    # a 16-bit mono WAV file -> (samples, samples per second)
    with wave.open(str(path)) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, "16-bit mono expected"
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16), w.getframerate()


def wav_bytes(sound, rate) -> bytes:
    # samples -> a WAV file in memory, the form the APIs take
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(sound, dtype=np.int16).tobytes())
    return buffer.getvalue()


def resample(sound, old, new):
    from scipy.signal import resample_poly
    out = resample_poly(np.asarray(sound, dtype=np.float32), new, old)
    return np.clip(out, -32768, 32767).astype(np.int16)


# ------------------------------------------------------------------------------------------------ the three calls
def hear(sound, model=EARS):
    # 16 kHz speech -> text
    t0 = time.perf_counter()
    reply = client.audio.transcriptions.create(
        model=model,
        file=("clip.wav", wav_bytes(sound, 16000)),
        language="hy",
    )
    usage = reply.model_dump().get("usage") or {}
    log_call("hear", model, usage.get("cost"), seconds=round(time.perf_counter() - t0, 3))
    return reply.text


def speak(text, model=VOICE_MODEL):
    # text -> pieces of sound, 24 kHz 16-bit mono, as they arrive
    t0, size, first = time.perf_counter(), 0, None
    with client.audio.speech.with_streaming_response.create(
        model=model,
        voice=VOICE,
        input=text,
        response_format="pcm",
    ) as reply:
        for piece in reply.iter_bytes(4800):              # 4,800 bytes = 0.1 s
            first = first or round(time.perf_counter() - t0, 3)
            size += len(piece)
            yield piece
    seconds = size / 2 / 24000
    # the reply is raw sound and carries no price: 25 audio tokens a second at $9 per million, plus the text
    cost = seconds * 25 * (6e-6 if "lite" in model else 9e-6) + len(text) / 2 * 0.5e-6
    log_call("speak", model, cost, characters=len(text), audio_seconds=round(seconds, 2), first=first,
             seconds=round(time.perf_counter() - t0, 3), generation_id=reply.headers.get("x-generation-id"))


# ------------------------------------------------------------------------------------------------ the loop of video 05
sys.path.append(str(HERE.parent / "03_tools_agents"))
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather in a city: now, or the forecast for a date at an hour. Includes low cloud, "
                       "visibility and PM2.5, which decide whether distant mountains are visible.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name in English, e.g. Yerevan"},
                "date": {"type": "string", "description": "YYYY-MM-DD for a forecast; leave out for now"},
                "hour": {"type": "integer", "description": "Local hour 0-23 for a forecast, default 9"},
            },
            "required": ["city"],
        },
    },
}
VOICE_RULES = ("Your answer is read aloud by a voice. Answer in Armenian, in one or two short sentences. "
               "No lists, no markdown, no links. Write numbers and units as Armenian words, "
               "and English words in Armenian letters.")

SHORT_FIRST = VOICE_RULES + " Begin with a complete sentence of four to eight words, then add one more short sentence."


def system_prompt(day, rules=VOICE_RULES):
    return (f"You are a helpful assistant in Yerevan, Armenia. Today is {day:%A, %Y-%m-%d}. "
            f"Use the tools when a question needs current information. {rules}")


def run_tool(name, raw_args):
    # every way a tool call can go wrong becomes a message for the model, never a crash
    from requests import RequestException
    from tools_lib import get_weather
    if name != "get_weather":
        return {"error": f"there is no tool called {name!r}"}
    try:
        return get_weather(**json.loads(raw_args or "{}"))
    except (json.JSONDecodeError, TypeError) as error:
        return {"error": f"bad arguments: {error}"}
    except RequestException as error:
        return {"error": f"the weather service did not answer: {type(error).__name__}"}


def agent(question, model=LLM, rules=VOICE_RULES, max_steps=6, note=None):
    # video 05's loop without the recorder: returns the whole answer
    note = note or (lambda *event: None)
    messages = [
        {"role": "system", "content": system_prompt(date.today(), rules)},
        {"role": "user", "content": question},
    ]
    for step in range(1, max_steps + 1):
        # 1. ask the model: an answer, or tool requests
        t0 = time.perf_counter()
        reply = client.chat.completions.create(model=model, messages=messages, tools=[WEATHER_TOOL],
                                               temperature=0, max_tokens=400, extra_body=NO_THINKING)
        if not reply.choices:
            raise RuntimeError(f"provider error: {reply.model_dump().get('error')}")
        message = reply.choices[0].message
        usage = reply.model_dump()["usage"]
        log_call("think", model, usage.get("cost"), seconds=round(time.perf_counter() - t0, 3),
                 prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"])

        # 2. no tool request means: done
        if not message.tool_calls:
            note("answer", message.content)
            return message.content

        # 3. run every requested tool, append the request and the results, go round again
        messages.append({"role": "assistant", "content": message.content or "",
                         "tool_calls": [c.model_dump() for c in message.tool_calls]})
        for call in message.tool_calls:
            note("tool", f"{call.function.name}({call.function.arguments})")
            result = run_tool(call.function.name, call.function.arguments)
            note("result", result)
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result, ensure_ascii=False)})
    raise RuntimeError("the step cap was hit before an answer")


def agent_stream(question, model=LLM, rules=VOICE_RULES, max_steps=6, note=None, history=()):
    # the same loop, but the answer comes out in pieces, while the model is still writing
    note = note or (lambda *event: None)
    messages = [
        {"role": "system", "content": system_prompt(date.today(), rules)},
        *history,
        {"role": "user", "content": question},
    ]
    for step in range(1, max_steps + 1):
        t0, calls, text, usage = time.perf_counter(), {}, "", None
        stream = client.chat.completions.create(model=model, messages=messages, tools=[WEATHER_TOOL],
                                                temperature=0, max_tokens=400, extra_body=NO_THINKING,
                                                stream=True, stream_options={"include_usage": True})
        for chunk in stream:
            if chunk.usage:
                usage = chunk.usage.model_dump()
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:                              # 1. a piece of the answer: pass it on at once
                text += delta.content
                yield delta.content
            for part in delta.tool_calls or []:            # 2. a piece of a tool request: collect it
                call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
                call["id"] = part.id or call["id"]
                call["name"] = part.function.name or call["name"]
                call["arguments"] += part.function.arguments or ""
        log_call("think", model, (usage or {}).get("cost"), seconds=round(time.perf_counter() - t0, 3), stream=True,
                 prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"])
        if not calls:
            note("answer", text)
            return

        # 3. run the tools and go round again, exactly as before
        messages.append({"role": "assistant", "content": text, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in calls.values()]})
        for c in calls.values():
            note("tool", f"{c['name']}({c['arguments']})")
            result = run_tool(c["name"], c["arguments"])
            note("result", result)
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result, ensure_ascii=False)})
    raise RuntimeError("the step cap was hit before an answer")


LATIN_ENDS = ".!?"
ARMENIAN_ENDS = "։:.!?"                         # U+0589 first; many people and models type a colon instead


def sentences(pieces, ends=ARMENIAN_ENDS):
    # pieces of text in, whole sentences out, each one as soon as it is complete
    buffer = ""
    for piece in pieces:
        buffer += piece
        while found := re.search(rf"[{re.escape(ends)}][»\"]?\s", buffer):
            yield buffer[:found.end()].strip()
            buffer = buffer[found.end():]
    if buffer.strip():
        yield buffer.strip()


def take(waiting_line, cancel):
    # the next thing another thread has put in, or None once cancel is set; its errors are raised here, not lost there
    while not cancel.is_set():
        try:
            thing = waiting_line.get(timeout=0.05)
        except queue.Empty:
            continue
        if isinstance(thing, BaseException):
            raise thing
        return thing


VOICES_AT_ONCE = 1                              # OpenRouter refused two voice requests at once with $2.50 on the account
FREE_VOICE = threading.Semaphore(VOICES_AT_ONCE)


def speak_ahead(texts, model=VOICE_MODEL, cancel=None):
    # ask for every sentence's sound as early as we may, hand the sounds out in order; cancel ends it at once
    lanes, cancel = queue.Queue(), cancel or threading.Event()

    def fill(text, lane):
        try:
            with FREE_VOICE:                              # sentence 2 is asked for the moment sentence 1 is made
                if cancel.is_set():
                    return                                # nobody will hear it: do not ask, do not pay
                for piece in speak(text, model):
                    lane.put(piece)
            lane.put(None)
        except BaseException as error:
            lane.put(error)

    def ask():
        try:
            for text in texts:
                if cancel.is_set():
                    return
                lane = queue.Queue()
                lanes.put((text, lane))
                threading.Thread(target=fill, args=(text, lane), daemon=True).start()
                time.sleep(0.01)                          # so that the threads queue up in the order of the sentences
            lanes.put(None)
        except BaseException as error:
            lanes.put(error)

    threading.Thread(target=ask, daemon=True).start()
    while (item := take(lanes, cancel)) is not None:
        text, lane = item
        yield text, iter(lambda: take(lane, cancel), None)


# ------------------------------------------------------------------------------------------------ one turn, timed
class Speaker:
    """Plays 24 kHz sound while it is still arriving. stop() drops everything at once: that is barge-in."""

    def __init__(self, live=True):
        self.live, self.waiting, self.played = live, bytearray(), 0
        if live:
            import sounddevice as sd
            self.stream = sd.RawOutputStream(samplerate=24000, channels=1, dtype="int16", callback=self._fill)
            self.stream.start()

    def _fill(self, out, frames, clock, status):
        ready = bytes(self.waiting[:len(out)])
        del self.waiting[:len(ready)]
        self.played += len(ready)
        out[:] = ready + bytes(len(out) - len(ready))      # silence when nothing is waiting

    def feed(self, piece):
        self.waiting += piece

    def stop(self):
        self.waiting.clear()

    def busy(self):
        return bool(self.waiting)

    def finish(self):
        while self.live and self.waiting:
            time.sleep(0.05)
        if self.live:
            time.sleep(self.stream.latency + 0.1)
            self.stream.close()


def hole(spoken):
    # seconds of silence inside the answer: a sentence whose sound was not ready when the one before it ended
    silence, free = 0.0, spoken[0]["ready"]
    for part in spoken:
        silence += max(0.0, part["ready"] - free)
        free = max(free, part["ready"]) + part["seconds"]
    return round(silence, 2)


class Stopwatch:
    """When did each thing happen, in seconds since the question ended? Only the first time counts."""

    def __init__(self):
        self.start, self.times = time.perf_counter(), {}

    def now(self):
        return round(time.perf_counter() - self.start, 3)

    def mark(self, name):
        self.times.setdefault(name, self.now())

    def watch(self, pieces, name):
        # passes every piece on, and marks the moment of the first one
        for piece in pieces:
            self.mark(name)
            yield piece


def note_tools(clock, turn):
    # the agent reports its tool calls here: what it asked for, and when it had the last result
    def note(event, value):
        if event == "tool":
            clock.mark("tool_asked")
            turn["tools"].append(value)
        if event == "result":
            clock.times["tool_done"] = clock.now()
            if "error" in value:
                turn["tool_error"] = value["error"]       # kept, and left out of the medians
    return note


def turn_in_order(sound, rules=VOICE_RULES, voice_model=VOICE_MODEL):
    # one spoken question -> one spoken answer; every stage waits for the one before it
    clock, turn = Stopwatch(), {"tools": []}
    turn["heard"] = hear(sound)
    clock.mark("heard")
    turn["said"] = agent(turn["heard"], rules=rules, note=note_tools(clock, turn))
    clock.mark("answered")
    audio = b"".join(speak(turn["said"], voice_model))
    clock.mark("first_sound")
    return {**turn, "times": clock.times, "audio_seconds": round(len(audio) / 48000, 2)}, audio


def turn_streamed(sound, ends=ARMENIAN_ENDS, rules=VOICE_RULES, voice_model=VOICE_MODEL):
    # the same turn, but every stage starts as soon as the one before it has something to give
    clock, turn, audio = Stopwatch(), {"tools": [], "spoken": []}, b""
    turn["heard"] = hear(sound)
    clock.mark("heard")
    words = clock.watch(agent_stream(turn["heard"], rules=rules, note=note_tools(clock, turn)), "first_word")
    whole = clock.watch(sentences(words, ends), "first_sentence")
    for sentence, pieces in speak_ahead(whole, voice_model):
        ready, clip = None, b""
        for piece in clock.watch(pieces, "first_sound"):
            ready = ready or clock.now()
            clip += piece
        turn["spoken"].append({"text": sentence, "ready": ready, "seconds": round(len(clip) / 48000, 3)})
        audio += clip
    clock.mark("done")
    turn["said"] = " ".join(part["text"] for part in turn["spoken"])
    turn["hole"] = hole(turn["spoken"])
    return {**turn, "times": clock.times, "audio_seconds": round(len(audio) / 48000, 2)}, audio


# ------------------------------------------------------------------------------------------------ whose turn is it
VAD_CHUNK = 512                                 # samples: 32 ms at 16 kHz


def speech_curve(sound, vad):
    # one number between 0 and 1 for every 32 ms: how much this sounds like speech
    import torch
    vad.reset_states()
    x = torch.from_numpy(np.asarray(sound, dtype=np.float32) / 32768)
    return [vad(x[i:i + VAD_CHUNK], 16000).item() for i in range(0, len(x) - VAD_CHUNK + 1, VAD_CHUNK)]


def pauses(curve, threshold=0.5):
    # silences between the first and the last moment of speech, in milliseconds
    speech = [p >= threshold for p in curve]
    first, last = speech.index(True), len(speech) - 1 - speech[::-1].index(True)
    lengths, run = [], 0
    for talking in speech[first:last + 1]:
        if talking and run:
            lengths.append(run * 32)
        run = 0 if talking else run + 1
    return lengths


def microphone(seconds, rate=16000):
    # the live microphone as a stream of 32 ms blocks
    import sounddevice as sd
    blocks = queue.Queue()
    with sd.InputStream(samplerate=rate, channels=1, dtype="int16", blocksize=VAD_CHUNK,
                        callback=lambda data, frames, clock, status: blocks.put(data[:, 0].copy())):
        end = time.time() + seconds
        while time.time() < end:
            yield blocks.get()


LETTERS_PER_SECOND = 14.6                       # our voice: the middle of 142 answers


def answer_aloud(sound, speaker, cancel, history):
    # one answer, sentence by sentence; stops wherever it is when cancel is set
    question, said = hear(sound), ""
    print("you:", question)
    words = agent_stream(question, rules=SHORT_FIRST, history=history)
    for sentence, pieces in speak_ahead(sentences(words), cancel=cancel):
        print("bot:", sentence)
        said += sentence + " "
        for piece in pieces:
            speaker.feed(piece)
    while speaker.busy() and not cancel.is_set():
        time.sleep(0.02)
    if cancel.is_set():
        # the next question must build on what the user heard, not on what we generated
        said = said[:int(speaker.played / 48000 * LETTERS_PER_SECOND)]
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": said or "(interrupted)"}]


def converse(blocks, speaker, wait_ms=500):
    # listen all the time; answer when the user stops; stop talking when the user starts
    import torch
    from silero_vad import VADIterator, load_silero_vad
    ears = VADIterator(load_silero_vad(), sampling_rate=16000, min_silence_duration_ms=wait_ms)
    history, before, turn, recording = [], deque(maxlen=10), [], False
    answer, cancel = None, threading.Event()
    for block in blocks:
        event = ears(torch.from_numpy(block.astype(np.float32) / 32768)) or {}
        if "start" in event:
            if answer and answer.is_alive():              # barge-in: stop the sound, then the work behind it
                cancel.set()
                speaker.stop()
                print("     (interrupted)")
                answer.join(0.2)                          # it stops within 0.05 s; never wait longer, we must listen
                speaker.stop()                            # a last piece may have slipped in
            turn, recording = list(before), True          # with the 0.3 s before the detector noticed
        if recording:
            turn.append(block)
        before.append(block)
        if "end" in event and recording:
            recording, cancel, speaker.played = False, threading.Event(), 0
            answer = threading.Thread(target=answer_aloud, args=(np.concatenate(turn), speaker, cancel, history))
            answer.start()
    if answer:
        answer.join()
    return history


# ------------------------------------------------------------------------------------------------ word error rate
HYPHENS = re.compile(r"[-֊‐‑–]")                # with the Armenian one, U+058A: «լեփ-լեցուն» is «լեփլեցուն»
MARKS = re.compile(r"[՞՛՜՝`։:․.,;!?«»\"“”„()\[\]…]")


def tidy(text):
    # how a strict score sees the text: words as written; only the two ways of typing the full stop are made equal
    return re.sub(r":(?=\s|$)", "։", text).split()


def normalize(text, numbers=()):
    # what was said, not how it was written: no marks, no capitals, one spelling of "և", numbers in one form
    text = MARKS.sub("", HYPHENS.sub("", text)).lower()
    text = " ".join("եւ" if word == "եվ" else word for word in text.replace("և", "եւ").split())
    for spoken, written in numbers:
        text = re.sub(rf"(?<!\S){re.escape(spoken)}(?!\S)", written, text)
    return text.split()


def word_errors(reference, heard):
    # the edit distance: the fewest wrong, missing and invented words that explain the difference
    return Levenshtein.distance(reference, heard)


def error_rate(pairs):
    # errors of all sentences / words of all sentences, not the average of the sentences' rates
    return sum(e for e, n in pairs) / sum(n for e, n in pairs)


def interval(pairs, draws=10000, seed=SEED):
    # bootstrap: draw as many sentences again, with replacement; the middle 95% of the rates
    rng = np.random.default_rng(seed)
    e, n = np.array(pairs, dtype=float).T
    i = rng.integers(len(e), size=(draws, len(e)))
    return np.percentile(e[i].sum(1) / n[i].sum(1), [2.5, 97.5])


def gap_interval(pairs_a, pairs_b, draws=10000, seed=SEED):
    # the same resampled sentences for both models, so an easy or a hard sentence hits both
    rng = np.random.default_rng(seed)
    (ea, n), (eb, _) = np.array(pairs_a, dtype=float).T, np.array(pairs_b, dtype=float).T
    i = rng.integers(len(n), size=(draws, len(n)))
    return np.percentile((ea[i].sum(1) - eb[i].sum(1)) / n[i].sum(1), [2.5, 97.5])


# ------------------------------------------------------------------------------------------------ one model instead of three
REALTIME = "wss://openrouter.ai/api/alpha/realtime"       # alpha: may change without notice
REALTIME_PRICES = {                                       # dollars per token (OpenRouter, 2026-12-22)
    "google/gemini-live-1": {"text_in": 0.75e-6, "text_out": 4.5e-6, "audio_in": 3e-6, "audio_out": 12e-6},
    "openai/gpt-realtime-2.1": {"text_in": 4e-6, "text_out": 24e-6, "audio_in": 32e-6, "audio_out": 64e-6},
}


def realtime_session(rate=24000):
    # everything the model must know, sent once at the start; the tool is the same, one level flatter
    return {
        "type": "realtime",
        "instructions": system_prompt(date.today()),
        "output_modalities": ["audio"],
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": rate}, "turn_detection": {"type": "server_vad"}},
            "output": {"format": {"type": "audio/pcm", "rate": rate}},
        },
        "tools": [{"type": "function", **WEATHER_TOOL["function"]}],
    }


def realtime_cost(model, usage):
    # response.done reports tokens by kind; cached input is billed here at the full price, so this is an upper bound
    price = REALTIME_PRICES[model]
    got, gave = usage.get("input_token_details") or {}, usage.get("output_token_details") or {}
    if not got and not gave:
        raise RuntimeError(f"no token details in {usage}")
    return (got.get("text_tokens", 0) * price["text_in"] + got.get("audio_tokens", 0) * price["audio_in"]
            + gave.get("text_tokens", 0) * price["text_out"] + gave.get("audio_tokens", 0) * price["audio_out"])


class OpenLine:
    """One open connection for one spoken question: how our side sends, and a log of what happened when."""

    def __init__(self, ws, model, show):
        self.ws, self.model, self.show = ws, model, show
        self.sound, self.question_ended = bytearray(), None
        self.tools_open, self.answered = 0, False
        self.log = {"model": model, "events": [], "tools": [], "times": {}, "usage": []}

    def since_question(self):
        return None if self.question_ended is None else round(time.perf_counter() - self.question_ended, 3)

    async def send(self, kind, **fields):
        await self.ws.send(json.dumps({"type": kind, **fields}))

    async def microphone(self, clip, rate):
        # the clip at the speed of speech, then silence: a real microphone never stops sending
        tenth = rate // 10
        clip = np.concatenate([clip, np.zeros(tenth, dtype=np.int16)])
        for start in itertools.count(step=tenth):
            if start >= len(clip) and self.question_ended is None:
                self.question_ended = time.perf_counter()     # the user has just stopped talking: the clock starts
            piece = clip[start:start + tenth] if start < len(clip) else np.zeros(tenth, dtype=np.int16)
            await self.send("input_audio_buffer.append", audio=base64.b64encode(piece.tobytes()).decode())
            await asyncio.sleep(0.1)

    def log_cost(self):
        known = [realtime_cost(self.model, usage) for usage in self.log["usage"] if usage]
        log_call("realtime", self.model, sum(known) if known else 0.005, usage=self.log["usage"], estimated=not known)


class RealtimeTurn(OpenLine):
    """Everything the model can tell us, and what we do about it."""

    async def on_event(self, event):
        # returns True when the answer is complete
        kind = event["type"]
        if not kind.endswith(".delta"):
            self.log["events"].append([self.since_question(), kind])
            self.show(self.since_question(), kind)

        if kind == "response.output_audio.delta":             # a piece of its voice
            self.log["times"].setdefault("first_sound", self.since_question())
            self.sound += base64.b64decode(event["delta"])
            self.answered = self.tools_open == 0              # "let me see" before a tool call is not the answer yet
        elif kind == "response.function_call_arguments.done":  # it wants a tool
            await self.use_tool(event)
        elif kind == "response.done":                         # it has finished speaking, or asking for tools
            self.log["usage"].append(event["response"].get("usage"))
            if self.tools_open:
                self.tools_open = 0
                if self.model.startswith("openai/"):          # this one waits to be asked for the answer
                    await self.send("response.create")
            return self.answered
        elif kind.endswith("input_audio_transcription.completed"):
            self.log["heard"] = event.get("transcript")
        elif kind == "error":
            self.log.setdefault("errors", []).append(event["error"])
        return False

    async def use_tool(self, event):
        self.log["times"].setdefault("tool_asked", self.since_question())
        self.log["tools"].append(f"{event['name']}({event['arguments']})")
        self.tools_open, self.answered = self.tools_open + 1, False
        result = await asyncio.to_thread(run_tool, event["name"], event["arguments"])
        if "error" in result:
            self.log["tool_error"] = result["error"]
        await self.send("conversation.item.create", item={
            "type": "function_call_output", "call_id": event["call_id"], "output": json.dumps(result, ensure_ascii=False)})


async def realtime_turn(sound, model, show=lambda when, kind: None, patience=40):
    # one question, one answer, one connection
    import websockets
    rate = 24000
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    async with websockets.connect(f"{REALTIME}?model={model}", additional_headers=headers, max_size=None) as ws:
        turn = RealtimeTurn(ws, model, show)
        await turn.send("session.update", session=realtime_session(rate))
        talking = asyncio.create_task(turn.microphone(resample(sound, 16000, rate), rate))
        try:
            async with asyncio.timeout(patience):
                async for message in ws:
                    if await turn.on_event(json.loads(message)):
                        break
        finally:
            talking.cancel()
            turn.log_cost()
    turn.log["times"]["done"] = turn.since_question()
    turn.log["audio_seconds"] = round(len(turn.sound) / 2 / rate, 2)
    return turn.log, bytes(turn.sound)
