"""The paid measurements of video 12, all through OpenRouter. Hard cap: $1.00 for the whole video, notebook included
(Aik, 2026-12-22); this script stops launching at $0.90 so that the notebook can still be executed.

Every call goes to the ledger results/v12_calls.jsonl. Work already in the results files is skipped, so a crash or a second
run never pays twice. Raw replies are saved before anything is scored.

  questions  the spoken demo questions (synthetic voice, timing only)      -> data/questions/, data/questions.json
  llm        3 candidates for the loop: first word, 5 Armenian answers      -> results/v12_llm.json
  stt        6 hosted recognizers on the 40 clips                          -> results/v12_stt.json
  silence    the same six on a clip without speech, hiss and hum           -> results/v12_silence.json
  cascade    3 questions, one after another and streamed, timed            -> results/v12_cascade.json
  realtime   Gemini Live 1, and 3 runs of GPT-Realtime 2.1                 -> results/v12_realtime.json
  tts        20 sentences spoken by the voice and by people, one recognizer -> results/v12_tts.json
             and the "2 ... 20" sentence, 5 takes

Run one of a kind first:  ./ma/.venv/Scripts/python.exe llms/05_voice/py_src/v12_runs.py stt --limit 1
Then everything:          ./ma/.venv/Scripts/python.exe llms/05_voice/py_src/v12_runs.py stt
Needs OPENROUTER_API_KEY in the repository's .env. About 10 min for all steps.
"""
import argparse
import asyncio
import base64
import json
import logging
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import openai

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import voice_lib as V  # noqa: E402
from v12_local import CLIPS, load, local_ears, noise_clips, save  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
log = logging.getLogger("v12_runs")
log.addHandler(logging.FileHandler(REPO / "logs" / "v12_runs.log", encoding="utf-8"))
STOP_AT = 0.90

QUESTIONS = {
    "sky": {"text": "Ինչո՞ւ է երկինքը կապույտ։", "tools": 0},
    "ararat": {"text": "Վաղն առավոտյան Երևանից Արարատը կերևա՞։", "tools": 1},
    "warmer": {"text": "Հիմա որտե՞ղ է ավելի տաք՝ Երևանում, թե Գյումրիում։", "tools": 2},
}
FILLER = "Մի վայրկյան, հիմա կստուգեմ։"
MORE_QUESTIONS = {
    "gradient": "Մեկ նախադասությամբ բացատրեք՝ ի՞նչ է գրադիենտը։",
    "second_city": "Ո՞րն է Հայաստանի երկրորդ ամենամեծ քաղաքը։",
}
CANDIDATES = ["openai/gpt-4o-mini", "google/gemini-3-flash-preview", "deepseek/deepseek-v4.1-flash"]
HOSTED = {
    "scribe_v2": "elevenlabs/scribe-v2",
    "gemini_3_flash": "google/gemini-3-flash-preview",
    "gpt_transcribe": "openai/gpt-transcribe",
    "mai_transcribe": "microsoft/mai-transcribe-2.5",
    "nova_3": "deepgram/nova-3",
    "whisper_v3": "openai/whisper-large-v3",
}
CHAT_PROMPT = "Transcribe this Armenian speech word for word, in Armenian script. Output only the transcription."


def room_left():
    if V.spent() >= STOP_AT:
        raise SystemExit(f"stopped: the ledger is at ${V.spent():.4f}, batch runs end at ${STOP_AT:.2f}")


def patient(work, *args, **kwargs):
    """OpenRouter refuses a call (402, "in flight") while others are not settled yet and the balance is small: wait and
    try again. Any other error stops the script."""
    waits = [20, 30, 60, 125, 125]
    for attempt in range(1, len(waits) + 2):
        try:
            return work(*args, **kwargs)
        except openai.APIStatusError as error:
            if error.status_code != 402 or "in_flight" not in str(error) or attempt > len(waits):
                raise
            log.warning(f"402 in flight, waiting {waits[attempt - 1]} s (attempt {attempt})")
            time.sleep(waits[attempt - 1])


def transcribe(name, sound):
    """One clip through one hosted recognizer; the whole raw reply is kept."""
    model, t0 = HOSTED[name], time.perf_counter()
    wav = V.wav_bytes(sound, 16000)
    if name == "gemini_3_flash":                         # a chat model that takes sound
        reply = V.client.chat.completions.create(
            model=model, temperature=0, max_tokens=300, extra_body=V.NO_THINKING,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": CHAT_PROMPT},
                {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}}]}])
        raw = reply.model_dump()
        text, finish = raw["choices"][0]["message"]["content"] or "", raw["choices"][0]["finish_reason"]
    else:
        reply = V.client.audio.transcriptions.create(model=model, file=("clip.wav", wav), language="hy")
        raw, finish = reply.model_dump(), None
        text = raw["text"]
    cost = (raw.get("usage") or {}).get("cost")
    seconds = round(time.perf_counter() - t0, 3)
    V.log_call("stt", model, cost, seconds=seconds, provider=raw.get("provider"))
    return {"text": text, "seconds": seconds, "cost": cost, "finish_reason": finish, "raw": raw}


def questions(limit):
    folder = V.DATA / "questions"
    folder.mkdir(exist_ok=True)
    index = json.loads((V.DATA / "questions.json").read_text(encoding="utf-8")) if (V.DATA / "questions.json").exists() \
        else {"voice": f"{V.VOICE_MODEL}, {V.VOICE}, no style prompt: SYNTHETIC, for timing only", "questions": {}}
    todo = {**{k: v["text"] for k, v in QUESTIONS.items()}, "filler": FILLER}
    for name, text in list(todo.items())[:limit]:
        if name in index["questions"]:
            continue
        room_left()
        t0, first, sound = time.perf_counter(), None, b""
        for piece in V.speak(text):
            first = first or time.perf_counter() - t0
            sound += piece
        pcm = V.resample(np.frombuffer(sound, dtype=np.int16), 24000, 16000)
        loud = np.flatnonzero(np.abs(pcm) > 300)          # cut the silence at both ends: the clock starts at the last sound
        pcm = pcm[max(0, loud[0] - 1600):loud[-1] + 1]
        (folder / f"{name}.wav").write_bytes(V.wav_bytes(pcm, 16000))
        index["questions"][name] = {"text": text, "wav": f"questions/{name}.wav", "seconds": round(len(pcm) / 16000, 2),
                                    "tools": QUESTIONS.get(name, {}).get("tools")}
        (V.DATA / "questions.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
        log.info(f"{name}: {len(pcm) / 16000:.1f} s, first sound after {first:.2f} s | ledger ${V.spent():.4f}")


def llm(limit):
    out = load("v12_llm.json", {"date": str(date.today()), "place": "Yerevan", "runs": []})
    done = {(r["model"], r["question"]) for r in out["runs"]}
    asks = {**{k: v["text"] for k, v in QUESTIONS.items()}, **MORE_QUESTIONS}
    todo = [(m, q) for q in asks for m in CANDIDATES if (m, q) not in done][:limit]
    for model, q in todo:
        room_left()
        before, t0, first, tools, text = V.spent(), time.perf_counter(), None, [], ""
        note = lambda event, value: tools.append(value) if event == "tool" else None  # noqa: E731
        for piece in V.agent_stream(asks[q], model=model, note=note):
            first = first or round(time.perf_counter() - t0, 3)
            text += piece
        out["runs"].append({"model": model, "question": q, "asked": asks[q], "first_word": first,
                            "done": round(time.perf_counter() - t0, 3), "tools": tools, "answer": text,
                            "cost": round(V.spent() - before, 6)})
        save("v12_llm.json", out)
        log.info(f"{model} {q}: first word {first} s, tools {tools}, {text}")


def stt(limit):
    out = load("v12_stt.json", {"clips": len(CLIPS), "runs": {}})
    todo = [(name, c) for name in HOSTED for c in CLIPS[:limit]
            if c["id"] not in out["runs"].get(name, {}).get("clips", {})]
    log.info(f"{len(todo)} calls to make, ledger ${V.spent():.4f}")
    for i, (name, c) in enumerate(todo, 1):
        room_left()
        run = out["runs"].setdefault(name, {"model": HOSTED[name], "date": str(date.today()), "where": "OpenRouter",
                                            "clips": {}})
        run["clips"][c["id"]] = patient(transcribe, name, V.read_wav(V.DATA / c["wav"])[0])
        save_quietly("v12_stt.json", out)
        log.info(f"{i}/{len(todo)} {name} {c['id']} {run['clips'][c['id']]['seconds']} s "
                 f"${run['clips'][c['id']]['cost']:.5f} | ledger ${V.spent():.4f}")


def save_quietly(name, value):
    (V.RESULTS / name).write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def silence(limit):
    out = load("v12_silence.json", {"note": "10 s each, no speech, synthetic", "runs": {}})
    for name in list(HOSTED)[:limit]:
        for kind, sound in noise_clips().items():
            if kind in out["runs"].get(name, {}):
                continue
            room_left()
            try:
                out["runs"].setdefault(name, {})[kind] = transcribe(name, sound)["text"]
            except openai.APIStatusError as error:                     # some services refuse a clip without speech: that is a result
                out["runs"].setdefault(name, {})[kind] = f"ERROR: {str(error)[:300]}"
            save("v12_silence.json", out)
            log.info(f"{name} {kind}: {out['runs'][name][kind]!r}")


KINDS = {                                                # each step changes one thing
    "one_after_another": (V.turn_in_order, {}),
    "streamed": (V.turn_streamed, {}),
    "short_first": (V.turn_streamed, {"rules": V.SHORT_FIRST}),
    "short_first_latin": (V.turn_streamed, {"rules": V.SHORT_FIRST, "ends": V.LATIN_ENDS}),
    "short_first_lite": (V.turn_streamed, {"rules": V.SHORT_FIRST, "voice_model": "google/gemini-3.8-flash-lite-tts"}),
}
REPEATS = {"short_first_latin": 3, "short_first_lite": 3}   # the others 5


def cascade(limit, repeats=5):
    out = load("v12_cascade.json", {"place": "Yerevan", "date": str(date.today()), "llm": V.LLM, "ears": V.EARS,
                                    "voice": f"{V.VOICE_MODEL} {V.VOICE}", "runs": []})
    made = 0
    for k in range(repeats):                              # round robin, so a slow minute hits every version
        for q in QUESTIONS:
            for kind, (one_turn, settings) in KINDS.items():
                have = sum(r["question"] == q and r["kind"] == kind and "tool_error" not in r for r in out["runs"])
                if k >= REPEATS.get(kind, repeats) or have > k or (limit and made >= limit):
                    continue
                room_left()
                time.sleep(8)                             # let the last calls settle on the account; not part of any timing
                before = V.spent()
                run, audio = patient(one_turn, V.read_wav(V.DATA / "questions" / f"{q}.wav")[0], **settings)
                out["runs"].append({"question": q, "kind": kind, "at": time.strftime("%H:%M:%S"),
                                    "cost": round(V.spent() - before, 6), **run})
                save_quietly("v12_cascade.json", out)
                made += 1
                if k == 0 and kind in ("one_after_another", "short_first"):
                    keep(f"{kind}_{q}", audio)
                log.info(f"{k + 1} {q} {kind}: {run['times']} | {run['said']} | {run.get('tool_error', '')} | "
                         f"ledger ${V.spent():.4f}")


def keep(name, audio, rate=24000):                       # later cut down to 8 files and turned into MP3 by hand (ffmpeg)
    """A few answers are kept to be played in class."""
    (V.DATA / "answers").mkdir(exist_ok=True)
    pcm = V.resample(np.frombuffer(audio, dtype=np.int16), rate, 16000)
    (V.DATA / "answers" / f"{name}.wav").write_bytes(V.wav_bytes(pcm, 16000))


def realtime(limit, repeats=5):
    out = load("v12_realtime.json", {"place": "Yerevan", "date": str(date.today()), "endpoint": V.REALTIME, "runs": []})
    plan = [("google/gemini-live-1", q) for _ in range(repeats) for q in QUESTIONS] \
        + [("openai/gpt-realtime-2.1", q) for q in QUESTIONS]
    ears, made = None, 0
    for i, (model, q) in enumerate(plan):
        same = sum(p == (model, q) for p in plan[:i])
        if sum((r["model"], r["question"]) == (model, q) and not {"error", "tool_error", "incomplete"} & set(r)
               for r in out["runs"]) > same:
            continue
        if limit and made >= limit:
            break
        room_left()
        before = V.spent()
        try:
            run, audio = asyncio.run(V.realtime_turn(V.read_wav(V.DATA / "questions" / f"{q}.wav")[0], model))
        except Exception as error:                        # the exact error is a result: the endpoint is alpha
            out["runs"].append({"question": q, "model": model, "error": f"{type(error).__name__}: {error}"})
            save_quietly("v12_realtime.json", out)
            raise
        ears = ears or local_ears()
        pcm = V.resample(np.frombuffer(audio, dtype=np.int16), 24000, 16000)
        run["heard_by_nvidia"] = ears.recognize(pcm.astype(np.float32) / 32768, sample_rate=16000) if len(pcm) else ""
        out["runs"].append({"question": q, "at": time.strftime("%H:%M:%S"), "cost": round(V.spent() - before, 6), **run})
        save_quietly("v12_realtime.json", out)
        made += 1
        if same == 0:
            keep(f"{model.split('/')[1].replace('.', '_')}_{q}", audio)
        log.info(f"{model} {q}: {run['times']} tools {run['tools']} | {run['heard_by_nvidia']} | "
                 f"ledger ${V.spent():.4f}")


TWO_TWENTY = {
    "digits": "Մի հետազոտությունում վաճառվող 2 մոդել աղմուկը թուլացրին մինչև 20 դեցիբելով։",
    "words": "Մի հետազոտությունում վաճառվող երկու մոդել աղմուկը թուլացրին մինչև քսան դեցիբելով։",
}


def spoken(text):
    return b"".join(V.speak(text))


def tts(limit, takes=5):
    out = load("v12_tts.json", {"voice": f"{V.VOICE_MODEL} {V.VOICE}, no style prompt", "date": str(date.today()),
                                "ears": ["elevenlabs/scribe-v2", "nvidia"], "sentences": {}, "two_twenty": []})
    ears = local_ears()

    def both(sound16):
        return {"scribe_v2": patient(transcribe, "scribe_v2", sound16),
                "nvidia": ears.recognize(sound16.astype(np.float32) / 32768, sample_rate=16000)}

    for c in CLIPS[:20][:limit]:
        if c["id"] in out["sentences"]:
            continue
        room_left()
        sound = np.frombuffer(patient(spoken, c["text"]), dtype=np.int16)
        out["sentences"][c["id"]] = {"seconds": round(len(sound) / 24000, 2), **both(V.resample(sound, 24000, 16000))}
        save_quietly("v12_tts.json", out)
        log.info(f"{c['id']}: {out['sentences'][c['id']]['nvidia']} | ledger ${V.spent():.4f}")
    have = {(t["form"], t["take"]) for t in out["two_twenty"]}
    for take in range(takes if not limit else 0):
        for form, text in TWO_TWENTY.items():
            if (form, take) in have:
                continue
            room_left()
            sound = np.frombuffer(patient(spoken, text), dtype=np.int16)
            pcm = V.resample(sound, 24000, 16000)
            out["two_twenty"].append({"form": form, "take": take, "text": text, **both(pcm)})
            save_quietly("v12_tts.json", out)
            keep(f"two_twenty_{form}_{take}", sound.tobytes())
            log.info(f"{form} {take}: {out['two_twenty'][-1]['nvidia']} | {out['two_twenty'][-1]['scribe_v2']['text']}")


if __name__ == "__main__":
    STEPS = {"questions": questions, "llm": llm, "stt": stt, "silence": silence, "cascade": cascade,
             "realtime": realtime, "tts": tts}
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=STEPS)
    ap.add_argument("--limit", type=int, default=None, help="only the first N of the step (a probe)")
    args = ap.parse_args()
    V.connect()
    t0 = time.perf_counter()
    STEPS[args.step](args.limit)
    log.info(f"{args.step}: {time.perf_counter() - t0:.0f} s, ledger ${V.spent():.4f}")
