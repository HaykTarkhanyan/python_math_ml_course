"""The free measurements of video 12, all on this machine:

  stt      NVIDIA's Armenian FastConformer (int8, ONNX) on the 40 clips        -> results/v12_stt.json (engine "nvidia")
  silence  the same model on a silent and two noisy clips                      -> results/v12_silence.json
  turns    Silero VAD on the 40 clips: pauses inside sentences, the wait sweep  -> results/v12_vad.json
  bargein  a simulated microphone: background noise + the bot's echo + a user   -> results/v12_bargein.json
  onset    how late Silero says "start"; the true start is taken from loudness   -> results/v12_onset.json
  splitter sentence ends found with Latin marks and with Armenian ones          -> results/v12_splitter.json

Raw outputs are saved before anything is scored. ~2 min in total, one CPU job at a time.
Run:  ./ma/.venv/Scripts/python.exe llms/05_voice/py_src/v12_local.py [stt silence turns bargein onset splitter]
"""
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import voice_lib as V  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(REPO / "logs" / "v12_local.log", encoding="utf-8")])
log = logging.getLogger("v12_local")

LOCAL_MODEL = "Vana-Labs/stt-fastconformer-armenian"      # an ONNX copy of nvidia/stt_hy_fastconformer_hybrid_large_pc
REVISION = "ec92cef52199c3874681321b13853e8fe602d23f"
CLIPS = json.loads((V.DATA / "clips.json").read_text(encoding="utf-8"))["clips"]


def load(name, default):
    path = V.RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save(name, value):
    V.RESULTS.mkdir(exist_ok=True)
    (V.RESULTS / name).write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info(f"wrote results/{name}")


def local_ears():
    import onnx_asr
    return onnx_asr.load_model(LOCAL_MODEL, revision=REVISION, quantization="int8")


def noise_clips(seconds=10, rate=16000):
    """Silence, faint room hiss and a hum: no speech in any of them. Synthetic, seed 509."""
    rng = np.random.default_rng(V.SEED)
    n = seconds * rate
    hum = 600 * np.sin(2 * np.pi * 50 * np.arange(n) / rate) + 200 * np.sin(2 * np.pi * 150 * np.arange(n) / rate)
    return {"silence": np.zeros(n, dtype=np.int16),
            "hiss": np.clip(rng.normal(0, 150, n), -32768, 32767).astype(np.int16),
            "hum": (hum + rng.normal(0, 60, n)).astype(np.int16)}


def stt():
    ears = local_ears()
    out = load("v12_stt.json", {"clips": len(CLIPS), "runs": {}})
    run = {}
    for i, c in enumerate(CLIPS, 1):
        sound, rate = V.read_wav(V.DATA / c["wav"])
        t0 = time.perf_counter()
        text = ears.recognize(sound.astype(np.float32) / 32768, sample_rate=rate)
        run[c["id"]] = {"text": text, "seconds": round(time.perf_counter() - t0, 3), "cost": 0.0}
        log.info(f"{i}/{len(CLIPS)} {c['id']} {run[c['id']]['seconds']} s")
    out["runs"]["nvidia"] = {"model": f"{LOCAL_MODEL}@{REVISION[:8]} int8", "date": time.strftime("%Y-%m-%d"),
                             "where": "this laptop's CPU", "clips": run}
    save("v12_stt.json", out)


def silence():
    ears = local_ears()
    out = load("v12_silence.json", {"note": "10 s each, no speech, synthetic", "runs": {}})
    out["runs"]["nvidia"] = {name: ears.recognize(sound.astype(np.float32) / 32768, sample_rate=16000)
                             for name, sound in noise_clips().items()}
    log.info(out["runs"]["nvidia"])
    save("v12_silence.json", out)


def turns():
    from silero_vad import load_silero_vad
    vad = load_silero_vad()
    curves = {}
    for c in CLIPS:
        sound, _ = V.read_wav(V.DATA / c["wav"])
        curves[c["id"]] = [round(p, 3) for p in V.speech_curve(sound, vad)]
    gaps = {k: V.pauses(v) for k, v in curves.items()}
    waits = [200, 300, 400, 500, 600, 700, 800, 1000]
    sweep = [{"wait_ms": w, "cut_off": sum(any(g >= w for g in gs) for gs in gaps.values()), "of": len(gaps)}
             for w in waits]
    for s in sweep:
        log.info(s)
    save("v12_vad.json", {"chunk_ms": 32, "threshold": 0.5, "date": time.strftime("%Y-%m-%d"), "curves": curves,
                          "pauses_ms": gaps, "sweep": sweep,
                          "note": "read sentences; people who think while they talk pause longer, so the share cut "
                                  "off is a lower bound"})


def room_echo(sound, gain_db, rate=16000, delay_ms=30, tail_ms=120):
    """What the microphone gets from the loudspeaker: later, quieter and smeared by the room. Simulated."""
    rng = np.random.default_rng(V.SEED)
    n = int(tail_ms / 1000 * rate)
    room = rng.normal(0, 1, n) * np.exp(-np.arange(n) / (n / 5))
    room[0] = 6.0
    room /= np.sqrt((room ** 2).sum())
    wet = np.convolve(sound.astype(np.float32), room)
    wet *= np.sqrt((sound.astype(np.float32) ** 2).mean()) / np.sqrt((wet ** 2).mean())
    return np.concatenate([np.zeros(int(delay_ms / 1000 * rate)), wet]) * 10 ** (gain_db / 20)


def loud(sound, rms=2000):
    x = sound.astype(np.float32)
    return x * rms / np.sqrt((x ** 2).mean())


def bargein():
    from silero_vad import VADIterator, load_silero_vad
    vad = load_silero_vad()
    rng = np.random.default_rng(V.SEED)
    rate, results = 16000, []
    # 20 pairs: clip k is the bot, clip k+20 the user, who starts talking 3 s after the bot
    for level in (None, -40, -30, -20, -10):
        for threshold in (0.5, 0.9):
            for k in range(20):
                bot = loud(V.read_wav(V.DATA / CLIPS[k]["wav"])[0])
                user = loud(V.read_wav(V.DATA / CLIPS[k + 20]["wav"])[0])
                onset = V.speech_curve(user.astype(np.int16), vad)
                first = next(i for i, p in enumerate(onset) if p >= 0.5) * V.VAD_CHUNK     # when the user really starts
                start = 3 * rate
                mic = rng.normal(0, 20, start + len(user))
                if level is not None:
                    echo = room_echo(bot, level)[:len(mic)]
                    mic[:len(echo)] += echo
                mic[start:] += user
                mic = np.clip(mic, -32768, 32767).astype(np.int16)
                turn = VADIterator(vad, threshold=threshold, sampling_rate=rate, min_silence_duration_ms=500)
                heard = None
                for i in range(0, len(mic) - V.VAD_CHUNK + 1, V.VAD_CHUNK):
                    import torch
                    event = turn(torch.from_numpy(mic[i:i + V.VAD_CHUNK].astype(np.float32) / 32768))
                    if event and "start" in event:
                        heard = i + V.VAD_CHUNK
                        break
                turn.reset_states()
                false = heard is not None and heard <= start
                results.append({"pair": k, "echo_db": level, "threshold": threshold, "false": bool(false),
                                "missed": heard is None,
                                "delay_ms": None if heard is None or false else round((heard - start - first) / rate * 1000)})
            part = [r for r in results if r["echo_db"] == level and r["threshold"] == threshold]
            delays = [r["delay_ms"] for r in part if r["delay_ms"] is not None]
            log.info(f"echo {level} dB, threshold {threshold}: {sum(r['false'] for r in part)}/20 false, "
                     f"{sum(r['missed'] for r in part)} missed, median delay {np.median(delays) if delays else None} ms")
    save("v12_bargein.json", {"note": "simulated microphone: noise + delayed, attenuated, smeared copy of the bot's voice "
                                      "+ a user who starts after 3 s; echo_db is the echo's loudness against the user's",
                              "date": time.strftime("%Y-%m-%d"), "runs": results})


def loud_start(sound, share):
    """The first 50 ms in a row louder than this share of the clip's loud parts, in samples."""
    frames = sound[:len(sound) // 160 * 160].reshape(-1, 160)
    ok = np.sqrt((frames ** 2).mean(1))
    ok = ok > share * np.percentile(ok, 90)
    return next(i for i in range(len(ok) - 5) if ok[i:i + 5].all()) * 160


def onset():
    import torch
    from silero_vad import VADIterator, load_silero_vad
    vad, rng, rate = load_silero_vad(), np.random.default_rng(V.SEED), 16000
    late = {share: [] for share in (0.1, 0.2, 0.3)}               # three definitions of "the user has started"
    for c in CLIPS:
        user = loud(V.read_wav(V.DATA / c["wav"])[0])
        for shift in (0, V.VAD_CHUNK // 2):                       # speech does not start at the edge of a block
            start = rate + shift
            mic = rng.normal(0, 20, start + len(user))
            mic[start:] += user
            mic = np.clip(mic, -32768, 32767).astype(np.float32) / 32768
            turn = VADIterator(vad, threshold=0.5, sampling_rate=rate, min_silence_duration_ms=500)
            for i in range(0, len(mic) - V.VAD_CHUNK + 1, V.VAD_CHUNK):
                if "start" in (turn(torch.from_numpy(mic[i:i + V.VAD_CHUNK])) or {}):
                    for share in late:
                        late[share].append(round((i + V.VAD_CHUNK - start - loud_start(user, share)) / rate * 1000))
                    break
            turn.reset_states()
    for share, ms in late.items():
        log.info(f"start = {share:.0%} of loud: n {len(ms)}, median {np.median(ms):.0f} ms, 90% within {np.percentile(ms, 90):.0f} ms")
    save("v12_onset.json", {"note": "ms from the start of speech to the detector's event; the start is where 50 ms in a row are "
                                    "louder than this share of the clip's loud parts", "date": time.strftime("%Y-%m-%d"),
                            "late_ms": late})


def splitter():
    texts = {"answer": "Այո, կերևա։ Ցածր ամպեր գրեթե չկան։",
             "typed_colon": "Այո, կերևա: Ցածր ամպեր գրեթե չկան:",
             "english": "Yes, it will. There are almost no low clouds."}
    out = {}
    for name, text in texts.items():
        pieces = [text[i:i + 4] for i in range(0, len(text), 4)]          # as a model would send it, piece by piece
        out[name] = {"text": text, "latin_marks": list(V.sentences(pieces, V.LATIN_ENDS)),
                     "armenian_marks": list(V.sentences(pieces, V.ARMENIAN_ENDS))}
        log.info(f"{name}: {len(out[name]['latin_marks'])} piece(s) with Latin marks, "
                 f"{len(out[name]['armenian_marks'])} with Armenian marks")
    save("v12_splitter.json", out)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["stt", "silence", "turns", "bargein", "onset", "splitter"]
    t0 = time.perf_counter()
    for step in steps:
        {"stt": stt, "silence": silence, "turns": turns, "bargein": bargein, "onset": onset,
         "splitter": splitter}[step]()
    log.info(f"finished {steps} in {time.perf_counter() - t0:.0f} s")
