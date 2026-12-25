"""How do speech recognizers handle Armenian mixed with English ML terms? Ten 20-second clips from five published lectures.

The clips are drawn with a seed before any recognizer hears them. Nobody has checked a text by hand (instructor, Q145), so this
measures no error rate: it shows where the recognizers agree and how each of them writes the English terms.

  fetch      five lectures, a random 40 s of each, cut in two          -> clips/ (not in git), results/clips.json
  recognize  three hosted recognizers and NVIDIA's model on this CPU   -> results/transcripts.json (raw, saved after every call)

About 2 min to fetch and 2 min to recognize, about $0.04. Needs yt-dlp, ffmpeg and OPENROUTER_API_KEY in the repository's .env.
Run:  ./ma/.venv/Scripts/python.exe llms/interview_prep/speech_test/mixed_speech.py fetch recognize
"""
import base64
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import openai

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llms" / "05_voice"))
import voice_lib as V  # noqa: E402

V.LEDGER, V.CAP = HERE / "results" / "calls.jsonl", 0.20
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(REPO / "logs" / "mixed_speech.log", encoding="utf-8")])
log = logging.getLogger("mixed_speech")
LECTURES = {"1j_xYLQrUAg": "[06] overfitting, cross validation", "P4vtUkkjMIU": "[08] hyperparameter tuning",
            "pYbmFtNxWQw": "[15] class imbalance, SMOTE", "dQThBIudT14": "[18] random forest", "oo3k0Mv-4RI": "[32] clustering"}
HOSTED = {"scribe_v2": "elevenlabs/scribe-v2", "gemini_3_flash": "google/gemini-3-flash-preview", "mai_transcribe": "microsoft/mai-transcribe-2.5"}
PROMPT = "Transcribe this Armenian speech word for word. Output only the transcription."
YT_DLP = ["yt-dlp", "--no-warnings", "--js-runtimes", "node", "--remote-components", "ejs:github"]   # without them: 403
CLIPS, TEXTS = HERE / "results" / "clips.json", HERE / "results" / "transcripts.json"


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def fetch():
    rng, out = np.random.default_rng(V.SEED), []
    (HERE / "clips").mkdir(exist_ok=True)
    for video, title in LECTURES.items():
        url = f"https://www.youtube.com/watch?v={video}"
        length = int(subprocess.run([*YT_DLP, "--print", "duration", url], capture_output=True, text=True, check=True).stdout)
        start = int(rng.uniform(0.2, 0.8) * length)                       # not the hello, not the goodbye
        whole, sound = HERE / "clips" / f"{video}.audio", HERE / "clips" / f"{video}.wav"
        if not whole.exists():                                            # the whole track: YouTube throttles a cut-out part
            subprocess.run([*YT_DLP, "-q", "-f", "139/bestaudio", "-o", str(whole), url], check=True, timeout=300)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", "40", "-i", str(whole), "-ac", "1", "-ar", "16000",
                        str(sound)], check=True)
        samples, rate = V.read_wav(sound)
        assert rate == 16000, rate
        for half in (0, 1):
            name = f"{video}_{half}"
            part = samples[half * 20 * rate:(half + 1) * 20 * rate]
            (HERE / "clips" / f"{name}.wav").write_bytes(V.wav_bytes(part, rate))
            out.append({"id": name, "lecture": title, "url": f"{url}&t={start + half * 20}s", "seconds": round(len(part) / rate, 1)})
        log.info(f"{title}: {length // 60} min, clip at {start} s")
        save(CLIPS, out)


def hosted(model, sound):
    wav = V.wav_bytes(sound, 16000)
    if "gemini" in model:
        reply = V.client.chat.completions.create(model=model, temperature=0, max_tokens=500, extra_body=V.NO_THINKING, messages=[
            {"role": "user", "content": [{"type": "text", "text": PROMPT},
                                         {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}}]}]).model_dump()
        text = reply["choices"][0]["message"]["content"]
    else:
        reply = V.client.audio.transcriptions.create(model=model, file=("clip.wav", wav), language="hy").model_dump()
        text = reply["text"]
    V.log_call("stt", model, (reply.get("usage") or {}).get("cost"))
    return text


def recognize():
    import onnx_asr
    V.connect()
    clips = json.loads(CLIPS.read_text(encoding="utf-8"))
    out = json.loads(TEXTS.read_text(encoding="utf-8")) if TEXTS.exists() else {}
    laptop = None
    for i, clip in enumerate(clips, 1):
        sound, _ = V.read_wav(HERE / "clips" / f"{clip['id']}.wav")
        mine = out.setdefault(clip["id"], {})
        for name, model in HOSTED.items():
            while name not in mine:
                try:
                    mine[name] = hosted(model, sound)
                except openai.APIStatusError as error:                    # too little credit for calls that are not settled yet
                    if error.status_code != 402 or "in_flight" not in str(error):
                        raise
                    log.warning("402 in flight, waiting 30 s")
                    time.sleep(30)
                save(TEXTS, out)
        if "nvidia_laptop" not in mine:
            laptop = laptop or onnx_asr.load_model("Vana-Labs/stt-fastconformer-armenian", revision="ec92cef52199c3874681321b13853e8fe602d23f", quantization="int8")
            mine["nvidia_laptop"] = laptop.recognize(sound.astype(np.float32) / 32768, sample_rate=16000)
            save(TEXTS, out)
        log.info(f"{i}/{len(clips)} {clip['id']} ${V.spent():.4f}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    for step in sys.argv[1:]:
        {"fetch": fetch, "recognize": recognize}[step]()
    log.info(f"finished {sys.argv[1:]} in {time.perf_counter() - t0:.0f} s")
