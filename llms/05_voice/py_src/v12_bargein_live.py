"""Interrupting the bot, against the real services: converse() of voice_lib with a simulated microphone and loudspeaker.
                                                                                       -> results/v12_bargein_live.json
Two scenes, 32 ms blocks in real time, from a queue like the real microphone, so blocks pile up while nobody reads them:
  talks   the user asks again one second after the bot has started to talk
  early   the user goes on 1.5 s after the question, before the bot has said anything
Saved: every event with its time, how far the program fell behind the microphone, and the wait from the user's last word to
the bot's next sound (it includes the 0.5 s of silence that ends a turn).
"first_version" in the results file is one run of each scene with the code of 22 December, measured on 25 December: it waited
for the old request to finish before it listened again.

About 50 s and $0.01 for one run of each scene. Paid calls go on the ledger of voice_lib. With less than about $2 of credit
OpenRouter refuses the second or third scene (402, in flight): that ended the run of 25 December after one of each.
Run:  ./ma/.venv/Scripts/python.exe llms/05_voice/py_src/v12_bargein_live.py [runs]
"""
import json
import logging
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import voice_lib as V  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(REPO / "logs" / "v12_bargein_live.log", encoding="utf-8")])
log = logging.getLogger("v12_bargein_live")
OUT = V.RESULTS / "v12_bargein_live.json"
SCENES = {"talks": [("wait", 0.6), ("say", "sky"), ("until_talking", 1.0), ("say", "sky"), ("until_talking", 2), ("wait", 2)],
          "early": [("wait", 0.6), ("say", "sky"), ("wait", 1.5), ("say", "sky"), ("until_talking", 2), ("wait", 2)]}
T0 = time.perf_counter()


def now():
    return round(time.perf_counter() - T0, 2)


class Room:
    """A loudspeaker that plays 24 kHz sound at the speed of speech, silently, and notes when it starts and stops."""

    def __init__(self):
        self.waiting, self.played, self.talking, self.events = bytearray(), 0, False, []
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        while True:
            time.sleep(0.02)
            n = min(len(self.waiting), 960)                       # 20 ms
            if bool(n) != self.talking:
                self.talking = bool(n)
                self.events.append((now(), "bot starts" if n else "bot stops"))
            del self.waiting[:n]
            self.played += n

    def feed(self, piece):
        self.waiting += piece

    def stop(self):
        self.waiting.clear()

    def busy(self):
        return bool(self.waiting)


def microphone(script, room, events, behind):
    line, rng = queue.Queue(), np.random.default_rng(V.SEED)

    def talk():
        def put(sound):
            for i in range(0, len(sound) - V.VAD_CHUNK + 1, V.VAD_CHUNK):
                line.put(sound[i:i + V.VAD_CHUNK])
                time.sleep(V.VAD_CHUNK / 16000)

        def quiet(seconds):
            put(rng.normal(0, 15, int(seconds * 16000)).astype(np.int16))

        for kind, value in script:
            if kind == "say":
                events.append((now(), "user starts"))
                put(V.read_wav(V.DATA / "questions" / f"{value}.wav")[0])
                events.append((now(), "user stops"))
            elif kind == "wait":
                quiet(value)
            else:
                while not room.talking:
                    quiet(0.064)
                quiet(value)
        line.put(None)

    threading.Thread(target=talk, daemon=True).start()
    while (block := line.get()) is not None:
        behind.append(line.qsize() * V.VAD_CHUNK / 16000)
        yield block


def play(scene):
    room, events, behind, before = Room(), [], [], V.spent()
    history = V.converse(microphone(SCENES[scene], room, events, behind), room)
    events = sorted(events + room.events)
    last = max(t for t, what in events if what == "user stops")
    run = {"scene": scene, "answer_after": round(next(t for t, what in events if what == "bot starts" and t > last) - last, 2),
           "microphone_behind": round(max(behind), 2), "events": events, "history": history,
           "cost": round(V.spent() - before, 5)}
    log.info(f"{scene}: next answer {run['answer_after']} s after the user's last word, program at most "
             f"{run['microphone_behind']} s behind the microphone, ${run['cost']}")
    return run


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    V.connect()
    out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    out.setdefault("now", [])                                     # earlier runs stay
    for _ in range(runs):
        for scene in SCENES:
            out["now"].append({**play(scene), "date": time.strftime("%Y-%m-%d")})
            OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info(f"finished in {now():.0f} s, ledger ${V.spent():.4f}")
