"""Do LiveKit's own sentence splitters find Armenian sentence ends? Free, ~5 s, no network.
Writes ../results/v14_livekit_splitter.json.
    uv run --project llms/06_voice/livekit_bot python llms/06_voice/livekit_bot/check_splitters.py
"""
import json
from importlib.metadata import version
from pathlib import Path

from livekit.agents import tokenize

from bot import ArmenianSentences

TEXTS = {"armenian": "Այո, կերևա։ Ցածր ամպեր գրեթե չկան, ուստի տեսանելիությունը լավ կլինի։ Բարի ճանապարհ։",
         "english": "Yes, it will. There are almost no low clouds, so visibility will be good. Have a good trip."}
SPLITTERS = {"LiveKit blingfire (default)": tokenize.blingfire.SentenceTokenizer(min_sentence_len=1),
             "LiveKit basic": tokenize.basic.SentenceTokenizer(min_sentence_len=1), "ours": ArmenianSentences()}
found = {name: {lang: len(s.tokenize(text)) for lang, text in TEXTS.items()} for name, s in SPLITTERS.items()}
out = {"livekit_agents": version("livekit-agents"), "true_sentences": 3, "texts": TEXTS, "found": found}
path = Path(__file__).resolve().parents[1] / "results" / "v14_livekit_splitter.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(found)
