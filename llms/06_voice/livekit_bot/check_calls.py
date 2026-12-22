"""One real call to each service through the bot's own session objects: does LiveKit's OpenAI plugin work with OpenRouter?
No microphone. About $0.002, written to ../results/v14_calls.jsonl with estimated costs (LiveKit does not report them).
    uv run --project llms/06_voice/livekit_bot python llms/06_voice/livekit_bot/check_calls.py
"""
import asyncio
import json
import time
import wave
from datetime import datetime
from pathlib import Path

from livekit import rtc
from livekit.agents import AgentSession

import bot

HERE = Path(__file__).resolve().parents[1]
LEDGER = HERE / "results" / "v14_calls.jsonl"


def ledger(model, cost, note):
    line = {"time": datetime.now().isoformat(timespec="seconds"), "kind": "livekit", "model": model, "cost": cost,
            "estimated": True, "note": note}
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


async def main():
    session: AgentSession = bot.build_session()
    with wave.open(str(HERE / "data" / "questions" / "ararat.wav")) as w:
        pcm, rate = w.readframes(w.getnframes()), w.getframerate()
    t0 = time.perf_counter()
    heard = await session.stt.recognize(rtc.AudioFrame(pcm, rate, 1, len(pcm) // 2), language="hy")
    print(f"ears  {time.perf_counter() - t0:.2f} s:", heard.alternatives[0].text)
    ledger("elevenlabs/scribe-v2", len(pcm) / 2 / rate * 6.11e-5, "check_calls: ears")

    await session.start(agent=bot.Assistant())
    result = await session.run(user_input=heard.alternatives[0].text)
    for event in result.events:
        print("loop ", type(event).__name__, str(getattr(event, "item", ""))[:230])
    ledger("deepseek/deepseek-v4.1-flash", 0.0003, "check_calls: the loop")

    voice, t0, first, seconds = session.tts, time.perf_counter(), None, 0.0
    async with voice.stream() as stream:
        stream.push_text("Այո, կերևա։ Ցածր ամպեր գրեթե չկան։")
        stream.end_input()
        async for piece in stream:
            first = first or time.perf_counter() - t0
            seconds += piece.frame.duration
    print(f"mouth {first:.2f} s to the first sound, {seconds:.1f} s of sound")
    ledger("google/gemini-3.8-flash-tts", seconds * 25 * 9e-6, "check_calls: mouth")
    await session.aclose()


if __name__ == "__main__":
    asyncio.run(main())
