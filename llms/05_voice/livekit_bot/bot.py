"""The voice agent of video 12's notebook, built with LiveKit Agents: the same ears, model, tool and voice, about 40
lines instead of our 200, because the framework brings the microphone, the turn-taking and barge-in.

Runs in the terminal, without a LiveKit server or account. Wear headphones.
    uv run --project llms/05_voice/livekit_bot python llms/05_voice/livekit_bot/bot.py console
Ctrl+C ends it. Needs OPENROUTER_API_KEY in the repository's .env. A minute of talking costs about a cent.
"""
import os
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, function_tool, tts
from livekit.agents import tokenize as splitters
from livekit.plugins import openai, silero

REPO = Path(__file__).resolve().parents[3]
load_dotenv(REPO / ".env")
sys.path.append(str(REPO / "llms" / "03_tools_agents"))
import tools_lib  # noqa: E402  (the weather tool of video 05)

OPENROUTER = {"base_url": "https://openrouter.ai/api/v1", "api_key": os.environ["OPENROUTER_API_KEY"]}
RULES = (f"You are a helpful assistant in Yerevan, Armenia. Today is {date.today():%A, %Y-%m-%d}. Use the tools when a "
         "question needs current information. Your answer is read aloud by a voice. Answer in Armenian. Begin with a "
         "complete sentence of four to eight words, then add one more short sentence. No lists, no markdown. Write numbers and "
         "units as Armenian words, and English words in Armenian letters.")


class Assistant(Agent):
    def __init__(self):
        super().__init__(instructions=RULES)

    @function_tool
    async def get_weather(self, city: str, date: str = "", hour: int = 9) -> dict:
        """Weather in a city (English name): now, or the forecast for a date (YYYY-MM-DD) at an hour (0-23)."""
        return tools_lib.get_weather(city, date or None, hour)


def armenian_sentences(text: str) -> list[tuple[str, int, int]]:
    """LiveKit's own splitters look for . ? ! and miss the Armenian full stop, so the voice would wait for the end."""
    out, start = [], 0
    for i, letter in enumerate(text):
        if letter in "։:.!?" and (i + 1 == len(text) or text[i + 1].isspace()):
            out.append((text[start:i + 1].strip(), start, i + 1))
            start = i + 1
    if text[start:].strip():
        out.append((text[start:].strip(), start, len(text)))
    return out


class ArmenianSentences(splitters.SentenceTokenizer):
    def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
        return [sentence for sentence, _, _ in armenian_sentences(text)]

    def stream(self, *, language: str | None = None) -> splitters.SentenceStream:
        return splitters.token_stream.BufferedSentenceStream(
            tokenizer=armenian_sentences, min_token_len=1, min_ctx_len=1)


def build_session() -> AgentSession:
    voice = openai.TTS(model="google/gemini-3.8-flash-tts", voice="Sadaltager", response_format="pcm", **OPENROUTER)
    return AgentSession(
        vad=silero.VAD.load(),                                                        # is anyone speaking?
        stt=openai.STT(model="elevenlabs/scribe-v2", language="hy", use_realtime=False, **OPENROUTER),
        llm=openai.LLM.with_openrouter(model="deepseek/deepseek-v4.1-flash", reasoning_effort="none"),
        tts=tts.StreamAdapter(tts=voice, sentence_tokenizer=ArmenianSentences()),     # one sentence at a time
        turn_handling={"turn_detection": "vad",                                       # silence ends a turn
                       "endpointing": {"min_delay": 0.5},
                       "interruption": {"mode": "vad", "min_duration": 0.5}},         # barge-in
    )


server = AgentServer()


@server.rtc_session()
async def talk(ctx: JobContext):
    await build_session().start(agent=Assistant(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
