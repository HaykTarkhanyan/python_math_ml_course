"""The ears and the mouth: speech to text for the answers, text to speech for the questions. The two models of the voice lesson."""
import hashlib
import re

from interview_app import config, shared
from interview_app.limits import Refused

NOTES = re.compile(r"\[[^\]]*\]")           # [pause], [music]: what the recognizer says about the sound, not what was said
BYTES_PER_SECOND = 48_000                   # the voice sends 24,000 numbers a second, two bytes each


def hear(recording, kind, interview, user):
    """A recording, as the browser made it -> what was said."""
    if len(recording) > config.MAX_RECORDING_BYTES:
        raise Refused(413, "too_long", "The recording is too long.")
    file_type = kind.split(";")[0].split("/")[-1]                # "audio/webm;codecs=opus" -> "webm"

    with shared.budget.paying(user, "recording", interview["id"]) as bill:
        reply = shared.client.audio.transcriptions.create(
            model=config.EARS,
            language=interview["language"],
            file=(f"answer.{file_type}", recording, kind),
        ).model_dump()
        bill.cost = reply["usage"]["cost"]

    text = " ".join(NOTES.sub("", reply["text"]).split())
    if not any(letter.isalnum() for letter in text):
        raise Refused(422, "heard_nothing", "No words were heard.")
    return text


def speak(text, interview, user):
    """A question -> a WAV file with our voice. Made once and kept: the questions of the bank come back again and again."""
    name = hashlib.sha256(f"{config.MOUTH} {config.VOICE} {text}".encode()).hexdigest()[:24]
    file = config.SOUNDS / f"{name}.wav"
    if file.exists():
        return file.read_bytes()

    with shared.budget.paying(user, "sentence", interview["id"]) as bill:
        sound = shared.client.audio.speech.create(
            model=config.MOUTH,
            voice=config.VOICE,
            input=text,
            response_format="wav",
        ).content
        bill.cost = len(sound) / BYTES_PER_SECOND * config.PRICE_PER_SPOKEN_SECOND       # this reply carries no price

    config.SOUNDS.mkdir(parents=True, exist_ok=True)
    unfinished = file.with_suffix(".part")
    unfinished.write_bytes(sound)
    unfinished.replace(file)                                     # nobody ever reads half a file
    return sound
