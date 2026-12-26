# Waiting for a cancelled thread is not cancelling it: the voice bot went deaf for 3.7 s

**Symptom.** `converse()` in `llms/05_voice/voice_lib.py` stopped the sound at once when the user interrupted, and all tests with
fake services passed. Against the real services (25 Dec 2026, simulated microphone in real time) the program then fell 1.6 s
and 3.7 s behind the microphone, and the next answer came 6.9 s after the user's last word.

**Cause.** After `cancel.set()` the main loop called `answer.join()`. The answer thread checked `cancel` only when a piece of sound
arrived, and it was blocked in `queue.get()` until the voice service had made the whole clip.

**Fix.** Every wait has to notice the cancel: `get(timeout=0.05)` in a loop that checks the event, no new request after it, and
`join(0.2)` instead of `join()`. Now: at most 0.42 s behind in 4 runs; the next
answer after 4.2 and 5.6 s (`results/v12_bargein_live.json`). One run had suggested a bigger gain than two did.

**Why the tests missed it.** The fake services answered at once, so there was nothing to wait for. A fake that stands in for a slow
service has to be slow.
