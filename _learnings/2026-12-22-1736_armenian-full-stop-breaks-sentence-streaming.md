# Sentence splitters do not know the Armenian full stop, so a voice bot waits for the whole answer

**Symptom.** Streaming speech sends the first finished sentence to the voice while the model is still writing. In Armenian
nothing was sent until the end of the answer, and no error appeared.

**Cause.** The usual splitters look for `.`, `?` and `!`. An Armenian sentence ends with `։` (U+0589). LiveKit Agents 1.9.6
has two built-in splitters; on a text of 3 sentences both find 3 in English and 1 in Armenian
(`llms/06_voice/results/v14_livekit_splitter.json`). In our bot the mistake cost 1.2 to 1.6 s on every answer.

**What to do.** Split on `։` and also on a plain colon at the end of a word, because many people and models type the colon
instead. Test every text tool on one Armenian paragraph before trusting its default.

**Also measured the same day:** Gemini 3.8 Flash TTS does not stream through OpenRouter. It makes the whole clip first, about
4.7 s for 156 characters, so the length of the first sentence decides how long the user waits. Flash-Lite TTS, with the same
voice name, starts in under a second.
