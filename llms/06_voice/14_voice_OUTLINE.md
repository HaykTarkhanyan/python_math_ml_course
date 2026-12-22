# Video 14 - Voice in and out: outline (deck `14_voice` and notebook `14_voice_solution`)

**Status:** draft for approval, 2026-12-22. Nothing built. Options, prices and sources: `VOICE_PLAN.md`. Open choices: Q91-Q96
there. A frame or part marked with a Q number changes with that answer; unmarked ones do not.

Evidence labels: **measured** (by our notebook or batch script, saved to `results/`), **cited** (source and date on the
slide), **illustration** (labelled as such).

## The session in one paragraph

Students put ears and a mouth on the agent loop from video 05. The first version works and feels broken: the user waits in
silence. They time each stage, stream it, and time it again. Then they decide whose turn it is to speak, let the user
interrupt, and compare the whole thing with one speech-to-speech model. Last, they check whether any of it can hear
Armenian, with a number and its uncertainty.

What students already have: API calls and streaming text (video 04), the tool loop (05), edit distance (video 13, "Edit
distance, by hand"), confidence intervals and the bootstrap (statistics part). What they do not have: transformer theory, audio
theory (L35 and L36 were never taught).

## Checked before writing this outline

- **By-hand example** (run with `rapidfuzz`, already in `ma`): reference «Վաղը ժամը քանիսի՞ն է դասը։», heard as «Վաղը ժամը
  քանիսին է դաս։». Counting marks: 2 wrong words of 5, 40%. After removing marks: 1 of 5, 20%.
- **The sentence splitter:** a splitter on `.`, `?`, `!` finds 0 sentence ends in «Այո, կերևա։ Ցածր ամպեր գրեթե չկան։»; adding `։`
  finds 2.
- **SDK:** `openai` 2.6.1 in `ma` already has the speech and transcription calls, and `websockets` 17.4 is installed.
- The Armenian lines in this file pass the style lint with 0 errors.

## Deck, frame by frame

Skeleton per `ml/SLIDE_STYLE.md`. Figures come from `py_src/v14_figs.py`, which reads `results/*.json`. Armenian text goes inside
the figures. Model names carry their year on the slides. The plan page guessed about 12 new frames; this list has 28 new
ones (the recap included) and 4 reworked from L35, mostly because Armenian now has real numbers to show.

### 0. Cold open

1. **"Ask it about Ararat, out loud"** - the video 05 question, now spoken: «Վաղն առավոտյան Երևանից Արարատը կերևա՞։» The
   first working version answers correctly after a long silence. Play the clip. Measured.
2. **"Predict: where did the seconds go?"** - five suspects: waiting to be sure you finished, speech-to-text, the model, the
   weather tool, text-to-speech. Students rank them; section 2 answers.

Outline frame.

### 1. Ears and a mouth on the loop (transition: "Three models, and a loop you already wrote.")

3. **"The cascade"** - sound, speech-to-text, `agent()`, text-to-speech, sound. The middle box is video 05's loop, unchanged.
   Illustration.
4. **"Three calls"** - the one code frame: transcribe, `agent(question)`, speak. Same client, same key. (Model names: Q91, Q92)
5. **"Write for the ear"** - the same answer with and without a voice prompt: no lists, no markdown, two short sentences.
   Measured: seconds of speech before and after.
6. **"What the text cannot carry"** - from L35's "The cascade, and what falls out of it": emotion, pace, who is speaking,
   "say that again, but angrier". Reworded without references to untaught lectures.

### 2. Where the time goes (transition: "The user does not care which box is slow.")

7. **"What we time"** - from the last moment of speech to the first moment of sound: time to first audio. ElevenLabs publishes
   about 100 ms for Eleven v4 Turbo and says itself that this excludes the network, the model and the player. Cited.
8. **"One after another"** - waterfall of the first version, each stage waiting for the last. Median of 5 runs, with the range.
   Measured (`v14_01_waterfall_batch`).
9. **"Start talking before you finish thinking"** - tokens fill a sentence, the sentence goes to text-to-speech, sound starts while
   the model still writes. Illustration.
10. **"The splitter that never fires"** - by hand: the usual splitter looks for `.`, `?`, `!`; Armenian ends a sentence with `։`, so
    nothing is sent until the very end and streaming gains nothing. Measured: time to first audio with and without the fix.
11. **"Streamed"** - both waterfalls together. Measured (`v14_02_waterfall_streamed`).
12. **"What to say while a tool runs"** - the weather call is silence too; a short "let me check" covers it. Measured on
    the one-tool and two-tool questions.

### 3. Whose turn is it? (transition: "People leave gaps of about a fifth of a second. Software has to guess." L35's number; find its source at build)

13. **"Is anyone speaking?"** - voice activity detection (VAD): every 32 ms, one number between 0 and 1. Our clip with the curve under
    it. Measured (`v14_03_vad`). (Q94)
14. **"Predict: how long a silence means 'I am done'?"** - then the sweep from 200 to 1,000 ms: a short wait cuts people off,
    a long one is added to every single answer. OpenAI's docs use 500 ms in their example. Measured (`v14_04_endpoint`).
15. **"Barge-in: four things to stop"** - the speaker, the queue of sound, the model and speech requests still running, and the
    history: keep only what the user heard. Illustration, with the measured time from the first word to silence.
16. **"The bot that interrupts itself"** - its own voice reaches the microphone. Measured with a simulated echo: false
    interruptions with and without it. Fix: headphones, or the browser's echo cancellation.

### 4. One model instead of three (transition: "What if nothing is turned into text?")

17. **"Speech to speech"** - one open connection; sound goes in and out as events; the tools keep the same JSON schema. (Q93)
18. **"The same questions, both ways"** - table: time to first audio, cost, right tool called, transcript available.
    Measured (`v14_05_realtime`). (Q93)
19. **"The honest counter-argument"** - from L35: why cascades are still used: you can read the transcript, swap a part, and
    audit it. Our measured numbers replace L35's.

### 5. Can it hear Armenian? (transition: "Every vendor lists Armenian. A list is not a measurement.")

20. **"Word error rate, by hand"** - video 13's edit distance on words, with the example above: 40% or 20%, depending on
    whether the question mark counts.
21. **"The mark inside the word"** - `՞` sits inside the Armenian word, so one missed mark is one wrong word. ArmBench: BuzzASR (2026) on
    Common Voice scores 22.9% counting marks and capitals, 4.1% without. Always ask which one a number is. Cited.
22. **"What vendors say"** - AssemblyAI's Armenian page: "industry-leading accuracy"; its own docs put Armenian at 25 to 50% WER for
    Universal-2. ElevenLabs: 5 to 10%. Deepgram: a language code and no number. Cited.
23. **"What one outside test found"** - ArmBench v1.1 (Nov 2026), six rows by three kinds of speech. Two notes on the slide:
    three of its five sets are private, and its makers' own model is second. Cited (`v14_06_armbench`).
24. **"Same model, different speech"** - Deepgram Nova-3: 7.3% on Common Voice, 33.6% on FLEURS, 75.8% on films. Test on the
    speech you will really get. Cited.
25. **"Predict, then look: our sentences"** - each model on our 20 and on 20 FLEURS clips, with intervals.
    Measured (`v14_07_wer`). (Q91, Q96)
26. **"What 20 sentences can tell you"** - at 10% on about 200 words, plus or minus 4 points at best. A paired bootstrap over
    sentences: which gaps survive? Measured.
27. **"Give it silence"** - Whisper invented text in about 1% of recordings, mostly around long silences (Koenecke et al., 2024;
    L35's box). Ours: a silent clip and a noisy one through every model. The VAD from section 3 is the fix. Measured.
28. **"And can it speak Armenian?"** - no independent comparison found. Our test: a model speaks 20 sentences, a recognizer
    writes them down, we count errors; then a person listens. The recognizer's own errors are the floor. Measured. (Q92)

### 6. Before you build one (transition: "A demo talks to you. A product talks to strangers.")

29. **"What a minute costs"** - cascade and realtime, from our ledger; the idea of L35's "The bill". Measured.
30. **"A voice is personal data"** - consent, how long recordings are kept, and that a few seconds are enough to copy a voice (OhanTTS asks for a
    3 to 10 second clip). Where the sound is processed: video 15.
31. **"What a framework gives you"** - our parts beside Pipecat's names for them: transport, VAD, turn-taking, interruption.
    Cited. (Q95)

### Recap and Next

32. **Recap** - one line per section. **Next:** cloud AI platforms (video 15). The Armenian voice prep assistant (project 2) starts from
    this notebook.

Not used from L35: the signal-processing primer, the encoder designs, `latency_budget` (our measurement replaces it) and "Where audio
models still fail", except its silence box. L35 and L36 stay whole for the theory part.

## Notebook `14_voice_solution.ipynb`

Written and executed by `py_src/build_voice_nb.py` (CONVENTIONS "Notebooks": helpers in the notebook, no recorder, the first call of
each kind prints everything). Every cell works on a recorded clip; the live microphone is one cell in part F.

| Part | What happens | Saves | Needs |
|---|---|---|---|
| A. Sound in and out | load a clip, look at it, play it, record 5 seconds | - | Q94 for recording |
| B. The first cascade | transcribe, `agent()` from video 05 without the recorder, speak; every step printed; the voice prompt | - | Q91, Q92 |
| C. Time it | a small timer; 3 questions (no tool, one tool, two tools), 5 runs each; the waterfall | `results/v14_cascade.json` | B |
| D. Stream it | streaming version of the loop; the splitter with and without `։`; same questions, same timer | `results/v14_cascade.json` | B |
| E. Whose turn | VAD on a clip; the silence sweep on clips with pauses inside sentences | `results/v14_vad.json` | Q94 |
| F. Barge-in | a clip played into a simulated microphone while the bot speaks; the echo test; then one live cell | `results/v14_bargein.json` | Q94 |
| G. Speech to speech | one session with every event printed; the 3 questions, timed; the same tools | `results/v14_realtime.json` | Q93 |
| H. Armenian | WER by hand and in code; all models on both sets; intervals and the paired bootstrap; the silent clip | `results/v14_stt.json`, `results/v14_silence.json` | Q91, Q96 |
| I. Speaking Armenian | the round trip | `results/v14_tts.json` | Q92 |
| Homework | 10 sentences in your own voice, two models, one honest paragraph: is the difference real? Free route: NVIDIA's model on the CPU | - | - |

Heavy or repeated paid work (C, D, G, H, I) runs once in `py_src/v14_runs.py`, which writes the JSON and a cost ledger
`results/v14_calls.jsonl`; the notebook reads it and makes a few live calls of each kind.

## What gets measured, and how

- **Time to first audio:** from the last sample of speech (marked by hand in the clip) to the first sample given to the
  speaker. Stages: end-of-turn wait, speech-to-text, first model token, tools, first sound. Median and range of 5 runs, with
  date and city. The end-of-turn wait is a setting, not a measurement, so it is drawn in another colour.
- **WER:** strict and normalized side by side, total errors over total words. Normalizing removes marks and capitals and
  makes `եւ` and `և` equal; numbers are accepted as digits or as words, by listing both in the reference.
- **Intervals:** bootstrap over sentences (seed 509); model against model on the same resampled sentences.
- **Turn-taking:** for each silence setting, the share of sentences cut off and the wait added.
- **Barge-in:** milliseconds from the first word of the interruption to silence; false interruptions per minute of bot speech.

Each results file stores the date, model ID, provider, raw output, seconds and cost for every call, so figures can be redrawn
without paying again.

## The 20 sentences (after Q96)

Five each of four kinds, drafted for your approval before recording. Examples:

- a question: «Վաղը ժամը քանիսի՞ն է դասը։»
- a date and a time: «Քննությունը հունվարի 15-ին է, առավոտյան ժամը 10-ին։»
- a name or a place: «Երևանից Արարատը երևո՞ւմ է։»
- an English term inside Armenian: «Ի՞նչ է overfitting-ը, կարո՞ղ եք օրինակ բերել։»

## What can start before any answer

- Deck: frames 1-3, 5-12, 15, 16, 19-24, 26, 29, 30, and all transitions. Their text and layout are fixed; the measured
  numbers wait for the runs.
- Notebook: the loop without the recorder, its streaming version tested on text only, the splitter, the timer, the WER and bootstrap
  functions, the results format.

## Files

- `14_voice.tex` and `.pdf` (plus the `_notes.pdf` copy until taught), `VOICE_PLAN.md`, this file
- `14_voice_solution.ipynb` and `.html`
- `py_src/`: `build_voice_nb.py`, `v14_runs.py`, `v14_figs.py`; with Q95 (a), `pipecat_bot/` with its own environment
- `data/`: clips and their texts (own recordings only if Q96 allows), `results/`, `fig/`
