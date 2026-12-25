# Video 12 - Voice in and out: outline (deck `12_voice` and notebook `12_voice_solution`)

**Status:** approved and built 2026-12-22. Answers to Q91-Q96 and what the build found: `VOICE_PLAN.md`, sections 0 and 0b. The
frame list below is the deck as built; frames that were added or changed against the approved outline are marked.

Evidence labels: **measured** (by our notebook or batch script, saved to `results/`), **cited** (source and date on the
slide), **illustration** (labelled as such).

## The session in one paragraph

Students put ears and a mouth on the agent loop from video 05. The first version works and feels broken: the user waits in
silence. They time each stage, stream it, and time it again. Then they decide whose turn it is to speak, let the user
interrupt, and compare the whole thing with one speech-to-speech model. Last, they check whether any of it can hear
Armenian, with a number and its uncertainty.

What students already have: API calls and streaming text (video 04), the tool loop (05), confidence intervals and the bootstrap
(statistics part). What they do not have: the edit distance (its by-hand table is in video 13, after this one), transformer theory, audio
theory (L35 and L36 were never taught).

## Checked before writing this outline

- **By-hand example** (run with `rapidfuzz`, already in `ma`): reference «Վաղը ժամը քանիսի՞ն է դասը։», heard as «Վաղը ժամը
  քանիսին է դաս։». Counting marks: 2 wrong words of 5, 40%. After removing marks: 1 of 5, 20%.
- **The sentence splitter:** a splitter on `.`, `?`, `!` finds 0 sentence ends in «Այո, կերևա։ Ցածր ամպեր գրեթե չկան։»; adding `։`
  finds 2.
- **SDK:** `openai` 2.6.1 in `ma` already has the speech and transcription calls, and `websockets` 17.4 is installed.
- The Armenian lines in this file pass the style lint with 0 errors.

## Deck, frame by frame (as built)

Figures come from `py_src/v12_figs.py` and numbers from `py_src/v12_numbers.py`; both read `results/*.json`. Armenian text is drawn
inside the figures.

0. **Cold open.** "Ask it about Ararat, out loud" (our first run, with its silence); "Predict: where did the seconds go?"; Outline.
1. **Ears and a mouth on the loop.** The cascade; Three calls (code); Write for the ear (measured); What the text cannot carry
   (from L35).
2. **Where the time goes.** What we time; One after another (measured); **new: The voice that does not stream** (measured: through
   OpenRouter Aik's voice makes the whole clip first); Start talking before you finish thinking; The splitter that never fires (now with
   LiveKit's own splitters, measured); Four versions of the same bot (measured; adds "short first sentence" and "the faster voice
   model"); What to say while a tool runs.
3. **Whose turn is it?** Is anyone speaking?; Predict: how long a silence (sweep on 40 clips); Barge-in: four things to stop; The bot
   that interrupts itself (simulated echo).
4. **One model instead of three.** Speech to speech; The same questions, both ways (measured); **new: Fast is not the same as right**
   (GPT-Realtime asked for the wrong day); The honest counter-argument (from L35).
5. **Can it hear Armenian?** Word error rate, by hand; One transcript, three scores (**now a real clip**); What the vendors say; What
   one outside test found (**takes in** "Same model, different speech"); Predict; 40 sentences, 551 words (measured, with the FLEURS
   warning); What 40 sentences can tell you (paired bootstrap); **new: Open the failures before you blame the model** (the same Whisper
   on two companies); Now give them nothing to hear (measured); The round trip (measured); **new: Two models or twenty?** (measured).
6. **Before you build one.** What an answer costs; A voice is personal data; What a framework gives you (**LiveKit Agents**).
   Recap; Next: video 13.

Not used from L35: the signal-processing primer, the encoder designs, `latency_budget` (our measurement replaces it) and "Where audio
models still fail". L35 and L36 stay whole for the theory part.

## Notebook `12_voice_solution.ipynb`

Written and executed by `py_src/build_voice_nb.py` (CONVENTIONS "Notebooks": helpers in the notebook, no recorder, the first call of
each kind prints everything). Every cell works on a recorded clip; the live microphone is one cell in part F.

| Part | What happens | Reads or saves |
|---|---|---|
| A. Sound | load a clip, look at it, play it; LIVE: record yourself | `data/questions.json` |
| B. The first cascade | the three calls one by one, everything printed; the voice rules against a written answer | `results/v12_for_the_ear.json` (saved) |
| C. Where the seconds go | `turn_in_order`, one fresh run, then 5 runs of 3 questions; the choice of the model | `v12_cascade.json`, `v12_llm.json` |
| D. Streaming | the streaming loop, the splitter, one fresh run, five versions compared | `v12_cascade.json`, `v12_livekit_splitter.json` |
| E. Whose turn | the VAD curve computed live, the silence sweep | `v12_vad.json` |
| F. Barge-in | `Speaker`, `converse`; LIVE: a minute of conversation; the echo simulation | `v12_bargein.json` |
| G. Speech to speech | one fresh session with every event, then the comparison | `v12_realtime.json` |
| H. Armenian | WER by hand and in code, 7 recognizers on 40 clips, intervals, gaps, failures, silence | `v12_stt.json`, `v12_stt_providers.json`, `v12_silence.json` |
| I. Speaking Armenian | the round trip, "2 ... 20" | `v12_tts.json` |
| Homework | ten sentences of your own, two recognizers, one honest paragraph | - |

Heavy or repeated paid work (C, D, G, H, I) runs once in `py_src/v12_runs.py`, which writes the JSON and a cost ledger
`results/v12_calls.jsonl`; the notebook reads it and makes a few live calls of each kind.

## What gets measured, and how

- **Time to first audio:** from the last sample of speech (the clip is cut at its last sound) to the first sample given to the
  speaker. Stages: end-of-turn wait, speech-to-text, first model token, tools, first sound. The middle run and the range of 5 runs (3 for two of the versions), with
  date and city. The end-of-turn wait is a setting, not a measurement, so it is drawn in another colour.
- **WER:** strict and normalized side by side, total errors over total words. Normalizing removes marks and capitals and
  makes `եւ` and `և` equal; numbers are accepted as digits or as words, by listing both in the reference.
- **Intervals:** bootstrap over sentences (seed 509); model against model on the same resampled sentences.
- **Turn-taking:** for each silence setting, the share of sentences cut off and the wait added.
- **Barge-in:** how fast the detector notices the user, and in how many of 20 simulated answers the bot interrupts itself.

Each results file stores the date, model ID, provider, raw output, seconds and cost for every call, so figures can be redrawn
without paying again.

## The clips (Q96)

40 FLEURS recordings with Metric's corrected references, drawn by `py_src/v12_clips.py`; rules, sources and known slips in
`data/SOURCES.md`. The spoken demo questions are synthetic.

## Files

- `12_voice.tex` and `.pdf` (plus the `_notes.pdf` copy until taught), `12_voice_numbers.tex` (generated), `VOICE_PLAN.md`, this file
- `12_voice_solution.ipynb` and `.html`; `voice_lib.py` (the functions, copied into the notebook by the builder)
- `py_src/`: `v12_clips.py` (picks the clips), `v12_local.py` (free measurements), `v12_runs.py` (paid measurements, ledger, cap),
  `v12_figs.py`, `v12_numbers.py`, `build_voice_nb.py` with the cells in `v12_nb_text.py`
- `livekit_bot/`: the same agent in LiveKit Agents, its own uv project
- `data/`, `results/`, `fig/`
