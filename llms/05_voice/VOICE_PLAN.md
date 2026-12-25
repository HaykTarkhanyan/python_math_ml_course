# Plan: video 12, Voice in and out

**Status:** approved and built on 2026-12-22 (answers in section 0, what building it taught us in section 0b). The frame list is
in `12_voice_OUTLINE.md`. Every price and date below was checked on 2026-12-22 unless a row says otherwise. Sections 1 to 8 are the
plan as it was approved; where the build found something else, section 0b wins.

Labels: **vendor** = the maker's own claim; **ArmBench** = measured by Metric AI Lab, outside every vendor except
Metric itself; **not verified** = I looked and could not confirm it.

## 0. Decided (Aik, 2026-12-22)

- **Q91** (a) Scribe v2 in the live loop, and the test of 7 recognizers with NVIDIA's model on this CPU.
- **Q92** None of the four options: Gemini 3.8 Flash TTS, voice **Sadaltager, no style prompt**, already chosen by ear over two rounds
  in his `ughegh_amprop` project. No listening page. OpenRouter lists the model and the voice name.
- **Q93** (a) Gemini Live 1 through OpenRouter, plus 3 runs of GPT-Realtime 2.1.
- **Q94** (a) `sounddevice` with headphones, `silero-vad`, every cell also on a recorded clip (coordinator's call, not asked).
- **Q95** (b) **LiveKit Agents**, not Pipecat: one mapping frame and a short script in its own project, `livekit_bot/`.
- **Q96** (b) FLEURS only, no recordings by Aik. 40 clips instead of 20, one per sentence, at most 9 s, drawn with seed 509 before any
  transcript. The slides say that several models may have trained on this data. The spoken demo questions are synthetic and used
  for timing only.
- **Budget:** $1.00 for everything, batch runs stop at $0.90.
- **The model in the loop:** three candidates measured (`results/v12_llm.json`); DeepSeek V4.1 Flash used. Aik can overrule it: the
  constant is `LLM` in `voice_lib.py`.

## 0b. What the build found that the plan did not know

All measured on 2026-12-22 in Yerevan; files in `results/`.

1. **Aik's voice does not stream through OpenRouter.** The docs list streaming; for 156 characters the first sound came after 4.7 s
   and the other 9 s of speech within 0.3 s, on both Google hosts and in both stream formats. The delay is about 2 s plus 1.3 s per 100
   characters. The same voice name on Gemini 3.8 Flash-Lite TTS does stream: first sound after about 0.6 s, two thirds of the price.
   Both are in `data/answers/` (`voice_flash.mp3`, `voice_flash_lite.mp3`).
2. **Middle times to the first sound, the weather tool left out** (no tool / one call / two calls): one after another 7.5 / 8.1 / 7.3 s;
   streamed 7.0 / 8.0 / 5.8; with a short first sentence 4.7 / 6.5 / 5.6; with the faster voice model 2.8 / 3.5 / 3.7. Splitting on Latin
   marks costs 1.2 to 1.6 s. LiveKit's own two splitters find 1 sentence in an Armenian text of 3.
3. **The OpenRouter account limits what can run at once.** With about $2.5 of credit it refused a second voice request while the first was
   running (402, `in_flight_budget_exhausted`). The code therefore asks for one voice at a time (`VOICES_AT_ONCE`). **Live barge-in
   needs more credit**: the interrupted request still counts. The loop was tested with a simulated microphone and fake services, not
   live. **25 December:** tested against the real services. After an interruption the program waited for the old request and did
   not listen for up to 3.7 s; fixed (`results/v12_bargein_live.json`). With $1.85 of credit the third scene was refused.
4. **The realtime endpoint works** with the repo key: 22 sessions, no endpoint errors. Gemini Live 1 starts after 1.1 s without a tool
   and does return the caller's transcript, which the docs say is refused. GPT-Realtime 2.1 costs about $0.03 an answer, asked for the
   weather of the wrong day, and its Armenian confused the recognizer.
5. **Hearing** (40 clips, 551 words, marks removed): Gemini 3 Flash 2.5%, Scribe v2 2.7%, MAI-Transcribe 2.7%, NVIDIA on this laptop 5.1%, GPT
   Transcribe 6.5%, Nova-3 29.2% (loses the end of 29 clips), Whisper large-v3 40.8%. The first three are level, and at the floor of the
   answer key.
6. **Whisper's first score was 83%** because the host OpenRouter picked returned 20 of 40 transcripts empty. The same model on Together:
   none empty.
7. **Gemini 3 Flash invents whole paragraphs** when it hears silence, hiss or a hum. The plan had this only for Whisper.
8. **"2 models" is read as "twenty"** in 5 of 5 takes when a 20 follows, and never when the number is a word.
9. **A stricter detector does not stop the bot from hearing itself**: at an echo 32 times quieter than the user, 20 of 20 false
   interruptions at both thresholds (simulated).
10. **Read speech hides the turn-taking problem**: at 400 ms no sentence was cut off. The live cell has to show it.
11. **Neither framework fits `ma`**, as the plan said; LiveKit has its own project. The three packages for `ma` moved nothing else.
12. **The weather service failed 5 times in about 100 calls** and took 1.6 to 14 s. For class, keep the saved results at hand.

**Spend:** $0.61 of the $1.00 cap, in `results/v12_calls.jsonl`; checked against the key's own counter, the two agree within $0.001. The
plan's estimate was $1.03, mostly because it priced a more expensive voice. Google's prices for this voice double on 1 January 2027.

## 1. What the research changed

1. **One key now covers the whole session.** OpenRouter has a speech-to-text endpoint, a text-to-speech endpoint (both
   work with the `openai` SDK and a changed base URL) and, in alpha, a realtime WebSocket for speech-to-speech models.
   A free metadata call with the repo's key returned 22 realtime models, so the key can see them. No session was
   opened: that costs money. The old worry "realtime voice needs a new vendor key" is gone.
2. **Armenian speech-to-text has been measured.** ArmBench-ASR v1.1 (20 Nov 2026): 46 models, 10,113 clips, 20.7 hours.
   The proposal page still says "vendor claims, not measured". Our 20 sentences become a check of that table on our own kind of
   speech, not the first measurement.
3. **Armenian text-to-speech has not.** I found no independent comparison. The ear of a native speaker and our own
   round-trip test are the only evidence we will have.
4. **Ohan ASR and Ohan TTS are public**, but they need Linux and a large GPU, so they do not run on this laptop (section 2.3).
5. **A small open Armenian model fits a CPU laptop**: NVIDIA's FastConformer, 115M parameters, 131 MB after int8
   quantization, 19.9% on ArmBench against 17.7% for ElevenLabs Scribe v2.

## 2. Options

### 2.1 Speech-to-text

ArmBench columns are strict word error rate (WER) in percent, lower is better, numbers normalized, punctuation and capitals
counted. "Norm." is the combined score after removing punctuation and case.

| Model | Armenian listed officially | All / FLEURS / Movies (norm.) | Streaming | Price | Key | On OpenRouter |
|---|---|---|---|---|---|---|
| ElevenLabs Scribe v2 (Scribe v3 is newer, not on ArmBench) | yes, "5 to 10% WER" (vendor) | 17.7 / 9.4 / 49.8 (8.5) | yes, as `scribe-v2-realtime` and `scribe-v3-live` | $0.22 an hour; v3 $0.20 | existing | yes |
| Google Gemini 3 Flash Preview, a chat model given audio | not checked for this model | 16.6 / 9.0 / 51.4 (8.0) | no | $1 per 1M audio tokens, 32 tokens a second: about $0.12 an hour plus output | existing | yes |
| Google Gemini 3.5 Transcribe | yes, `hy-AM` | 19.6 / 10.9 / 46.5 (11.5) | separate Live model, Google only | about $0.30 an hour | existing | yes |
| OpenAI GPT Transcribe | not in the pages I read | 22.4 / 15.4 / 51.9 (13.9) | text as it is written, OpenAI only | $0.27 an hour | existing | yes |
| Deepgram Nova-3 | yes, `hy` | 28.5 / 33.6 / 75.8 (20.5) | not checked | $0.26 an hour | existing | yes, files |
| Microsoft MAI-Transcribe 2.5 | yes | not on ArmBench; 5.6 on FLEURS in the TinyASR benchmark | not checked | 0.1, read as $ per hour (unit not stated in the API) | existing | yes |
| Google Chirp 3 | `chirp` and `chirp_2` list `hy-AM`; Chirp 3 not verified | not on ArmBench; 5.8 on FLEURS in the TinyASR benchmark | not checked | $0.96 an hour | existing | yes, files |
| AssemblyAI | yes, through Universal-2: "25 to 50% WER" (vendor's own docs) | not tested | not verified for Armenian | $0.30 an hour for Universal-3.6 Pro | existing | yes, but not Universal-2 |
| Gladia Solaria-1 | yes | not tested | not checked | not checked | new | no |
| HiSpeech (Armenian company) | yes, Armenian only | older models: 16.6 / 13.1 / 41.3 (7.2) and 17.6 / 14.4 / 49.5 (8.3) | none in the docs | free: 10 minutes a day, no card; then from $4.99 a month | new sign-up | no, but the API is OpenAI-compatible |
| Whisper large-v3, open | yes | 65.1 / 51.8 / 106.2 (58.6) | no | $0.027 an hour | existing | yes |
| NVIDIA FastConformer hy, open, 115M | yes, Armenian only | 19.9 / 15.0 / 60.8 (10.2) | no | free, local CPU | none | no |
| Lapillus-v2, open, fine-tune of the row above | yes, Armenian only | 18.2 / 12.8 / 58.2 (8.3) | not stated | free, local CPU | none | no |
| OhanASR-v0.1, open weights | yes, Armenian only | 16.1 / 10.8 / 42.6 (7.0), measured by its own makers | yes, as OhanASR-Streaming: 19.1 all | free, GPU | gated repo | no |
| GigaAM Multilingual v2, open, 776M | yes | not on ArmBench; 3.1, test set not named (vendor) | yes, 160 to 640 ms | free, local, speed on this CPU unknown | none | no |

How to read it:

- ArmBench's first place, Gemini 2.5 Pro (13.8), is not listed on OpenRouter under that name today.
- Three of ArmBench's five sets (poems, movies, news) are private, and Metric's own OhanASR is ranked second on Metric's own
  benchmark. That is not a reason to distrust it, but it is not an outside measurement of Ohan either.
- The TinyASR numbers (up to 400 clips) come from the authors of a competing model. The page does not say how text was
  normalized, so do not compare them with ArmBench's.
- The local model runs through the `onnx-asr` package. The ONNX export was checked by its author on three clips only.

### 2.2 Text-to-speech

No row has an independent Armenian quality number.

| Model | Armenian listed officially | Streaming | Price | 150-character answer | Key | On OpenRouter |
|---|---|---|---|---|---|---|
| ElevenLabs Eleven v4 Turbo | yes | yes; "about 100 ms", server side only (vendor) | $40 per 1M characters | $0.0060 | existing | yes |
| ElevenLabs Eleven v4 | yes | yes | $80 per 1M characters | $0.0120 | existing | yes |
| Google Gemini 3.8 Flash TTS | yes | yes | $9 per 1M audio tokens, 25 a second | $0.0023 | existing | yes |
| Google Gemini 3.8 Flash-Lite TTS | yes | yes | $6 per 1M audio tokens | $0.0015 | existing | yes |
| Fish Audio S3 Pro | yes, lowest of four tiers: "short phrases and general use" | yes | $15 per 1M bytes (an Armenian letter is 2 bytes); a free variant exists | $0.0045 or $0 | existing | yes, both |
| Azure Speech, voices Anahit and Hayk | yes | not checked | not checked | - | new account | no |
| OpenAI text-to-speech | yes, "optimized for English" | yes | not checked | - | new | no |
| Piper, voice `hy_AM-gor-medium`, open | yes | runs locally | free | $0 | none | no |
| OhanTTS-v0.1, open weights | yes | yes, 331 ms to first audio on an NVIDIA GB10 (vendor) | free, GPU | $0 | gated repo | no |
| OmniVoice, open | yes | not checked | free, GPU advised | $0 | none | no |

### 2.3 Ohan ASR and Ohan TTS: what is public

| | OhanASR-v0.1 | OhanASR-Streaming-v0.1 | OhanTTS-v0.1 |
|---|---|---|---|
| Where | Hugging Face, `Metric-AI/OhanASR-v0.1` | `Metric-AI/OhanASR-Streaming-v0.1` | `Metric-AI/OhanTTS-v0.1` |
| Access | gated, approved by hand | same | same |
| Size | 2.28B parameters, 9.1 GB file | 9.1 GB file | 3.3 GB file |
| Runs on | Linux, Python 3.10 or 3.11, fairseq2; CPU possible in float32 | same | SGLang-Omni server, Python 3.12 |
| Licence | CC BY-NC 4.0 | CC BY-NC 4.0 | CC BY-NC 4.0 |
| Reported | WER 16.1 strict, 7.0 normalized | 19.1 and 8.6; 1 s chunks, text 0.3 s after each | WER 14.7 when NVIDIA's model listens to it, 1,500 clips |
| Hosted API | none found | none found | none found |

The Hugging Face account connected to this session could open files inside both gated repos I tried (OhanASR and OhanTTS), so
access looks approved already. In 16 GB of RAM on Windows neither is realistic; a rented GPU is. OhanASR uses bfloat16 on a
GPU, which I have not tested on Colab's T4.

### 2.4 Realtime speech-to-speech

All through `wss://openrouter.ai/api/alpha/realtime`. OpenRouter warns that path, events, models and prices can change without
notice. It holds $0.50 of balance per open session (not a charge).

| Model | Armenian | Our tools work | Transcripts | Price |
|---|---|---|---|---|
| Google Gemini Live 1 | yes, `hy` in the language table | yes, declared once at the start | none in the alpha | $3 in and $12 out per 1M audio tokens; about $0.003 for 5 s in, 10 s out |
| OpenAI GPT-Realtime 2.1 | not in the pages I read | yes | caller refused in the alpha; reply not stated | $32 in and $64 out per 1M audio tokens; about $0.014 for the same |
| ElevenLabs Realtime v1 Mini | "90+ languages", Armenian not verified | yes | caller yes; reply not stated | $0.08 a minute |
| xAI Grok Voice | not verified | yes | both sides | $0.08 a minute |
| Gemini Live 1 directly from Google | yes | yes | yes, documented | same prices, plus a free tier; needs a Google key; card not checked |

### 2.5 Voice activity detection (VAD)

The course env `ma` is Python 3.11.13; the system Python is 3.14. "3.14" below means a wheel exists or the package is pure
Python. Nothing was installed, so no install was tested.

| Package | Version, date | Windows / 3.14 | Notes |
|---|---|---|---|
| `silero-vad` | 6.3, 2026-11-23 | pure Python / yes | MIT; needs torch, already in `ma`; `VADIterator` takes 32 ms chunks |
| `pysilero-vad` | 3.4.1, 2026-11-15 | wheel / yes | the same kind of model with no dependencies, 2.8 MB; good for students |
| `ten-vad` | 1.0.6.10, 2026-11-27 | not verified | needs only numpy |
| `webrtcvad` | 2.0.10, 2017-01-07 | no wheel | the package most tutorials name; `webrtcvad-wheels` 2.0.14.post1 (2026-10-02) has wheels to 3.14 |
| server-side VAD | - | - | built into the realtime API; hides the lesson |

### 2.6 Microphone and speakers in Jupyter on Windows

| Way | Version, date | Windows / 3.14 | Echo cancelled | Notes |
|---|---|---|---|---|
| `sounddevice` | 0.5.6, 2026-08-17 | wheel / yes | no: headphones needed | local kernel only, not Colab; `abort()` stops playback at once, which barge-in needs |
| `PyAudio` | 0.2.14, 2024-11-20 | wheels to 3.13 only | no | what Pipecat's local mode uses |
| A page in the browser | - | - | yes, by the browser | JavaScript next to Python; whether VS Code notebooks allow the microphone is not verified |
| `gradio` 6.34.0 or `fastrtc` 0.0.34 | 2026-12-17 / 2025-11-24 | yes / yes | in the browser | large; `fastrtc` needs gradio below 6 |
| Recorded clips only | - | - | - | always works, but no live barge-in |

### 2.7 Framework, after the hand-written version

| | Pipecat | LiveKit Agents | None |
|---|---|---|---|
| Version, date | 1.19.0, 2026-12-18 | 1.9.6, 2026-12-18 | - |
| Python | 3.11 and later | 3.10 to 3.15 | - |
| Runs locally without a server | yes, local audio through PyAudio | yes, `lk agent console` in a terminal | - |
| OpenRouter | documented | documented | - |
| Fits `ma` as pinned | no: wants protobuf below 7, `ma` has 7.36.2 | no: wants openai 3.19 or later, `ma` pins 2.6.1 | yes |

Either one would need its own small environment.

### 2.8 The Armenian test sentences

| Source | What it is | Good | Bad |
|---|---|---|---|
| Our own recordings | 20 sentences read by the instructor, about 10 minutes of work | our kind of speech: questions, dates, names, English terms | one speaker; a voice recording in a public repo |
| FLEURS, corrected references | 932 Armenian clips; Metric fixed 314 reference texts; CC BY 4.0 | no work; 20 clips load without the 693 MB download | read encyclopedia text, public for years, and several models trained on its training split |
| Common Voice 26 | 6,892 clips in Metric's copy | short everyday sentences | same exposure problem |
| Students' recordings | - | many voices | needs their consent, and arrives late |

Speech made by a text-to-speech model is not a source: it would test one model with another.

## 3. The options as they were asked (answers in section 0)

**Q91. Speech-to-text.**
- (a) **Scribe v2 in the live loop, and a test of 7: Scribe v2, Gemini 3 Flash, GPT Transcribe, MAI-Transcribe 2.5, Nova-3,
  Whisper large-v3, and NVIDIA's model on this CPU.** Scribe v2 has an outside Armenian number, a streaming version and the
  existing key.
- (b) The same, plus OhanASR from one rented-GPU run and HiSpeech (you create the free account).
- (c) Only the local model: free and private, weaker, no streaming.
- Flips to (b) if you want the Armenian-made systems on the slide; to (c) if students must pay nothing.

**Q92. Text-to-speech.**
- (a) **Listen first: 5 Armenian sentences in 4 voices (Eleven v4 Turbo, Gemini 3.8 Flash TTS and Flash-Lite TTS, Fish S3
  Pro) on one page, about $0.03, and you pick.** Nobody has published an Armenian comparison.
- (b) Eleven v4 Turbo without a listening test: made for low delay, the most expensive of the four.
- (c) Gemini 3.8 Flash-Lite TTS without a test: about a quarter of the price.
- (d) Piper on the CPU: free and offline.
- Flips to (b) or (c) if you do not want to listen; to (d) for a free student stack.

**Q93. The realtime model.**
- (a) **Gemini Live 1 through OpenRouter, plus 3 runs of GPT-Realtime 2.1.** The only one whose docs I found listing Armenian,
  the cheapest, and no new key.
- (b) Gemini Live 1 with a Google key: not alpha, has transcripts and a free tier, but a second client and key.
- (c) GPT-Realtime 2.1 only.
- Flips to (b) if the alpha endpoint is unstable in the build test.

**Q94. Microphone and VAD.**
- (a) **`sounddevice` with headphones, and `silero-vad`; every cell also accepts a recorded clip.** The notebook then executes
  without a microphone, and the live part is one cell.
- (b) A small browser page: the browser removes the echo, so speakers work, at the price of JavaScript.
- (c) Recorded clips only.
- Flips to (b) if you must teach through loudspeakers.

**Q95. A framework.**
- (a) **One frame that maps our parts to Pipecat's, and a short Pipecat script with its own environment, outside the
  notebook.** It runs locally without a server or a second account.
- (b) The same with LiveKit Agents.
- (c) No framework: one line naming both.
- Flips to (b) if project 2 should run on a phone line or in a web room; to (c) to keep the build small.

**Q96. The 20 Armenian sentences.**
- (a) **You read 20 sentences I draft (about 10 minutes), and 20 FLEURS clips run next to them as a control.** Public clips
  alone cannot tell a good model from one that has seen the data.
- (b) FLEURS only: no work for you (as with the phone photos, Q84), weaker claim.
- (c) Students record them, with consent.
- With (a), also say whether the recordings may be committed; the repo is public. If not, only transcripts and scores go in.

**Not asked now, but yours to decide at the build:** the language model inside the loop. Video 05 used `gpt-4o-mini`; in
video 07's Armenian question set it found 0 of 10. I will bring time to first token and 5 Armenian answers for 3 models
before fixing it. Q14 (exam or interview prep) does not block this session.

## 4. Risks

| Risk | What we do |
|---|---|
| The realtime endpoint is alpha and may change before class | results saved to JSON the day they are measured; the deck uses those; option Q93 (b) as the way out |
| The bot hears itself through the speakers and interrupts itself | headphones; the effect is also shown on purpose with a simulated echo |
| The video 05 loop goes through `recorder.py`, which new notebooks may not use (#116) | port `agent()` and `run_tool()` with direct calls, about 40 lines; the logic stays the same |
| Latency depends on the network and the hour | report median and range of 5 runs, with date and city; never one number |
| 20 sentences are few: at 10% WER and 200 words the 95% interval is about plus or minus 4 points, wider in practice | report the interval; compare models on the same sentences; claim only large gaps |
| Hosted models change under the same name | date on every number |
| Gemini 3.8 Flash doubles in price on 1 Jan 2027; Gemini 3.6 Flash leaves OpenRouter on 28 Jan 2027 | neither is in the recommended set |
| pdflatex stops at the first Armenian letter | Armenian text goes inside Python-made figures (`_learnings/2026-10-03-1854`) |
| L35's frames lean on lectures the class has not had (L33, L36, attention) | only the frames listed in the outline are used, reworded |

## 5. Build order

1. Port the loop without the recorder; write the timing helper, the sentence splitter and the WER functions. No answers needed.
2. After Q94: a 5-minute check on your laptop that Python hears the microphone. Installs: `sounddevice==0.5.6`,
   `silero-vad==6.3`, and for the local model `onnx-asr==0.13.0` plus a 136 MB model download. I will ask before each.
3. After Q92: the listening page.
4. After Q91 and Q96: the speech-to-text test.
5. Batch and streamed cascade, timed.
6. Turn-taking and barge-in, on recorded clips, then live.
7. After Q93: one realtime session as a check, then the timed runs.
8. Notebook, figures from the saved JSON, deck, then the Pipecat script (Q95).

Paid runs go in one script, `py_src/v12_runs.py`, with a cost ledger, a cap, and skipping of work already done (the
video 13 pattern, #134). The notebook reads its results and makes a few cheap live calls.

## 6. Estimated spend

Clips: 20 of ours at 7 s and 20 FLEURS clips at 11.6 s (the set's average) = 372 s.

| Step | Arithmetic | Cost |
|---|---|---|
| Speech-to-text test, 6 hosted models | 372 s x $0.000302 a second, all six together | $0.11 |
| Second run of Gemini, to see how much it varies | 372 s x $0.000059 | $0.02 |
| Listening page | 500 characters: $0.020 + $0.008 + $0.005 + Fish free | $0.03 |
| Round trip, 20 sentences x 4 voices, heard by Scribe v2 | $0.080 + $0.032 + $0.021 + free, plus 560 s x $0.0000611 | $0.17 |
| Cascade timing | 3 questions x 5 repeats x 2 versions = 30 runs x $0.0081 | $0.24 |
| Gemini Live 1 | 15 sessions x $0.0034 x 1.5 for tool turns | $0.08 |
| GPT-Realtime 2.1 | 3 sessions x $0.0144 x 2 | $0.09 |
| Silent and noisy clips | 30 s through six models | $0.01 |
| Test executions of the notebook | 4 x about $0.07, a guess | $0.28 |
| **Total** | | **about $1.03** |

One cascade run = 5 s of speech ($0.0003) + about 1,800 tokens in and 300 out at Gemini 3 Flash's price ($0.0018) + 150
characters of Eleven v4 Turbo ($0.0060). Token counts are guesses until the first call. Proposed cap: $1.50 (Aik set $1.00). To stay under $1,
as in video 13: 3 repeats instead of 5 saves $0.10, dropping GPT-Realtime saves $0.09. Q91 (b) adds a rented GPU session, not priced
here.

## 7. What I could not verify

- How long any of this takes from here: no paid call was made, so there is no latency number of our own.
- Whether a realtime session really opens with this key. Listing the models works; connecting was not tried.
- Armenian in GPT-Realtime 2.1, ElevenLabs Realtime v1 Mini, Grok Voice and Chirp 3.
- The voice quality of any Armenian text-to-speech.
- The unit of MAI-Transcribe's price.
- The microphone inside VS Code notebooks through a browser widget.
- Wav.am and Talk2Edit, two Armenian vendors on ArmBench: their sites did not show an API page or prices to a plain fetch.
- That the packages install together in `ma`: read from their metadata, not resolved.

## 8. Sources (checked 2026-12-22)

- OpenRouter: https://openrouter.ai/docs/guides/overview/multimodal/stt,
  https://openrouter.ai/docs/guides/overview/multimodal/tts,
  https://openrouter.ai/docs/guides/overview/multimodal/realtime; prices from https://openrouter.ai/api/v1/models?output_modalities=all
  and https://openrouter.ai/api/v1/models/google/gemini-live-1/endpoints (same path for the other realtime models)
- ArmBench-ASR: https://metric-ai-armbench-asr.static.hf.space/index.html; numbers from `results/v1.1.csv` in
  https://huggingface.co/spaces/Metric-AI/ArmBench-ASR
- Ohan: https://huggingface.co/Metric-AI/OhanASR-v0.1, https://huggingface.co/Metric-AI/OhanASR-Streaming-v0.1,
  https://huggingface.co/Metric-AI/OhanTTS-v0.1
- Open speech-to-text: https://huggingface.co/nvidia/stt_hy_fastconformer_hybrid_large_pc,
  https://huggingface.co/Vana-Labs/stt-fastconformer-armenian (ONNX), https://huggingface.co/davitlive5/Lapillus-v2,
  https://huggingface.co/BuzzASR/armenian, https://huggingface.co/ai-sage/GigaAM-Multilingual-v2, https://github.com/istupakov/onnx-asr
- TinyASR benchmark: https://dkaraush.github.io/tinyasr/benchmark.html
- ElevenLabs: https://elevenlabs.io/docs/overview/models, https://elevenlabs.io/docs/overview/capabilities/speech-to-text,
  https://elevenlabs.io/docs/eleven-api/concepts/latency-methodology
- Google: https://ai.google.dev/gemini-api/docs/speech-generation, https://ai.google.dev/gemini-api/docs/live-api/capabilities,
  https://ai.google.dev/gemini-api/docs/models/gemini-3.5-transcribe, https://ai.google.dev/gemini-api/docs/pricing,
  https://ai.google.dev/gemini-api/docs/audio, https://docs.cloud.google.com/speech-to-text/docs/speech-to-text-supported-languages
- OpenAI: https://developers.openai.com/api/docs/guides/realtime-vad, https://developers.openai.com/api/docs/guides/realtime-costs,
  https://developers.openai.com/api/docs/guides/text-to-speech, https://developers.openai.com/api/docs/models/gpt-realtime-2.1
- Others: https://developers.deepgram.com/docs/models-languages-overview,
  https://www.assemblyai.com/docs/pre-recorded-audio/supported-languages, https://www.assemblyai.com/languages/armenian,
  https://docs.gladia.io/chapters/language/supported-languages,
  https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=tts,
  https://docs.fish.audio/developer-guide/models-pricing/models/s3-pro, https://www.hispeech.ai/, https://www.hispeech.ai/api.html
- Open text-to-speech: https://huggingface.co/rhasspy/piper-voices/tree/main/hy/hy_AM/gor/medium, https://huggingface.co/k2-fsa/OmniVoice
- Test clips: https://huggingface.co/datasets/Metric-AI/open-asr-leaderboard-multilingual-datasets,
  https://huggingface.co/datasets/Metric-AI/fleurs-corrections, https://huggingface.co/datasets/google/fleurs
- Packages: `https://pypi.org/pypi/<name>/json` for each version, date and requirement; docs through Context7:
  https://github.com/snakers4/silero-vad, https://github.com/spatialaudio/python-sounddevice,
  https://github.com/pipecat-ai/docs, https://docs.livekit.io/agents/server/startup-modes/
