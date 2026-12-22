# Where the sound comes from

| Files | What | Source |
|---|---|---|
| `fleurs/01.wav` to `40.wav`, `clips.json` | 40 Armenian sentences read aloud, 304 s, 551 words, with reference texts | FLEURS (Google, 2022, CC BY 4.0), test split, config `hy_am`, with the reference texts corrected by Metric AI Lab: https://huggingface.co/datasets/Metric-AI/open-asr-leaderboard-multilingual-datasets, https://huggingface.co/datasets/Metric-AI/fleurs-corrections |
| `questions/*.wav`, `questions.json` | the spoken demo questions | **synthetic**: Gemini 3.8 Flash TTS, voice Sadaltager, no style prompt. Used for timing only, never for a word error rate |

- Picked by `py_src/v14_clips.py`: one recording per sentence, at most 9 seconds, 40 of the 136 such sentences, seed 509, before
  any model had transcribed them. Converted from 32-bit float to 16-bit.
- `same_thing` in `clips.json`: other correct ways to write a number or a Latin term (6 and «վեց»), also fixed before the
  first transcript.
- The references are not perfect: some sentences are clumsy translations and a few corrected texts still have slips, so every
  error rate has a small floor. 33 of the 40 end with a typed colon instead of the Armenian full stop.
- FLEURS has been public since 2022 and several Armenian models were trained on its training split (NVIDIA's says so on its
  card). The test clips are other recordings, but the topics and the reading style are the same.

`answers/`: eight spoken answers to play in class, all synthetic, from the paid runs of 2026-12-22: the first cascade run, the improved
one, Gemini Live 1 and GPT-Realtime 2.1 on the same question, the "2 ... 20" sentence with digits and with words, and one sentence in
our voice on both of Google's models (`voice_flash`, `voice_flash_lite`).
