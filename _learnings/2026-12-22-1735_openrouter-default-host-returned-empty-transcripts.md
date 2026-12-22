# OpenRouter's default host returned half of Whisper's transcripts empty

**Symptom.** Whisper large-v3 (2023) scored 83% wrong words on 40 Armenian FLEURS clips (video 14, 2026-12-22). ArmBench
gives it 46% on the same kind of clips.

**Cause.** The same open model is served by several companies, and OpenRouter picks one. The one it picked returned an empty
text for 20 of the 40 clips, with a normal, successful reply and no error. Nothing else was changed:

| Who runs the model | wrong words | empty transcripts |
|---|---|---|
| OpenRouter's default choice | 83% | 20 of 40 |
| Together, set with the provider option | 41% | 0 of 40 |

(`llms/06_voice/results/v14_stt.json` and `v14_stt_providers.json`.)

**Consequences.** Count empty outputs before computing any score. For an open model, name the host in the request and write
it next to the number. An odd result is a reason to change one thing (the host) and run again, not to blame the model.
