# Do speech recognizers understand Armenian mixed with English ML terms?

**Short answer: yes, the hosted ones do.** Ten 20-second clips from five published lectures, drawn with a seed before any recognizer heard
them (`mixed_speech.py`, 25 December 2026, $0.03). Nobody checked the texts by hand (instructor, Q145), so there is no error rate here. A
term counts as heard when it can be recognised in the transcript, in either alphabet; I judged that by reading the four versions side by side.

| Term in the clip | Scribe v2 | Gemini 3 Flash | MAI-Transcribe 2.5 | NVIDIA, on the laptop |
|---|---|---|---|---|
| split | սպլիտ | սպլիթ | սպլիտ | սպլիտ |
| preprocess | պրեպրոցես | պրեպրոցես | պրեփրոցես | պրեպրոցես |
| train, test | թրեյնինգ, թեստ | թրեյն, թեստ | թրեյն, թեստ | թրեյն, թեստ |
| Optuna | օպտունա | օպտունա | օպտունա | օպտունա |
| exploration exploitation | in English | in English | in English | **lost** |
| training (random forest) | թրեյնինգ | թրեյնինգ | թրեյնինգ | **lost** |
| dataset | **դատաստ** | դատասեթ | **դատաստ** | **դատաստ** |
| Adjusted Rand Index | in English | in English | **Justit Rand** | **lost** |
| Rand index, then Adjusted Rand index | Rand, Adjusted Rand | ռանդ, աջասթիդ ռանդ | RAND, Adjusted RAND | **lost** |
| **heard, of 9** | **8** | **9** | **7** | **4** |

What this means for the platform:

- **Voice is possible in Armenian.** The free model on the laptop, only twice as many errors on read sentences, loses the English terms.
- **The same word comes in two alphabets:** "exploration exploitation" in Latin letters, but «թրեյնինգ» and «սպլիտ» in Armenian ones. The
  grader has to treat «թրեյնինգ» and "training" as one word. Never compare strings.
- **The person must see and be able to correct the transcript** before it is scored: «դատաստ» for "dataset" is one letter away from a wrong
  meaning.
- Limits: one speaker, a good microphone, ten clips. A student at home will sound different.
