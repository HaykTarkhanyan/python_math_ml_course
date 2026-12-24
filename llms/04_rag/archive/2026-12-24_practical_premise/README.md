# Tests made before the RAG practical was built (2026-12-24)

One-off scripts, kept as evidence for DECISIONS #142.

| File | What it does | Result |
|---|---|---|
| `rag_premise_probe.py` -> `premise_probe.json` | Kargin: four embedding models on the 10 hazy questions of video 07, then gpt-4o-mini names the sketch from the top 10 | 8 of 10 with Gemini Embedding 2 on the dialogues (video 07's regex tools: 0 of 10); $0.18 |
| `infocom_bm25_probe.py` | Infocom: BM25 in plain Python on two question sets, with and without the headline | hit@10 on the staff questions: 0.28 body only, 0.37 with the headline, 0.43 with the first 5 letters. Weaviate's own BM25 later gave 0.37 for both |

`infocom_bm25_probe.py` reads the private `infocom_rag` repo.
