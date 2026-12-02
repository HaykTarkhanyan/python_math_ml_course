# Fact-check: RAG evaluation metrics (checked 2 Dec 2026)

Tags: [paper text] = read in the full paper; [docs] = official docs or library source; [abstract only]; [secondary]. Line-break hyphens in PDF quotes were rejoined ("extract-ing" -> "extracting").

## Things most likely to be misstated in slides

- F1. The Ragas paper never gives a value for n (number of generated questions in answer relevance). The library default `strictness=3` is a library choice, not from the paper.
- F2. Ragas Context Precision divides by the number of relevant chunks *inside the retrieved top K*, not by all relevant chunks. That is not standard AP: one relevant chunk at rank 1 scores 1.0 even if five relevant chunks exist.
- F3. The current Ragas "Context Relevance" metric is a different metric from the paper's (0/1/2 judge vs sentence extraction). The paper's metric was deprecated and removed in v0.2.0.
- F4. TREC DL grade 1 is "Related" for passages but "Relevant" for documents, and the binary cut differs between the two tasks.
- F5. Thomas et al. give two different maximum kappas in the same paper (0.62 and 0.64).
- F6. The original Jarvelin and Kekalainen DCG is not sum rel_i / log2(i+1). With b = 2, ranks 1 and 2 both get weight 1.

## 1. The Ragas paper

Source: Es, James, Espinosa-Anke, Schockaert. "RAGAS: Automated Evaluation of Retrieval Augmented Generation." EACL 2024 System Demonstrations, pp. 150-158. https://aclanthology.org/2024.eacl-demo.16/ ; arXiv v2 (28 Apr 2025) https://arxiv.org/abs/2309.15217. I read both full texts; the wording is the same. The agreement table is **Table 1 in arXiv v2** and **Table 4 in the EACL version**. [paper text]

**Models**
- Judge: "all prompts are evaluated using the gpt-3.5-turbo-16k model". [paper text]
- Embeddings for answer relevance: "text-embedding-ada-002". [paper text]
- WikiEval questions and answers were generated with "ChatGPT" (no exact model version given). [paper text]

**WikiEval construction**
- "we first selected 50 Wikipedia pages covering events that have happened since the start of 2022" (footnote: past the model's training cutoff). "we prioritised those with recent edits". So 50 questions in total. [paper text]
- One question per page: ChatGPT was asked "to suggest a question that can be answered based on the introductory section of the page". ChatGPT then answered it with the introductory section as context. [paper text]
- Low faithfulness: "we first used ChatGPT to answer the question without access to any additional context." [paper text]
- Low answer relevance: ChatGPT was prompted with "Answer the given question in an incomplete manner." [paper text]
- Low context relevance: "we first added additional sentences to the context by scraping back-links to the corresponding Wikipedia page ... For the few pages without any back-links, we instead used ChatGPT to complete the given context." [paper text]

**Human annotation**
- "All questions were annotated along the three considered quality dimensions by two annotators. Both annotators were fluent in English". [paper text]
- The judgments were pairwise, not absolute. Faithfulness: "judge which of the two answers was the most faithful". Answer relevance: "indicate which of the two answers had the highest answer relevance". For context relevance the annotator task is not spelled out. Section 5 says "Each WikiEval instance requires the model to compare two answers or two context fragments." [paper text]
- Agreement is raw percent agreement, not kappa: "For faithfulness and context relevance, the two annotators agreed in around 95% of cases. For answer relevance, they agreed in around 90% of the cases. Disagreements were resolved after a discussion". [paper text]

**How agreement with humans was computed**
- "We count how often the answer/context preferred by the model (i.e. with highest estimated faithfulness, answer relevance, or context relevance) coincides with the answer/context preferred by the human annotators. We report the results in terms of accuracy (i.e. the fraction of instances on which the model agrees with the annotators)." [paper text]
- GPT Score baseline: ChatGPT gives each candidate a score from 0 to 10; "Ties ... were broken randomly". GPT Ranking baseline: ChatGPT is asked "to select the preferred answer/context". [paper text]

| | Faith. | Ans. Rel. | Cont. Rel. |
|---|---|---|---|
| Ragas | 0.95 | 0.78 | 0.70 |
| GPT Score | 0.72 | 0.52 | 0.63 |
| GPT Ranking | 0.54 | 0.40 | 0.52 |

[paper text]

**Prompts (verbatim)** The paper notes: "we include a demonstration as part of the prompt. This demonstration is not explicitly shown". [paper text]

Faithfulness step 1 (statement extraction):
```
Given a question and answer, create one or more statements from each sentence in the given answer.
question: [question]
answer: [answer]
```
Faithfulness step 2 (verification):
```
Consider the given context and following statements, then determine whether they are supported by the information present in the context. Provide a brief explanation for each statement before arriving at the verdict (Yes/No). Provide a final verdict for each statement in order at the end in the given format. Do not deviate from the specified format.
statement: [statement 1]
...
statement: [statement n]
```
Answer relevance (question generation; the paper says "generate n potential questions" but gives no value for n):
```
Generate a question for the given answer.
answer: [answer]
```
Context relevance (sentence extraction):
```
Please extract relevant sentences from the provided context that can potentially help answer the following question. If no relevant sentences are found, or if you believe the question cannot be answered from the given context, return the phrase "Insufficient Information". While extracting candidate sentences you're not allowed to make any changes to sentences from given context.
```

**Formulas** [paper text]
- F = |V| / |S|: "|V| is the number of statements that were supported according to the LLM and |S| is the total number of statements".
- AR = (1/n) * sum_{i=1..n} sim(q, q_i), where sim is "the cosine between the corresponding embeddings".
- CR = number of extracted sentences / total number of sentences in c(q).

## 2. The current Ragas library

Source: Ragas v0.4.4 (released 14 Nov 2026; the repo moved to github.com/vibrantlabsai/ragas). Code read: `src/ragas/metrics/collections/*` and the legacy `src/ragas/metrics/_*.py`. Docs: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/ (pages faithfulness, answer_relevance, context_precision, context_recall, answer_correctness, nvidia_metrics). [docs]

**Faithfulness**
- Steps: split the response into statements, check each one against the joined contexts (`"\n".join(retrieved_contexts)`), then score = supported / total. The score is NaN if no statements are produced. [docs]
- Statement prompt (current):
```
Given a question and an answer, analyze the complexity of each sentence in the answer. Break down each sentence into one or more fully understandable statements. Ensure that no pronouns are used in any statement.
```
- Verdict prompt (current; outputs statement, reason and verdict 0/1):
```
Your task is to judge the faithfulness of a series of statements based on a given context. For each statement you must return verdict as 1 if the statement can be directly inferred based on the context or 0 if the statement can not be directly inferred based on the context.
```
- NLI-model variant: yes. `FaithfulnesswithHHEM` swaps step 2 for Vectara's HHEM-2.1-Open (the docs call it a "classifier model (T5)"; HF id `vectara/hallucination_evaluation_model`). Each (context, statement) pair gets a score that is rounded, so 0.5 or above counts as supported. Defaults: CPU, batch size 10. Step 1 still uses the LLM. The docs list it under "Legacy Metrics API". [docs]

**Response relevancy / answer relevancy**
- n = `strictness`, default 3. Docs: "Generate a set of artificial questions (default is 3)". [docs]
- Prompt (current):
```
Generate a question for the given answer and identify if the answer is noncommittal.
Give noncommittal as 1 if the answer is noncommittal (evasive, vague, or ambiguous) and 0 if the answer is substantive.
Examples of noncommittal answers: "I don't know", "I'm not sure", "It depends".
```
- Score in code: `cosine_sim.mean() * int(not all_noncommittal)`. The score drops to 0 only if **all** n generations are flagged noncommittal (`np.all`), not if any one is. The docs formula leaves this multiplier out. The docs also note the score "is not guaranteed" to stay in [0, 1], because cosine can be negative. [docs]
- Embeddings: whatever the user passes in. The modern OpenAI provider defaults to `text-embedding-3-small`, which the docs example uses. The legacy `embedding_factory()` defaults to `text-embedding-ada-002`. When no judge is given, `evaluate()` uses `gpt-4o-mini`. [docs]

**Context precision**
- Variants:
  - `ContextPrecisionWithReference`: LLM judge, context vs reference answer. Alias `ContextPrecision`, name "context_precision".
  - `ContextPrecisionWithoutReference`: LLM judge, context vs the generated response. Alias `ContextUtilization`.
  - `NonLLMContextPrecisionWithReference`: string similarity (rapidfuzz) between retrieved and reference contexts, threshold 0.5.
  - `IDBasedContextPrecision` = |retrieved IDs in reference IDs| / |retrieved IDs|. This is plain precision with no rank weighting.
  [docs]
- Docs formula: Context Precision@K = sum_{k=1..K} (Precision@k * v_k) / "Total number of relevant items in the top K results", where "v_k in {0, 1} is the relevance indicator at rank k". So v_k = 1 if relevant, 0 otherwise is correct. [docs]
- Code: `denominator = cumsum + 1e-10`, where cumsum is the number of relevant items among the retrieved ones (see F2). [docs]
- The judge decides usefulness, not topical relevance: `Given question, answer and context verify if the context was useful in arriving at the given answer. Give verdict as "1" if useful and "0" if not with json output.` [docs]

**Context relevance**
- The paper's sentence-extraction `context_relevancy` still existed in v0.1.10 with a warning: "The 'context_relevancy' metric is going to be deprecated soon! Please use the 'context_precision' metric instead." The file is gone in v0.2.0. [docs]
- The current `ContextRelevance` (docs page "Nvidia metrics") is a new metric. Two different judge prompts each rate 0, 1 or 2. Each rating is divided by 2 and the two are averaged; if only one rating is valid, that one is used. [docs]
- Judge 1 rubric (verbatim; note the odd wording, where "any relevant information" earns the top grade):
```
0. If the context does not contains any relevant information to answer the question, say 0.
1. If the context partially contains relevant information to answer the question, say 1.
2. If the context contains any relevant information to answer the question, say 2.
```

**Other metrics (one line each)** [docs]
- Context recall (LLM) = reference statements attributable to the retrieved context / all reference statements, with each statement judged 1/0. ID-based recall = |retrieved IDs in reference| / |reference IDs|.
- Answer correctness = weighted average of factual F-beta and semantic similarity. Default `weights=[0.75, 0.25]`, `beta=1.0`. The F-beta is computed over TP/FP/FN statements labelled by the LLM; the docs write F1 as |TP| / (|TP| + 0.5*(|FP|+|FN|)). (The docs text says "sum" but the code uses `np.average(..., weights)`.)
- Factual correctness: TP = response claims supported by the reference, FP = response claims not supported, FN = reference claims not supported by the response. Modes: precision TP/(TP+FP), recall TP/(TP+FN), f1 (default, beta 1). Atomicity and coverage default to "low". The result is rounded to 2 decimals.
- Semantic similarity = cosine between the embeddings of response and reference, with an optional threshold that turns it into a binary score. The docstring credits the SAS paper.
- `evaluate()` with no metrics runs answer_relevancy, context_precision, faithfulness and context_recall.

## 3. Other tools' answer relevancy

- **DeepEval `AnswerRelevancyMetric`:** score = "Number of Relevant Statements / Total Number of Statements". An LLM extracts the statements from `actual_output`, then classifies each one against `input`. The verdict labels depend on the version:
  - Tag v4.1.8 template: 'yes', 'no' or 'idk'. Its code counts every verdict that is `!= "no"` as relevant, so 'idk' counts as relevant.
  - Current main: 'idk' was renamed 'borderline' ("ambiguous/supporting information"), and the scoring passes YES and BORDERLINE.
  - Default threshold 0.5; `strict_mode` sets the threshold to 1.
  Docs: https://deepeval.com/docs/metrics-answer-relevancy ; source: github.com/confident-ai/deepeval `deepeval/metrics/answer_relevancy/`. [docs]
- **TruLens answer relevance (`relevance` / `relevance_with_cot_reasons`):** one LLM-judge call per (prompt, response) on a Likert scale with defaults `min_score_val=0`, `max_score_val=3`, temperature 0. The score is normalized as (score - min) / (max - min) to [0, 1]. Rubric lines include: "RESPONSE that is RELEVANT and answers the entire PROMPT completely should get a score of {max_score}" and "'I don't know' and model refusals, should also be counted as the least RELEVANT". Source: github.com/truera/trulens `src/feedback/trulens/feedback/llm_provider.py` and `templates/rag.py` (PyPI trulens 2.16.0). [docs]

## 4. Graded relevance in practice

**TREC DL**
- Source: Craswell, Mitra, Yilmaz, Campos, Voorhees. "Overview of the TREC 2019 Deep Learning Track." arXiv:2003.07820 (2020). [paper text]
- Passage task, verbatim:
  - "[3] Perfectly relevant: The passage is dedicated to the query and contains the exact answer."
  - "[2] Highly relevant: The passage has some answer for the query, but the answer may be a bit unclear, or hidden amongst extraneous information."
  - "[1] Related: The passage seems related to the query but does not answer it."
  - "[0] Irrelevant: The passage has nothing to do with the query."
- Document task: grade 1 is "Relevant: Document provides some information relevant to the query, which may be minimal". Grade 3 is "Document is dedicated to the query, it is worthy of being a top result in a search engine." [paper text]
- Binary cut: for documents, everything above 0 counts as relevant. For passages, "only Highly and Perfectly Relevant were considered to be relevant for binary measures ... though nDCG scores did use a gain value of 1 for the Related passages." [paper text]
- Who judges and how: NIST assessors ("topic was judged by the same NIST assessor for both documents and passages"). [paper text] The procedure:
  - "create a top-10 pool across all runs in the task, and add any document that contains a judgment in the MARCO sparse judgments"
  - "then another 100 documents selected ... using the University of Waterloo's HiCAL", iterating until enough of the relevant set was found.
  - The 2019 evaluation set ended up with 43 topics.

**Thomas, Spielman, Craswell, Mitra (SIGIR 2024)**
- "Large Language Models can Accurately Predict Searcher Preferences." DOI 10.1145/3626772.3657707 ; arXiv:2309.10621 v3. [paper text]
- Abstract: "LLMs are as accurate as human labellers and as useful for finding the best systems and hardest queries". [paper text]
- Setup: "an in-house version of GPT-4"; TREC-Robust 2004; a stratified sample of 3000 topic:document pairs. [paper text]
- Cohen's kappa across 32 prompt variants "varies from as low as 0.20 (prompt "R---M") to 0.64 (prompt "-DNA-")". A later paragraph says "0.20 to 0.62" and compares that with Damessie et al.: "0.24 to 0.52 for crowd workers, and 0.58 for workers in a controlled lab". Two groups of trained assessors (Cormack et al. data) give kappa = 0.52. [paper text]
- Paraphrasing the prompt moves mean kappa from 0.50 to 0.72. [paper text]
- Bing (Table 4, relative accuracy vs typical crowd workers): employees +24%, best crowd +19%, LLM (GPT-4) +28%. For the LLM: throughput about x10 and cost about 1/20. LLM labels have been used "since late 2022". [paper text]

**UMBRELA**
- Upadhyay, Pradeep, Thakur, Craswell, Lin. arXiv:2406.06519 (2024). [paper text]
- What it reproduces: Thomas et al.'s DNA prompt, run with GPT-4o (temperature 0) on TREC DL 2019-2023. Its prompt uses the TREC DL passage scale. [paper text]
- Cohen's kappa vs NIST labels: 0.31-0.37 on the four-point scale and 0.42-0.50 binarized (DL19 0.3613/0.4989 ... DL23 0.3081/0.4176). [paper text]
- System rankings by nDCG@10: Kendall tau 0.87-0.94, Spearman 0.97-0.99. [paper text]
- Per-label accuracy is about 75% for non-relevant, and about 50%, 30% and 45% for grades 1, 2 and 3. [paper text]
- The paper says it "will be used in the TREC 2024 RAG Track". [paper text]

**nDCG origin and formulas**
- Jarvelin and Kekalainen, "Cumulated gain-based evaluation of IR techniques", ACM TOIS 20(4):422-446, 2002, DOI 10.1145/582415.582418. [paper text, read from a third-party copy of the ACM PDF]
  - CG[i] = G[1] if i = 1, otherwise CG[i-1] + G[i].
  - DCG[i] = CG[i] if i < b; DCG[i-1] + G[i] / log_b(i) if i >= b. The paper says "we do not apply the discount case for ranks less than the logarithm base".
  - nDCG: the (D)CG vectors are divided "by the corresponding ideal (D)CG vectors, component by component". The ideal vector "is based on the recall base of the search topic".
  - Their example uses grades 0-3 and b = 2.
- Burges et al., "Learning to Rank using Gradient Descent", ICML 2005 (Bonn). Eq. 16: N_i = n_i * sum_{j=1..15} (2^{r(j)} - 1) / log(1 + j), with n_i chosen "so that a perfect ordering gets NDCG score 1". Ratings run 0-5. The log base is not stated (it cancels after normalization). Burges cites "(Jarvelin & Kekalainen, 2000)", the earlier SIGIR paper, which I did not read. https://icml.cc/Conferences/2005/proceedings/papers/012_LearningToRank_BurgesEtAl.pdf [paper text]
- Today's "linear" form: NIST trec_eval `ndcg` cites the 2002 paper and computes gain = relevance level, discount = log2(rank + 1). [docs]

## 5. ALCE citation checking

Source: Gao, Yen, Yu, Chen. "Enabling Large Language Models to Generate Text with Citations." EMNLP 2023. https://aclanthology.org/2023.emnlp-main.398/ ; arXiv:2305.14627. [paper text]

- Citation recall: "its citation recall is 1 if and only if there is at least one citation (C_i != empty) and phi(concat(C_i), s_i) = 1". Here phi is the NLI model, "that outputs 1 if the premise entails the hypothesis, and 0 otherwise". The score is averaged over the statements in the response. [paper text]
- Citation precision: a citation c_ij is "irrelevant" iff "(a) phi(c_ij, s_i) = 0, AND (b) phi(concat(C_i \ {c_ij}), s_i) = 1". "c_ij has a precision of 1 if s_i has recall=1 and c_ij is not irrelevant". The score is averaged over all citations. [paper text]
- At most 3 citations are allowed per statement (footnote 4). [paper text]
- NLI model: "TRUE (Honovich et al., 2022), a T5-11B ... model fine-tuned on a collection of natural language inference (NLI) datasets". HF id `google/t5_xxl_true_nli_mixture`. [paper text]
- Agreement with humans: "Cohen's kappa coefficient between human and ALCE suggests substantial agreement for citation recall (0.698) and moderate agreement for citation precision (0.525)". Treating the human labels as gold, the automatic check is "85.1% for citation recall and 77.6% for citation precision" accurate. System rankings agree (Tables 8-9). The human precision rule is looser than the automatic one: a citation scores 1 if it "at least 'partially supports'" the sentence. [paper text]

## 6. Other retrieval metrics

Definitions are taken from NIST trec_eval's measure descriptions (github.com/usnistgov/trec_eval). [docs]
- **Precision@k:** relevant in the top k / k. If fewer than k documents are retrieved, "it is assumed nonrelevant docs fill in the rest". Classic measure; I found no single origin paper. [docs]
- **Hit rate@k:** 1 if any relevant item is in the top k, else 0, then averaged over queries. trec_eval calls it `success@k` ("History: Developed by Stephen Tomlinson"). With exactly one relevant item, recall@k is also 0 or 1, so the two are equal. [docs]
- **AP / MAP:** "Precision measured after each relevant doc is retrieved, then averaged for the topic, and then averaged over topics". trec_eval divides by all relevant documents (`num_rel`), so a relevant document that is never retrieved adds 0. "History: Developed by Chris Buckley after TREC 1." [docs]
- **R-precision:** "Precision after R documents have been retrieved. R is the total number of relevant docs ... this is the point that Precision = Recall." Also Buckley, after TREC 1. [docs]
- **MRR:** trec_eval `recip_rank`, the "Reciprocal Rank of the first relevant retrieved doc", averaged over queries. [docs]
- **ERR:** Chapelle, Metzler, Zhang, Grinspan, CIKM '09 (Hong Kong), DOI 10.1145/1645953.1646033. [paper text, read from an archived author copy] It uses a cascade user model:
  - R_i = R(g_i), with R(g) = (2^g - 1) / 2^{g_max}.
  - ERR = sum_{r=1..n} (1/r) * prod_{i=1..r-1} (1 - R_i) * R_r.
  - "Definition 2 ... a cascade based metric with phi(r) = 1/r."

**What the tools report**
- Ragas: none of the classical IR metrics above (no P@k, hit rate, MAP, R-precision, nDCG, MRR or ERR) as of v0.4.4. ID-based context precision and recall are plain set precision and recall. Context precision (LLM) is the AP-like variant described in F2. [docs]
- LlamaIndex `RetrieverEvaluator`: there is no default set; you pass names from the registry: `hit_rate, mrr, precision, recall, ap, ndcg, cohere_rerank_relevancy`. NDCG uses binary relevance only (rel = id in expected set), with mode "linear" by default or "exponential" (2^rel - 1), and discount log2(i+1). AP divides by len(expected). `HitRate` has a granular option: hits / len(expected). Source: `llama-index-core/llama_index/core/evaluation/retrieval/metrics.py` (main). [docs]
- BEIR: `evaluate()` returns NDCG@k, MAP@k, Recall@k and P@k through pytrec_eval, for k = 1, 3, 5, 10, 100, 1000. `evaluate_custom` adds MRR@k, R_cap@k, Hole@k and top_k_accuracy (= hit rate). The paper's headline metric: "compute nDCG@10 for all datasets" (Thakur et al., arXiv:2104.08663; OpenAlex lists only the arXiv record, so I did not verify the venue). [docs; paper text]
- R-precision and ERR are not reported by default in any of these three tools. [docs]
