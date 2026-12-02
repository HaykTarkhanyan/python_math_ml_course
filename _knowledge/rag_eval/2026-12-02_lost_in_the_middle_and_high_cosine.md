# Literature check: "lost in the middle" and high cosine between unrelated texts

Checked 2026-12-02. [paper text] = read in the paper or card; [abstract only] = only the abstract read; [secondary] = blog, docs, forum, code. OpenAlex worked and confirmed every citation and venue below.

## Part A: lost in the middle

### A1. The original result

- **Citation.** Liu, Lin, Hewitt, Paranjape, Bevilacqua, Petroni, Liang (2024). "Lost in the Middle: How Language Models Use Long Contexts". TACL 12:157-173. https://doi.org/10.1162/tacl_a_00638, arXiv 2307.03172. [paper text]
- **Setup.** Multi-document QA on NaturalQuestions-Open (2655 queries): 10/20/30 Wikipedia passages (max 100 tokens), exactly one has the answer, distractors from Contriever. Plus key-value retrieval: 75/140/300 UUID pairs, 500 examples each. [paper text]
- **Models.** MPT-30B-Instruct, LongChat-13B (16K), GPT-3.5-Turbo (4K, 16K), Claude-1.3 (8K, 100K); also GPT-4 on 500 questions, Flan-T5/UL2, Llama-2 7B/13B/70B. [paper text]
- **U-curve, GPT-3.5-Turbo, 20 documents** (arXiv v3 Appendix G.2, Table 6; TACL only plots it, Figure 5): answer at position 1: 75.8%, 5: 57.2%, 10: 53.8%, 15: 55.4%, 20: 63.2%. Closed-book 56.1%, oracle 88.3% (Table 1). The middle is below closed-book. [paper text]
- Claude-1.3, 20 docs: 59.9 / 56.8 / 60.1% (first / middle / last), closed-book 48.3%, a much flatter curve. Key-value: Claude-1.3 "nearly perfectly" at all lengths. GPT-4: higher but still U-shaped (Figure 15, no numbers). Llama-2-7B "solely recency-biased"; only 13B and 70B show the U (Figure 16). [paper text]
- 50 instead of 20 retrieved documents adds only 1.5% (GPT-3.5-Turbo) and 1% (Claude-1.3). Repeating the query before and after the documents does not fix the curve (Figure 9). [paper text]

### A2. What later work found

- **Hsieh et al. (2024)**, "Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization", Findings of ACL 2024, https://doi.org/10.18653/v1/2024.findings-acl.890. U-shaped attention bias: start and end get more attention whatever their relevance; calibrating it improves RAG by up to 15 percentage points. [abstract only]
- **Zhang et al. (2024)**, "Found in the Middle: How Language Models Use Long Contexts Better via Plug-and-Play Positional Encoding" (Ms-PoE), NeurIPS 2024, arXiv 2403.04797. Training-free rescaling of RoPE positions: up to +3.8 average accuracy on ZeroSCROLLS. [abstract only]
- **An et al. (2024)**, "Make Your LLM Fully Utilize the Context" (IN2, FILM-7B), NeurIPS 2024, arXiv 2404.16811. Synthetic QA with answers anywhere in 4K-32K contexts; NarrativeQA F1 23.5 -> 26.9. [abstract only]
- **RULER**, Hsieh et al. (2024), COLM 2024, arXiv 2404.06654. 17 models: near-perfect on vanilla needle-in-a-haystack, but only half stay satisfactory at 32K. [abstract only]
- **NoLiMa**, Modarressi et al. (2025), ICML 2025, arXiv 2502.05167. Needles with little word overlap with the question: at 32K, 11 of 13 models fall below 50% of their short-context score; GPT-4o 99.3% -> 69.7%. Middle dip for one-hop questions (Llama 3.3 70B, Figure 3); for two-hop, length matters more than position. [paper text]
- **Chroma "Context Rot"**, Hong, Troynikov, Huber (July 2025), https://www.trychroma.com/research/context-rot. 18 models incl. GPT-4.1, Claude Opus 4 / Sonnet 4, Gemini 2.5, Qwen3: "increasingly unreliable as input length grows", even on simple tasks; one distractor already hurts; yet "Testing across 11 needle positions, we find no notable variation". [secondary: technical report, not peer reviewed]
- **Literal needle tests are nearly solved:** Gemini 1.5 ">99%" retrieval up to at least 10M tokens (arXiv 2403.05530) [abstract only]; Claude 2.1 from 27% to 98% with one response prefix (Anthropic blog, 6 Dec 2023) [secondary].
- **Veseli et al. (2025)**, "Positional Biases Shift as Inputs Approach Context Window Limits", COLM 2025, arXiv 2508.07479. Llama-3.x-70B, Qwen-2.5-32B, Mistral-Small-24B, Gemma-2-27B: strongest when input fills up to 50% of the window; beyond that primacy weakens, recency stays, a distance-from-the-end bias. [paper text]
- **Gabin, Perez, Parapar (2026)**, "Lost in the Evidence? Reproducing Document Position and Context Size Effects in RAG", SIGIR 2026, https://doi.org/10.1145/3805712.3808569. LLaMA-3.1-8B, Mistral-NeMo-12B: "comparatively flat across positions" in their rebuilt setup; small topic sets "can mask or exaggerate ordering effects"; on multi-hop HotpotQA, stronger passages later help. [paper text]
- **Zhang et al. (2026)**, arXiv 2605.23170 (preprint). Reasoning task moved from end to middle: MiMo-v2-Flash -88 pp at 64K; three of four newer releases within +/-6 pp, but with another filler all four drop 16-56 pp. [abstract only]
- **Recency usually beats primacy:** Llama-2-7B (Liu), Veseli above, Cuconasu (A4), and Anthropic's docs: queries at the end "can improve response quality by up to 30 percent in tests" [secondary].

### A3. Proposed causes

- **Causal mask -> primacy:** "causal masking inherently biases attention toward earlier positions"; RoPE adds distance decay; the two trade off. Wu, Wang, Jegelka, Jadbabaie (2025), "On the Emergence of Position Bias in Transformers", ICML 2025, arXiv 2502.01951. [abstract only]
- **RoPE long-term decay:** "decaying inter-token dependency with increasing relative distances" (Su et al., RoFormer, Neurocomputing 2024, arXiv 2104.09864); Ms-PoE targets it. [abstract only]
- **Attention sinks:** strong attention to initial tokens "even if they are not semantically important" (Xiao et al., ICLR 2024, arXiv 2309.17453); Salvatore, Wang, Zhang (2025, arXiv 2510.10276) link sinks to primacy. [abstract only]
- **Training data:** "insufficient explicit supervision during the long-context training" (An et al. 2024); the U emerges from training on mixed uniform-recall and recent-recall demands, like human serial-position effects (Salvatore et al. 2025). [abstract only] Instruction tuning alone is ruled out: base MPT-30B is also U-shaped (Liu, Figure 10). [paper text]

### A4. RAG ordering and context size

- **LangChain LongContextReorder** only cites Liu et al., no evaluation of its own. From the code: the top document lands first for an odd count, last for an even count. [secondary: source code]
- **Jin, Yoon, Han, Arik (2025)**, "Long-Context LLMs Meet RAG", ICLR 2025, arXiv 2410.05983. More passages help, then hurt (inverted U), mainly with a strong retriever (e5), whose hard negatives hurt more than BM25's. Reordering (best first, second-best last) "significantly and consistently outperforms" the original order with many passages, "negligible" with few; gains only in Figure 4. [paper text]
- **Cuconasu et al. (2024)**, "The Power of Noise", SIGIR 2024, https://doi.org/10.1145/3626772.3657834. Llama2, Table 1: gold passage alone 0.564; plus one related but answerless passage 0.428; with 18: gold next to the query 0.378, gold first 0.235, gold in the middle 0.180 (closed-book 0.112). The "random documents up to +35%" headline comes from small 2023 open models; not advice to teach. [paper text]
- **Yu, Xu, Akkiraju (2024)**, "In Defense of RAG in the Era of Long-Context Language Models", arXiv 2409.01666. Llama3.1-70B, En.QA: chunks in document order 44.43 F1 vs 38.40 in score order (128 chunks); 16K retrieved tokens (44.43) beat the full 117K context without RAG (34.26); peak at 48K. [paper text]
- Gabin et al. (2026): "stronger retrieval favours shorter contexts". [paper text]

## Part B: why unrelated texts get high cosine

- **Model cards, verbatim** (multilingual-e5-small FAQ 3; e5-small-v2 identical): "**3. Why does the cosine similarity scores distribute around 0.7 to 1.0?** This is a known and expected behavior as we use a low temperature 0.01 for InfoNCE contrastive loss. For text embedding tasks like text retrieval or semantic similarity, what matters is the relative order of the scores instead of the absolute values, so this should not be an issue." https://huggingface.co/intfloat/multilingual-e5-small, https://huggingface.co/intfloat/e5-small-v2 [paper text: model card]
- **E5 paper:** "tau is set to 0.01 in our experiments by default". Wang et al. (2022), "Text Embeddings by Weakly-Supervised Contrastive Pre-training", arXiv 2212.03533. The mE5 report (arXiv 2402.05672) states no temperature, only that other settings match English E5. [paper text]
- **Model author, HF forum (2 Feb 2024):** "Lower temperature will push the cosine scores to concentrate in a narrow range, but the ranking performance will improve based on our preliminary experiments"; sentence-transformers uses 0.05. https://huggingface.co/intfloat/multilingual-e5-base/discussions/17 [secondary]
- **Ethayarajh (2019)**, "How Contextual are Contextualized Word Representations?", EMNLP-IJCNLP 2019, https://doi.org/10.18653/v1/D19-1006. Random words have non-zero mean cosine in almost all layers of BERT, ELMo, GPT-2; GPT-2 ~0.6 in layers 2-8, "almost perfect" in the last layer. [paper text]
- **Gao et al. (2019)**, "Representation Degeneration Problem in Training Natural Language Generation Models", ICLR 2019, arXiv 1907.12009. Embeddings trained with likelihood and weight tying "degenerate and be distributed into a narrow cone"; fix: cosine regularizer. [paper text]
- **Li et al. (2020)**, "On the Sentence Embeddings from Pre-trained Language Models" (BERT-flow), EMNLP 2020, https://doi.org/10.18653/v1/2020.emnlp-main.733. BERT gives "a non-smooth anisotropic semantic space", tied to word frequency; a flow maps it to an isotropic Gaussian. [paper text]
- **Su et al. (2021)**, "Whitening Sentence Representations for Better Semantics and Faster Retrieval", arXiv 2103.15316. Whitening (zero mean, identity covariance) is competitive with BERT-flow and cuts dimensions. [paper text]
- **Gao, Yao, Chen (2021)**, SimCSE, EMNLP 2021, https://doi.org/10.18653/v1/2021.emnlp-main.552. Contrastive training "flattens" the singular value distribution, improving uniformity. STS-B dev by temperature (Table D.1): 0.001: 84.9, 0.01: 85.4, 0.05: 86.2, 0.1: 82.0, 1: 64.0. [paper text]
- **Wang and Isola (2020)**, "Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere", ICML 2020, arXiv 2005.10242. Contrastive loss optimizes alignment (positives close) and uniformity (spread on the sphere), in the limit of infinite negatives. [paper text]
- **Temperature and spread:** Wang and Liu (2021), "Understanding the Behaviour of Contrastive Loss", CVPR 2021, https://doi.org/10.1109/CVPR46437.2021.00252: small tau focuses on hard negatives and makes image embeddings *more* uniform. [paper text] That does not match the E5 explanation, and I found no paper testing E5's claim. My own reasoning, not from a source: InfoNCE sees score gaps divided by tau, so at tau = 0.01 a cosine gap of 0.05 is already 5 logits (~148x odds); once positives win by a small margin, nothing pushes unrelated pairs toward 0, and the starting encoder (Multilingual-MiniLM for mE5-small, per its card) is anisotropic.
- **Practical consequence:** "what matters is the relative order of the scores instead of the absolute values" (E5 card); the author suggests embeddings as a coarse filter plus a stronger reranker (HF forum, 8 Aug 2023) [secondary]. Since models train at different temperatures (0.01 for E5, 0.05 for sentence-transformers), a cosine threshold does not carry over between models.

## Suggested slide content

**What later work found (lost in the middle)**

- The U-curve was clear in 2023: GPT-3.5-Turbo at 75.8% with the answer first, 53.8% in the middle, 63.2% last, below its 56.1% with no documents (Liu et al. 2024).
- New models nearly solve simple "find the sentence" tests (>99% for Gemini 1.5), but still lose accuracy with length when question and answer share few words (NoLiMa: 11 of 13 models below half their short-context score at 32K).
- The middle dip is smaller now and setup-dependent: some 2025-2026 studies find flat curves, others still find large drops.
- The end of the prompt is the safest spot: the start advantage fades in long inputs, the end advantage stays (Veseli et al. 2025).
- Proposed causes: causal attention favors early tokens, RoPE favors nearby tokens, attention sinks, and training data that rarely asks about the middle.
- For RAG: best chunk next to the question or at the edges, drop weak chunks; more chunks help, then hurt (Jin et al. 2025; Yu et al. 2024).

**Appendix: why unrelated texts score ~0.7**

- Pretrained transformer embeddings fill a narrow cone, not the whole sphere: random words already have high cosine (Ethayarajh 2019; Gao et al. 2019).
- This is anisotropy; BERT-flow and whitening fix it after training, contrastive training (SimCSE) reduces it.
- E5 trains with InfoNCE at temperature 0.01: relevant pairs only need to score a bit higher than irrelevant ones, not unrelated pairs near 0.
- The E5 model card says scores sit around 0.7 to 1.0; our 0.716 to 0.767 for unrelated chunks is normal.
- For retrieval only the order of scores matters, not the absolute value.
- A cosine threshold is model-specific: re-tune it per embedding model, or use top-k plus a reranker.
