# LLM-13 - Fine-tuning on a budget: outline

**Status:** rebuilt 2026-12-22 (first version 2026-10-06, 22 pages, never taught). Not reviewed by Aik yet. The rebuild
was asked for without an interview, so the content choices below are mine; the open ones are Q120-Q124 at the end.

Deck: `LLM13_lora.tex` (93 pages). Figures: `py_src/lora_figs.py` (mechanism), `py_src/lora_practice_figs.py` (data, run,
failures); shared helpers in `py_src/lora_common.py`. Measurements: `py_src/lora_lowrank_exp.py` (new),
`py_src/lora_gpt2_demo.py` (October's demo, code unchanged). Results: `results/*.json`.

**The question of the lecture:** what is the cheapest thing that reaches the error rate I need, and if that is a
fine-tune, how do I run one that works? Running example: the **translit fixer** (Latin-typed Armenian to Armenian script).

---

## What was kept, changed and cut

| Old deck | Now | Why |
|---|---|---|
| Two maps, "Next on the map" | kept | shared by the whole chapter |
| Cold open: GPT-2 learns "Good question!", 0 to 20 of 20 | **moved** to "How it fails" and re-read | the 20 of 20 hides that 13 answers are wrong copies of training answers (below) |
| The ladder: prompt, RAG, fine-tune (one frame) | **nine frames**: levers, six requests with links to videos 04, 05, 08-10, the order of the questions, evidence on facts, good reasons, continued pretraining, hosted against open | the decision comes before the method |
| 112 GB for a "7B" | 128 GB for Llama 3.1 8B (2024), byte by byte | LLM-12 works with an 8B model; one model runs through the bill, LoRA, QLoRA and the T4 |
| `x W + (alpha/r) x B A` (GPT-2's row convention) | `W x + (alpha/r) B (A x)` | LLM-4 writes `q = W_Q e` with column vectors |
| "B = 0, so step 0 is the base model" (one bullet) | predict-first, the three starts compared, two training steps by hand | the mechanism, step by step |
| "alpha/r keeps the update's size, so the learning rate need not be retuned" | **corrected** | see "Mistakes" |
| Why low rank (three bullets, Hu et al. only) | own section: a measurement, Hu et al.'s Table 6, where it stops working (Biderman et al., 2024), a capacity sum | the brief asks for the evidence and its limits |
| QLoRA: 3.5 GB for a 7B | what is in 4 bits and what is not, 5.7 GB by hand for the 8B, a real run's 10.9 GiB next to it | the old number left out the parts that stay in 16 bits |
| The recipe (one frame) | two sections: the data (10 frames), the run (9 frames) | this is where practice is decided |
| Library-free (DECISIONS #75) | still library-free up to one code frame, one frame on its defaults, one on the QLoRA lines | the brief asks for one canonical code frame; the *practical's* library stays open (Q120) |
| arm-gemma as the continued-pretraining example | Ayb-0.5-0.8B (Metric AI Lab, Nov 2026) | newer, and its card gives tokens and GPU-hours |

**Left out on purpose:** adapters other than LoRA (prefix tuning, bottleneck adapters), the singular-value story of
"intruder dimensions" (Shuttleworth et al., 2024), DPO on adapters (LLM-9 has DPO), GGUF export commands (tool-specific,
belongs to the practical).

## Mistakes found in the old deck

1. **"20 of 20" was shown as a success.** Re-reading `results/lora_gpt2.json`: of the 20 answers, 14 are word for word
   answers from the 32 training pairs, 13 of those wrong (a dog and a bicycle have "Eight", because a spider does). Right
   answers: 3 of 20. The old slide said only that "the facts did not improve".
2. **"Change r and alpha keeps the update's size, so the learning rate need not be retuned."** The LoRA paper says the
   scaling "helps to reduce the need to retune". For random sheets the update grows like the square root of r, so dividing
   by r shrinks it (rsLoRA, 2023). Schulman et al. (2025) measured a shift of the best learning rate below 2x from rank 4 to
   512. The slide now says all three things.
3. **"QLoRA: 3.5 GB of raw weights, about 12 GB to spare."** Embedding table and output head stay in 16 bits. QLoRA's own
   Figure 6 gives 5,046 MB for the 7B base; TRL's Colab notebook reports 10.9 GiB for a whole 8B run. That
   leaves about 4 GB of a T4, not 12.
4. **Notation** contradicted LLM-4 (rows against columns).
5. **"Only GPT-2 is fully cached"** (outline, provenance) is no longer true: GPT-2 left the cache in the November disk
   cleanup. The demo cannot be re-run without a download, so its numbers were re-checked from the JSON only.

## Measured for this deck

**`lora_lowrank_exp.py`, 22 Dec 2026** (multilingual-e5-small, 118M weights, already cached; 2 threads; one seed). Query: a
Latin-typed Armenian sentence; target: the same sentence in Armenian script among 150. 480 training pairs, 40 steps.

| | right first | search never trained on: Armenian (MRR x 100) | English (MRR x 100) |
|---|---|---|---|
| before | 30% | 23 | 43 |
| all weights of the 72 matrices (21,233,664) | 81% | 15 | 28 |
| that update cut to its top 1 / 4 / 16 / 64 of 384 directions | 73 / 74 / 80 / 81% | - | - |
| LoRA rank 8 (663,552) | 79% | 15 | 26 |

- The first direction holds 22% of the update's squared size and 84% of the gain.
- Paired bootstrap: all four drops on the untrained searches exclude zero; LoRA against full fine-tuning never does. So this
  run does **not** reproduce "LoRA forgets less" (Biderman et al., 2024). It is one small model, one learning rate each.
- Limits: one run per arm, learning rates fixed beforehand (1e-4; 1e-3 for LoRA) and not tuned, a short run.
- Cost: 665 and 524 CPU-seconds on 2 threads; 14 and 11 minutes of wall clock, because the machine was full.

**NF4 on real weights** (`lora_figs.py`): rounding error (root mean square) 19% smaller than 15 even levels, on the same
21.2M weights in blocks of 64.

**The code frame** was run on 22 Dec 2026 with trl 1.20.0, peft 0.22.0, transformers 5.27.1, torch 2.15.0, on a tiny random
model on the CPU: it trains and saves; the training
string and the scored part are exactly those of the template slide; the number of trained weights equals r x (in + out) summed
over all linear layers; adapters in 32 bits, base in bf16. The four "bad defaults" were printed from the same versions, and a
`messages` dataset is indeed scored in full unless `assistant_only_loss=True`. The environment was a throwaway in the scratchpad;
`ma` was not touched. The QLoRA lines were not run (no GPU).

## Frames by section

1. **Cold open** (9, with title, maps and outline): the job; "tar" has four spellings; 10,368 ways to read one sentence; predict: what do
   you do first?; B, and the 2016 result (1.1% wrong characters).
2. **Should you fine-tune?** (10, transitions counted here and below): levers; six requests, predict and answer; the order of the questions; facts (Ovadia,
   Gekhman); good reasons; continued pretraining; whose model.
3. **The bill** (4): predict; 128 GB by hand; freeze, but then what do we train?
4. **LoRA, step by step** (14): W + change; one column times one row; the letter Ayb at rank 1 to 8; forward pass by hand; the
   brackets; how small; predict the start; two training steps by hand; alpha; which matrices (weights per matrix, evidence).
5. **Why can a low rank be enough?** (7): the test; one sheet of 384; LoRA from the start; GPT-3; where it ends; bits.
6. **After training** (5): merge by hand; many adapters; merge or keep; cousins.
7. **QLoRA** (10): the frozen base; what is in 4 bits; flow; NF4; double quantization by hand; the T4; gradient checkpointing;
   quality; do you need it?
8. **The data** (10): template; mask; without the mask; making data backwards; three test sets; how many; learning curve;
   leak; base model.
9. **The run** (9): knobs; code; four bad defaults; QLoRA lines; time; cost; predict and answer the break-even.
10. **How it fails** (12): the perfect demo, predict and answer; overfitting; loss against whole answers; character error rate
    by hand; template mismatch; forgetting, measured and published; the table to fill in; symptom table; three projects.
11. Recap, next on the map, sources (3).

## How the three student projects use this lecture

**Project 5, the translit fixer (DECISIONS #106).** Everything on screen is this project.
- *Before training:* 100-200 real Latin-typed messages with corrected keys, split off first. Fill the first three rows of "The
  table to fill in": rules, the base model with five examples, a big hosted model with five examples.
- *Data:* 10,000 clean Armenian sentences, romanized with YerevaNN's letter table (`results/translit_hy_yerevann2016.json`;
  `romanize()` in `lora_lowrank_exp.py`). Split by article, then romanize. Add chat-like text, not only Wikipedia.
- *Training:* a model of about 1B weights in 16 bits, plain LoRA, rank 16, all linear layers. 4 bits are not needed.
- *Score:* character error rate and whole sentences right, on synthetic and real messages, plus 50 general questions.
- *A serious rival:* YerevaNN's 2016 network reached 1.1% on fiction. If the fine-tune does not beat a small character model
  trained from scratch, say so; that is a result.

**Project 7, the Armenian embedding model (#107).** Same matrices, other loss.
- *Use:* the low-rank section (our experiment is this project in small), leaks (one paragraph with several questions stays on
  one side), learning curves, forgetting (score English and another domain too).
- *Data:* ATE-2 (2026) used 10,000 machine-translated pairs and found that cleaner or more diverse ones added little. The project
  can test exactly that on a textbook (it feeds project 1).
- *Score:* recall@k and MRR (videos 09, 10) against multilingual-e5 and ATE-2 without training. ATE-2 is the bar.
- *Budget:* the full model can be trained at this size (0.1-0.6B weights), so compare LoRA with full fine-tuning.

**Project 8, a 1B model that calls tools (#107).**
- *Use:* the template section above all: tool calls have their own tags, and the tool list is part of the prompt (TRL takes a
  `tools` column). Score only the call. Include requests where **no** tool fits, or it will always call one.
- *Data:* a strong model writes requests and calls for the tools of video 05 (distillation, LLM-9); every call is checked by
  running it. Split by tool as well: some tools appear only in the test.
- *Score:* right tool, right arguments, valid syntax, and correct refusals, against a big model with the tools in its prompt.
- *Candidates:* Ayb-0.5-0.8B (its card says it was **not** trained for tool calls, so before/after is meaningful) and
  functiongemma-270m-it (Google, 2025; its card: "intended to be fine-tuned for your specific function-calling task"). Both need an access request on Hugging Face.

## Sources, checked 2026-12-22

Papers were looked up in OpenAlex and their numbers read in the arXiv PDF.

| Claim on a slide | Source |
|---|---|
| LoRA: definition, B = 0, attention only, Table 3 (68.1 / 68.2 / 70.4), Table 6 (rank 1 to 64) | Hu et al. 2021, arXiv 2106.09685 |
| QLoRA: all linear layers needed, rank matters less, NF4, 0.127 and 0.373 bits, 567 and 18 MB, 5.0 GB base, 65B on 48 GB, 99.3%, 80 prompts | Dettmers et al. 2023, arXiv 2305.14314, sec. 2-5, App. A, Fig. 6 |
| 200 random directions, 90% on MRPC | Aghajanyan et al. 2020, arXiv 2012.13255, abstract |
| HumanEval 35.8 / 41.7 / 49.8 / 49.7; update rank 10-100x; learns less, forgets less | Biderman et al. 2024, arXiv 2405.09673, sec. 4 |
| Learning rate 10x; feed-forward against attention; < 2x from rank 4 to 512; 2 bits and 1 bit | Schulman et al. 2025, thinkingmachines.ai/blog/lora |
| Square root of r | Kalajdzievski 2023, arXiv 2312.03732 |
| Retrieval against fine-tuning on new events | Ovadia et al. 2023, arXiv 2312.05934, Table 2 |
| New facts: 37.5 to 25.8 | Gekhman et al. 2024, arXiv 2405.05904, Table 2 |
| Forgetting in 1B-7B models | Luo et al. 2023, arXiv 2308.08747 |
| 10,000 noisy pairs | Navasardyan et al. 2026, arXiv 2603.22290 (abstract page only) |
| 405 edits of 36,694; more than 2,500; 42 hours; letter table; overlap "can be very high" | YerevaNN blog, 9 Sep 2016, and its GitHub repository |
| Ayb-0.5: 26.2B tokens, about 2,800 GPU-hours, tokens per word, licence | model cards, huggingface.co/Metric-AI |
| OpenAI ended self-serve fine-tuning on 15 Dec 2026 | developers.openai.com/api/docs/deprecations |
| Template with the empty think block | chat_template.jinja of Qwen/Qwen3.5-0.8B |
| Defaults of `LoraConfig` and `SFTConfig`; masking; bf16 needs Ampere or newer | PEFT and TRL docs and source |
| 10.9 GB on Colab for Llama 3.1 8B | TRL `examples/sft_qlora/sft_qlora.ipynb` (it divides by 1024^3, so GiB) |
| Qwen3.5 not recommended in 4 bits; instruct against base by data size | unsloth.ai docs |
| Prices | colab.research.google.com/signup ($9.99 per 100 units); runpod.io/pricing (L4 $0.69, RTX 4090 $0.89); together.ai/pricing (LoRA $0.34 per 1M tokens, $4 minimum); developers.openai.com (GPT-6 Luna $0.10 / $0.50) |
| Colab T4: 1.19 units per hour | **not official**: mccormickml.com, 10 Mar 2026; Google does not publish it |

**Assumptions, labelled on the slides:** 1.5 s per step, 100 tokens per training pair, 330 tokens in and 30 out per hosted
message, the same run time on every GPU, 30 scored tokens per answer.

**Perishable:** prices, library versions and defaults, the Unsloth note, the OpenAI date. Re-check before teaching.

---

## Open questions for Aik

**Q120. The library for the practical (D5).**
- a) **PEFT + TRL** *(recommended)*: it is the slide's code, every step can be opened, and Hugging Face keeps a free-T4 notebook.
- b) Unsloth: less memory, free notebooks for Qwen3.5 0.8B to 4B, export to GGUF in one call. A new release almost daily, so
  it needs a hard pin.
- c) A hand-written LoRA loop in PyTorch, as in our GPT-2 demo, then (a): the most understanding, one session more.
- d) Managed (Together): $4 a job, no GPU trouble, and students see nothing of the inside.
- *Flips it:* the 20-step probe on a free T4 runs out of memory or predicts more than an hour: then (b).

**Q121. The base model for the practical (D6).**
- a) **Ayb-0.5-0.8B** *(recommended)*: 2.90 tokens per Armenian word, 1.75 GB, already writes Armenian. But access is granted
  by hand on Hugging Face and the licence is non-commercial (CC BY-NC 4.0).
- b) Qwen3.5-2B: Apache 2.0, no gate, about 4.5 GB; 5.51 tokens per word and weaker Armenian to start from.
- c) Gemma 4 E2B: Apache 2.0, no gate, 4.39 tokens per word; about 10 GB in 16 bits, tight on a T4.
- d) Llama 3.1 8B with QLoRA: only if showing 4-bit training is the point; the worst tokenizer for Armenian of the four.
- *Flips it:* Metric AI Lab cannot open access for a whole class: then (b). First measure each candidate with five examples in
  the prompt on the same 100 sentences; that needs downloads, so it needs your yes.

**Q122. Where do the 100-200 real Latin-typed messages come from?** Hard to reverse: this repo is public, and a published
message cannot be taken back.
- a) **Students type given Armenian sentences the way they would in a chat** *(recommended)*: consent and a key for free.
- b) Your own messages, with names removed. Closer to life, private.
- c) Public comments: real, but other people's, and someone has to correct them.
- *Flips it:* (a) turns out too tidy; then add 50 of (b) and keep them out of the repo.

**Q123. "QLoRA translit fixer" or "LoRA translit fixer"?** #106 names QLoRA. At about 1B weights the base takes under 2 GB in
16 bits, and Unsloth advises against 4-bit training of Qwen3.5, which Ayb is built on.
- a) **Plain LoRA, with one QLoRA run as an extension** *(recommended)*.
- b) QLoRA as written, with a bigger base (then Q121 d).
- *Flips it:* you want "QLoRA" on the students' CVs: then (b), or (a) with the extension made compulsory.

**Q124. The GPT-2 demo cannot be re-run here any more** (the model left the cache).
- a) **Keep it from the saved JSON** *(recommended)*: the slides need nothing else.
- b) Download GPT-2 again (about 550 MB) and run it with three seeds, to show how stable "13 copies" is.
- *Flips it:* you want to run it live in class.
