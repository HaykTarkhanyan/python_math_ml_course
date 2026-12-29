# LLM-14 Anatomy of a 2026 LLM - outline

Session 14, the last of the LLM chapter. First built 2026-10-06 (27 pages), rebuilt 2026-12-29 (76 pages, 82 after the student review). Not taught yet.
Model facts read 2026-12-29. This deck never had an outline; this one describes the rebuilt version.

**Thread:** decoding waits for memory. For every idea the same three questions: what is stored, what is read, what does it save.
Each idea gets a picture, a toy by hand, and its bill from a real configuration file.

## Frames

| Section | Pages | Frames |
|---|---|---|
| Opening | 1-7 | title; the two maps; four things you have already noticed (users first); three configuration files (predict); they all make the model cheaper to run; outline |
| 1. Prefill and decode | 8-13 | the KV cache in one minute (points to LLM-6, LLM-12); the two phases (picture); what is the GPU waiting for (predict); answer by hand (a pass takes as long as the slower of reading and arithmetic); what it explains, plan for the lecture |
| 2. A smaller cache | 14-43 | |
| - sharing heads | 14-17 | who shares with whom (picture); do heads with a shared key say the same (toy); the bill and the price in quality |
| - latent attention | 18-23 | compress, store, rebuild (picture); toy; fold the matrix into the query; the values: mix first, widen once; the bill of DeepSeek-V3 |
| - windows | 24-27 | the mask; the bill of gpt-oss-20b (predict); reach through depth |
| - linear attention | 28-34 | brackets; may we drop the softmax; the delta rule (Ani moves); what a fixed size cannot do; the bill of Qwen4; does it cost quality |
| - sparse attention | 35-39 | toy (door code, two scorings); compared with RAG; the bill of DeepSeek-V3.2; who teaches the indexer |
| - together | 40-43 | four ways to look back; seven years of the same bill (same units); borrow and merge (picture); 890 bytes by hand |
| 3. Mixture of experts | 44-52 | which weights a token touches (picture); the router by hand; where 21B and 3.6B come from; stored and used 2023-2026; what is saved and when; keeping experts busy (bias by hand); does maths go to the maths expert (predict, answer) |
| 4. Fewer trips to memory | 53-58 | the grid that does not fit; tile by tile (picture); softmax in pieces by hand; more arithmetic and almost six times faster; where 40 GB come from |
| 5. More than one token per pass | 59-62 | the model drafts for itself (picture); one block, several guesses (picture); what it buys by hand |
| 6. Serving many users | 63-68 | batching by hand; how many users fit; static and continuous batching; pages; the prompt-caching discount explained |
| 7. Read a 2026 model yourself | 69-79 | three models layer by layer; four large open models of late 2026; Qwen4-35B-A3B's config in three frames; two lines the course did not teach; same idea, different names; your turn: GLM-5.4, answered; what did not change |
| Close | 80-82 | recap table; end of the map; sources |

## What changed on 2026-12-29, and why

- **Thin to full:** 2 figures became 23 of its own; every mechanism has a toy worked by hand; eleven transition slides, where there were four.
- **Way in through use:** students have used APIs, prompt caching, agents, RAG and voice before this lecture, so it opens with what
  they saw there and comes back to it on the discount frame.
- **The KV cache is recalled, not taught:** LLM-6 teaches it (new section), LLM-12 has its size.
- **New: sparse attention.** All four large open models checked (Qwen4-35B-A3B, DeepSeek-V4.1-Flash, GLM-5.4, Kimi K3.1 Pro) now read
  only the best 512 to 2,048 entries, chosen by a learned index. In October the deck did not mention it.
- **A real 2026 configuration:** Qwen4-35B-A3B (December 2026) joins the opening table, replaces Qwen3-Next (2025) in the bills, and is the
  file read line by line at the end. gpt-oss-20b (2025) stays for windows and experts, because its numbers can be rebuilt completely.
- **Corrected:** FlashAttention does 13% more arithmetic, not "about the same"; on-chip memory is about 13 times faster, not 10; MLA does
  not rebuild old keys while decoding (the matrix is folded into the query); "experts are not topics" now quotes Mixtral and adds
  DeepSeek-V3's finding, which points the other way.
- **Labels:** the old PDF was compiled before the renumbering and showed old LLM-n numbers.

## Student review, 2026-12-29

One reader, rendered pages only. Six new frames: the values in MLA's folded form, may we drop the softmax, borrow and merge, where 40 GB come
from, one block several guesses, same idea different names. The table of four models moved to section 7, after experts and drafting are taught.
Main repairs:

- One drafting layer can give several guesses, because it runs again on its own output; 1 + p became 1 + p + p^2 + ...
- The index score and the attention score are named as two different numbers, and the toy no longer flips the order.
- DeepSeek-V3 to V4.1-Flash is compared in the same units: 27 times by design, 3.6 times by fewer bits, 170 bytes back for index keys.
- A pass takes as long as the slower of reading and arithmetic, not the sum.
- GQA's 5.4 times comes with its setting (up to 32 texts at once per chip).

## Decisions

- vLLM's "2.25 tokens accepted per step" for Qwen4 is not on the slides: the post does not say whether the sure token is counted. The Qwen
  report's Table 4 (4.07 with four guesses) is used instead.

- Toys are made up and marked as toys. Claims about real models come from a configuration file, a paper or the vendor.
- The GPU of the prefill / decode example has round numbers (1,000 GB/s, 100 TFLOP/s). It is not a product.
- The steps from 512 numbers to 890 bytes (DeepSeek-V4.1-Flash) are our own sum. It gives the paper's total exactly, but the paper does not
  print the steps. The slide says so.
- Hyper-connections, n-gram tables and looped layers get one frame ("two lines this course did not teach"): months old, not yet standard.

## Open points

- The table "Four large open models of late 2026" and the opening table age fastest. Read the configs again before the lecture.
- "The KV cache, in one minute" points to LLM-6's new section; check the wording of both once that section is final.
- No homework or `.qmd` text was changed.
