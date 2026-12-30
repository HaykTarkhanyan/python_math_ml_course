# Physical AI and JEPA: plan of the block (6 decks, 2 practicals)

Scope chosen by the instructor on 2026-12-30: three new decks, both practicals, the three old decks fixed and updated.

**The one question of the block:** a model that only talks can be wrong for free. What changes when it has to move something?

## Teaching order

| # | Deck | Folder | Question it answers |
|---|---|---|---|
| 1 | **L49 Physical AI** (new) | `ml/ch21_physical_ai/` | What is it, why is it hard, what already works? |
| 2 | **L38 Vision-Language-Action models** (revised) | `ml/ch15_vla/` | One network from camera and sentence to motor command |
| 3 | **L50 World models you can watch** (new) | `ml/ch21_physical_ai/` | A model that predicts what happens next, as pictures |
| 4 | **L39 JEPA: the objective** (revised) | `ml/ch16_jepa/` | Why predict a representation and not the pixels? |
| P1 | **Practical: a tiny JEPA and its collapse** (new) | `ml/ch16_jepa/xx_tiny_jepa_collapse_solution.ipynb` | The loss looks great, the representation is dead |
| 5 | **L40 JEPA: world models and planning** (revised) | `ml/ch16_jepa/` | Use the prediction to choose actions |
| P2 | **Practical: a tiny world model** (new) | `ml/ch16_jepa/xx_tiny_world_model_solution.ipynb` | Learn a small world from pixels, plan in it, watch it drift |
| 6 | **L51 JEPA in 2026** (new) | `ml/ch16_jepa/` | LeWorldModel, H-JEPA, and what is settled by December 2026 |

L-numbers are build order, not teaching order (DECISIONS #13 on numbering).

## What the class knows when the block starts

Taught: Python, NumPy, pandas, statistics (confidence intervals, bootstrap), regression to trees, clustering, PCA, neural networks,
CNN, RNN, and of the LLM part: tokenization, decoding, tools and agents, RAG, voice. The transformer theory (LLM-3 to LLM-14) and
vision come before this block.

**Not taught, so nothing may lean on it:** autoencoders (ch8), GANs (ch8b), diffusion (ch10), reinforcement learning (ch11),
CLIP / vision-language models (ch12), tabular foundation models (ch14). They sit under "Maybe in future". Every deck here explains
what it needs of them in one or two frames of its own. "You saw this in ch10" is a mistake in this block.

## Shared vocabulary and colours

- `s_t` state or representation, `a_t` action, `o_t` observation (the picture); **encoder** `s_t = E(o_t)`, **predictor** `P(s_t, a_t)`.
- Same colour for the same role in every figure and table of the block: **blue = real / observed**, **red = predicted / imagined**,
  **orange = action**, **green = goal**. Grey = everything else.
- "World model" always comes with its kind: *watchable* (predicts pictures, L50) or *latent* (predicts representations, L39, L40, L51).

## Threads that run through the block

1. **An average of two right answers is a wrong answer** (L38 two ways around the obstacle, L39 the bouncing ball).
2. **Errors feed themselves** (L38 compounding error, L50 drifting video, L40 and L51 planning horizon).
3. **A score means nothing without its protocol** (L38 Wilson interval, L40 one goal picture or several, L51 the same model at 94%, 53%, 18%).
4. **Demo, company number, or measured benchmark?** Every number on a slide says which of the three it is.
