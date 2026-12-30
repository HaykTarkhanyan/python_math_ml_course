# World models you can watch: facts behind deck L50

All sources opened and read on **30 December 2026**. Label of every number: **measured** (in a paper), **company** (reported by the maker, no outside
test found), **toy** (made up or measured on a tiny example of ours), **ours** (computed by us from their numbers).

Deck: `ml/ch21_physical_ai/L50_world_models.tex`. Toy results: `ml/ch21_physical_ai/results/l50_toys.json`.

## Ha and Schmidhuber, World Models (2018)

Source: https://arxiv.org/abs/1803.10122 (v4, 9 May 2018)

| Fact | Value | Label |
|---|---|---|
| CarRacing weights: V (autoencoder), M (RNN), C (controller) | 4,348,547 / 422,368 / 867 | measured |
| 867 = (32 code + 256 memory) x 3 actions + 3 | matches | ours |
| CarRacing score, V only / V and M / best earlier | 632 ± 251 / 906 ± 21 / 838 ± 11 (solved: 900) | measured, 100 tracks |
| CarRacing controller was trained | in the real game, M only gives features | paper, section 3.2 |
| Take Cover, trained only in the dream, temperature 0.10 | dream 2086 ± 140, real 193 ± 58 | measured, Table 2 |
| same, 1.00 / 1.15 / 1.30 | dream 1145 / 918 / 732, real 868 / 1092 / 753 | measured |
| random player / solved | 210 ± 108 / 750 | measured |

**Two different failures, easy to mix up.** At temperature 0.1 the monsters "fail to shoot fireballs, no matter what the agent does, due to mode
collapse": the dream is empty, nothing is learned. The *cheating* controller (moves so that monsters never fire, or extinguishes fireballs "as if it has
superpowers in the environment") is a separate observation from their first experiments (section 4.5). The deck keeps them on separate slides.

## The Dreamer line

- **DreamerV3** (Hafner et al., 2023; v2 of 17 April 2024), https://arxiv.org/abs/2301.04104. Measured: first to collect diamonds in Minecraft from scratch, no human
  data; all agents (10 seeds) find at least one during 100M environment steps; at the budget 0.4% of episodes contain one; imagination horizon 16 steps; 1 GPU,
  9 days. "About 100 days of in-game time" is their figure (100M steps at 20 per second is 58 days, ours). Controls simplified: abstract crafting,
  block breaking without holding the key.
- **Dreamer 4** (Hafner, Yan, Lillicrap, 2025), https://arxiv.org/abs/2509.24527. Measured: 1000 one-hour episodes; diamond 0.7%, iron pickaxe 29.0% (copying from the same
  world model: 0.0% and 16.9%; copying from Gemma 3: 0.0% and 11.2%). 2B weights, 21 pictures per second on one H100, 9.6 s of context, code of a 360 x 640
  picture: 512 x 16 = 8,192 numbers.
  **Not "from video alone"**: the 2,541 hours include keyboard and mouse actions, and game events supply the rewards; a fixed prompt sequence leads to the diamond.
  With actions for only 100 hours: 85% (PSNR) and 100% (SSIM) of the gain between no actions and all actions (Figure 7).
- 7 of 1000: 95% Wilson interval 0.3% to 1.4% (ours).

## GR00T 2 and DreamDojo (NVIDIA, November 2026), all **company**

Sources: https://research.nvidia.com/labs/gear/gr00t-2/ and https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf

| Fact | Value | Where |
|---|---|---|
| Practice (reinforcement learning) inside the learned world model DreamDojo, tested on the real robot, 60 trials per policy and task | 43.3 to 81.7, 51.7 to 73.3, 63.3 to 76.7, 11.7 to 55.0%; mean 42.5 to 71.7% | F.5 |
| the same as counts | 102 of 240 to 172 of 240 | ours |
| RoboLab simulator, 5,000 episodes per policy | 51.32 to 70.88% | F.5 |
| what the dream needed first | a few hundred rollouts of the first policy per task | 4.5.3 |
| finer rewards | "can be exploited by the policy" | 4.5.3 |
| 50 tasks unseen on this robot | 40% zero-shot, 95% after five episodes; tasks chosen among those learned with five episodes, so "high partly by construction" | 3.1 |
| four versions (0, 1, 10, 100% of the human video): success in own films | 30, 33, 38, 51% (2,160 films per version, graded by a vision-language model) | C.1.5 |
| the same four on the real robot | 18, 27, 28, 41% (216 runs per version, graded by an operator) | C.1.5 |
| size, history | 2B, built on Cosmos-Predict2.5-2B; sees 0.8 s of past | 2 |
| Lightning on the robot's own computer | 124 ms per 1.6 s chunk | project page |

**Is GR00T 2 "based on DreamZero"?** NVIDIA says so twice: "GR00T 2 - previewed at GTC 2026, based on DreamZero world-action-model research"
(https://developer.nvidia.com/isaac/gr00t/llm-info.md, page dated August 2026) and "a next-generation robot foundation model based on DreamZero research"
(https://www.nvidia.com/en-us/glossary/world-action-model/). The whitepaper itself does not say it: there DreamZero appears only as a compared policy, and the
backbone is Cosmos-Predict2.5-2B, not Wan 2.1. The glossary's "more than twice as often as leading vision-language action models" is a company claim.

## Genie (Google DeepMind)

- **Genie 1** (Bruce et al., February 2024), https://arxiv.org/abs/2402.15391. Measured: 6.8M clips of 16 s (30k hours) of 2D platform games, 160 x 90 at 10 per
  second, 8 latent actions, 10.7B weights, 16 pictures of memory, about 1 picture per second. CoinRun: matches the oracle with as few as 200 labelled expert samples.
  **Why a code means the same in another picture.** The authors claim: a code "should encode the most meaningful changes between the past and the future"
  (the decoder sees only the history and the code), and "the meaning of each action remained consistent across different inputs". The counting argument
  (30,000 hours at 10 per second = 1.08 billion pairs, 135 million per code) and "what the past predicts needs no code" are ours.
  **Where it breaks:** Nikulin et al., 2025, https://arxiv.org/abs/2502.00379 (v5, read 31 December 2026), measured on LAPO (latent action policies, not Genie): with moving background
  videos, camera shaking and colour changes the latent actions get poor; true labels for 2.5% of the data during training improve the result 4.2 times on
  average. Their argument for the clean case is the same as ours: the codes recover the true actions "as they are most predictive of the dynamics".
- **Genie 2** (4 December 2024), https://deepmind.google/blog/genie-2-a-large-scale-foundation-world-model/. Company: "up to a minute"; samples from an undistilled model,
  a distilled one runs in real time at lower quality.
- **Genie 3** (5 August 2025), https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/. Company: 24 per second, 720p, consistent for "a few minutes", visual
  memory "as far back as one minute ago".
- **Genie 4** (27 October 2026), https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/ and https://deepmind.google/models/genie/. Company: sound and
  speech, steering by sentences while it runs, Gemini 3.8 Flash watches and plans. Model page: "currently supports around a minute of continuous interaction",
  i.e. less than Genie 3's "few minutes". No resolution, frame rate or memory length published. Press reports of "about two minutes" were not used.

## Cosmos 3 and the Waymo World Model, **company**

- **Cosmos 3** (press release of 31 May 2026: https://nvidianews.nvidia.com/news/nvidia-launches-cosmos-3-the-open-frontier-foundation-model-for-physical-ai;
  article of 1 June 2026: https://huggingface.co/blog/nvidia/cosmos-3-for-physical-ai): Nano 16B, Super 64B; the five
  input and output combinations of the slide are their table.
- **Waymo World Model** (6 February 2026), https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation: built on Genie 3, camera and lidar, three
  kinds of control, "nearly 200 million fully autonomous miles". No accuracy numbers.

## World-action models

**DreamZero** (Ye et al., NVIDIA, February 2026), https://arxiv.org/abs/2602.15922, measured by the authors:

| Fact | Value |
|---|---|
| backbone, data | Wan2.1-I2V-14B; about 500 hours in 22 environments (AgiBot), DROID for the Franka arm |
| chunk | 48 steps at 30 per second = 1.6 s; memory 33 pictures = 6.6 s |
| speed | 5.7 s to 0.15 s (38x), about 7 per second on 2 GB200 |
| AgiBot, trained tasks: progress | 62.2% against 27.4% (pi-0.5) and 8.4% (GR00T N1.6), 80 runs per model |
| AgiBot, unseen tasks: progress | 39.5% against 16.3% and 5.0%, 80 runs per model |
| Franka, unseen verbs: finished | 22.5%, 12.5%, 7.5% of 40 runs = 9, 5, 3 runs (counts: ours); Fisher 9 against 5: p = 0.38 (ours) |
| Franka, unseen verbs: progress | 49% against 31% and 33% |
| size | 5B 21% ± 4.2, 14B 50% ± 6.3 progress on easy tasks |
| failures | "Most DreamZero failures stem from video generation errors rather than action prediction" |

"Over 2x" is about task progress on the AgiBot, not about finished tasks on the Franka.

**pi-0.7** (Physical Intelligence, v2 of 24 April 2026), https://arxiv.org/abs/2604.15483: subgoal pictures from a "lightweight world model" initialised from BAGEL (14B), at the latest
every 4 s, 1.25 s on 4 H100; "critical for success" on Reverse Fridge to Microwave. No action goes into that model.

## IntPhys 2 (Bordes et al., Meta, June 2025)

Source: https://arxiv.org/abs/2506.09849, Table 2, main set, 253 scenes, 1,012 videos, measured: people 96.44%, V-JEPA 2 57.51, Gemini 2.5 Flash 55.63,
VideoMAEv2 / V-JEPA / GPT-4o 53.75, Gemini 1.5 Pro and Qwen-VL 2.5 52.27, Cosmos-4B 49.41. Held-out set: people 92.44, best model 56.40. Models get their best of about a dozen settings. A coin
on 1,012 videos: 50 ± 3.1 points (ours). It asks models to judge films, not to draw them. No 2026 model in the table.

## LeWorldModel (Maes et al., 2026)

Source: https://arxiv.org/abs/2603.19312. One vector of 192 numbers per 224 x 224 picture (150,528 numbers): 784 times fewer (ours).

## Our toys (seed 509)

- **luck**: 20 actions, all 50%; the best of a log with n tries promises 100, 98, 79, 67, 59, 55% for n = 1, 3, 10, 30, 100, 300.
- **denoise** (notation of L38: t is the share of the picture): exact best denoiser for 40 possible futures; 8 steps give one sharp future (471 of 1000 left), one step gives the average.
- **buttons**: k-means on frame differences finds 5 hidden keys, 96.7% agreement; named with 5, 10, 20, 50 labels: 63, 84, 94, 97%.
- **ball**: one step ahead 0.1% of the box; fed with itself 1.0, 2.6, 18, 44% after 10, 20, 40, 100 steps; with a real state every 10 steps about 1%; energy off by 52% after
  100 steps although each dreamed step is within 0.18% of legal physics. The first version of the "real" world did not keep the energy exactly at a bounce; it was fixed and
  the experiment rerun before any number went on a slide.
- **squeeze**: 256-number pictures to 2 numbers and back: PCA explains 43% of the variance, a small autoencoder 99%.
