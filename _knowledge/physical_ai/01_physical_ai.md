# 01 - Physical AI: the facts behind deck L49

Sources read on **30 December 2026** unless a line says otherwise. Labels: **measured** (in a paper or an official statistic), **company** (reported by the
company itself), **estimate** (market research, projections), **ours** (computed by us, script `ml/ch21_physical_ai/py_src/l49_numbers.py`), **second-hand**
(the primary source could not be opened).

This field moves every month. Anything about deployments, prices or versions needs a new check before reuse.

## 1. The idea and the word

| Fact | Source | Label |
|---|---|---|
| "Physical AI enables autonomous machines, such as robots in factories and robotaxis, to perceive, understand, and perform complex actions in the physical world." | [NVIDIA glossary](https://www.nvidia.com/en-us/glossary/generative-physical-ai/) | company definition |
| Landscape of human competence: lowlands "arithmetic", "rote memorization"; foothills "theorem proving", "chess playing"; peaks "locomotion", "hand-eye coordination", "social interaction". "Advancing computer performance is like water slowly flooding the landscape." | Moravec, [When will computer hardware match the human brain?](https://jetpress.org/volume1/moravec.htm), 1998 | read in the article |
| Moravec's paradox itself: *Mind Children*, 1988 | the book was **not** opened (the archive.org copy is lending-only) | paraphrased on the slide, not quoted |
| Deep Blue beat Kasparov in May 1997 | same Moravec article | read |
| GPT-4: 298 of 400 on a simulated Uniform Bar Exam, "top 10%" | [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774), table 1 | company, 2023 |
| The percentile is disputed: overall "below the 69th percentile", about 48th on the essays | Martinez, [Re-evaluating GPT-4's bar exam performance](https://doi.org/10.1007/s10506-024-09396-9), 2024 | abstract only (Crossref) |
| Shirt on a hanger: 75% (easy start), **70%** (messy start), 8,658 demonstrations. Shoelace: 70% easy, **40%** messy, 5,133 demonstrations. 20 trials each | ALOHA Unleashed, [Zhao et al., 2024](https://arxiv.org/abs/2410.13126), table 1 | measured |

## 2. Reaction times

| Fact | Source | Label |
|---|---|---|
| First word of DeepSeek V4.1 Flash from Yerevan: 0.62 s (middle of three questions without a tool), 2.97 s with one weather call (one run), 22 Dec 2026 | `llms/05_voice/results/v12_llm.json` | measured by us |
| Racing drone Swift 40 ms, expert human pilots 220 ms on average | [Kaufmann et al., Nature 2023](https://www.nature.com/articles/s41586-023-06419-4) | measured (the 220 ms is cited there from another study) |

## 3. Simulation and the sim-to-real gap

| Fact | Source | Label |
|---|---|---|
| Block reorientation, successes in a row (max 50), simulation / real hand: hand-chosen randomization 42.5 / **2.7**; automatic, same training time 40.5 / 13.3; automatic, much longer 46.7 / 32.0. 500 trials in simulation, 10 on the robot | OpenAI, [Solving Rubik's Cube with a Robot Hand](https://arxiv.org/abs/1910.07113), 2019, table 3 | measured |
| Rubik's cube, best network, 10 trials: half of the scramble 60%, full **20%** with a sensor cube (Giiker); cameras only 20% and **0%** | same, table 6 | measured |
| The sequence of turns comes from the Kociemba solver, not from the network | same, section 1 and reference 111 | read |
| About 13 thousand years of simulated experience, "several months", 64 V100 GPUs and 920 machines with 32 CPU cores | same, section 6.3 | measured |
| ANYmal: 9 days of simulated time in 4 hours (walking, running), 79 days in 11 hours (getting up); simulator "roughly a thousand times faster than real time"; one PC; 1.5 m/s on the robot, 25% above its old record; 25 microseconds per decision; about 32 kg | [Hwangbo et al., 2019](https://arxiv.org/abs/1901.08652) | measured |
| Swift: 5 of 9, 4 of 7, 6 of 9 races won (15 of 25); 10^8 steps in 50 minutes on one workstation; about 50 s of real flight for the correction; fails when the look of the track changes; not trained to recover from a crash | Kaufmann et al., 2023, Fig. 3 and Methods | measured |
| Detector trained only on simulated images with random textures: 1.5 cm error on real images | [Tobin et al., 2017](https://arxiv.org/abs/1703.06907) | measured |
| ALVINN: camera 30x32 and laser range finder 8x32 to 45 direction units, trained on **simulated** road images | [Pomerleau, 1988](https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html) | read |
| CNN from one front camera to the steering command | [Bojarski et al., 2016](https://arxiv.org/abs/1604.07316) | read |

**Our toy** (`results/l49_toys.json`): a P + D controller tuned by 3,000 random tries in one simulator (friction 4) stops in 0.76 s there and hits the wall on
48 of 200 unseen frictions; tuned over 30 random frictions it needs 1.08 s and hits the wall on 8. Four other seeds: 34 to 53 against 0 to 6.

## 4. Self-driving and safety statistics

| Fact | Source | Label |
|---|---|---|
| 339.1 million rider-only miles through September 2026 (Phoenix 102.1, Bay Area 99.1, Los Angeles 82.5, Austin 26.9, Atlanta 12.0, six others 16.5) | [Waymo safety hub](https://waymo.com/safety/impact/), download file 1 | company |
| In these miles: **3** crashes with a death, **4** with a serious injury or worse, **215** with any injury | same, download files 2 and 3 | company (counts from reports to the regulator) |
| Human benchmark in the same areas: 0.225 serious-injury and 3.995 any-injury crashes per million miles; Waymo's own interval for serious injuries: 85% to 99% fewer | same, file 3 | company |
| "Currently, there is not enough Waymo VMT to detect statistical significance" on fatalities | same, question 2.1.4 | company |
| The three fatal crashes: San Francisco 19 Jan 2025, Tempe 14 Sep 2025, Dallas 7 Aug 2026. In each report another vehicle hit first | NHTSA Standing General Order files ([current](https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/SGO-2021-01_Incident_Reports_ADS.csv), archive 2021-2025), reports 30270-9724, 30270-11713, 30270-16196 | written by Waymo |
| 1.10 deaths per 100 million miles in the US in 2025, 1.19 in 2024 | [NHTSA DOT HS 813 800](https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/813800), April 2026 | official early estimate |
| Passenger vehicles (cars, SUVs, vans, pickups) in fatal crashes, 2024: 42,205; they drive 89% of all miles. With 39,254 deaths at 1.19 per 100 million miles that is 3.30 trillion miles in all, so **1.44 per 100 million miles** (ours) | [NHTSA DOT HS 813 837](https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/813837), October 2026, and 813 800 | official counts, division ours |
| Passenger vehicles in fatal crashes on **surface streets**, 2022, per 100 million miles: US **1.80**, Maricopa County 2.42, San Francisco County 3.95, Los Angeles County 2.35. Miles needed to prove a driver with half the human fatal rate (80% power): 1,451 million | Scanlon et al., 2024, [arXiv 2312.13228](https://arxiv.org/abs/2312.13228), tables 2 and 3 | peer-reviewed, authors work at Waymo |
| Fatal crash involvement is on average 2.3 times higher on surface streets than on freeways, and 7.5 times higher in Memphis than in Boston (2023 data) | Scanlon et al., 2026, [abstract](https://waymo.com/research/high-resolution-urban-fatal-crash-rate-benchmarks/) | abstract only, authors work at Waymo |
| 1.09 per 100 million miles (2013) needs 275 million failure-free miles, 12.5 years with 100 cars at 25 mph; 8.8 billion miles to know the rate within 20% | Kalra and Paddock, [Driving to Safety](https://www.rand.org/pubs/research_reports/RR1478.html), RAND, 2016 | computed there, recomputed by us |
| 68% fewer police-reportable crashes, 81% fewer injury crashes, about 50 million driverless miles, 64 driverless crashes; Phoenix -76%, Los Angeles -71%, San Francisco -35%, Austin +4% (small sample). About half of all crashes and a third of injury crashes go unreported | [IIHS, 23 July 2026](https://www.iihs.org/news/detail/waymos-driverless-cars-crash-less-often-than-people) | measured, independent |
| 15 cities, over 7,000 cars, over 925,000 rides in the week before, more than 7 million miles a week | [Waymo, 22 Dec 2026](https://waymo.com/blog/2026/12/2026-year-in-review/) | company |
| Neither purely modular nor purely end to end; a "separate and rigorous onboard validation layer"; teachers "too big to run on vehicles" | [Waymo, 9 Dec 2025](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving/) | company |
| Sixth-generation sensors: 13 cameras, 4 lidars, 6 radars | [Waymo, Aug 2024](https://waymo.com/blog/2024/08/meet-the-6th-generation-waymo-driver/) | company |
| Waymo World Model on Genie 3, camera and lidar output, "billions of miles in virtual worlds" | [Waymo, 6 Feb 2026](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation) | company |

**Ours:** 3 fatal crashes in 339.1M miles is 0.88 per 100M miles, exact Poisson interval 0.18 to 2.59. Ratio to human drivers: serious injury 0.05 (0.01 to 0.13), any
injury 0.16 (0.14 to 0.18), fatal crashes 0.49 (0.10 to 1.44) against the US surface-street rate of 1.80. Do **not** compare with 1.10: that counts dead people.
Phoenix, San Francisco city and Los Angeles alone: 2 cars in fatal crashes, 7.5 expected, ratio 0.27 (0.03 to 0.97); with one crash more 0.08 to 1.17. The 2022 rates are from a
deadlier year (1.34 deaths per 100M miles, 1.10 in 2025).

**Traps to repeat every time:** dead people, crashes and cars in crashes are different units; national rates include highways and the countryside; robots report every scratch; the
software changes; the company defines and counts.

**Not used on slides:** the Swiss Re study of 10 December 2026 (220.7 million miles, 95.2% fewer bodily-injury claims). It is published through Waymo and counts
insurance claims, not crashes. Good extra material on "who is at fault".

## 5. Humanoids and factories

| Fact | Source | Label |
|---|---|---|
| 5,079,078 industrial robots in operation at the end of 2025, 603,307 installed in 2025 | [IFR, World Robotics 2026, executive summary](https://ifr.org/img/worldrobotics/Executive_Summary_WR_2026_-_Industrial_Robots.pdf) | industry statistic |
| Humanoids 2025: "roughly 18,000" | [IDC blog, 17 Sep 2026](https://www.idc.com/resource-center/blog/physical-ai-scaled-deployment/) | estimate. Omdia's is lower (about 13,000, page returned 403, **not** on a slide) |
| Humanoids, first half of 2026: over 22,000; above 60% entertainment, research and data collection, manufacturing 13%, logistics 5% | [Counterpoint, 20 Aug 2026](https://counterpointresearch.com/en/insights/global-humanoid-robot-shipments-soar-nearly-300-percent-yoy-in-h1-2026) | estimate |
| The same half-year: about 19,100; more than 70% "industrial and commercial applications" | [TechNode, 11 Aug 2026](https://technode.com/2026/08/11/chinese-makers-accounted-for-more-than-97-of-global-humanoid-robot-shipments-in-h1-2026/) | second-hand. The page does not name the firm; web search says Smart Analytics Global |
| Unitree: about 11,200 humanoids in Q1 to Q3 2026; "This whitepaper was sponsored by Unitree Robotics" | [ABI Research, 15 Dec 2026](https://www.abiresearch.com/press/unitree-ships-11200-bipedal-humanoids-in-2026-setting-early-pace-for-the-physical-ai-market) | estimate, paid for by the maker |
| UBTech: 1,079 full-size humanoids sold in 2025, 921 in H1 2026; "annual production target of 10,000 units" | [annual results 2025](https://www1.hkexnews.hk/listedco/listconews/sehk/2026/0331/2026033102607.pdf), [interim results 2026](https://www1.hkexnews.hk/listedco/listconews/sehk/2026/0828/2026082801691.pdf) | company filing |
| Agility's Digit: more than 65,000 hours, "deployed or committed for deployment across nine customer facilities", parts about $125,000 per robot; "Today's humanoid robots must generally remain confined to workcells or other safety barriers that create physical separation from humans." | [S-4/A, 30 Sep 2026](https://www.sec.gov/Archives/edgar/data/2074973/000121390026105334/ea0297114-05.htm) | company filing |
| Tesla: first "production-quality" Optimus robots off the Fremont line; deliveries to other companies at the end of 2027 | [TechCrunch, 21 Oct 2026](https://techcrunch.com/2026/10/21/tesla-stars-optimus-robot-production-in-california-as-profit-falls-43/), [Shacknews call notes](https://www.shacknews.com/article/151101/tesla-tsla-q3-2026-earnings-call-transcript) | second-hand (the letter itself was not opened) |
| Figure at BMW: 1,250+ hours, 90,000+ parts, 30,000+ cars, cycle 84 s, target above 99% per shift, target zero interventions; no result given for the two targets | [Figure, 19 Nov 2025](https://www.figure.ai/news/production-at-bmw) | company |
| 1X NEO: owners can "schedule a 1X Expert to guide it through unknown tasks" | [1X](https://www.1x.tech/discover/neo-home-robot) | company |

## 6. The computer on board

| Fact | Source | Label |
|---|---|---|
| Jetson T5000: 128 GB, 273 GB/s, 40 to 130 W, 100 x 87 mm. T4000: 64 GB, 273 GB/s, 40 to 70 W | [NVIDIA Jetson Thor](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/) | company spec |
| Jetson T3000: 32 GB, 273 GB/s, "roughly half the size and power of the T5000", "similar inference performance" | [NVIDIA blog, 15 July 2026](https://blogs.nvidia.com/blog/jetson-thor-robotics-edge-ai-agent/) | company |
| H100: 80 GB, 3.35 TB/s, up to 700 W | [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) | company spec |
| Figure 03 battery: 2.3 kWh, 5 hours at peak performance | [Figure](https://www.figure.ai/news/f-03-battery-development) | company |

**Ours:** 7 billion weights in 16 bits are 14 GB, so at most 273 / 14 = 19.5 tokens per second and, with 7 tokens per decision, 2.8 decisions per second
(5.6 in 8 bits, 11.1 in 4 bits). An upper limit: image input and everything else come on top.

## 7. Free tools

| Tool | State on 30 Dec 2026 | Source |
|---|---|---|
| MuJoCo (Google DeepMind) | 4.2.0 of 16 Dec 2026, Apache 2.0 | [GitHub](https://github.com/google-deepmind/mujoco) |
| LeRobot (Hugging Face) | 0.7.1 of 10 Dec 2026, Apache 2.0, Python 3.12 | [GitHub](https://github.com/huggingface/lerobot) |
| SO-101 arm (TheRobotStudio) | last change 20 Nov 2026; parts $121.94 for one arm, $229.88 for leader and follower, without printing and shipping | [GitHub](https://github.com/TheRobotStudio/SO-ARM100) |
