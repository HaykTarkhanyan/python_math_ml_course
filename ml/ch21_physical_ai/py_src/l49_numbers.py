"""L49: every number a slide computes by hand, recomputed and compared with what the slide prints. Stops at the first difference.

Writes results/l49_numbers.json (the crash-rate intervals), which l49_figs.py reads.
Run from the repo root:  ./ma/.venv/Scripts/python.exe ml/ch21_physical_ai/py_src/l49_numbers.py      (after l49_toys.py)
Runtime: about 1 s (measured 2026-12-30).
"""
import json
import math

from scipy.stats import chi2

from l49_common import RESULTS, ROOT, check, load_json, setup_logging

log = setup_logging("l49_numbers")


def poisson_ci(k, conf=0.95):
    """Exact interval for the mean of a Poisson count k."""
    a = 1 - conf
    return (chi2.ppf(a / 2, 2 * k) / 2 if k else 0.0), chi2.ppf(1 - a / 2, 2 * k + 2) / 2


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


# ---------------------------------------------------------------- section 1: metres while the model thinks
v = 50 / 3.6
check("50 km/h in m/s", round(v, 1), 13.9)
runs = json.loads((ROOT / "llms/05_voice/results/v12_llm.json").read_text(encoding="utf-8"))["runs"]
flash = [r for r in runs if r["model"].startswith("deepseek/")]
no_tool = sorted(r["first_word"] for r in flash if not r["tools"])
one_tool = [r["first_word"] for r in flash if len(r["tools"]) == 1]
check("questions without a tool", len(no_tool), 3)
check("questions with one tool", len(one_tool), 1)
llm, llm_tool = no_tool[1], one_tool[0]
check("first word, middle of three", round(llm, 2), 0.62)
check("first word with one weather call", round(llm_tool, 2), 2.97)
metres = {"drone": 0.040 * v, "tenth": 0.1 * v, "pilot": 0.220 * v, "llm": llm * v, "tool": llm_tool * v}
for k, want in {"drone": 0.6, "tenth": 1.4, "pilot": 3.1, "llm": 8.6, "tool": 41.2}.items():
    check(f"metres {k}", round(metres[k], 1), want)
check("braking distance at 8 m/s2", round(v * v / 16, 1), 12.1)

fleet_km = 7e6 * 1.609344                                    # 7 million miles a week (Waymo, 22 December 2026)
check("fleet km a week, millions", round(fleet_km / 1e6, 1), 11.3)
for per_km, days, years, week in ((1e3, 5, None, 11265), (1e6, 5000, 13.7, 11), (1e8, 500000, 1369, 0.11)):
    check("days for one car", per_km / 200, days)
    if years:
        check("years for one car", round(per_km / 200 / 365.25, 1 if years < 100 else 0), years)
    check("per week for the fleet", round(fleet_km / per_km, 2 if week < 1 else 0), week)
check("weeks between two, rarest row", round(1e8 / fleet_km), 9)

# ---------------------------------------------------------------- section 2: control by hand
x, seen = 0.0, [0.0]
for _ in range(4):
    x += 0.5 * (10 - x)
    seen.append(x)
check("P controller", seen, [0.0, 5.0, 7.5, 8.75, 9.375])
x, seen = 0.0, [0.0]
for _ in range(5):
    x += 0.5 * (10 - x) - 1
    seen.append(x)
check("P on a slope", seen, [0.0, 4.0, 6.0, 7.0, 7.5, 7.75])
check("where P stops on the slope", 0.5 * (10 - 8) - 1, 0.0)
check("integral term cancels the slope", round(0.1 * 5 * 2, 9), 1.0)
x_open, x_closed = 0.0, 0.0
for _ in range(10):
    x_open += 0.9 * 1.0
    x_closed += 0.9 * 0.5 * (10 - x_closed)
check("open loop ends", round(x_open, 2), 9.0)
check("closed loop ends", round(x_closed, 2), 9.97)
toys = load_json("l49_toys.json")
x = v_ = 0.0                                                # the cart of "From steps to forces": 1 kg, force 4 x error, 0.25 s steps
rows_ = []
for _ in range(4):
    force = 4 * (1 - x)
    v_new = v_ + force * 0.25
    rows_.append((round(x, 2), round(1 - x, 2), round(force, 2), round(v_new, 2)))
    v_, x = v_new, x + v_new * 0.25
check("cart by hand", rows_, [(0.0, 1.0, 4.0, 1.0), (0.25, 0.75, 3.0, 1.75), (0.69, 0.31, 1.25, 2.06), (1.2, -0.2, -0.81, 1.86)])
check("P pushes, D brakes", (round(4 * 0.2, 1), round(3 * 0.8, 1)), (0.8, 2.4))
check("PD offset = push / kp", 2.0 / 4.0, 0.5)
check("PD ends", toys["pid"]["PD"]["end"], 0.5)
check("PID ends", toys["pid"]["PID"]["end"], 1.0)
check("P swings up to", toys["pid"]["P"]["max"], 1.0)

# ---------------------------------------------------------------- section 3: the dream
g = 9.8
v0 = math.sqrt(2 * 0.20 * g * 2.0)
check("launch speed", round(v0, 9), 2.8)
check("puck, friction 0.25", round(v0 ** 2 / (2 * 0.25 * g), 9), 1.6)
check("puck, friction 0.16", round(v0 ** 2 / (2 * 0.16 * g), 9), 2.5)
check("robot dog, walking", 9 * 24 / 4, 54.0)
check("robot dog, getting up", round(79 * 24 / 11), 172)
check("Rubik years per year of six months", 13000 / 0.5, 26000.0)
check("block reorientation, kept", round(100 * 2.7 / 42.5), 6)
check("block, real hand, XXL over hand-chosen", round(32.0 / 2.7), 12)
check("block reorientation, XXL kept", round(100 * 32.0 / 46.7), 69)
lo, hi = wilson(2, 10)
check("Wilson 2 of 10", (round(100 * lo), round(100 * hi)), (6, 51))
check("Swift wins", (5 + 4 + 6, 9 + 7 + 9), (15, 25))
d = toys["dream"]
check("toy, one simulator", (d["one"]["real_crashes"], d["one"]["sim_time_at_exact"]), (48, 0.76))
check("toy, thirty simulators", (d["many"]["real_crashes"], d["many"]["sim_time_at_exact"]), (8, 1.08))
check("toy, shares", (100 * 48 / 200, 100 * 8 / 200), (24.0, 4.0))
others = toys["dream_other_seeds"]
check("other seeds, one simulator", (min(o["one"] for o in others), max(o["one"] for o in others)), (34, 53))
check("other seeds, thirty", (min(o["many"] for o in others), max(o["many"] for o in others)), (0, 6))
check("toy, extra time", round(1.08 - 0.76, 2), 0.32)
check("toy, crash limits", (d["one"]["crash_below"], d["many"]["crash_below"]), (2.2, 1.1))

# ---------------------------------------------------------------- section 4: is the driver safe?
MILES = 339.098                                              # million rider-only miles, Waymo CSV1, through September 2026
check("chance that a human gets through 100M miles", round(100 * math.exp(-1.10)), 33)
check("ln 20", round(math.log(20), 2), 3.00)
check("rule of three, RAND rate", round(3 / 1.09e-8 / 1e6), 275)
check("RAND, exact", round(-math.log(0.05) / 1.09e-8 / 1e6), 275)
check("100 cars, one year, M miles", round(100 * 25 * 24 * 365 / 1e6, 1), 21.9)
check("years for 100 cars", round(275 / 21.9, 1), 12.6)
check("bound after 100M miles", 3 / 1.0, 3.0)
rows = {}
for name, k, human in (("fatal", 3, 0.0180), ("serious", 4, 0.2253389), ("injury", 215, 3.995243)):
    lo, hi = poisson_ci(k)
    rows[name] = {"k": k, "rate": k / MILES, "lo": lo / MILES, "hi": hi / MILES, "human": human,
                  "ratio": k / MILES / human, "r_lo": lo / MILES / human, "r_hi": hi / MILES / human}
check("Poisson interval for 3", tuple(round(z, 2) for z in poisson_ci(3)), (0.62, 8.77))
f = rows["fatal"]
check("fatal per 100M", tuple(round(100 * f[z], 2) for z in ("rate", "lo", "hi")), (0.88, 0.18, 2.59))
check("fatal ratio, US without highways", tuple(round(f[z], 2) for z in ("ratio", "r_lo", "r_hi")), (0.49, 0.1, 1.44))
check("upper end over lower end", round(f["hi"] / f["lo"]), 14)
check("human cars in fatal crashes, 1.80", round(MILES / 100 * 1.80), 6)
vmt = 39254 / 1.19e-8                                       # all US miles of 2024, from deaths and rate (NHTSA)
check("miles of cars, trillions", round(0.89 * vmt / 1e12, 2), 2.94)
check("cars in fatal crashes per 100M miles", (round(42205 / (0.89 * vmt) * 1e8, 2), round(42205 / 29400, 2)), (1.44, 1.44))
for area, cars, miles, want in (("US", 38507, 2140140, 1.80), ("Phoenix", 602, 24865, 2.42), ("Los Angeles", 702, 29952, 2.34)):
    check(f"Scanlon 2024, {area}", round(100 * cars / miles, 2), want, 0.011)          # the paper prints 18.0, 24.2, 23.5 per billion
check("Scanlon 2024, San Francisco", round(100 * 34 / 862, 2), 3.95, 0.011)
parts = [102.126 * 0.0242, 77.673 * 0.0395, 82.461 * 0.0235]
check("expected, three cities", ([round(q, 1) for q in parts], round(sum(parts), 1)), ([2.5, 3.1, 1.9], 7.5))
check("ratio, three cities", round(2 / sum(parts), 2), 0.27)
check("interval with 2", tuple(round(z / sum(parts), 2) for z in poisson_ci(2)), (0.03, 0.97))
check("interval with 3", tuple(round(z / sum(parts), 2) for z in poisson_ci(3)), (0.08, 1.17))
check("less deadly since 2022, %", round(100 * (1 - 1.10 / 1.34)), 18)
s = rows["serious"]
check("serious per M", tuple(round(s[z], 3) for z in ("rate", "lo", "hi")), (0.012, 0.003, 0.030))
check("serious ratio", tuple(round(s[z], 3) for z in ("ratio", "r_lo", "r_hi")), (0.052, 0.014, 0.134))
i = rows["injury"]
check("injury ratio", tuple(round(i[z], 2) for z in ("ratio", "r_lo", "r_hi")), (0.16, 0.14, 0.18))
check("serious, fewer", round(100 * (1 - s["ratio"])), 95)
check("injury, fewer", round(100 * (1 - i["ratio"])), 84)
lo, hi = poisson_ci(64)
rows["iihs"] = {"k": 64, "ratio": 0.32, "r_lo": 0.32 * lo / 64, "r_hi": 0.32 * hi / 64}
check("IIHS ratio interval", (round(rows["iihs"]["r_lo"], 2), round(rows["iihs"]["r_hi"], 2)), (0.25, 0.41))
check("IIHS crashes per million miles", round(64 / 50, 2), 1.28)
rows["miles"] = MILES
check("million km", round(MILES * 1.609344), 546)
check("human injury crashes", round(MILES * 3.995243), 1355)
check("human serious crashes", round(MILES * 0.2253389), 76)

# ---------------------------------------------------------------- section 5: humanoids
check("industrial robots per humanoid, 2025", round(603307 / 18000), 34)
check("the two firms differ by", round(100 * (22000 / 19100 - 1)), 15)
check("parts per hour", 90000 / 1250, 72.0)
check("seconds per part", 3600 / 72, 50.0)
check("cars", 90000 / 3, 30000.0)
check("hours needed at 84 s", 30000 * 84 / 3600, 700.0)
check("share of the hours", 100 * 700 / 1250, 56.0)
check("cycles in a 10-hour shift", int(10 * 3600 / 84), 428)
check("failures per shift at 99%", round(428 * 0.01, 1), 4.3)
check("UBTech share of its target", round(100 * 921 / 10000, 1), 9.2)
check("one good take in ten at 30%", round(100 * (1 - 0.7 ** 10)), 97)
check("one good take in ten at 10%", round(100 * (1 - 0.9 ** 10)), 65)
check("Waymo hours, millions", round(MILES / 25, 1), 13.6)
check("Waymo hours over Digit hours", round(MILES * 1e6 / 25 / 65000, -1), 210.0)
check("shirts", (0.70 * 20, 0.40 * 20), (14.0, 8.0))

# ---------------------------------------------------------------- section 6: the brain on board
BW = 273
for bits, gb, tok, dec in ((16, 14.0, 19.5, 2.8), (8, 7.0, 39.0, 5.6), (4, 3.5, 78.0, 11.1)):
    check("7B size", 7 * bits / 8, gb)
    check("tokens per second", round(BW / gb, 1), tok)
    check("decisions per second", round(BW / gb / 7, 1), dec)
check("metres between two decisions, 16 bits", round(v / (BW / 14 / 7), 1), 5.0)
check("metres between two decisions, 4 bits", round(v / (BW / 3.5 / 7), 1), 1.2)
check("computer energy over 5 hours", 130 * 5, 650)
check("share of a 2.3 kWh battery", round(100 * 650 / 2300), 28)
check("H100, 7B in 16 bits", round(3350 / 14), 239)
check("H100 over Jetson, bandwidth", round(3350 / 273), 12)

# ---------------------------------------------------------------- section 7: the arm
check("one arm, parts", round(6 * 13.89 + 10.6 + 7 + 10 + 5 + 6, 2), 121.94)
check("two arms, parts", round(12 * 13.89 + 2 * 10.6 + 7 + 2 * 10 + 9 + 6, 2), 229.88)

(RESULTS / "l49_numbers.json").write_text(json.dumps({"rows": rows, "metres": metres, "llm": llm, "tool": llm_tool}, indent=1),
                                          encoding="utf-8")
log.info("all numbers agree with the slides")
