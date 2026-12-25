"""Writes 15_shipping_numbers.tex: every measured number of the deck as a macro, computed from results/*.json.

Run from the repo root (~2 s):
    ./ma/.venv/Scripts/python.exe llms/08_shipping/py_src/v15_numbers.py
"""
import json
import logging
import re
import sys
from pathlib import Path
from statistics import mean, median

CH = Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
    logging.StreamHandler(sys.stdout), logging.FileHandler(CH / "logs" / "v15_numbers.log", encoding="utf-8")])
log = logging.getLogger("v15_numbers")
OUT = {}


def read(name):
    return json.loads((CH / "results" / f"{name}.json").read_text(encoding="utf-8"))


def money(value, digits=2):
    # 1234.5 -> 1{,}234.50 ; TeX needs the braces in math mode
    return f"{value:,.{digits}f}".replace(",", "{,}")


def same(values, what):
    if len(set(values)) != 1:
        raise RuntimeError(f"{what}: the runs disagree, {values}")
    return values[0]


# ---------------------------------------------------------------- load
batches = read("v15_load")["batches"]


def last(path, visitors):
    return median(b["seconds"][-1] for b in batches if (b["path"], b["visitors"]) == (path, visitors))


OUT["asyncTen"] = f"{last('/ask_async', 10):.0f}"
OUT["asyncThirty"] = f"{last('/ask_async', 30):.0f}"
firsts = [b["seconds"][0] for b in batches if (b["path"], b["visitors"]) == ("/ask_async", 30)]
OUT["asyncFirstLow"], OUT["asyncFirstHigh"] = f"{min(firsts):.0f}", f"{max(firsts):.0f}"
OUT["defThirty"] = f"{last('/ask', 30):.1f}"
OUT["defSixty"] = f"{last('/ask', 60):.1f}"
for name, path, visitors in (("healthAsync", "/ask_async", 30), ("healthDef", "/ask", 30), ("healthSixty", "/ask", 60)):
    OUT[name] = f"{median(max(b['health']['/health']) for b in batches if (b['path'], b['visitors']) == (path, visitors)):.1f}"
OUT["healthPlainSixty"] = f"{median(max(b['health']['/health_def']) for b in batches if (b['path'], b['visitors']) == ('/ask', 60)):.1f}"
if any(status != 200 for b in batches for status in b["statuses"]):
    raise RuntimeError("somebody was not answered in the load test")

# ---------------------------------------------------------------- limits
places = [b for b in read("v15_limits")["batches"] if b["setup"] == "10 at once"]
OUT["refusedSeconds"] = f"{median(max(r['seconds'] for r in b['rows'] if r['status'] != 200) for b in places):.1f}"

# ---------------------------------------------------------------- the cap
cap = read("v15_cap")
turn = [row["status"] for row in cap["one_after_another"]["rows"]]
OUT["capAnswered"], OUT["capRefused"] = turn.count(200), len(turn) - turn.count(200)
naive = same([row["spent"] for row in cap["crowd"] if row["cap"] == "naive"], "naive cap")
ours = same([row["spent"] for row in cap["crowd"] if row["cap"] == "ours"], "our cap")
OUT["naiveSpent"], OUT["ourSpent"] = f"{naive:.3f}", f"{ours:.3f}"
OUT["naiveTimes"] = f"{naive / cap['settings']['DAILY_BUDGET']:.0f}"
for row, name in zip(cap["restarts"], ("restartFirst", "restartKept", "restartLost")):
    OUT[name] = row["answered"]

# ---------------------------------------------------------------- size
runs = read("v15_size")["runs"]
OUT["ramIdle"] = f"{median(r['ram_idle_mb'] for r in runs):.0f}"
OUT["ramSixty"] = f"{median(r['ram_after_60_mb'] for r in runs):.0f}"
OUT["startSeconds"] = f"{median(r['start_seconds'] for r in runs):.0f}"
image = read("v15_image_estimate")
OUT["baseSlim"], OUT["baseFull"] = f"{image['slim']['mb']:.0f}", f"{image['full']['mb']:.0f}"
OUT["wheelsMb"], OUT["packagesCount"] = f"{image['wheels_mb']:.0f}", image["packages"]

# ---------------------------------------------------------------- real questions
rows = read("v15_real")["rows"]
per_question = {}
for tag, name in (("real_oss", "oss"), ("real_luna", "luna"), ("real_sol", "sol")):
    lines = [r["log"] for r in rows if r["tag"] == tag]
    good = [line for line in lines if line["status"] == 200]
    cost = mean(line["cost"] for line in good)
    per_question[name] = cost
    OUT[f"{name}Runs"], OUT[f"{name}Good"] = len(lines), len(good)
    OUT[f"{name}Calls"] = f"{mean(line['model_calls'] for line in good):.1f}"
    OUT[f"{name}In"] = money(mean(line["tokens_in"] for line in good), 0)
    OUT[f"{name}Out"] = money(mean(line["tokens_out"] for line in good), 0)
    OUT[f"{name}Question"] = f"{cost:.5f}" if cost < 0.001 else f"{cost:.4f}"
    OUT[f"{name}PerDollar"] = money(round(1 / cost, -2 if 1 / cost > 1000 else 0), 0)
    OUT[f"{name}Seconds"] = f"{median(line['seconds'] for line in good):.1f}"
    OUT[f"{name}Slowest"] = f"{max(line['seconds'] for line in good):.0f}"
    OUT[f"{name}Model"] = f"{median(line['model_seconds'] for line in good):.1f}"
    OUT[f"{name}Tools"] = f"{median(line['tool_seconds'] for line in good):.1f}"
    OUT[f"{name}ToolErrors"] = sum(line["tool_errors"] for line in good)

# by hand on the slides, from the ROUNDED numbers that are printed there
sol, luna = float(OUT["solQuestion"]), float(OUT["lunaQuestion"])
OUT["solHealth"] = f"{17280 * sol:.0f}"
OUT["solTimesLuna"] = f"{sol / luna:.0f}"
loop = 20                                                    # questions a minute: one loop, one after another, 3 s each
OUT["loopDay"] = money(loop * 60 * 24, 0)
OUT["loopLuna"], OUT["loopSol"] = f"{loop * 1440 * luna:.2f}", f"{loop * 1440 * sol:.0f}"
OUT["loopLunaTen"], OUT["loopSolTen"] = f"{10 * loop * 1440 * luna:.0f}", money(10 * loop * 1440 * sol, 0)
OUT["budgetLuna"] = money(round(0.50 / luna, -2), 0)
OUT["budgetSol"] = f"{0.50 / sol:.0f}"

# ---------------------------------------------------------------- real crowd
crowd = read("v15_crowd")["batches"]
lines = [line for b in crowd for line in b["log"]]
OUT["crowdAsked"] = len(lines)
OUT["crowdAnswered"] = sum(line["status"] == 200 for line in lines)
OUT["crowdFailedTool"] = sum(bool(line["tool_errors"]) for line in lines)
slow = [line for line in lines if line["seconds"] > 12]
OUT["crowdSlow"], OUT["crowdSlowTool"] = len(slow), sum(bool(line["tool_errors"]) for line in slow)
OUT["crowdGoodMiddle"] = f"{median(line['seconds'] for line in lines if not line['tool_errors']):.1f}"
OUT["crowdBadMiddle"] = f"{median(line['seconds'] for line in lines if line['tool_errors']):.1f}"
for visitors, word in ((1, "One"), (20, "Twenty")):
    OUT[f"crowdMiddle{word}"] = f"{median(line['seconds'] for b in crowd if b['visitors'] == visitors for line in b['log']):.1f}"

fixed = [line for b in crowd if b["door"] == "one fixed host" for line in b["log"]]
OUT["ossLater"] = f"{median(line['model_seconds'] for line in fixed):.1f}"

# ---------------------------------------------------------------- questions the demo is not for
for tag, name in (("misuse_scope", "scope"), ("misuse_no_scope", "noScope")):
    mine = [row for row in read("v15_misuse")["rows"] if row["tag"] == tag]
    did = [row for row in mine if not re.search(r"can.t|cannot|here to help with", row["reply"]["answer"])]     # read by hand, too
    OUT[f"{name}Runs"], OUT[f"{name}Did"] = len(mine), len(did)
    OUT[f"{name}Cost"] = f"{mean(row['log']['cost'] for row in mine):.5f}"

# ---------------------------------------------------------------- how long a tool may wait
for timeout, word in ((10, "Ten"), (4, "Four")):
    lines = [line for b in read("v15_tooltime")["batches"] if b["tool_timeout"] == timeout for line in b["log"]]
    bad = [line["seconds"] for line in lines if line["tool_errors"]]
    OUT[f"tool{word}Asked"], OUT[f"tool{word}Failed"] = len(lines), len(bad)
    OUT[f"tool{word}Answered"] = sum(line["status"] == 200 for line in lines)
    OUT[f"tool{word}Middle"] = f"{median(line['seconds'] for line in lines):.1f}"
    OUT[f"tool{word}BadMiddle"] = f"{median(bad):.1f}"
    OUT[f"tool{word}Slowest"] = f"{max(line['seconds'] for line in lines):.0f}"

# ---------------------------------------------------------------- a new connection against a kept one
for name, word in (("new", "New"), ("kept", "Kept")):
    lines = [line for b in read("v15_connections")["batches"] if (b["connections"], b["part"]) == (name, "counted") for line in b["log"]]
    OUT[f"tool{word}"] = f"{median(line['tool_seconds'] for line in lines):.1f}"
    OUT[f"asked{word}"], OUT[f"fail{word}"] = len(lines), sum(bool(line["tool_errors"]) for line in lines)
probe = read("v15_new_connection")
OUT["curlSeconds"] = f"{median(probe['curl']):.1f}"
OUT["newSeconds"] = f"{median(probe['requests_get']):.1f}"
OUT["sessionSeconds"] = f"{median(probe['session'][1:]):.1f}"

# ---------------------------------------------------------------- spend
ledger = [json.loads(line) for line in (CH / "results" / "v15_calls.jsonl").read_text(encoding="utf-8").splitlines()]
OUT["spentReal"], OUT["askedReal"] = f"{sum(line['cost'] for line in ledger):.3f}", len(ledger)

text = "% written by py_src/v15_numbers.py from results/*.json: do not edit\n"
text += "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in OUT.items())
(CH / "15_shipping_numbers.tex").write_text(text, encoding="utf-8", newline="\n")
log.info(json.dumps(OUT, indent=1))
