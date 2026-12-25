"""Video 14: how many job postings name Azure, AWS and GCP, by posting AND by company.

Reads the repository's own snapshot (_knowledge/ml_job_market/results/skills_2026-10-28.json, no network) and writes
results/v14_jobs.json. The company count is there because one employer posts most of the Armenian cloud jobs.

Run (<1 s):
    ./ma/.venv/Scripts/python.exe llms/07_cloud_platforms/py_src/v14_jobs.py
"""
import json
import logging
import sys
from collections import Counter
from pathlib import Path

CH = Path(__file__).resolve().parents[1]
SNAPSHOT = CH.parents[1] / "_knowledge" / "ml_job_market" / "results" / "skills_2026-10-28.json"
CLOUDS = ("Azure", "AWS", "GCP")
GROUPS = {"AM_core": "Armenia, core ML and AI postings", "GL_llm": "global LLM postings"}

logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(levelname)s %(message)s")
log = logging.getLogger("v14_jobs")


def count(postings):
    with_cloud = [p for p in postings if set(p["skills"]) & set(CLOUDS)]
    by_company = Counter(p["company"] for p in with_cloud)
    return {
        "postings": len(postings),
        "companies": len({p["company"] for p in postings}),
        "postings_naming": {c: sum(c in p["skills"] for p in postings) for c in CLOUDS},
        "companies_naming": {c: len({p["company"] for p in postings if c in p["skills"]}) for c in CLOUDS},
        "any_cloud": len(with_cloud),
        "all_three": sum(set(CLOUDS) <= set(p["skills"]) for p in postings),
        "top_companies_among_any_cloud": by_company.most_common(5),
    }


data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
out = {"snapshot": data["snapshot"], "source": SNAPSHOT.relative_to(CH.parents[1]).as_posix(), "groups": {}}
for group, label in GROUPS.items():
    out["groups"][group] = {"label": label, **count([p for p in data["postings"] if p["group"] == group])}
    log.info(f"{group}: {out['groups'][group]}")
(CH / "results" / "v14_jobs.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
