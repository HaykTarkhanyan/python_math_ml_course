"""Fetch the 2025-2026 works of Daniel Rueckert's lab from OpenAlex for the searchable list on the lab map page.

    python -I medical_ai/tools/fetch_lab_works.py        # ~10 s, writes medical_ai/src/fast_track/01_lab_map.json

OpenAlex splits his papers over two author profiles, so both are read. Preprints and their published versions are merged by
title (the published one wins, the arXiv link is kept). Each work gets one theme by keywords in title and abstract: a rough
sorting that is wrong for some papers, good enough for browsing. The page's text must not quote these counts as exact.
"""
import json
import re
import sys
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src" / "fast_track" / "01_lab_map.json"
AUTHORS = "A5006461848|A5162584286"
SKIP_TYPES = {"dataset", "software", "erratum", "paratext", "peer-review", "conference-abstract", "supplementary-materials"}

# First match wins, so the specific themes come before the broad ones.
THEMES = [
    ("Privacy and memorisation", r"privacy|federated|memori[sz]|unlearning|membership inference|secure|confidential"),
    ("Language models and agents", r"\bllms?\b|language model|\bagents?\b|agentic|chatbot|\bgpt|red-teaming|retrieval-augmented|report generation|clinical notes|speech|prompt"),
    ("Reconstruction and image quality", r"reconstruct|undersampl|k-space|super-resolution|denois|implicit neural|neural implicit|artifact|artefact|motion correct|inverse problem|low-dose|dark-field|accelerated"),
    ("Registration, atlases, motion", r"registration|atlas|deformation|deformable|morpholog|shape model|template"),
    ("Explanation, uncertainty, fairness", r"explain|interpretab|uncertaint|calibrat|fairness|bias|counterfactual|trustworth|robustness|multiplicity|saliency|attribution|equally valid"),
    ("Records, survival, time series", r"survival|electronic health|\behr\b|\becg\b|electrocardiogram|time series|time-series|longitudinal patient|tabular|wearable|intensive care|\bicu\b"),
    ("Foundation and multimodal models", r"foundation model|self-supervised|pre-?train|contrastive|multimodal|multi-modal|vision-language|representation learning|masked"),
    ("Segmentation and detection", r"segment|detect|delineat|locali[sz]|labeling|labelling|topolog"),
    ("Tumour growth and physics models", r"tumou?r growth|glioblastoma|glioma|biophysical"),
    ("General machine learning", r"looped language|equivariance helps"),
    ("Clinical and population studies", r""),
]
# Sorted by hand on 2026-12-24 after reading all titles: (start of the title, theme number in THEMES order, 0-based).
PRIVACY, LLM, RECON, REGISTER, TRUST, RECORDS, FOUNDATION, SEGMENT, TUMOUR, GENERAL, CLINICAL = (name for name, _ in THEMES)
BY_HAND = [(start.lower(), theme) for theme, starts in {
    REGISTER: ["What Cohort INRs Encode"],
    LLM: ["DDX-TRACE", "Longitudinal Language-Model Reasoning", "A Structured, Tagged, and Localized", "COMPASS-GH"],
    RECON: ["GestaltHeart", "3D Cerebrovascular Shape", "Accelerating cardiac diffusion", "MedFuncta"],
    RECORDS: ["TILTomorrow", "AI-driven preclinical", "Whole-Body Representation Learning For", "Detection of previous knee", "Learning the shared structure", "When Layer Selection"],
    TRUST: ["Deciding What to Measure", "The Predictability Bias"],
    FOUNDATION: ["RadPRISM", "EchoTab", "What Makes a Good Medical Image Tokenizer", "Does DINOv3", "Echo2ECG", "MultiMAE", "Towards cardiac MRI foundation", "Fake It Till", "MRIComp4Flow"],
    SEGMENT: ["Independent Benchmarking of Prompt", "Temporally Consistent Graph", "WSI-INR", "TPTBox", "Attachment Anchors", "The Ischemic Stroke Lesion", "ISLES'24", "Evaluating normative", "Language Models Meet Anomaly"],
    TUMOUR: ["TumorFlow", "A Biophysically", "From Fiber Tracts", "A Lightweight Optimization", "Efficient Deep Learning-based Forward", "Inpainting physics"],
    GENERAL: ["Benefit of Structured", "Gradient-Weight", "Laplace Sample", "Depth-adaptive Inference", "How Much Is One Recurrence", "A Tale of Two Classes"],
    CLINICAL: ["Multi-centric study of fetal", "Empowering cancer research", "Versatile and comprehensive", "Beyond mild", "The Developing Human Connectome", "The developing Human Connectome", "Pooled two-cohort", "Local and global patterns",
               "Aligning Evaluation", "Lungevaty", "OCT-based AI-assisted", "Automatic quantification of human", "Functional Outcomes Across", "A cortical signature", "Neural network surrogate", "External Validation of a Brain",
               "Promises and limitations", "Improving risk assessment", "Deep white matter", "Paediatric traumatic", "Stroke outcome and evolution", "Lesion-Centered Functional", "Using adaptive optics", "Features of intermediate", "Targeted Microperimetry",
               "Hyperspectral characterization", "Dual Assistance", "A Label-Free Hyperspectral", "Redefining Spectral", "HyperProbe", "Atlas-Based Mapping of Hepatic"],
}.items() for start in starts]
NOT_A_PAPER = ("findings of the association", "baiosphere medical")


def text_of(inverted):
    return " ".join(w for _, w in sorted((p, w) for w, ps in (inverted or {}).items() for p in ps))


def fetch():
    works, number = [], 1
    while True:
        url = (f"https://api.openalex.org/works?filter=authorships.author.id:{AUTHORS.replace('|', '%7C')},from_publication_date:2025-01-01&per-page=100&page={number}"
               "&select=id,doi,title,publication_date,type,primary_location,authorships,abstract_inverted_index,cited_by_count,locations")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "course-page-builder/1.0"}), timeout=60) as r:
            page = json.load(r)
        works += page["results"]
        if len(works) >= page["meta"]["count"]:
            return works
        number += 1


def main():
    merged, used = {}, set()
    for w in fetch():
        if not w["title"] or w["type"] in SKIP_TYPES or w["title"].lower().startswith(NOT_A_PAPER):
            continue
        title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", w["title"])).translate(str.maketrans("\u2010\u2011\u2013\u2014\u2018\u2019\u201c\u201d", "----''\"\""))
        key = re.sub(r"[^a-z0-9]", "", title.lower())[:80]
        venue = ((w["primary_location"] or {}).get("source") or {}).get("display_name") or ""
        arxiv = next((m.group(1) for loc in w["locations"] or [] for m in [re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", (loc.get("landing_page_url") or "") + " " + (loc.get("pdf_url") or ""))] if m), None)
        arxiv = arxiv or (re.search(r"arxiv\.(\d{4}\.\d{4,5})", w["doi"] or "", re.I) or [None, None])[1]
        text = (title + " " + text_of(w["abstract_inverted_index"])).lower()
        theme = next(name for name, pattern in THEMES if re.search(pattern, title.lower())) if any(p and re.search(p, title.lower()) for _, p in THEMES) else next(name for name, p in THEMES if re.search(p, text))
        theme = next((t for start, t in BY_HAND if title.lower().startswith(start)), theme)
        used.update(start for start, _ in BY_HAND if title.lower().startswith(start))
        names = [a["author"]["display_name"].translate(str.maketrans("\u2010\u2011", "--")) for a in w["authorships"]]
        item = {"t": title, "a": names[0] if names else "", "n": len(names), "d": w["publication_date"][:7], "v": venue, "h": theme, "c": w["cited_by_count"], "u": w["doi"] or w["id"], "x": arxiv}
        preprint = bool(re.search(r"arxiv|rxiv|research square|ssrn", venue, re.I))
        old = merged.get(key)
        if old is None or (old["_pre"] and not preprint):
            if old:
                item["x"] = item["x"] or old["x"]
                item["c"] = max(item["c"], old["c"])
            merged[key] = {**item, "_pre": preprint}
        else:
            old["x"] = old["x"] or arxiv
            old["c"] = max(old["c"], item["c"])
    works = sorted(({k: v for k, v in w.items() if k != "_pre"} for w in merged.values()), key=lambda w: w["d"], reverse=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"fetched": date.today().isoformat(), "themes": [n for n, _ in THEMES], "works": works}, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n")
    print("hand rules that match nothing (title changed?):", [s for s, _ in BY_HAND if s not in used])
    print(len(works), "works,", Counter(w["h"] for w in works).most_common())
    print("venues:", Counter(w["v"] for w in works).most_common(12))
    return works


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    shown = main()
    print("by year:", {y: Counter(w["h"] for w in shown if w["d"].startswith(y)).most_common() for y in ("2025", "2026")})
