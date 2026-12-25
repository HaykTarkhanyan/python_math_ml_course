"""Make the data files of the RAG practical from the private infocom_rag repository (DECISIONS #142).

Writes data/articles.jsonl.gz, chunks.jsonl.gz, vectors.npy (16-bit floats) and questions.json. Git ignores all of them:
the articles and the staff questions are Infocom's. The same files go to Colab by hand, as data/news_data.zip.

--check-chunks cuts every article again with our own chunking.py and compares: the lesson's code must give the chunks
that were embedded.

Run from the project folder (reads only; about 35 s, with --check-chunks about 2 min):
    uv run python scripts/build_data.py --check-chunks
"""
import argparse
import gzip
import json
import logging
import time
import zipfile
from pathlib import Path

import numpy as np

from news_search import chunking, config
from news_search.data import article_id

SOURCE = Path.home() / "OneDrive" / "Desktop" / "infocom_rag"
QUESTION_FILES = (("staff", "non_essential/eval_set_infocom.json", "expected_article_ids"),
                  ("curated", "eval_set_important.json", "source_article_ids"))

config.LOGS_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(config.LOGS_DIR / "build_data.log", encoding="utf-8")],
)
log = logging.getLogger(__name__)


def write_jsonl(path, rows):
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_chunks():
    """Copy the chunks with the fields we use. Returns them with their old ids and the ids of their posts."""
    chunks, chunk_ids, post_ids = [], [], []
    with (SOURCE / "data/chunks.jsonl").open(encoding="utf-8") as file:
        for line in file:
            old = json.loads(line)
            chunk_ids.append(old["chunk_id"])
            post_ids.append(old["post_id"])
            chunks.append({"article_id": article_id(old["url"]), "url": old["url"], "title": old["title"],
                           "published": old["published"], "text": old["text"], "tokens": old["n_tokens"]})
    write_jsonl(config.CHUNKS_PATH, chunks)
    return chunks, chunk_ids, post_ids


def build_articles(post_ids):
    """The full text of every article that has chunks, in the same order as the chunks."""
    raw = {}
    for path in sorted((SOURCE / "data/news").glob("*.jsonl")):
        with path.open(encoding="utf-8") as file:
            for line in file:
                post = json.loads(line)
                raw[post["post_id"]] = {"article_id": article_id(post["url"]), "url": post["url"],
                                        "title": post["title"], "published": post["published"], "text": post["text"]}
    wanted = list(dict.fromkeys(post_ids))
    articles = [raw[post_id] for post_id in wanted if post_id in raw]
    log.info(f"{len(articles)} full articles, {len(wanted) - len(articles)} were deleted from the site since")
    write_jsonl(config.ARTICLES_PATH, articles)
    return articles


def check_chunks(articles, chunks):
    """Cut every article with chunking.py and compare with the chunks that were embedded."""
    saved = {}
    for chunk in chunks:
        saved.setdefault(chunk["article_id"], []).append(chunk["text"])
    different = []
    started = time.time()
    for number, article in enumerate(articles, start=1):
        if [chunk["text"] for chunk in chunking.chunk_article(article)] != saved[article["article_id"]]:
            different.append(article["article_id"])
        if number % 5000 == 0:
            elapsed = time.time() - started
            log.info(f"checked {number}/{len(articles)}, about {elapsed / number * (len(articles) - number):.0f} s left")
    log.info(f"chunking.py gives the same chunks for {len(articles) - len(different)} of {len(articles)} articles; "
             f"different: {different[:10]}")


def build_vectors(chunk_ids):
    index = np.load(SOURCE / "data/vectors_large.npz", allow_pickle=True)   # our own file; the ids are Python objects
    if list(index["chunk_ids"]) != chunk_ids:
        raise RuntimeError("the vectors and the chunks are not in the same order")
    np.save(config.VECTORS_PATH, index["vectors"].astype(np.float16))
    return index["vectors"].shape


def build_questions(articles):
    """Keep a question when at least one of its linked articles is in our data, with only those articles."""
    questions = []
    for group, name, key in QUESTION_FILES:
        rows = json.loads((SOURCE / "Infocom" / name).read_text(encoding="utf-8"))
        for row in rows["items"] if isinstance(rows, dict) else rows:
            expected = sorted({article_id(str(linked)) for linked in row[key] or []} & articles)
            if expected:
                questions.append({"set": group, "question": row["question"], "expected": expected})
    config.QUESTIONS_PATH.write_text(json.dumps(questions, ensure_ascii=False, indent=1), encoding="utf-8")
    return questions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-chunks", action="store_true")
    arguments = parser.parse_args()
    started = time.time()
    config.DATA_DIR.mkdir(exist_ok=True)

    chunks, chunk_ids, post_ids = build_chunks()
    known = {chunk["article_id"] for chunk in chunks}
    log.info(f"{len(chunks)} chunks of {len(known)} articles")
    articles = build_articles(post_ids)
    log.info(f"vectors {build_vectors(chunk_ids)}")
    questions = build_questions(known)
    log.info(f"{len(questions)} questions, {sum(q['set'] == 'staff' for q in questions)} from the staff")

    zip_path = config.DATA_DIR / "news_data.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path in (config.ARTICLES_PATH, config.CHUNKS_PATH, config.VECTORS_PATH, config.QUESTIONS_PATH):
            archive.write(path, path.name)
    log.info(f"{zip_path.name}: {zip_path.stat().st_size / 1e6:.0f} MB, {time.time() - started:.0f} s so far")

    if arguments.check_chunks:
        check_chunks(articles, chunks)


if __name__ == "__main__":
    main()
