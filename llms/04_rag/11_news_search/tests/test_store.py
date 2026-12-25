"""The parts of store.py and search.py that need no running Weaviate."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

pytest.importorskip("weaviate")
from news_search import data, search, store


def test_article_id_from_both_kinds_of_links():
    assert data.article_id("https://infocom.am/10041827/") == "10041827"
    assert data.article_id("https://infocom.am/%D5%A1%D5%A2/") == "աբ"


def test_word_starts_join_the_forms_of_one_word():
    assert store.word_starts("Կառավարության, կառավարությունը") == "կառավ կառավ"
    assert store.word_starts("և 2026") == "եւ 2026"


def test_stored_chunks_drop_the_prefix_and_keep_the_date():
    chunk = {"article_id": "7", "url": "https://infocom.am/7/", "title": "Վերնագիր", "text": "passage: Վերնագիր\n\nՏեքստ",
             "published": "2026-03-01T17:04:00"}
    properties = store.chunk_to_object(5, chunk)
    assert properties["text"] == "Վերնագիր\n\nՏեքստ" and properties["number"] == 5
    assert properties["published"] == datetime(2026, 3, 1, 17, 4, tzinfo=timezone.utc)


def test_no_dates_no_filter():
    assert search.date_filter() is None
    assert search.date_filter("2026-01-01", "2026-01-31") is not None


def test_distance_becomes_similarity():
    properties = {"number": 3, "article_id": "7", "title": "t", "url": "u", "text": "x", "published": datetime(2026, 1, 1)}
    near = SimpleNamespace(properties=properties, metadata=SimpleNamespace(distance=0.25, score=None))
    scored = SimpleNamespace(properties=properties, metadata=SimpleNamespace(distance=None, score=3.5))
    assert [hit["score"] for hit in search.to_hits(SimpleNamespace(objects=[near, scored]))] == [0.75, 3.5]
