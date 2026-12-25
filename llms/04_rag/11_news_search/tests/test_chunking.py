"""Chunking with a toy ruler: one word is one token. The rules are the same, and the numbers can be checked by eye."""
from types import SimpleNamespace

import pytest

from news_search import chunking


@pytest.fixture(autouse=True)
def words_are_tokens(monkeypatch):
    class WordTokenizer:
        def encode(self, text, add_special_tokens=False):
            return SimpleNamespace(ids=text.split())

        def decode(self, ids):
            return " ".join(ids)

    monkeypatch.setattr(chunking, "embedder_tokens", lambda text: len(text.split()))
    monkeypatch.setattr(chunking, "embedder_tokenizer", WordTokenizer)


def make_article(text, title="Title"):
    return {"article_id": "7", "url": "https://infocom.am/7/", "title": title, "published": "2026-03-01", "text": text}


def texts(article, max_tokens):
    return [chunk["text"] for chunk in chunking.chunk_article(article, max_tokens)]


def test_a_short_article_is_one_chunk_with_its_headline():
    assert texts(make_article("One two.\n\nThree four."), 20) == ["passage: Title\n\nOne two.\n\nThree four."]


def test_the_next_chunk_starts_with_the_last_sentence_of_the_one_before():
    article = make_article("A a a. B b.\n\nC c c c.")
    assert texts(article, 8) == ["passage: Title\n\nA a a. B b.", "passage: Title\n\nB b.\n\nC c c c."]


def test_no_overlap_when_it_does_not_fit():
    article = make_article("A a a a a.\n\nC c c c.")
    assert texts(article, 8) == ["passage: Title\n\nA a a a a.", "passage: Title\n\nC c c c."]


def test_a_section_heading_goes_into_the_header():
    article = make_article("Intro.\n\n## Prices\n\nUp again.")
    assert texts(article, 20) == ["passage: Title\n\nIntro.", "passage: Title\nPrices\n\nUp again."]


def test_a_long_paragraph_is_cut_between_sentences():
    assert texts(make_article("A a a. B b b. C c."), 7) == ["passage: Title\n\nA a a.", "passage: Title\n\nB b b. C c."]


def test_a_long_sentence_is_cut_anyway():
    assert texts(make_article("one two three four five"), 4) == [
        "passage: Title\n\none two", "passage: Title\n\nthree four", "passage: Title\n\nfive"]


def test_no_chunk_is_longer_than_the_limit():
    text = "\n\n".join("w " * length + "end." for length in (3, 9, 1, 30, 2, 2, 7))
    chunks = chunking.chunk_article(make_article(text), 12)
    assert max(chunk["tokens"] for chunk in chunks) <= 12


def test_armenian_full_stop_ends_a_sentence():
    assert chunking.split_sentences("Առաջին։ Երկրորդ։") == ["Առաջին։", "Երկրորդ։"]


def test_a_headline_longer_than_the_limit_is_an_error():
    with pytest.raises(ValueError, match="headline"):
        chunking.chunk_article(make_article("Text.", title="a b c d e"), 4)
