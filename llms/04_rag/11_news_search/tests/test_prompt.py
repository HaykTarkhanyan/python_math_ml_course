import pytest
from conftest import make_hit

from news_search import prompt


def ids(hits):
    return [hit["article_id"] for hit in hits]


def test_one_chunk_per_article_keeps_the_best(hits):
    assert ids(prompt.one_per_article(hits)) == ["a", "b", "c", "d"]


def test_budget_stops_before_the_article_that_does_not_fit():
    hits = [make_hit("a", words=20), make_hit("b", words=500), make_hit("c", words=20)]
    assert ids(prompt.fit_budget(hits, max_articles=3, token_budget=200)) == ["a"]


def test_budget_respects_the_article_limit(hits):
    assert len(prompt.fit_budget(prompt.one_per_article(hits), max_articles=2, token_budget=10_000)) == 2


def test_second_best_goes_last():
    assert ids(prompt.best_at_the_ends([make_hit(name) for name in "abcd"])) == ["a", "c", "d", "b"]
    assert ids(prompt.best_at_the_ends([make_hit(name) for name in "ab"])) == ["a", "b"]


def test_an_article_block_shows_the_headline_once():
    block = prompt.format_article(2, make_hit("a", words=3))
    assert block.startswith("[2] Headline a\nDate: 2026-03-01 | Link: https://example.com/a/\n")
    assert block.count("Headline a") == 1


def test_prompt_numbers_match_the_returned_articles(hits):
    text, articles = prompt.assemble("What happened?", hits)
    for number, hit in enumerate(articles, start=1):
        assert f"[{number}] {hit['title']}" in text
    assert text.startswith(prompt.RULES) and text.endswith("QUESTION\nWhat happened?")


def test_sources_come_from_the_cited_numbers(hits):
    sources = prompt.cited_sources("Fact [2]. Another [1][2].", hits)
    assert [source["number"] for source in sources] == [1, 2]


def test_an_invented_number_is_an_error(hits):
    with pytest.raises(ValueError, match="9"):
        prompt.cited_sources("Fact [9].", hits)
