from news_search import eda


def test_describe_by_hand():
    assert eda.describe([5, 1, 2, 3, 4, 6, 7, 8, 9, 100]) == {
        "smallest": 1, "median": 6, "mean": 14, "90% are below": 100, "largest": 100}


def test_shares_months_and_cost():
    rows = [{"embedder_tokens": 100, "month": "2026-02", "chat_tokens": 400_000},
            {"embedder_tokens": 600, "month": "2026-01", "chat_tokens": 600_000}]
    assert eda.share_too_long(rows, limit=512) == 0.5
    assert eda.articles_per_month(rows) == {"2026-01": 1, "2026-02": 1}
    assert eda.archive_cost(rows, dollars_per_million=0.10) == 0.1


def test_chunks_per_article():
    assert eda.chunks_per_article([{"article_id": name} for name in "aabccc"]) == {1: 1, 2: 1, 3: 1}
