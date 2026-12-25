from conftest import make_hit

from news_search import evaluate


def test_an_article_stands_where_its_best_chunk_stands(hits):
    assert evaluate.article_order(hits) == ["a", "b", "c", "d"]


def test_scores_by_hand():
    scores = evaluate.score_question(["x", "right1", "y", "right2"], {"right1", "right2", "never found"}, k=3)
    assert scores == {"hit": 1.0, "recall": 1 / 3, "reciprocal_rank": 1 / 2, "first_rank": 2}


def test_nothing_found():
    scores = evaluate.score_question(["x", "y"], {"right"})
    assert scores == {"hit": 0.0, "recall": 0.0, "reciprocal_rank": 0.0, "first_rank": None}


def test_more_right_articles_than_places():
    expected = {str(number) for number in range(16)}
    assert evaluate.score_question([str(number) for number in range(10)], expected)["recall"] == 1.0


def test_averages():
    questions = [{"question": "one", "expected": ["a"]}, {"question": "two", "expected": ["b"]}]
    averages, rows = evaluate.score_search(lambda text: [make_hit("a")], questions)
    assert averages == {"hit@10": 0.5, "recall@10": 0.5, "MRR": 0.5}
    assert [row["first_rank"] for row in rows] == [1, None]
