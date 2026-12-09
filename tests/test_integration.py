"""End-to-end checks on the real MovieLens dataset.

Skipped unless the dataset is already in ``data/`` (run the app or CLI once,
or ``python -c "from movie_recommender.data import download_movielens; download_movielens()"``).
Run only these with ``pytest -m integration``.
"""

import pytest

from movie_recommender.data import is_downloaded

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not is_downloaded(), reason="MovieLens dataset not downloaded"),
]


@pytest.fixture(scope="module")
def engine():
    from movie_recommender.engine import MovieRecommender

    return MovieRecommender.from_movielens(download=False)


def test_dataset_shape(engine):
    stats = engine.stats()
    assert stats["movies"] == 9742
    assert stats["users"] == 610
    assert stats["ratings"] == 100836


def test_sequels_are_found(engine):
    titles = list(engine.similar("Toy Story", n=5)["title"])
    assert "Toy Story 2" in titles


def test_search_handles_typos_and_sequels(engine):
    assert engine.movie("the matrx")["title"] == "The Matrix"
    assert engine.movie("godfather 2")["title"] == "The Godfather: Part II"


def test_new_user_gets_on_taste_picks(engine):
    result = engine.from_ratings({"Toy Story": 5, "Finding Nemo": 4.5}, n=10)
    animated = result["genres"].map(lambda g: "Animation" in g).mean()
    assert animated >= 0.7


def test_popular_horror_is_horror(engine):
    result = engine.popular(n=10, genre="Horror")
    assert result["genres"].map(lambda g: "Horror" in g).all()


def test_collaborative_beats_popularity_baseline(engine):
    from movie_recommender.evaluation import evaluate

    report = evaluate(engine.data, methods=["popularity", "collaborative"], max_users=150)
    ranking = report["ranking"]
    assert ranking["collaborative"]["ndcg"] > ranking["popularity"]["ndcg"]
    assert report["rating"]["rmse"] < report["rating"]["baseline_rmse"]
