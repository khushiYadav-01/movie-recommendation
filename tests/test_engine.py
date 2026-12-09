import pytest

from movie_recommender.engine import MovieRecommender
from movie_recommender.exceptions import MovieNotFoundError, UserNotFoundError


@pytest.fixture
def engine(movie_data):
    return MovieRecommender(movie_data, n_factors=2, min_ratings=0)


@pytest.mark.parametrize("method", ["hybrid", "content", "collaborative"])
def test_similar_every_method_has_same_columns(engine, method):
    result = engine.similar("Star Voyage", n=3, method=method)
    assert {"movieId", "title", "year", "genres", "rating_mean", "rating_count", "score"} <= set(result.columns)
    assert set(result["movieId"]) == {2, 3, 4}


def test_similar_accepts_id_title_and_typos(engine):
    by_id = engine.similar(1, n=3)
    assert list(engine.similar("star voyag", n=3)["movieId"]) == list(by_id["movieId"])
    assert list(engine.similar("1", n=3)["movieId"]) == list(by_id["movieId"])


@pytest.mark.parametrize("method", ["hybrid", "content", "collaborative"])
def test_for_user_every_method(engine, method):
    result = engine.for_user(1, n=3, method=method)
    assert result.loc[0, "movieId"] == 4
    assert not engine.collaborative.seen_movies(1) & set(result["movieId"])


def test_from_ratings_with_titles(engine):
    result = engine.from_ratings({"Love in Paris": 5, "Wedding Season": 4.5, "Star Voyage": 1}, n=2)
    assert set(result["movieId"]) == {7, 8}


def test_from_ratings_empty_returns_popular(engine):
    assert list(engine.from_ratings({}, n=3)["movieId"]) == list(engine.popular(n=3)["movieId"])


def test_min_ratings_default_applies(movie_data):
    engine = MovieRecommender(movie_data, n_factors=2, min_ratings=5)
    assert (engine.similar(1, n=20)["rating_count"] >= 5).all()


def test_movie_and_history(engine):
    movie = engine.movie("haunted manor")
    assert movie["movieId"] == 9 and movie["year"] == 1980
    history = engine.user_history(1)
    assert list(history["rating"]) == sorted(history["rating"], reverse=True)
    assert len(engine.user_history(1, n=2)) == 2


def test_stats(engine):
    stats = engine.stats()
    assert stats["movies"] == 12 and stats["users"] == 14
    assert 0 < stats["density"] < 1


def test_errors(engine):
    with pytest.raises(MovieNotFoundError):
        engine.similar("qqqqqqqq")
    with pytest.raises(MovieNotFoundError):
        engine.resolve(999)
    with pytest.raises(UserNotFoundError):
        engine.user_history(999)
    with pytest.raises(ValueError):
        engine.similar(1, method="magic")


def test_from_movielens(movielens_dir):
    engine = MovieRecommender.from_movielens(movielens_dir, download=False, n_factors=2)
    assert engine.users == list(range(1, 15))
