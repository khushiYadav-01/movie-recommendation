import pytest

from movie_recommender.exceptions import NotFittedError
from movie_recommender.popularity import PopularityRecommender


@pytest.fixture
def model(movie_data):
    return PopularityRecommender(quantile=0.5).fit(movie_data.movies)


def test_weighted_rating_formula(model, movie_data):
    row = model.movies.set_index("movieId").loc[9]
    v, R = row["rating_count"], row["rating_mean"]
    expected = v / (v + model.m) * R + model.m / (v + model.m) * model.C
    assert row["weighted_rating"] == pytest.approx(expected)


def test_few_votes_are_pulled_to_the_mean(model):
    # Movie 9 has a perfect 5.0 but only 2 votes, so its weighted score is far below 5.
    row = model.movies.set_index("movieId").loc[9]
    assert row["rating_mean"] == 5.0
    assert model.C < row["weighted_rating"] < 5.0


def test_top_sorted_and_excludes_unrated(model):
    top = model.top(n=20)
    assert list(top["score"]) == sorted(top["score"], reverse=True)
    assert 12 not in set(top["movieId"])  # never rated


def test_genre_filter_is_case_insensitive(model):
    top = model.top(n=10, genre="horror")
    assert set(top["movieId"]) == {9, 10}


def test_year_filters_and_exclude(model):
    top = model.top(n=20, min_year=1990, max_year=2000, exclude=[3])
    assert set(top["movieId"]) == {5, 8}


def test_genres_list(model):
    genres = model.genres()
    assert genres == sorted(genres)
    assert {"Sci-Fi", "Romance", "Horror"} <= set(genres)
    assert "(no genres listed)" not in genres


def test_errors(movie_data):
    with pytest.raises(ValueError):
        PopularityRecommender(quantile=1.0)
    with pytest.raises(NotFittedError):
        PopularityRecommender().top()
    unrated = movie_data.movies.assign(rating_count=0)
    with pytest.raises(ValueError):
        PopularityRecommender().fit(unrated)
