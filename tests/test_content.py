import numpy as np
import pytest

from movie_recommender.content import ContentRecommender
from movie_recommender.exceptions import MovieNotFoundError, NotFittedError


@pytest.fixture
def model(movie_data):
    return ContentRecommender().fit(movie_data.movies)


def test_similar_returns_same_genre_first(model):
    result = model.similar(1, n=3)
    assert list(result["movieId"]) == [2, 3, 4]
    assert 1 not in set(result["movieId"])


def test_tags_break_genre_ties(model):
    # Movies 1 and 2 share identical genres AND the "space" tag, so 2 is closest to 1.
    result = model.similar(1, n=1)
    assert result.loc[0, "movieId"] == 2


def test_scores_are_cosine_similarities(model):
    scores = model.scores([5])
    assert scores.shape == (12,)
    assert scores[model.position(5)] == pytest.approx(1.0)
    assert np.all(scores >= -1e-9) and np.all(scores <= 1 + 1e-9)


def test_results_sorted_descending(model):
    result = model.similar(5, n=11)
    assert list(result["score"]) == sorted(result["score"], reverse=True)
    assert len(result) == 11


def test_romance_recommends_romance(model):
    top = model.similar(6, n=3)
    assert set(top["movieId"]) <= {5, 7, 8}


def test_recommend_from_several_movies_excludes_inputs(model):
    result = model.recommend_from([9, 10], n=5)
    assert not {9, 10} & set(result["movieId"])
    # Thriller genre links horror movie 10 to sci-fi thriller 4.
    assert result.loc[0, "movieId"] == 4


def test_movie_without_genres_still_works(model):
    result = model.similar(12, n=3)
    assert len(result) == 3


def test_min_ratings_filter(model):
    result = model.similar(1, n=20, min_ratings=3)
    assert (result["rating_count"] >= 3).all()
    assert 12 not in set(result["movieId"])


def test_unknown_movie_raises(model):
    with pytest.raises(MovieNotFoundError):
        model.similar(999)


def test_unfitted_model_raises():
    with pytest.raises(NotFittedError):
        ContentRecommender().similar(1)


def test_empty_input_raises(model):
    with pytest.raises(ValueError):
        model.recommend_from([])


def test_fit_without_any_tags(movie_data):
    movies = movie_data.movies.copy()
    movies["tags"] = [[] for _ in range(len(movies))]
    result = ContentRecommender().fit(movies).similar(1, n=2)
    assert set(result["movieId"]) == {2, 3}
