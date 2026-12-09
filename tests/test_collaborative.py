import numpy as np
import pandas as pd
import pytest

from movie_recommender.collaborative import MAX_RATING, MIN_RATING, CollaborativeRecommender
from movie_recommender.exceptions import MovieNotFoundError, NotFittedError, UserNotFoundError


@pytest.fixture
def model(movie_data):
    # The fixture has ~3 taste groups, so 2 latent factors capture it; more
    # factors would just memorise the observed ratings (see test below).
    return CollaborativeRecommender(n_factors=2).fit(movie_data.ratings)


def test_too_many_factors_overfit(movie_data):
    overfit = CollaborativeRecommender(n_factors=8).fit(movie_data.ratings)
    good = CollaborativeRecommender(n_factors=2).fit(movie_data.ratings)
    assert good.predict(1, 4) - good.predict(1, 8) > overfit.predict(1, 4) - overfit.predict(1, 8)


def test_scifi_fan_gets_unseen_scifi_first(model):
    result = model.recommend_for_user(1, n=3)
    assert result.loc[0, "movieId"] == 4
    assert model.predict(1, 4) > model.predict(1, 7)


def test_romance_fan_gets_unseen_romance_first(model):
    result = model.recommend_for_user(7, n=3)
    assert result.loc[0, "movieId"] == 8
    assert model.predict(7, 8) > model.predict(7, 3)


def test_recommendations_exclude_seen_movies(model, movie_data):
    seen = set(movie_data.ratings.loc[movie_data.ratings.userId == 2, "movieId"])
    assert model.seen_movies(2) == seen
    assert not seen & set(model.recommend_for_user(2, n=20)["movieId"])


def test_predictions_are_clipped(model):
    preds = model.predict_all(1)
    assert preds.min() >= MIN_RATING and preds.max() <= MAX_RATING


def test_predictions_fit_training_data(model, movie_data):
    sample = movie_data.ratings.sample(20, random_state=0)
    errors = [abs(model.predict(r.userId, r.movieId) - r.rating) for r in sample.itertuples()]
    assert np.mean(errors) < 1.0


def test_predict_unknown_movie_falls_back_to_user_mean(model):
    assert MIN_RATING <= model.predict(1, 999) <= MAX_RATING


def test_item_similarity_groups_tastes(model):
    sims = model.similar(1, n=3)
    assert set(sims["movieId"]) == {2, 3, 4}


def test_fold_in_new_user(model):
    result = model.recommend_from_ratings({5: 5.0, 6: 5.0, 1: 1.0}, n=3)
    assert {5, 6, 1}.isdisjoint(result["movieId"])
    assert set(result["movieId"][:2]) == {7, 8}


def test_fold_in_ignores_unknown_movies(model):
    preds = model.predict_from_ratings({1: 5.0, 2: 5.0, 999: 1.0})
    assert preds.shape == (len(model.item_ids),)


def test_fold_in_needs_a_known_movie(model):
    with pytest.raises(ValueError):
        model.predict_from_ratings({999: 4.0})


def test_min_ratings_filter(model):
    result = model.recommend_for_user(13, n=20, min_ratings=3)
    assert 11 not in set(result["movieId"])


def test_errors(model):
    with pytest.raises(UserNotFoundError):
        model.recommend_for_user(999)
    with pytest.raises(MovieNotFoundError):
        model.similar(12)  # movie 12 has no ratings
    with pytest.raises(NotFittedError):
        CollaborativeRecommender().predict(1, 1)
    with pytest.raises(ValueError):
        CollaborativeRecommender().fit(pd.DataFrame(columns=["userId", "movieId", "rating"]))


def test_factor_count_is_capped_by_data_size(movie_data):
    model = CollaborativeRecommender(n_factors=500).fit(movie_data.ratings)
    assert model.item_factors.shape[1] <= min(len(model.user_ids), len(model.item_ids)) - 1
