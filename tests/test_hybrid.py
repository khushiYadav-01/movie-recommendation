import numpy as np
import pytest

from movie_recommender.collaborative import CollaborativeRecommender
from movie_recommender.content import ContentRecommender
from movie_recommender.hybrid import HybridRecommender, _minmax


@pytest.fixture
def hybrid(movie_data):
    content = ContentRecommender().fit(movie_data.movies)
    collab = CollaborativeRecommender(n_factors=2).fit(movie_data.ratings)
    return HybridRecommender(content, collab, alpha=0.5)


def test_minmax():
    assert list(_minmax(np.array([2.0, 4.0, 6.0]))) == [0.0, 0.5, 1.0]
    assert list(_minmax(np.array([3.0, 3.0]))) == [0.0, 0.0]


def test_alpha_validation(hybrid):
    with pytest.raises(ValueError):
        HybridRecommender(hybrid.content, hybrid.collaborative, alpha=1.5)


def test_similar_blends_both_signals(hybrid):
    result = hybrid.similar(1, n=3)
    assert set(result["movieId"]) == {2, 3, 4}
    assert {"content_score", "collab_score", "score"} <= set(result.columns)
    assert list(result["score"]) == sorted(result["score"], reverse=True)


def test_alpha_zero_matches_content_ranking(hybrid):
    blended = hybrid.similar(5, n=5, alpha=0.0)
    content = hybrid.content.similar(5, n=5)
    assert list(blended["movieId"]) == list(content["movieId"])


def test_cold_start_movie_uses_content_only(hybrid):
    # Movie 12 has no ratings, so the collaborative model knows nothing about it.
    result = hybrid.similar(12, n=3)
    assert len(result) == 3
    assert result["collab_score"].isna().all()


def test_unrated_candidates_still_rankable(hybrid):
    result = hybrid.similar(1, n=11)
    assert 12 in set(result["movieId"])
    assert not result["score"].isna().any()


def test_recommend_for_user(hybrid):
    result = hybrid.recommend_for_user(1, n=3)
    assert result.loc[0, "movieId"] == 4
    assert "predicted_rating" in result.columns
    seen = hybrid.collaborative.seen_movies(1)
    assert not seen & set(result["movieId"])


def test_recommend_from_ratings_for_new_user(hybrid):
    result = hybrid.recommend_from_ratings({5: 5.0, 6: 4.5, 1: 1.0}, n=2)
    assert set(result["movieId"]) == {7, 8}


def test_recommend_from_ratings_only_unrated_movies(hybrid):
    # Only movie 12 (no ratings anywhere) -> falls back to content-based.
    result = hybrid.recommend_from_ratings({12: 5.0}, n=3)
    assert len(result) == 3
    assert result["predicted_rating"].isna().all()


def test_recommend_from_ratings_validates_range(hybrid):
    with pytest.raises(ValueError):
        hybrid.recommend_from_ratings({1: 7.0})


def test_liked_profile():
    ids, weights = HybridRecommender._liked({1: 5.0, 2: 3.0, 3: 1.0})
    assert ids == [1] and weights == [2.0]
    ids, _ = HybridRecommender._liked({1: 4.0, 2: 4.0})
    assert ids == [1, 2]
    assert HybridRecommender._liked({}) == ([], [])
