import math

import pandas as pd
import pytest

from movie_recommender.evaluation import (
    evaluate,
    format_report,
    mae,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    rmse,
    temporal_split,
    with_rating_stats,
)


def test_rmse_and_mae():
    assert rmse([3, 4], [3, 4]) == 0
    assert rmse([2, 4], [4, 4]) == pytest.approx(math.sqrt(2))
    assert mae([2, 4], [4, 5]) == pytest.approx(1.5)


def test_ranking_metrics():
    recs, relevant = [1, 2, 3, 4], {2, 4, 9}
    assert precision_at_k(recs, relevant, 4) == 0.5
    assert recall_at_k(recs, relevant, 4) == pytest.approx(2 / 3)
    assert recall_at_k(recs, set(), 4) == 0.0
    assert ndcg_at_k([2, 4, 9], relevant, 3) == pytest.approx(1.0)
    assert ndcg_at_k([5, 6, 7], relevant, 3) == 0.0
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3) + 1 / math.log2(4))
    assert ndcg_at_k(recs, relevant, 4) == pytest.approx(expected)


def test_temporal_split_holds_out_latest_ratings():
    ratings = pd.DataFrame(
        {
            "userId": [1] * 10 + [2] * 3,
            "movieId": list(range(10)) + [0, 1, 2],
            "rating": [4.0] * 13,
            "timestamp": list(range(10, 0, -1)) + [1, 2, 3],
        }
    )
    train, test = temporal_split(ratings, test_fraction=0.2, min_user_ratings=5)
    # User 1's two newest ratings are timestamps 10 and 9 -> movies 0 and 1.
    assert set(test["movieId"]) == {0, 1} and set(test["userId"]) == {1}
    # User 2 has too few ratings and stays in train.
    assert (train["userId"] == 2).sum() == 3
    assert len(train) + len(test) == len(ratings)
    assert train["timestamp"][train.userId == 1].max() < test["timestamp"].min()


def test_temporal_split_validates_fraction(movie_data):
    with pytest.raises(ValueError):
        temporal_split(movie_data.ratings, test_fraction=1.0)


def test_with_rating_stats_uses_only_given_ratings(movie_data):
    only_movie_9 = movie_data.ratings[movie_data.ratings.movieId == 9]
    movies = with_rating_stats(movie_data.movies, only_movie_9).set_index("movieId")
    assert movies.loc[9, "rating_count"] == 2
    assert movies.loc[1, "rating_count"] == 0


def test_evaluate_report(movie_data):
    report = evaluate(movie_data, k=3, n_factors=2, candidate_min_ratings=0, relevance_threshold=3.0)
    assert set(report["ranking"]) == {"popularity", "content", "collaborative", "hybrid"}
    for metrics in report["ranking"].values():
        for name in ("precision", "recall", "ndcg", "hit_rate", "coverage"):
            assert 0.0 <= metrics[name] <= 1.0
    assert report["rating"]["n_predictions"] > 0
    assert report["train_ratings"] + report["test_ratings"] == len(movie_data.ratings)
    text = format_report(report)
    assert "RMSE" in text and "hybrid" in text


def test_evaluate_rejects_unknown_method(movie_data):
    with pytest.raises(ValueError):
        evaluate(movie_data, methods=["magic"])


def test_evaluate_subset_of_methods(movie_data):
    report = evaluate(movie_data, n_factors=2, methods=["popularity"], max_users=2)
    assert list(report["ranking"]) == ["popularity"]
    assert report["users_evaluated"] <= 2
