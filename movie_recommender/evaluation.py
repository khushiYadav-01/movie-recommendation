"""Offline evaluation: hide each user's latest ratings and check the predictions.

Rating accuracy  – RMSE / MAE of predicted vs. real held-out ratings.
Ranking quality  – Precision@K, Recall@K, NDCG@K and hit rate, where a
                   held-out movie rated >= ``relevance_threshold`` is "relevant".
Catalogue        – coverage: share of the catalogue that ever gets recommended.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from .collaborative import CollaborativeRecommender
from .content import ContentRecommender
from .data import MovieData
from .hybrid import HybridRecommender
from .popularity import PopularityRecommender

RANKING_METHODS = ("popularity", "content", "collaborative", "hybrid")


# ------------------------------------------------------------------ splitting
def temporal_split(
    ratings: pd.DataFrame, test_fraction: float = 0.2, min_user_ratings: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each user's most recent ``test_fraction`` of ratings.

    Users with fewer than ``min_user_ratings`` ratings stay entirely in train.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    order = ["userId", "timestamp"] if "timestamp" in ratings else ["userId"]
    df = ratings.sort_values(order, kind="mergesort").reset_index(drop=True)
    size = df.groupby("userId")["movieId"].transform("size")
    position_from_end = df.groupby("userId").cumcount(ascending=False)
    n_test = np.ceil(size * test_fraction)
    is_test = (size >= min_user_ratings) & (position_from_end < n_test)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def with_rating_stats(movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Recompute ``rating_count`` / ``rating_mean`` from ``ratings`` (avoids test leakage)."""
    stats = ratings.groupby("movieId")["rating"].agg(rating_count="count", rating_mean="mean")
    out = movies.drop(columns=["rating_count", "rating_mean"]).join(stats, on="movieId")
    out["rating_count"] = out["rating_count"].fillna(0).astype(int)
    out["rating_mean"] = out["rating_mean"].fillna(0.0)
    return out


# -------------------------------------------------------------------- metrics
def rmse(predicted: Sequence[float], actual: Sequence[float]) -> float:
    diff = np.asarray(predicted, float) - np.asarray(actual, float)
    return float(np.sqrt(np.mean(diff**2)))


def mae(predicted: Sequence[float], actual: Sequence[float]) -> float:
    return float(np.mean(np.abs(np.asarray(predicted, float) - np.asarray(actual, float))))


def precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    return sum(1 for m in recommended[:k] if m in relevant) / k


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for m in recommended[:k] if m in relevant) / len(relevant)


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, m in enumerate(recommended[:k]) if m in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


# ------------------------------------------------------------------ evaluation
def evaluate(
    data: MovieData,
    k: int = 10,
    relevance_threshold: float = 4.0,
    test_fraction: float = 0.2,
    n_factors: int = 50,
    alpha: float = 0.5,
    candidate_min_ratings: int = 5,
    methods: Iterable[str] = RANKING_METHODS,
    max_users: int | None = None,
) -> dict:
    """Train on the older ratings, score against the held-out newer ones."""
    started = time.perf_counter()
    methods = tuple(methods)
    unknown = set(methods) - set(RANKING_METHODS)
    if unknown:
        raise ValueError(f"Unknown methods: {sorted(unknown)}")

    train, test = temporal_split(data.ratings, test_fraction)
    movies = with_rating_stats(data.movies, train)
    content = ContentRecommender().fit(movies)
    collab = CollaborativeRecommender(n_factors=n_factors).fit(train)
    hybrid = HybridRecommender(content, collab, alpha=alpha)
    popularity = PopularityRecommender().fit(movies)

    # --- rating prediction accuracy (only users / movies seen in training) ---
    known = test[test["userId"].map(collab.has_user) & test["movieId"].map(collab.has_movie)]
    predictions, baseline = [], []
    for user_id, group in known.groupby("userId"):
        all_preds = collab.predict_all(user_id)
        positions = group["movieId"].map(collab._item_index).to_numpy()
        predictions.extend(all_preds[positions])
        baseline.extend([collab.user_means[collab._user_index[int(user_id)]]] * len(group))
    actual = known["rating"].to_numpy()
    rating_metrics = {
        "rmse": rmse(predictions, actual),
        "mae": mae(predictions, actual),
        "baseline_rmse": rmse(baseline, actual),
        "global_mean_rmse": rmse(np.full(len(actual), collab.global_mean), actual),
        "n_predictions": int(len(actual)),
    }

    # --- top-K ranking quality ---
    relevant_by_user = (
        test[test["rating"] >= relevance_threshold].groupby("userId")["movieId"].agg(lambda s: set(map(int, s)))
    )
    users = [u for u in relevant_by_user.index if collab.has_user(u)]
    if max_users is not None:
        users = users[:max_users]

    def top_k(method: str, user_id: int) -> list[int]:
        if method == "popularity":
            return list(popularity.top(n=k, exclude=collab.seen_movies(user_id))["movieId"])
        if method == "collaborative":
            return list(collab.recommend_for_user(user_id, n=k, min_ratings=candidate_min_ratings)["movieId"])
        a = 0.0 if method == "content" else None
        return list(hybrid.recommend_for_user(user_id, n=k, alpha=a, min_ratings=candidate_min_ratings)["movieId"])

    ranking: dict[str, dict] = {}
    for method in methods:
        scores = {"precision": [], "recall": [], "ndcg": [], "hit_rate": []}
        recommended: set[int] = set()
        for user_id in users:
            relevant = relevant_by_user[user_id]
            recs = top_k(method, int(user_id))
            recommended.update(recs)
            scores["precision"].append(precision_at_k(recs, relevant, k))
            scores["recall"].append(recall_at_k(recs, relevant, k))
            scores["ndcg"].append(ndcg_at_k(recs, relevant, k))
            scores["hit_rate"].append(float(any(m in relevant for m in recs)))
        ranking[method] = {name: float(np.mean(v)) if v else 0.0 for name, v in scores.items()}
        ranking[method]["coverage"] = len(recommended) / len(movies)

    return {
        "k": k,
        "n_factors": n_factors,
        "alpha": alpha,
        "train_ratings": len(train),
        "test_ratings": len(test),
        "users_evaluated": len(users),
        "rating": rating_metrics,
        "ranking": ranking,
        "seconds": round(time.perf_counter() - started, 1),
    }


def format_report(report: dict) -> str:
    r = report["rating"]
    k = report["k"]
    lines = [
        f"Train ratings: {report['train_ratings']:,} | test ratings: {report['test_ratings']:,} "
        f"| users evaluated: {report['users_evaluated']} | factors={report['n_factors']} alpha={report['alpha']}",
        "",
        "Rating prediction (lower is better)",
        f"  SVD collaborative  RMSE {r['rmse']:.4f}  MAE {r['mae']:.4f}",
        f"  User-mean baseline RMSE {r['baseline_rmse']:.4f}",
        f"  Global-mean        RMSE {r['global_mean_rmse']:.4f}",
        "",
        f"Top-{k} ranking (higher is better)",
        f"  {'method':<14}{'P@' + str(k):>8}{'R@' + str(k):>8}{'NDCG@' + str(k):>9}{'Hit':>8}{'Cover':>8}",
    ]
    for method, m in report["ranking"].items():
        lines.append(
            f"  {method:<14}{m['precision']:>8.4f}{m['recall']:>8.4f}{m['ndcg']:>9.4f}"
            f"{m['hit_rate']:>8.3f}{m['coverage']:>8.3f}"
        )
    lines.append(f"\nFinished in {report['seconds']}s")
    return "\n".join(lines)
