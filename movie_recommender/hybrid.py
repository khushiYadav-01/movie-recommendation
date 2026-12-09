"""Hybrid recommender: a weighted blend of content-based and collaborative scores."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .collaborative import MAX_RATING, MIN_RATING, CollaborativeRecommender
from .content import ContentRecommender

RESULT_COLUMNS = ["movieId", "title", "year", "genres", "rating_mean", "rating_count"]


def _minmax(values: np.ndarray) -> np.ndarray:
    lo, hi = np.nanmin(values), np.nanmax(values)
    if not np.isfinite(lo) or hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


class HybridRecommender:
    """Blend content similarity with collaborative signals.

    ``alpha`` is the weight of the collaborative part (0 = content only,
    1 = collaborative only). Both parts are min-max scaled before blending so
    neither dominates just because of its range. Movies without ratings get
    only the content part, which solves the cold-start problem for new movies.
    """

    def __init__(self, content: ContentRecommender, collaborative: CollaborativeRecommender, alpha: float = 0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.content = content
        self.collaborative = collaborative
        self.alpha = alpha
        movie_ids = content.movies["movieId"].to_numpy()
        self._collab_positions = np.array(
            [collaborative._item_index.get(int(m), -1) for m in movie_ids]
        )

    def _align(self, collab_scores: np.ndarray, fill: float = np.nan) -> np.ndarray:
        """Re-order scores from the collaborative item order into the content order."""
        out = np.full(len(self._collab_positions), fill, dtype=float)
        known = self._collab_positions >= 0
        out[known] = collab_scores[self._collab_positions[known]]
        return out

    def _blend(self, content_scores, collab_scores, alpha, exclude, n, min_ratings) -> pd.DataFrame:
        content_part = _minmax(content_scores)
        if collab_scores is None or alpha == 0:
            collab_part = np.zeros_like(content_part)
            alpha = 0.0
        else:
            collab_part = _minmax(collab_scores)
            # Movies the collaborative model has never seen fall back to content only.
            collab_part = np.where(np.isnan(collab_part), content_part, collab_part)
        result = self.content.movies[RESULT_COLUMNS].copy()
        result["content_score"] = content_scores
        result["collab_score"] = collab_scores if collab_scores is not None else np.nan
        result["score"] = alpha * collab_part + (1 - alpha) * content_part
        mask = ~result["movieId"].isin(list(exclude))
        if min_ratings:
            mask &= result["rating_count"] >= min_ratings
        result = result[mask].sort_values(["score", "rating_count"], ascending=False, kind="mergesort")
        return result.head(n).reset_index(drop=True)

    @staticmethod
    def _liked(ratings: Mapping[int, float]) -> tuple[list[int], list[float]]:
        """Movies a user liked more than their own average, weighted by how much."""
        if not ratings:
            return [], []
        mean = float(np.mean(list(ratings.values())))
        liked = {m: r - mean for m, r in ratings.items() if r - mean > 0}
        if not liked:  # every rating is equal: use the ones that are at least "okay"
            liked = {m: 1.0 for m, r in ratings.items() if r >= 3.0}
        return list(liked), list(liked.values())

    def _content_profile_scores(self, ratings: Mapping[int, float]) -> np.ndarray:
        known = {m: r for m, r in ratings.items() if int(m) in self.content._index}
        ids, weights = self._liked(known)
        if not ids:
            return np.zeros(len(self.content.movies))
        return self.content.scores(ids, weights)

    # ------------------------------------------------------------------ API
    def similar(self, movie_id: int, n: int = 10, alpha: float | None = None, min_ratings: int = 0) -> pd.DataFrame:
        alpha = self.alpha if alpha is None else alpha
        content_scores = self.content.scores([movie_id])
        collab_scores = None
        if self.collaborative.has_movie(movie_id):
            collab_scores = self._align(self.collaborative.item_similarities(movie_id))
        return self._blend(content_scores, collab_scores, alpha, {int(movie_id)}, n, min_ratings)

    def recommend_for_user(
        self, user_id: int, n: int = 10, alpha: float | None = None, min_ratings: int = 0
    ) -> pd.DataFrame:
        alpha = self.alpha if alpha is None else alpha
        rated = self.collaborative.ratings
        rated = rated[rated["userId"] == user_id]
        user_ratings = dict(zip(rated["movieId"].astype(int), rated["rating"].astype(float)))
        collab_scores = self._align(self.collaborative.predict_all(user_id))
        result = self._blend(
            self._content_profile_scores(user_ratings), collab_scores, alpha, set(user_ratings), n, min_ratings
        )
        return result.rename(columns={"collab_score": "predicted_rating"})

    def recommend_from_ratings(
        self,
        user_ratings: Mapping[int, float],
        n: int = 10,
        alpha: float | None = None,
        min_ratings: int = 0,
    ) -> pd.DataFrame:
        """Recommendations for someone who is not in the dataset, from ``{movieId: rating}``."""
        alpha = self.alpha if alpha is None else alpha
        user_ratings = {int(m): float(r) for m, r in user_ratings.items()}
        for rating in user_ratings.values():
            if not MIN_RATING <= rating <= MAX_RATING:
                raise ValueError(f"Ratings must be between {MIN_RATING} and {MAX_RATING}")
        collab_scores = None
        if any(self.collaborative.has_movie(m) for m in user_ratings):
            collab_scores = self._align(self.collaborative.predict_from_ratings(user_ratings))
        result = self._blend(
            self._content_profile_scores(user_ratings), collab_scores, alpha, set(user_ratings), n, min_ratings
        )
        return result.rename(columns={"collab_score": "predicted_rating"})
