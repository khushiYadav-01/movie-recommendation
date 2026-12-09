"""Collaborative filtering with truncated SVD (matrix factorisation)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from .exceptions import MovieNotFoundError, NotFittedError, UserNotFoundError

MIN_RATING, MAX_RATING = 0.5, 5.0


class CollaborativeRecommender:
    """Learn latent "taste" factors from the user x movie rating matrix.

    Ratings are centred on a damped per-user mean (users with few ratings are
    pulled towards the global mean), factorised with truncated SVD, and the
    reconstruction ``user_mean + u . v`` is the predicted rating.

    New users who are not in the training data are "folded in": their
    centred ratings are projected onto the learned movie factors.
    """

    def __init__(self, n_factors: int = 50, damping: float = 3.0, random_state: int = 42):
        self.n_factors = n_factors
        self.damping = damping
        self.random_state = random_state
        self.global_mean = 0.0
        self.item_ids: np.ndarray | None = None
        self.user_ids: np.ndarray | None = None
        self._item_index: dict[int, int] = {}
        self._user_index: dict[int, int] = {}

    # ------------------------------------------------------------------ fitting
    def fit(self, ratings: pd.DataFrame) -> "CollaborativeRecommender":
        if ratings.empty:
            raise ValueError("Cannot fit on an empty ratings table")
        self.ratings = ratings[["userId", "movieId", "rating"]].reset_index(drop=True)
        self.global_mean = float(self.ratings["rating"].mean())

        self.user_ids = np.sort(self.ratings["userId"].unique())
        self.item_ids = np.sort(self.ratings["movieId"].unique())
        self._user_index = {int(u): i for i, u in enumerate(self.user_ids)}
        self._item_index = {int(m): i for i, m in enumerate(self.item_ids)}

        rows = self.ratings["userId"].map(self._user_index).to_numpy()
        cols = self.ratings["movieId"].map(self._item_index).to_numpy()
        values = self.ratings["rating"].to_numpy(dtype=float)

        sums = np.bincount(rows, weights=values, minlength=len(self.user_ids))
        counts = np.bincount(rows, minlength=len(self.user_ids))
        self.user_means = self._damped_mean(sums, counts)
        self.item_counts = np.bincount(cols, minlength=len(self.item_ids))

        centred = sparse.csr_matrix(
            (values - self.user_means[rows], (rows, cols)),
            shape=(len(self.user_ids), len(self.item_ids)),
        )
        k = max(1, min(self.n_factors, min(centred.shape) - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        self.user_factors = self.svd.fit_transform(centred)  # U * Sigma
        self.item_factors = self.svd.components_.T  # V
        self._item_vectors = normalize(self.item_factors * self.svd.singular_values_)
        self._seen = centred.tocsr()
        return self

    def _damped_mean(self, sums, counts):
        return (sums + self.damping * self.global_mean) / (counts + self.damping)

    # ----------------------------------------------------------------- helpers
    def _check_fitted(self) -> None:
        if self.item_ids is None:
            raise NotFittedError("CollaborativeRecommender must be fitted first")

    def has_movie(self, movie_id: int) -> bool:
        return int(movie_id) in self._item_index

    def has_user(self, user_id: int) -> bool:
        return int(user_id) in self._user_index

    def _user_pos(self, user_id: int) -> int:
        self._check_fitted()
        try:
            return self._user_index[int(user_id)]
        except KeyError:
            raise UserNotFoundError(f"Unknown userId {user_id}") from None

    def _item_pos(self, movie_id: int) -> int:
        self._check_fitted()
        try:
            return self._item_index[int(movie_id)]
        except KeyError:
            raise MovieNotFoundError(f"movieId {movie_id} has no ratings") from None

    def _frame(self, scores: np.ndarray, exclude: set[int], n: int, min_ratings: int) -> pd.DataFrame:
        result = pd.DataFrame({"movieId": self.item_ids, "score": scores, "rating_count": self.item_counts})
        mask = ~result["movieId"].isin(exclude) & (result["rating_count"] >= min_ratings)
        result = result[mask].sort_values(["score", "rating_count"], ascending=False, kind="mergesort")
        return result.head(n)[["movieId", "score"]].reset_index(drop=True)

    # ------------------------------------------------------------- predictions
    def predict_all(self, user_id: int) -> np.ndarray:
        """Predicted rating of ``user_id`` for every movie in ``item_ids``."""
        u = self._user_pos(user_id)
        raw = self.user_means[u] + self.user_factors[u] @ self.item_factors.T
        return np.clip(raw, MIN_RATING, MAX_RATING)

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predicted rating; falls back to the user's mean for unseen movies."""
        u = self._user_pos(user_id)
        if not self.has_movie(movie_id):
            return float(np.clip(self.user_means[u], MIN_RATING, MAX_RATING))
        return float(self.predict_all(user_id)[self._item_pos(movie_id)])

    def seen_movies(self, user_id: int) -> set[int]:
        u = self._user_pos(user_id)
        return {int(self.item_ids[i]) for i in self._seen[u].indices}

    def recommend_for_user(self, user_id: int, n: int = 10, min_ratings: int = 1) -> pd.DataFrame:
        """Top unseen movies by predicted rating (``score`` is the predicted rating)."""
        return self._frame(self.predict_all(user_id), self.seen_movies(user_id), n, min_ratings)

    def predict_from_ratings(self, user_ratings: Mapping[int, float]) -> np.ndarray:
        """Fold in a new user from ``{movieId: rating}`` and predict every movie."""
        self._check_fitted()
        known = {int(m): float(r) for m, r in user_ratings.items() if self.has_movie(m)}
        if not known:
            raise ValueError("None of the rated movies are known to the model")
        mean = self._damped_mean(sum(known.values()), len(known))
        vector = np.zeros(len(self.item_ids))
        for movie_id, rating in known.items():
            vector[self._item_index[movie_id]] = rating - mean
        user_factors = vector @ self.item_factors
        return np.clip(mean + user_factors @ self.item_factors.T, MIN_RATING, MAX_RATING)

    def recommend_from_ratings(
        self, user_ratings: Mapping[int, float], n: int = 10, min_ratings: int = 1
    ) -> pd.DataFrame:
        scores = self.predict_from_ratings(user_ratings)
        return self._frame(scores, {int(m) for m in user_ratings}, n, min_ratings)

    # -------------------------------------------------------- item similarity
    def item_similarities(self, movie_id: int) -> np.ndarray:
        """Cosine similarity between ``movie_id`` and every movie in latent space."""
        return self._item_vectors @ self._item_vectors[self._item_pos(movie_id)]

    def similar(self, movie_id: int, n: int = 10, min_ratings: int = 1) -> pd.DataFrame:
        return self._frame(self.item_similarities(movie_id), {int(movie_id)}, n, min_ratings)
