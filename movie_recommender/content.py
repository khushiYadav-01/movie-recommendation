"""Content-based filtering: movies are similar when their genres, tags and era match."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from .exceptions import MovieNotFoundError, NotFittedError


def _decade(year) -> str:
    return "unknown" if pd.isna(year) else f"{int(year) // 10 * 10}s"


class ContentRecommender:
    """Recommend movies with similar genres, user tags and release decade.

    Each movie becomes a vector made of three weighted blocks (genres, tags,
    decade). Rows are L2-normalised so a dot product equals cosine similarity.
    Similarities are computed on demand, so no N x N matrix is ever stored.
    """

    def __init__(self, genre_weight: float = 1.0, tag_weight: float = 0.6, decade_weight: float = 0.25):
        self.genre_weight = genre_weight
        self.tag_weight = tag_weight
        self.decade_weight = decade_weight
        self.movies: pd.DataFrame | None = None
        self.features: sparse.csr_matrix | None = None
        self._index: dict[int, int] = {}

    def fit(self, movies: pd.DataFrame) -> "ContentRecommender":
        self.movies = movies.reset_index(drop=True)
        blocks = [
            self.genre_weight * self._one_hot(self.movies["genres"]),
            self.decade_weight * self._one_hot(self.movies["year"].map(lambda y: [_decade(y)])),
        ]
        tag_docs = self.movies["tags"].map(lambda tags: " ".join(tags))
        if tag_docs.str.strip().astype(bool).any():
            tfidf = TfidfVectorizer(stop_words="english", min_df=1, sublinear_tf=True)
            blocks.append(self.tag_weight * normalize(tfidf.fit_transform(tag_docs)))
        self.features = normalize(sparse.hstack(blocks).tocsr())
        self._index = {int(mid): i for i, mid in enumerate(self.movies["movieId"])}
        return self

    @staticmethod
    def _one_hot(values: pd.Series) -> sparse.csr_matrix:
        encoder = MultiLabelBinarizer(sparse_output=True)
        return normalize(encoder.fit_transform(values).astype(float))

    def _check_fitted(self) -> None:
        if self.features is None:
            raise NotFittedError("ContentRecommender must be fitted first")

    def position(self, movie_id: int) -> int:
        self._check_fitted()
        try:
            return self._index[int(movie_id)]
        except KeyError:
            raise MovieNotFoundError(f"Unknown movieId {movie_id}") from None

    def scores(self, movie_ids: Iterable[int], weights: Iterable[float] | None = None) -> np.ndarray:
        """Cosine similarity of every movie to the (weighted) profile of ``movie_ids``."""
        positions = [self.position(m) for m in movie_ids]
        if not positions:
            raise ValueError("At least one movie is needed")
        w = np.ones(len(positions)) if weights is None else np.asarray(list(weights), dtype=float)
        profile = sparse.csr_matrix(w @ self.features[positions].toarray())
        profile = normalize(profile)
        return (self.features @ profile.T).toarray().ravel()

    def similar(self, movie_id: int, n: int = 10, min_ratings: int = 0) -> pd.DataFrame:
        """Movies most similar to ``movie_id`` (the movie itself is excluded)."""
        return self.recommend_from([movie_id], n=n, min_ratings=min_ratings)

    def recommend_from(
        self,
        movie_ids: Iterable[int],
        n: int = 10,
        weights: Iterable[float] | None = None,
        min_ratings: int = 0,
    ) -> pd.DataFrame:
        """Movies similar to a set of liked movies, excluding the movies themselves."""
        movie_ids = [int(m) for m in movie_ids]
        scores = self.scores(movie_ids, weights)
        return self._top(scores, exclude=movie_ids, n=n, min_ratings=min_ratings)

    def _top(self, scores: np.ndarray, exclude: Iterable[int], n: int, min_ratings: int) -> pd.DataFrame:
        result = self.movies[["movieId", "title", "year", "genres", "rating_mean", "rating_count"]].copy()
        result["score"] = scores
        mask = ~result["movieId"].isin(list(exclude))
        if min_ratings:
            mask &= result["rating_count"] >= min_ratings
        result = result[mask]
        # Ties (common for genre-only movies) are broken by popularity.
        result = result.sort_values(["score", "rating_count"], ascending=False, kind="mergesort")
        return result.head(n).reset_index(drop=True)
