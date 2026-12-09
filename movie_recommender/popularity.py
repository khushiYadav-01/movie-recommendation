"""Popularity ranking with an IMDb-style weighted (Bayesian) rating.

Used for brand-new users with no history and for "top movies by genre" lists.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .exceptions import NotFittedError


class PopularityRecommender:
    """Rank movies by ``WR = v/(v+m) * R + m/(v+m) * C``.

    * ``R`` – the movie's mean rating, ``v`` – its number of ratings
    * ``C`` – the mean rating across all movies
    * ``m`` – the rating count at ``quantile`` (movies need roughly this many votes to be trusted)

    A movie with three 5-star ratings is pulled strongly towards ``C``, so it
    cannot outrank a movie with hundreds of 4.5-star ratings.
    """

    def __init__(self, quantile: float = 0.9):
        if not 0.0 <= quantile < 1.0:
            raise ValueError("quantile must be in [0, 1)")
        self.quantile = quantile
        self.movies: pd.DataFrame | None = None

    def fit(self, movies: pd.DataFrame) -> "PopularityRecommender":
        rated = movies[movies["rating_count"] > 0]
        if rated.empty:
            raise ValueError("No rated movies to rank")
        votes = rated["rating_count"]
        self.C = float((rated["rating_mean"] * votes).sum() / votes.sum())
        self.m = max(1.0, float(votes.quantile(self.quantile)))
        v, R = movies["rating_count"], movies["rating_mean"]
        self.movies = movies.assign(weighted_rating=(v / (v + self.m)) * R + (self.m / (v + self.m)) * self.C)
        return self

    def genres(self) -> list[str]:
        self._check_fitted()
        return sorted({g for genres in self.movies["genres"] for g in genres})

    def _check_fitted(self) -> None:
        if self.movies is None:
            raise NotFittedError("PopularityRecommender must be fitted first")

    def top(
        self,
        n: int = 10,
        genre: str | None = None,
        min_year: int | None = None,
        max_year: int | None = None,
        exclude: Iterable[int] = (),
    ) -> pd.DataFrame:
        self._check_fitted()
        df = self.movies[self.movies["rating_count"] > 0]
        if genre:
            df = df[df["genres"].map(lambda gs: genre.lower() in {g.lower() for g in gs})]
        if min_year is not None:
            df = df[df["year"].fillna(-1) >= min_year]
        if max_year is not None:
            df = df[df["year"].fillna(10_000) <= max_year]
        excluded = {int(m) for m in exclude}
        if excluded:
            df = df[~df["movieId"].isin(excluded)]
        df = df.sort_values(["weighted_rating", "rating_count"], ascending=False, kind="mergesort")
        cols = ["movieId", "title", "year", "genres", "rating_mean", "rating_count", "weighted_rating"]
        return df[cols].head(n).rename(columns={"weighted_rating": "score"}).reset_index(drop=True)
