"""One object that loads the data, trains every model and exposes a simple API."""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from .collaborative import CollaborativeRecommender
from .content import ContentRecommender
from .data import MovieData, load_movielens
from .exceptions import MovieNotFoundError, UserNotFoundError
from .hybrid import RESULT_COLUMNS, HybridRecommender
from .popularity import PopularityRecommender
from .search import TitleSearch

METHODS = ("hybrid", "content", "collaborative")
# Tuned with `python -m movie_recommender evaluate` (see README): 20 factors gave
# the best NDCG@10; for personal picks the collaborative signal is stronger, while
# for "more like this" an even blend with content gives more on-topic results.
DEFAULT_FACTORS = 20
DEFAULT_ALPHA = 0.8
SIMILAR_ALPHA = 0.5
FEW_RATINGS = 10


class MovieRecommender:
    """Facade over the content, collaborative, hybrid and popularity models.

    >>> engine = MovieRecommender.from_movielens()
    >>> engine.similar("The Matrix", n=5)
    >>> engine.for_user(1)
    >>> engine.from_ratings({"Toy Story": 5, "Heat": 2})
    """

    def __init__(
        self,
        data: MovieData,
        n_factors: int = DEFAULT_FACTORS,
        alpha: float = DEFAULT_ALPHA,
        min_ratings: int = 10,
    ):
        started = time.perf_counter()
        self.data = data
        self.movies = data.movies
        self.min_ratings = min_ratings
        self.content = ContentRecommender().fit(data.movies)
        self.collaborative = CollaborativeRecommender(n_factors=n_factors).fit(data.ratings)
        self.hybrid = HybridRecommender(self.content, self.collaborative, alpha=alpha)
        self.popularity = PopularityRecommender().fit(data.movies)
        self.search = TitleSearch(data.movies)
        self._by_id = data.movies.set_index("movieId")
        self.fit_seconds = time.perf_counter() - started

    @classmethod
    def from_movielens(cls, data_dir: str | Path | None = None, download: bool = True, **kwargs) -> "MovieRecommender":
        return cls(load_movielens(data_dir, download=download), **kwargs)

    # ----------------------------------------------------------- lookups
    def find(self, query: str, n: int = 10) -> pd.DataFrame:
        return self.search.search(query, n=n)

    def resolve(self, movie: int | str) -> int:
        """Accept a movieId or a (fuzzy) title and return the movieId."""
        if isinstance(movie, (int,)) or (isinstance(movie, str) and movie.isdigit() and int(movie) in self._by_id.index):
            movie_id = int(movie)
            if movie_id not in self._by_id.index:
                raise MovieNotFoundError(f"Unknown movieId {movie_id}")
            return movie_id
        return self.search.resolve(str(movie))

    def movie(self, movie: int | str) -> dict:
        movie_id = self.resolve(movie)
        return {"movieId": movie_id, **self._by_id.loc[movie_id].to_dict()}

    @property
    def users(self) -> list[int]:
        return [int(u) for u in self.collaborative.user_ids]

    def user_history(self, user_id: int, n: int | None = None) -> pd.DataFrame:
        if not self.collaborative.has_user(user_id):
            raise UserNotFoundError(f"Unknown userId {user_id}")
        rated = self.data.ratings[self.data.ratings["userId"] == user_id]
        rated = rated.merge(self.movies[RESULT_COLUMNS], on="movieId")
        rated = rated.sort_values(["rating", "rating_count"], ascending=False)
        return (rated if n is None else rated.head(n)).reset_index(drop=True)

    def stats(self) -> dict:
        ratings = self.data.ratings
        return {
            "movies": len(self.movies),
            "users": ratings["userId"].nunique(),
            "ratings": len(ratings),
            "tags": len(self.data.tags),
            "genres": len(self.popularity.genres()),
            "density": round(len(ratings) / (ratings["userId"].nunique() * ratings["movieId"].nunique()), 4),
            "fit_seconds": round(self.fit_seconds, 2),
        }

    # ---------------------------------------------------- recommendations
    def _min(self, min_ratings: int | None) -> int:
        return self.min_ratings if min_ratings is None else min_ratings

    def _with_details(self, result: pd.DataFrame) -> pd.DataFrame:
        if "title" in result.columns:
            return result
        return result.merge(self.movies[RESULT_COLUMNS], on="movieId", how="left")[RESULT_COLUMNS + ["score"]]

    @staticmethod
    def _check_method(method: str) -> None:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")

    def similar(
        self, movie: int | str, n: int = 10, method: str = "hybrid", min_ratings: int | None = None
    ) -> pd.DataFrame:
        """Movies similar to ``movie`` (an id or a title)."""
        self._check_method(method)
        movie_id, min_ratings = self.resolve(movie), self._min(min_ratings)
        if method == "content":
            return self.content.similar(movie_id, n=n, min_ratings=min_ratings)
        if method == "collaborative":
            return self._with_details(self.collaborative.similar(movie_id, n=n, min_ratings=min_ratings))
        return self.hybrid.similar(movie_id, n=n, alpha=SIMILAR_ALPHA, min_ratings=min_ratings)

    def for_user(
        self, user_id: int, n: int = 10, method: str = "hybrid", min_ratings: int | None = None
    ) -> pd.DataFrame:
        """Personalised picks for a user in the dataset."""
        self._check_method(method)
        min_ratings = self._min(min_ratings)
        if method == "collaborative":
            return self._with_details(
                self.collaborative.recommend_for_user(user_id, n=n, min_ratings=min_ratings)
            )
        if method == "content":
            history = self.user_history(user_id)
            ratings = dict(zip(history["movieId"], history["rating"]))
            return self.hybrid.recommend_from_ratings(ratings, n=n, alpha=0.0, min_ratings=min_ratings)
        return self.hybrid.recommend_for_user(user_id, n=n, min_ratings=min_ratings)

    def from_ratings(
        self,
        ratings: Mapping[int | str, float],
        n: int = 10,
        method: str = "hybrid",
        min_ratings: int | None = None,
    ) -> pd.DataFrame:
        """Recommendations for a new user from ``{movie id or title: rating}``.

        With no ratings at all, the most popular movies are returned.
        """
        self._check_method(method)
        min_ratings = self._min(min_ratings)
        resolved = {self.resolve(movie): float(rating) for movie, rating in ratings.items()}
        if not resolved:
            return self.popular(n=n)
        alpha = {"content": 0.0, "collaborative": 1.0}.get(method)
        if alpha is None and len(resolved) < FEW_RATINGS:
            # A handful of ratings is too little for the collaborative fold-in alone.
            alpha = SIMILAR_ALPHA
        return self.hybrid.recommend_from_ratings(resolved, n=n, alpha=alpha, min_ratings=min_ratings)

    def popular(
        self, n: int = 10, genre: str | None = None, min_year: int | None = None, max_year: int | None = None
    ) -> pd.DataFrame:
        return self.popularity.top(n=n, genre=genre, min_year=min_year, max_year=max_year)
