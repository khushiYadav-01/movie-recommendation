"""Shared fixtures: a small, hand-built dataset with clear taste groups.

* Users 1-6 love sci-fi (movies 1-4) and dislike romance (5-8).
* Users 7-12 love romance (5-8) and dislike sci-fi (1-4).
* Users 13-14 love horror (9-10).

User 1 has not rated movie 4 (sci-fi) nor 7/8 (romance), and user 7 has not
rated movie 8 (romance) nor 3/4 (sci-fi), so the expected recommendations are obvious.
"""

from __future__ import annotations

import pandas as pd
import pytest

from movie_recommender.data import build_movie_data

MOVIES = [
    (1, "Star Voyage (1977)", "Sci-Fi|Adventure|Action"),
    (2, "Star Voyage II (1980)", "Sci-Fi|Adventure|Action"),
    (3, "Galaxy Raiders (1999)", "Sci-Fi|Action"),
    (4, "Robot Dawn (2004)", "Sci-Fi|Action|Thriller"),
    (5, "Love in Paris (1995)", "Romance|Comedy"),
    (6, "Wedding Season (2001)", "Romance|Comedy"),
    (7, "Notebook of Hearts (2004)", "Romance|Drama"),
    (8, "Summer Kiss (1999)", "Romance|Comedy"),
    (9, "Haunted Manor (1980)", "Horror"),
    (10, "Night Screams (1985)", "Horror|Thriller"),
    (11, "Lonely Planet, The (2010)", "Documentary"),
    (12, "Untitled Project", "(no genres listed)"),
]

TAGS = [
    (1, 1, "space"), (1, 1, "Classic"), (2, 1, "space"), (2, 2, "space"),
    (2, 2, "sequel"), (3, 3, "space"), (4, 4, "robots"), (7, 5, "paris"),
    (8, 6, "wedding"), (8, 6, "Wedding"), (13, 9, "ghosts"), (13, 10, "ghosts"),
]

LINKS = [(i, 100000 + i, 500 + i) for i in range(1, 13)]


def _ratings() -> list[tuple[int, int, float]]:
    rows: list[tuple[int, int, float]] = []
    scifi, romance, horror = [1, 2, 3, 4], [5, 6, 7, 8], [9, 10]
    for user in range(1, 7):
        for movie in scifi:
            if user == 1 and movie == 4:
                continue
            rows.append((user, movie, 5.0 if (user + movie) % 2 else 4.5))
        for movie in romance:
            if user == 1 and movie in (7, 8):
                continue
            rows.append((user, movie, 1.0 if (user + movie) % 2 else 1.5))
    for user in range(7, 13):
        for movie in romance:
            if user == 7 and movie == 8:
                continue
            rows.append((user, movie, 5.0 if (user + movie) % 2 else 4.5))
        for movie in scifi:
            if user == 7 and movie in (3, 4):
                continue
            rows.append((user, movie, 1.0 if (user + movie) % 2 else 2.0))
    for user in (13, 14):
        for movie in horror:
            rows.append((user, movie, 5.0))
        rows.append((user, 5, 2.0))
    rows.append((14, 11, 3.0))
    return rows


@pytest.fixture
def raw_tables() -> dict[str, pd.DataFrame]:
    ratings = pd.DataFrame(_ratings(), columns=["userId", "movieId", "rating"])
    ratings["timestamp"] = range(1_000_000, 1_000_000 + len(ratings))
    return {
        "movies": pd.DataFrame(MOVIES, columns=["movieId", "title", "genres"]),
        "ratings": ratings,
        "tags": pd.DataFrame(TAGS, columns=["userId", "movieId", "tag"]),
        "links": pd.DataFrame(LINKS, columns=["movieId", "imdbId", "tmdbId"]),
    }


@pytest.fixture
def movie_data(raw_tables):
    return build_movie_data(**raw_tables)


@pytest.fixture
def movielens_dir(tmp_path, raw_tables):
    """The fixture tables written to disk in the MovieLens folder layout."""
    folder = tmp_path / "ml-latest-small"
    folder.mkdir()
    for name, table in raw_tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    return tmp_path
