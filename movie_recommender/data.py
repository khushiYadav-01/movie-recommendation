"""Downloading, loading and cleaning the MovieLens dataset."""

from __future__ import annotations

import logging
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATASET_FOLDER = "ml-latest-small"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REQUIRED_FILES = ("movies.csv", "ratings.csv", "tags.csv", "links.csv")
NO_GENRES = "(no genres listed)"

_TITLE_YEAR = re.compile(r"^(?P<title>.*?)\s*\((?P<year>\d{4})(?:[-–]\d{0,4})?\)\s*$")
_TRAILING_ARTICLE = re.compile(r"^(?P<rest>.+), (?P<article>The|A|An|L'|La|Le|Les|Il|El|Die|Das|Der)$")


@dataclass
class MovieData:
    """The cleaned dataset used by every recommender."""

    movies: pd.DataFrame
    ratings: pd.DataFrame
    tags: pd.DataFrame


def dataset_path(data_dir: str | Path | None = None) -> Path:
    return Path(data_dir or DEFAULT_DATA_DIR) / DATASET_FOLDER


def is_downloaded(data_dir: str | Path | None = None) -> bool:
    folder = dataset_path(data_dir)
    return all((folder / name).exists() for name in REQUIRED_FILES)


def download_movielens(
    data_dir: str | Path | None = None,
    url: str = DATASET_URL,
    retries: int = 4,
    force: bool = False,
) -> Path:
    """Download and extract MovieLens into ``data_dir``; return the dataset folder."""
    data_dir = Path(data_dir or DEFAULT_DATA_DIR)
    if is_downloaded(data_dir) and not force:
        return dataset_path(data_dir)

    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "ml-latest-small.zip"
    last_error: Exception | None = None
    try:
        for attempt in range(1, retries + 1):
            try:
                logger.info("Downloading MovieLens (attempt %d/%d)", attempt, retries)
                with requests.get(url, stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    with open(archive, "wb") as fh:
                        for chunk in response.iter_content(chunk_size=1 << 16):
                            fh.write(chunk)
                _safe_extract(archive, data_dir)
                break
            except (requests.RequestException, zipfile.BadZipFile) as exc:
                last_error = exc
                logger.warning("Download failed: %s", exc)
                if attempt < retries:
                    time.sleep(min(2**attempt, 10))
        else:
            raise RuntimeError(f"Could not download MovieLens from {url}") from last_error
    finally:
        archive.unlink(missing_ok=True)

    if not is_downloaded(data_dir):
        raise RuntimeError("Downloaded archive did not contain the expected MovieLens files")
    return dataset_path(data_dir)


def _safe_extract(archive: Path, target: Path) -> None:
    """Extract a zip file, refusing any member that would escape ``target``."""
    target = target.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            destination = (target / member).resolve()
            if target not in destination.parents and destination != target:
                raise zipfile.BadZipFile(f"Unsafe path in archive: {member}")
        zf.extractall(target)


def parse_title(raw: str) -> tuple[str, int | None]:
    """Split ``"American President, The (1995)"`` into ``("The American President", 1995)``."""
    raw = (raw or "").strip()
    match = _TITLE_YEAR.match(raw)
    title, year = (match.group("title"), int(match.group("year"))) if match else (raw, None)

    # MovieLens stores alternate titles in brackets: "City of Lost Children, The (Cité des ...)".
    # Only the main title is moved around; the alternate part is kept as-is.
    main, sep, alternate = title.partition(" (")
    article = _TRAILING_ARTICLE.match(main)
    if article:
        joiner = "" if article.group("article").endswith("'") else " "
        main = f"{article.group('article')}{joiner}{article.group('rest')}"
    return f"{main}{sep}{alternate}".strip(), year


def split_genres(raw: str) -> list[str]:
    if not isinstance(raw, str) or raw == NO_GENRES:
        return []
    return [g for g in raw.split("|") if g and g != NO_GENRES]


def prepare_movies(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    tags: pd.DataFrame,
    links: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return one tidy row per movie with parsed title, year, genres, tags and rating stats."""
    df = movies[["movieId", "title", "genres"]].copy()
    parsed = df["title"].map(parse_title)
    df["display_title"] = df["title"]
    df["title"] = parsed.str[0]
    df["year"] = pd.array(parsed.str[1], dtype="Int64")
    df["genres"] = df["genres"].map(split_genres)

    tag_text = (
        tags.dropna(subset=["tag"])
        .assign(tag=lambda t: t["tag"].astype(str).str.strip().str.lower())
        .loc[lambda t: t["tag"] != ""]
        .drop_duplicates(subset=["movieId", "tag"])
        .groupby("movieId")["tag"]
        .agg(lambda s: sorted(s))
    )
    df["tags"] = df["movieId"].map(tag_text).map(lambda v: v if isinstance(v, list) else [])

    stats = ratings.groupby("movieId")["rating"].agg(rating_count="count", rating_mean="mean")
    df = df.join(stats, on="movieId")
    df["rating_count"] = df["rating_count"].fillna(0).astype(int)
    df["rating_mean"] = df["rating_mean"].fillna(0.0).round(3)

    if links is not None and not links.empty:
        link_cols = links.set_index("movieId")[["imdbId", "tmdbId"]]
        df = df.join(link_cols, on="movieId")
        df["imdbId"] = pd.array(df["imdbId"], dtype="Int64")
        df["tmdbId"] = pd.array(df["tmdbId"], dtype="Int64")
    else:
        df["imdbId"] = pd.array([pd.NA] * len(df), dtype="Int64")
        df["tmdbId"] = pd.array([pd.NA] * len(df), dtype="Int64")

    return df.sort_values("movieId").reset_index(drop=True)


def build_movie_data(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    tags: pd.DataFrame,
    links: pd.DataFrame | None = None,
) -> MovieData:
    """Clean raw MovieLens tables into a :class:`MovieData`."""
    ratings = ratings[["userId", "movieId", "rating"] + (["timestamp"] if "timestamp" in ratings else [])]
    ratings = ratings[ratings["movieId"].isin(movies["movieId"])].reset_index(drop=True)
    tags = tags[tags["movieId"].isin(movies["movieId"])].reset_index(drop=True)
    return MovieData(
        movies=prepare_movies(movies, ratings, tags, links),
        ratings=ratings,
        tags=tags,
    )


def load_movielens(data_dir: str | Path | None = None, download: bool = True) -> MovieData:
    """Load (downloading first if needed) and clean the MovieLens small dataset."""
    if not is_downloaded(data_dir):
        if not download:
            raise FileNotFoundError(f"MovieLens not found in {dataset_path(data_dir)}")
        download_movielens(data_dir)
    folder = dataset_path(data_dir)
    return build_movie_data(
        movies=pd.read_csv(folder / "movies.csv"),
        ratings=pd.read_csv(folder / "ratings.csv"),
        tags=pd.read_csv(folder / "tags.csv"),
        links=pd.read_csv(folder / "links.csv"),
    )
