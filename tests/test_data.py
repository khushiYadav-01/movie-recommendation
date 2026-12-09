import io
import zipfile

import pandas as pd
import pytest
import requests

from movie_recommender import data
from movie_recommender.data import (
    _safe_extract,
    download_movielens,
    is_downloaded,
    load_movielens,
    parse_title,
    split_genres,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Toy Story (1995)", ("Toy Story", 1995)),
        ("American President, The (1995)", ("The American President", 1995)),
        ("Usual Suspects, The (1995) ", ("The Usual Suspects", 1995)),
        ("Few Good Men, A (1992)", ("A Few Good Men", 1992)),
        ("Lonely Planet, The (2010)", ("The Lonely Planet", 2010)),
        (
            "City of Lost Children, The (Cité des enfants perdus, La) (1995)",
            ("The City of Lost Children (Cité des enfants perdus, La)", 1995),
        ),
        ("Babylon 5", ("Babylon 5", None)),
        ("Stranger Things (2016-)", ("Stranger Things", 2016)),
        ("", ("", None)),
    ],
)
def test_parse_title(raw, expected):
    assert parse_title(raw) == expected


def test_split_genres():
    assert split_genres("Action|Sci-Fi") == ["Action", "Sci-Fi"]
    assert split_genres("(no genres listed)") == []
    assert split_genres(None) == []


def test_prepare_movies_columns_and_values(movie_data):
    movies = movie_data.movies.set_index("movieId")
    assert len(movies) == 12
    assert movies.loc[11, "title"] == "The Lonely Planet"
    assert movies.loc[11, "display_title"] == "Lonely Planet, The (2010)"
    assert movies.loc[1, "year"] == 1977
    assert pd.isna(movies.loc[12, "year"])
    assert movies.loc[12, "genres"] == []
    # Tags are lowercased and de-duplicated.
    assert movies.loc[1, "tags"] == ["classic", "space"]
    assert movies.loc[6, "tags"] == ["wedding"]
    assert movies.loc[12, "tags"] == []
    # Rating statistics.
    assert movies.loc[12, "rating_count"] == 0
    assert movies.loc[9, "rating_count"] == 2
    assert movies.loc[9, "rating_mean"] == 5.0
    assert movies.loc[3, "tmdbId"] == 503


def test_build_movie_data_drops_ratings_for_unknown_movies(raw_tables):
    raw_tables["ratings"] = pd.concat(
        [raw_tables["ratings"], pd.DataFrame([{"userId": 1, "movieId": 999, "rating": 4.0, "timestamp": 1}])]
    )
    result = data.build_movie_data(**raw_tables)
    assert 999 not in set(result.ratings["movieId"])


def test_load_movielens_from_disk(movielens_dir):
    assert is_downloaded(movielens_dir)
    loaded = load_movielens(movielens_dir, download=False)
    assert len(loaded.movies) == 12
    assert len(loaded.ratings) > 50


def test_load_movielens_missing_without_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_movielens(tmp_path, download=False)


def _zip_bytes(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buffer.getvalue()


class _FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for i in range(0, len(self.payload), chunk_size):
            yield self.payload[i : i + chunk_size]


def test_download_retries_then_extracts(tmp_path, monkeypatch):
    payload = _zip_bytes({f"ml-latest-small/{name}": "a,b\n" for name in data.REQUIRED_FILES})
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise requests.ConnectionError("flaky network")
        return _FakeResponse(payload)

    monkeypatch.setattr(data.requests, "get", fake_get)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)

    folder = download_movielens(tmp_path)
    assert len(calls) == 2
    assert folder == tmp_path / "ml-latest-small"
    assert is_downloaded(tmp_path)
    assert not (tmp_path / "ml-latest-small.zip").exists()


def test_download_gives_up_after_retries(tmp_path, monkeypatch):
    def always_fail(url, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(data.requests, "get", always_fail)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="Could not download"):
        download_movielens(tmp_path, retries=2)


def test_download_skips_when_present(movielens_dir, monkeypatch):
    monkeypatch.setattr(data.requests, "get", lambda *a, **k: pytest.fail("should not download"))
    assert download_movielens(movielens_dir) == movielens_dir / "ml-latest-small"


def test_safe_extract_rejects_path_traversal(tmp_path):
    archive = tmp_path / "evil.zip"
    archive.write_bytes(_zip_bytes({"../escape.txt": "x"}))
    target = tmp_path / "out"
    target.mkdir()
    with pytest.raises(zipfile.BadZipFile):
        _safe_extract(archive, target)
    assert not (tmp_path / "escape.txt").exists()
