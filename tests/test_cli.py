import argparse

import pytest

from movie_recommender.cli import _parse_rating, main
from movie_recommender.engine import MovieRecommender


@pytest.fixture
def engine(movie_data):
    return MovieRecommender(movie_data, n_factors=2, min_ratings=0)


def run(capsys, engine, *argv):
    code = main(["--min-ratings", "0", *argv], engine=engine)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_similar(capsys, engine):
    code, out, _ = run(capsys, engine, "-n", "3", "similar", "star voyage")
    assert code == 0
    assert "Because you liked Star Voyage (1977)" in out
    assert "Star Voyage II (1980)" in out


def test_user(capsys, engine):
    code, out, _ = run(capsys, engine, "-n", "2", "user", "1")
    assert code == 0 and "Robot Dawn" in out


def test_rate(capsys, engine):
    code, out, _ = run(capsys, engine, "-n", "2", "rate", "Love in Paris=5", "Star Voyage=1")
    assert code == 0
    assert "Love in Paris=5" in out


def test_popular_with_genre(capsys, engine):
    code, out, _ = run(capsys, engine, "popular", "--genre", "Horror")
    assert code == 0 and "Haunted Manor" in out and "Love in Paris" not in out


def test_search_and_stats(capsys, engine):
    assert run(capsys, engine, "search", "galaxy")[1].strip().endswith("Galaxy Raiders (1999)")
    assert "movies: 12" in run(capsys, engine, "stats")[1]


def test_unknown_movie_prints_error(capsys, engine):
    code, out, _ = run(capsys, engine, "similar", "Star Voyagez")  # typo still resolves
    assert code == 0 and "Because you liked Star Voyage" in out
    code, _, err = run(capsys, engine, "similar", "xqzzzzzz")
    assert code == 1 and "Error: No movie found" in err


def test_parse_rating():
    assert _parse_rating("Heat=4.5") == ("Heat", 4.5)
    assert _parse_rating("Face/Off = 3") == ("Face/Off", 3.0)
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_rating("Heat")
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_rating("Heat=great")


def test_evaluate(capsys, engine):
    code, out, _ = run(capsys, engine, "-n", "3", "evaluate", "--factors", "2", "--max-users", "3")
    assert code == 0
    assert "Top-3 ranking" in out and "collaborative" in out


def test_loads_engine_from_data_dir(capsys, movielens_dir):
    code = main(["--data-dir", str(movielens_dir), "stats"])
    assert code == 0 and "users: 14" in capsys.readouterr().out
