import pytest

from movie_recommender.exceptions import MovieNotFoundError
from movie_recommender.search import TitleSearch, normalize_title, split_query_year


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("The Matrix", "matrix"),
        ("  Star   Voyage II!! ", "star voyage 2"),
        ("The Godfather: Part II", "godfather 2"),
        ("Star Wars: Episode IV - A New Hope", "star wars 4 a new hope"),
        ("V for Vendetta", "v for vendetta"),
        ("Amélie", "amelie"),
        ("Fast & Furious", "fast and furious"),
        ("A Bug's Life", "bug s life"),
    ],
)
def test_normalize_title(raw, expected):
    assert normalize_title(raw) == expected


def test_split_query_year():
    assert split_query_year("Toy Story (1995)") == ("Toy Story", 1995)
    assert split_query_year("toy story 1995") == ("toy story", 1995)
    assert split_query_year("1917") == ("1917", None)
    assert split_query_year("Heat") == ("Heat", None)


@pytest.fixture
def search(movie_data):
    return TitleSearch(movie_data.movies)


def test_exact_match_first(search):
    assert search.search("Star Voyage").loc[0, "movieId"] == 1


def test_prefix_match(search):
    result = search.search("star voy")
    assert set(result["movieId"][:2]) == {1, 2}


def test_article_and_case_insensitive(search):
    assert search.resolve("lonely planet") == 11
    assert search.resolve("THE LONELY PLANET") == 11


def test_typo_tolerance(search):
    assert search.resolve("Galaxy Raderz") == 3
    assert search.resolve("haunted manr") == 9


def test_sequel_numbers(search):
    assert search.resolve("star voyage 2") == 2
    assert search.resolve("Star Voyage II") == 2


def test_year_disambiguates(search):
    assert search.resolve("Star Voyage (1977)") == 1


def test_words_in_any_order(search):
    assert search.resolve("kiss summer") == 8


def test_no_match_raises_with_suggestions(search):
    with pytest.raises(MovieNotFoundError) as info:
        search.resolve("zzzzzz qqqq")
    assert info.value.suggestions == []


def test_empty_query(search):
    assert search.search("").empty
    assert search.search("   ").empty


def test_alternate_title_lookup(movie_data):
    movies = movie_data.movies.copy()
    movies.loc[0, "title"] = "Amelie (Fabuleux destin d'Amélie Poulain, Le)"
    assert TitleSearch(movies).resolve("amelie") == 1
