import pandas as pd
import pytest
import requests

from movie_recommender.posters import PosterClient, imdb_url, tmdb_url


def test_links():
    assert imdb_url(114709) == "https://www.imdb.com/title/tt0114709/"
    assert tmdb_url(862) == "https://www.themoviedb.org/movie/862"
    assert imdb_url(pd.NA) is None and tmdb_url(None) is None


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self.payload = payload or {}

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if self.error:
            raise self.error
        return self.response


def test_disabled_without_key(monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    client = PosterClient(session=FakeSession())
    assert not client.enabled
    assert client.poster_url(862) is None
    assert client.session.calls == []


def test_reads_key_from_environment(monkeypatch):
    monkeypatch.setenv("TMDB_API_KEY", " abc123 ")
    assert PosterClient().api_key == "abc123"


def test_poster_url_and_cache():
    session = FakeSession(FakeResponse(payload={"poster_path": "/toy.jpg"}))
    client = PosterClient(api_key="v3key", session=session)
    assert client.poster_url(862) == "https://image.tmdb.org/t/p/w342/toy.jpg"
    assert client.poster_url(862.0) == "https://image.tmdb.org/t/p/w342/toy.jpg"
    assert len(session.calls) == 1
    url, kwargs = session.calls[0]
    assert url.endswith("/movie/862") and kwargs["params"] == {"api_key": "v3key"}


def test_v4_token_uses_bearer_header():
    session = FakeSession(FakeResponse(payload={"poster_path": "/x.jpg"}))
    PosterClient(api_key="eyJhbGciOi.token", session=session).poster_url(1)
    assert session.calls[0][1]["headers"] == {"Authorization": "Bearer eyJhbGciOi.token"}


def test_missing_poster_and_missing_id():
    client = PosterClient(api_key="k", session=FakeSession(FakeResponse(payload={"poster_path": None})))
    assert client.poster_url(5) is None
    assert client.poster_url(pd.NA) is None


def test_bad_key_disables_client():
    client = PosterClient(api_key="bad", session=FakeSession(FakeResponse(status_code=401)))
    assert client.poster_url(1) is None
    assert not client.enabled


@pytest.mark.parametrize("error", [requests.Timeout("slow"), requests.ConnectionError("down")])
def test_network_errors_are_not_cached(error):
    session = FakeSession(error=error)
    client = PosterClient(api_key="k", session=session)
    assert client.poster_url(1) is None
    session.error, session.response = None, FakeResponse(payload={"poster_path": "/ok.jpg"})
    assert client.poster_url(1).endswith("/ok.jpg")
