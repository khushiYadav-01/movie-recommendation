"""Optional movie posters from TMDB plus IMDb / TMDB links.

Posters need a free TMDB API key (https://www.themoviedb.org/settings/api) in the
``TMDB_API_KEY`` environment variable or Streamlit secrets. Both the short
"API key (v3)" and the long "Read access token (v4)" work. Without a key the
app still works and shows placeholder cards.
"""

from __future__ import annotations

import logging
import os

import pandas as pd
import requests

logger = logging.getLogger(__name__)

TMDB_API = "https://api.themoviedb.org/3/movie/{tmdb_id}"
TMDB_IMAGE = "https://image.tmdb.org/t/p/w342{path}"


def imdb_url(imdb_id) -> str | None:
    return None if pd.isna(imdb_id) else f"https://www.imdb.com/title/tt{int(imdb_id):07d}/"


def tmdb_url(tmdb_id) -> str | None:
    return None if pd.isna(tmdb_id) else f"https://www.themoviedb.org/movie/{int(tmdb_id)}"


class PosterClient:
    """Fetch poster URLs from TMDB, caching results (including misses)."""

    def __init__(self, api_key: str | None = None, session: requests.Session | None = None, timeout: float = 5.0):
        self.api_key = (api_key if api_key is not None else os.environ.get("TMDB_API_KEY", "")).strip()
        self.session = session or requests.Session()
        self.timeout = timeout
        self._cache: dict[int, str | None] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _request_kwargs(self) -> dict:
        # v4 read-access tokens are JWTs (long, start with "eyJ"); v3 keys are 32 hex chars.
        if self.api_key.startswith("eyJ"):
            return {"headers": {"Authorization": f"Bearer {self.api_key}"}}
        return {"params": {"api_key": self.api_key}}

    def poster_url(self, tmdb_id) -> str | None:
        if not self.enabled or pd.isna(tmdb_id):
            return None
        tmdb_id = int(tmdb_id)
        if tmdb_id in self._cache:
            return self._cache[tmdb_id]
        url = None
        try:
            response = self.session.get(
                TMDB_API.format(tmdb_id=tmdb_id), timeout=self.timeout, **self._request_kwargs()
            )
            if response.status_code == 200:
                path = response.json().get("poster_path")
                url = TMDB_IMAGE.format(path=path) if path else None
            elif response.status_code == 401:
                logger.warning("TMDB rejected the API key; posters disabled")
                self.api_key = ""
        except (requests.RequestException, ValueError) as exc:
            logger.info("Poster lookup failed for %s: %s", tmdb_id, exc)
            return None  # network errors are not cached, so a retry can succeed
        self._cache[tmdb_id] = url
        return url
