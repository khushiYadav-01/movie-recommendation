"""Forgiving movie title search (case, accents, articles, typos and years)."""

from __future__ import annotations

import difflib
import re
import unicodedata

import pandas as pd

from .exceptions import MovieNotFoundError

_YEAR_IN_QUERY = re.compile(r"\(?\b(18|19|20)(\d{2})\)?\s*$")
_LEADING_ARTICLE = re.compile(r"^(the|a|an)\s+")
_ROMAN = {"ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7", "viii": "8", "ix": "9", "x": "10"}
_SEQUEL = re.compile(r"\b(?:part|chapter|episode)\s+(\d+)\b")


def normalize_title(text: str) -> str:
    """``"The Godfather: Part II"`` -> ``"godfather 2"``."""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9 ]+", " ", text.lower().replace("&", " and "))
    words = text.split()
    # Roman numerals only count as sequel numbers after the first word ("V for Vendetta" stays).
    words = words[:1] + [_ROMAN.get(w, w) for w in words[1:]]
    text = _SEQUEL.sub(r"\1", " ".join(words))
    return _LEADING_ARTICLE.sub("", text)


def split_query_year(query: str) -> tuple[str, int | None]:
    """``"Toy Story (1995)"`` -> ``("Toy Story", 1995)``. A bare number title like "1917" is kept."""
    query = query.strip()
    match = _YEAR_IN_QUERY.search(query)
    if match and match.start() > 0:
        return query[: match.start()].strip(), int(match.group(1) + match.group(2))
    return query, None


class TitleSearch:
    """Find movies by (partial or misspelled) title."""

    def __init__(self, movies: pd.DataFrame):
        self.movies = movies.reset_index(drop=True)
        self._keys = self.movies["title"].map(normalize_title)
        # Also index the main title without the alternate (foreign) title in brackets.
        self._short = self.movies["title"].str.split(" (", n=1, regex=False).str[0].map(normalize_title)
        self._lookup: dict[str, list[int]] = {}
        for pos, (full, short) in enumerate(zip(self._keys, self._short)):
            for key in {full, short}:
                self._lookup.setdefault(key, []).append(pos)

    def search(self, query: str, n: int = 10) -> pd.DataFrame:
        text, year = split_query_year(query or "")
        q = normalize_title(text)
        cols = ["movieId", "title", "year", "rating_count"]
        if not q:
            return pd.DataFrame(columns=cols + ["match"])

        full, short = self._keys, self._short
        all_words = pd.Series(True, index=full.index)
        for word in q.split():
            all_words &= full.str.contains(rf"\b{re.escape(word)}\b", regex=True)
        tiers = [
            (full.eq(q) | short.eq(q), 1.0),
            (full.str.startswith(q) | short.str.startswith(q), 0.9),
            (all_words, 0.8),
            (full.str.contains(q, regex=False), 0.75),
        ]
        scores: dict[int, float] = {}
        for mask, score in tiers:
            for pos in mask[mask].index:
                scores.setdefault(int(pos), score)

        if len(scores) < n:  # typo tolerance
            for key in difflib.get_close_matches(q, list(self._lookup), n=n, cutoff=0.6):
                ratio = difflib.SequenceMatcher(None, q, key).ratio()
                for pos in self._lookup[key]:
                    scores.setdefault(pos, round(0.7 * ratio, 4))

        if not scores:
            return pd.DataFrame(columns=cols + ["match"])
        result = self.movies.loc[list(scores), cols].copy()
        result["match"] = [scores[p] for p in result.index]
        if year is not None:
            same_year = result["year"] == year
            result.loc[same_year.fillna(False), "match"] += 0.05
        result = result.sort_values(["match", "rating_count"], ascending=False, kind="mergesort")
        return result.head(n).reset_index(drop=True)

    def resolve(self, query: str, min_match: float = 0.6) -> int:
        """Return the single best ``movieId`` for ``query`` or raise with suggestions."""
        results = self.search(query, n=5)
        if results.empty or results.loc[0, "match"] < min_match:
            raise MovieNotFoundError(
                f"No movie found for {query!r}",
                suggestions=[self.label(r) for r in results.itertuples()],
            )
        return int(results.loc[0, "movieId"])

    @staticmethod
    def label(row) -> str:
        year = getattr(row, "year", None)
        return f"{row.title} ({year})" if pd.notna(year) else str(row.title)
