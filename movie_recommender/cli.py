"""Command-line interface: ``python -m movie_recommender --help``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import pandas as pd

from .engine import DEFAULT_ALPHA, DEFAULT_FACTORS, METHODS, MovieRecommender
from .evaluation import evaluate, format_report
from .exceptions import RecommenderError


def _year(value) -> str:
    return "" if pd.isna(value) else f" ({int(value)})"


def format_table(result: pd.DataFrame, score_label: str = "score") -> str:
    if result.empty:
        return "No results."
    lines = [f"{'#':>3}  {'Title':<55} {'Avg':>4} {'Votes':>6} {score_label:>7}"]
    lines.append("-" * len(lines[0]))
    for rank, row in enumerate(result.itertuples(), start=1):
        title = f"{row.title}{_year(row.year)}"
        title = title if len(title) <= 55 else title[:52] + "..."
        lines.append(f"{rank:>3}  {title:<55} {row.rating_mean:>4.2f} {row.rating_count:>6} {row.score:>7.3f}")
    return "\n".join(lines)


def _parse_rating(text: str) -> tuple[str, float]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"Expected TITLE=RATING, got {text!r}")
    title, _, rating = text.rpartition("=")
    try:
        return title.strip(), float(rating)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Rating must be a number in {text!r}") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="movie_recommender", description="Movie recommendations from MovieLens.")
    parser.add_argument("--data-dir", help="Where the MovieLens dataset is (downloaded if missing)")
    parser.add_argument("-n", "--top", type=int, default=10, help="Number of results (default 10)")
    parser.add_argument("--min-ratings", type=int, default=10, help="Hide movies with fewer ratings (default 10)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("similar", help="Movies similar to a movie")
    p.add_argument("movie", help="Movie title (typos are fine) or movieId")
    p.add_argument("--method", choices=METHODS, default="hybrid")

    p = sub.add_parser("user", help="Recommendations for a MovieLens user")
    p.add_argument("user_id", type=int)
    p.add_argument("--method", choices=METHODS, default="hybrid")

    p = sub.add_parser("rate", help='Recommendations from your own ratings, e.g. "Toy Story=5" "Heat=3.5"')
    p.add_argument("ratings", nargs="+", type=_parse_rating, metavar="TITLE=RATING")
    p.add_argument("--method", choices=METHODS, default="hybrid")

    p = sub.add_parser("popular", help="Top rated movies (optionally by genre / years)")
    p.add_argument("--genre")
    p.add_argument("--from-year", type=int)
    p.add_argument("--to-year", type=int)

    p = sub.add_parser("search", help="Find a movie by title")
    p.add_argument("query")

    sub.add_parser("stats", help="Dataset statistics")

    p = sub.add_parser("evaluate", help="Offline evaluation of every method (takes ~1 minute)")
    p.add_argument("--factors", type=int, default=DEFAULT_FACTORS, help="SVD latent factors")
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Hybrid collaborative weight")
    p.add_argument("--max-users", type=int, help="Evaluate only the first N users (faster)")
    return parser


def run(args: argparse.Namespace, engine: MovieRecommender) -> str:
    n, min_ratings = args.top, args.min_ratings
    if args.command == "similar":
        movie = engine.movie(args.movie)
        result = engine.similar(movie["movieId"], n=n, method=args.method, min_ratings=min_ratings)
        return f"Because you liked {movie['title']}{_year(movie['year'])}:\n\n" + format_table(result)
    if args.command == "user":
        result = engine.for_user(args.user_id, n=n, method=args.method, min_ratings=min_ratings)
        return f"Recommendations for user {args.user_id}:\n\n" + format_table(result)
    if args.command == "rate":
        ratings = dict(args.ratings)
        result = engine.from_ratings(ratings, n=n, method=args.method, min_ratings=min_ratings)
        rated = ", ".join(f"{engine.movie(t)['title']}={r:g}" for t, r in ratings.items())
        return f"Based on your ratings ({rated}):\n\n" + format_table(result)
    if args.command == "popular":
        result = engine.popular(n=n, genre=args.genre, min_year=args.from_year, max_year=args.to_year)
        label = f" {args.genre}" if args.genre else ""
        return f"Top{label} movies:\n\n" + format_table(result, score_label="wr")
    if args.command == "search":
        result = engine.find(args.query, n=n)
        if result.empty:
            return "No matches."
        return "\n".join(f"{r.movieId:>7}  {r.title}{_year(r.year)}" for r in result.itertuples())
    if args.command == "stats":
        return "\n".join(f"{key:>12}: {value}" for key, value in engine.stats().items())
    if args.command == "evaluate":
        report = evaluate(
            engine.data, k=n, n_factors=args.factors, alpha=args.alpha, max_users=args.max_users
        )
        return format_report(report)
    raise ValueError(args.command)


def main(argv: Sequence[str] | None = None, engine: MovieRecommender | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        engine = engine or MovieRecommender.from_movielens(args.data_dir)
        print(run(args, engine))
    except RecommenderError as exc:
        message = f"Error: {exc}"
        suggestions = getattr(exc, "suggestions", None)
        if suggestions:
            message += "\nDid you mean: " + "; ".join(suggestions)
        print(message, file=sys.stderr)
        return 1
    return 0
