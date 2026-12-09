"""Streamlit web app: ``streamlit run app.py``."""

from __future__ import annotations

import html
import os

import pandas as pd
import streamlit as st

from movie_recommender.engine import DEFAULT_ALPHA, DEFAULT_FACTORS, MovieRecommender
from movie_recommender.evaluation import evaluate
from movie_recommender.exceptions import RecommenderError
from movie_recommender.posters import PosterClient, imdb_url, tmdb_url

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

CARDS_PER_ROW = 5
DEFAULT_MOVIE = "The Matrix"

CSS = """
<style>
.card {border:1px solid rgba(128,128,128,.25); border-radius:12px; padding:10px; height:100%;
       background:rgba(128,128,128,.04); margin-bottom:12px}
.poster {width:100%; aspect-ratio:2/3; max-height:340px; object-fit:cover; border-radius:8px; display:block}
.placeholder {width:100%; aspect-ratio:2/3; max-height:340px; border-radius:8px; display:flex; align-items:center;
       justify-content:center; text-align:center; padding:12px; box-sizing:border-box;
       font-weight:600; color:#fff; font-size:1.05rem; line-height:1.3}
.title {font-weight:600; margin:8px 0 2px; line-height:1.25}
.meta {font-size:.8rem; opacity:.75; margin-bottom:4px}
.badge {display:inline-block; font-size:.75rem; padding:2px 8px; border-radius:999px;
       background:rgba(229,9,20,.12); color:#e50914; font-weight:600}
.links a {font-size:.75rem; margin-right:8px}
</style>
"""

GRADIENTS = [
    ("#e50914", "#7b2ff7"), ("#0f9b8e", "#1e3c72"), ("#f7971e", "#c0392b"),
    ("#4776e6", "#8e54e9"), ("#11998e", "#38ef7d"), ("#fc466b", "#3f5efb"),
]


# ------------------------------------------------------------------ loading
def _secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "") or "")
    except Exception:  # no secrets.toml
        return ""


@st.cache_resource(show_spinner="Loading MovieLens and training the models (first run downloads ~1 MB)...")
def load_engine(data_dir: str | None) -> MovieRecommender:
    return MovieRecommender.from_movielens(data_dir)


@st.cache_resource
def poster_client() -> PosterClient:
    return PosterClient(api_key=os.environ.get("TMDB_API_KEY") or _secret("TMDB_API_KEY"))


@st.cache_data(show_spinner="Running offline evaluation (about a minute)...")
def run_evaluation(data_dir: str | None) -> dict:
    return evaluate(load_engine(data_dir).data, n_factors=DEFAULT_FACTORS, alpha=DEFAULT_ALPHA)


def label(row) -> str:
    year = row["year"] if isinstance(row, (dict, pd.Series)) else row.year
    title = row["title"] if isinstance(row, (dict, pd.Series)) else row.title
    return f"{title} ({int(year)})" if pd.notna(year) else str(title)


# ---------------------------------------------------------------- rendering
def card_html(row: pd.Series, score_text: str, posters: PosterClient, lookup: pd.DataFrame) -> str:
    info = lookup.loc[row["movieId"]]
    title = html.escape(str(row["title"]))
    poster = posters.poster_url(info["tmdbId"])
    if poster:
        image = f'<img class="poster" src="{html.escape(poster)}" alt="{title} poster">'
    else:
        start, end = GRADIENTS[int(row["movieId"]) % len(GRADIENTS)]
        image = f'<div class="placeholder" style="background:linear-gradient(135deg,{start},{end})">{title}</div>'
    year = "" if pd.isna(row["year"]) else f"{int(row['year'])} · "
    genres = html.escape(", ".join(row["genres"][:3]) or "No genre")
    links = []
    for name, url in (("IMDb", imdb_url(info["imdbId"])), ("TMDB", tmdb_url(info["tmdbId"]))):
        if url:
            links.append(f'<a href="{url}" target="_blank" rel="noopener">{name}</a>')
    rating = f"★ {row['rating_mean']:.1f} ({int(row['rating_count'])})" if row["rating_count"] else "No ratings yet"
    return (
        f'<div class="card">{image}<div class="title">{title}</div>'
        f'<div class="meta">{year}{genres}</div><div class="meta">{rating}</div>'
        f'<span class="badge">{html.escape(score_text)}</span>'
        f'<div class="links">{"".join(links)}</div></div>'
    )


def score_text(row: pd.Series, kind: str) -> str:
    if kind == "popular":
        return f"Score {row['score']:.2f}"
    predicted = row.get("predicted_rating")
    if kind == "user" and predicted is not None and pd.notna(predicted):
        return f"Predicted ★ {predicted:.1f}"
    if kind == "predicted":
        return f"Predicted ★ {row['score']:.1f}"
    return f"Match {max(0.0, min(1.0, row['score'])) * 100:.0f}%"


def show_cards(result: pd.DataFrame, engine: MovieRecommender, kind: str = "match") -> None:
    if result.empty:
        st.info("No movies match these settings. Try lowering *Minimum number of ratings* in the sidebar.")
        return
    posters, lookup = poster_client(), engine._by_id
    for start in range(0, len(result), CARDS_PER_ROW):
        columns = st.columns(CARDS_PER_ROW)
        for column, (_, row) in zip(columns, result.iloc[start : start + CARDS_PER_ROW].iterrows()):
            column.markdown(card_html(row, score_text(row, kind), posters, lookup), unsafe_allow_html=True)


# --------------------------------------------------------------------- pages
def similar_tab(engine, options, labels, n, min_ratings, method):
    st.subheader("Find movies like one you love")
    default = next((i for i, mid in enumerate(options) if engine._by_id.loc[mid, "title"] == DEFAULT_MOVIE), 0)
    movie_id = st.selectbox(
        "Pick a movie (type to search)", options, index=default, format_func=labels.get, key="similar_movie"
    )
    result = engine.similar(movie_id, n=n, method=method, min_ratings=min_ratings)
    st.caption(f"Because you liked **{labels[movie_id]}** · method: {method}")
    show_cards(result, engine)


def rate_tab(engine, options, labels, n, min_ratings, method):
    st.subheader("Rate a few movies, get personal picks")
    st.caption("Not in the dataset? No problem — your ratings are folded into the trained model on the fly.")
    picked = st.multiselect(
        "Movies you have watched", options, format_func=labels.get, max_selections=15, key="rate_movies"
    )
    ratings = {}
    if picked:
        columns = st.columns(min(len(picked), 3))
        for i, movie_id in enumerate(picked):
            ratings[movie_id] = columns[i % len(columns)].slider(
                labels[movie_id], 0.5, 5.0, 4.0, 0.5, key=f"rating_{movie_id}"
            )
    if st.button("Recommend for me", type="primary", key="rate_button"):
        if not ratings:
            st.warning("Pick at least one movie first — showing the all-time favourites instead.")
            show_cards(engine.popular(n=n), engine, kind="popular")
        else:
            # A few ratings give near-identical predicted stars, so show the blended match instead.
            show_cards(engine.from_ratings(ratings, n=n, method=method, min_ratings=min_ratings), engine)


def user_tab(engine, n, min_ratings, method):
    st.subheader("Recommendations for a MovieLens user")
    user_id = st.selectbox("User id", engine.users, index=0, key="user_id")
    history = engine.user_history(user_id)
    left, right = st.columns([1, 3])
    with left:
        st.markdown(f"**{len(history)} ratings** · average {history['rating'].mean():.2f}")
        st.markdown("**Their favourites**")
        for row in history.head(8).itertuples():
            st.markdown(f"- {html.escape(label(row))} — ★ {row.rating:g}")
    with right:
        result = engine.for_user(user_id, n=n, method=method, min_ratings=min_ratings)
        show_cards(result, engine, kind="predicted" if method == "collaborative" else "user")


def charts_tab(engine, n):
    st.subheader("Top charts")
    st.caption("Ranked by a Bayesian weighted rating, so a film with 3 perfect votes can't beat one with 300 great ones.")
    years = engine.movies["year"].dropna().astype(int)
    col1, col2 = st.columns([1, 2])
    genre = col1.selectbox("Genre", ["All genres"] + engine.popularity.genres(), key="chart_genre")
    lo, hi = col2.slider("Release years", int(years.min()), int(years.max()), (int(years.min()), int(years.max())))
    result = engine.popular(n=n, genre=None if genre == "All genres" else genre, min_year=lo, max_year=hi)
    show_cards(result, engine, kind="popular")


def about_tab(engine, data_dir):
    st.subheader("How it works")
    st.markdown(
        """
| Method | Idea | Good at |
|---|---|---|
| **Content-based** | TF-IDF vectors of genres, user tags and decade → cosine similarity | New / rarely rated movies, explainable "because it's also a sci-fi thriller" |
| **Collaborative (SVD)** | Factorise the user × movie rating matrix into 20 hidden taste factors | Discovering what people with similar taste loved |
| **Hybrid** | Weighted blend of both scores (falls back to content when a movie has no ratings) | Best of both — the default |
| **Popularity** | IMDb-style weighted rating | Brand-new users with no history |
"""
    )
    stats = engine.stats()
    cols = st.columns(5)
    for col, (name, key) in zip(cols, [("Movies", "movies"), ("Users", "users"), ("Ratings", "ratings"),
                                       ("Tags", "tags"), ("Matrix density", "density")]):
        value = stats[key]
        if key == "density":
            text = f"{value:.2%}"
        else:
            text = f"{value / 1000:.1f}k" if value >= 100_000 else f"{value:,}"
        col.metric(name, text)
    st.caption(f"All models trained in {stats['fit_seconds']} s.")

    st.subheader("Offline evaluation")
    st.markdown("Each user's newest 20 % of ratings are hidden; the models train on the rest and must find them.")
    if st.button("Run evaluation", key="eval_button"):
        report = run_evaluation(data_dir)
        r = report["rating"]
        st.markdown(
            f"**Rating prediction RMSE:** SVD {r['rmse']:.3f} · user-mean baseline {r['baseline_rmse']:.3f} "
            f"· global mean {r['global_mean_rmse']:.3f}"
        )
        table = pd.DataFrame(report["ranking"]).T
        table.columns = ["Precision@10", "Recall@10", "NDCG@10", "Hit rate", "Coverage"]
        st.dataframe(table.style.format("{:.4f}"), width="stretch")


# ----------------------------------------------------------------------- app
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("🎬 Movie Recommender")
    st.caption("Content-based, collaborative (SVD) and hybrid recommendations on MovieLens — 100k ratings, 9.7k movies.")

    data_dir = os.environ.get("MOVIELENS_DATA_DIR") or None
    try:
        engine = load_engine(data_dir)
    except Exception as exc:  # network down on first run, etc.
        st.error(f"Could not load the MovieLens dataset: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Settings")
        method = st.radio(
            "Recommendation method", ["hybrid", "content", "collaborative"],
            format_func=str.capitalize, key="method",
        )
        n = st.slider("Number of results", 5, 30, 10, 5, key="n_results")
        min_ratings = st.slider(
            "Minimum number of ratings", 0, 100, 10, 5, key="min_ratings",
            help="Hide obscure movies that very few people rated.",
        )
        st.divider()
        if poster_client().enabled:
            st.success("Posters: TMDB connected")
        else:
            st.info("Posters off — add a free `TMDB_API_KEY` to show them (see README).")
        st.caption("Data: [MovieLens](https://grouplens.org/datasets/movielens/) by GroupLens Research.")

    popular_first = engine.movies.sort_values("rating_count", ascending=False)
    options = popular_first["movieId"].astype(int).tolist()
    labels = {int(r.movieId): label(r) for r in popular_first.itertuples()}

    tabs = st.tabs(["Similar movies", "Rate & discover", "MovieLens user", "Top charts", "How it works"])
    try:
        with tabs[0]:
            similar_tab(engine, options, labels, n, min_ratings, method)
        with tabs[1]:
            rate_tab(engine, options, labels, n, min_ratings, method)
        with tabs[2]:
            user_tab(engine, n, min_ratings, method)
        with tabs[3]:
            charts_tab(engine, n)
        with tabs[4]:
            about_tab(engine, data_dir)
    except RecommenderError as exc:
        st.error(str(exc))


main()
