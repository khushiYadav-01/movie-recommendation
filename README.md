# 🎬 Movie Recommendation System

[![tests](https://github.com/khushiYadav-01/movie-recommendation/actions/workflows/tests.yml/badge.svg)](https://github.com/khushiYadav-01/movie-recommendation/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end movie recommender built on the **MovieLens** dataset (100,836 ratings · 9,742 movies · 610 users).
It combines **content-based filtering**, **collaborative filtering (SVD matrix factorisation)** and a **hybrid** of the two,
ships with a **Streamlit web app** and a **command-line tool**, and is measured with a proper **offline evaluation**.

![Similar movies for The Matrix in the web app](docs/screenshots/similar-movies.png)

## ✨ Features

| | Feature | What it does |
|---|---|---|
| 🎞️ | **Similar movies** | Pick any movie and get the most similar ones ("more like this") |
| ⭐ | **Rate & discover** | Rate a few movies you've seen and get personal picks — works for brand-new users |
| 👤 | **MovieLens users** | Personal recommendations for any of the 610 users, next to their own favourites |
| 🔥 | **Top charts** | Best movies by genre and release years using a Bayesian weighted rating |
| 🔎 | **Forgiving search** | Handles typos (`the matrx`), missing articles, accents and sequel numbers (`godfather 2` → *The Godfather: Part II*) |
| 📊 | **Offline evaluation** | RMSE, Precision@10, Recall@10, NDCG@10, hit rate and coverage for every method |
| 🖼️ | **Posters (optional)** | Real posters from TMDB with a free API key; tidy placeholder cards without one |

## 📸 Screenshots

### Rate a few movies, get personal picks

![Rating Toy Story and Finding Nemo and getting recommendations](docs/screenshots/rate-and-discover.png)

| Recommendations for a MovieLens user | Top charts by genre and year |
|---|---|
| ![A user's favourites next to their recommendations](docs/screenshots/movielens-user.png) | ![Top charts ranked by weighted rating](docs/screenshots/top-charts.png) |

### Offline evaluation inside the app

![Evaluation table comparing the four methods](docs/screenshots/evaluation.png)

## 🚀 Quick start

```bash
git clone https://github.com/khushiYadav-01/movie-recommendation.git
cd movie-recommendation
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
```

The dataset (~1 MB) downloads automatically on the first run, and all models train in about a second — there are no large pickle files to manage.

### Command line

```bash
python -m movie_recommender similar "the matrx"            # typos are fine
python -m movie_recommender rate "Toy Story=5" "Finding Nemo=4.5" "Saw=1"
python -m movie_recommender user 1 --method collaborative
python -m movie_recommender popular --genre Horror --from-year 2000
python -m movie_recommender search "lord rings"
python -m movie_recommender evaluate                       # full offline evaluation (~40 s)
```

Example:

```text
$ python -m movie_recommender -n 5 similar "the matrx"
Because you liked The Matrix (1999):

  #  Title                                                    Avg  Votes   score
--------------------------------------------------------------------------------
  1  Equilibrium (2002)                                      3.88     44   0.785
  2  The Terminator (1984)                                   3.90    131   0.759
  3  Terminator 2: Judgment Day (1991)                       3.97    224   0.738
  4  Jurassic Park (1993)                                    3.75    238   0.735
  5  Heat (1995)                                             3.95    102   0.715
```

Global options: `-n/--top` (number of results), `--min-ratings` (hide obscure movies, default 10), `--data-dir`, and `--method hybrid|content|collaborative`.

### Python API

```python
from movie_recommender.engine import MovieRecommender

engine = MovieRecommender.from_movielens()
engine.similar("Toy Story", n=5)
engine.from_ratings({"Toy Story": 5, "Heat": 2})
engine.for_user(42)
engine.popular(genre="Comedy", min_year=2000)
```

## 🧠 How it works

```
               ┌────────────────────┐
 movies.csv ──►│  Content-based     │── genres + tags + decade → TF-IDF → cosine similarity
 tags.csv   ──►│                    │
               └─────────┬──────────┘
                         │  α-weighted blend   ┌──────────┐
                         ├────────────────────►│  Hybrid  │──► recommendations
                         │                     └──────────┘
               ┌─────────┴──────────┐
 ratings.csv ─►│  Collaborative SVD │── user × movie matrix → 20 latent taste factors
               └────────────────────┘
               ┌────────────────────┐
 ratings.csv ─►│  Popularity        │── Bayesian weighted rating (cold start, top charts)
               └────────────────────┘
```

### 1. Content-based filtering — [`content.py`](movie_recommender/content.py)
Each movie becomes a vector of three weighted blocks: one-hot **genres**, **TF-IDF of user tags** (e.g. *"mind-bending"*, *"pixar"*)
and the **release decade**. Rows are L2-normalised, so a dot product is the cosine similarity. Similarities are computed on demand
(~10 ms), instead of storing a 9,742 × 9,742 matrix.

### 2. Collaborative filtering — [`collaborative.py`](movie_recommender/collaborative.py)
Ratings are centred on a **damped user mean** (users with few ratings are pulled towards the global mean), then the sparse
user × movie matrix is factorised with **truncated SVD**. The predicted rating is `user_mean + uᵤ · vᵢ`.
New users who are not in the data are **folded in**: their centred ratings are projected onto the learned movie factors,
so no retraining is needed.

### 3. Hybrid — [`hybrid.py`](movie_recommender/hybrid.py)
Both scores are min-max scaled and blended: `score = α · collaborative + (1 − α) · content`.
Movies without any ratings fall back to content only, which solves the cold-start problem for new movies.
`α = 0.8` for personal picks, and `α = 0.5` for "similar movies" and for new users with fewer than 10 ratings.

### 4. Popularity — [`popularity.py`](movie_recommender/popularity.py)
The IMDb weighted rating `WR = v/(v+m)·R + m/(v+m)·C`. A movie with three 5-star ratings can't beat one with 300 4.5-star ratings.

## 📊 Evaluation

`python -m movie_recommender evaluate` hides each user's **most recent 20 % of ratings** (a time-based split, like real life),
trains on the rest, and checks how well each method finds the hidden movies the user rated ≥ 4.

**Rating prediction** (lower is better)

| Model | RMSE | MAE |
|---|---|---|
| Global mean | 1.057 | – |
| User-mean baseline | 0.962 | – |
| **SVD (20 factors)** | **0.943** | **0.728** |

**Top-10 ranking** (592 users, higher is better)

| Method | Precision@10 | Recall@10 | NDCG@10 | Hit rate | Coverage |
|---|---|---|---|---|---|
| Popularity | 0.056 | 0.045 | 0.069 | 31.8 % | 0.6 % |
| Content-based | 0.012 | 0.012 | 0.015 | 10.1 % | 9.0 % |
| Collaborative (SVD) | **0.074** | **0.059** | **0.094** | 39.4 % | 5.0 % |
| **Hybrid** | 0.072 | 0.058 | 0.091 | **41.1 %** | 6.4 % |

**What the numbers say**

* Collaborative filtering beats the popularity baseline by **~35 % NDCG** and finds at least one hidden favourite for 39 % of users.
* The **hybrid** keeps almost all of that accuracy, reaches the **most users (41 % hit rate)** and recommends a wider part of the catalogue.
* Content-based alone scores low on this metric (it can't know what's popular *right now*), but it's what makes "similar movies"
  on-topic and what handles movies nobody has rated yet.
* The number of SVD factors was tuned on this evaluation (NDCG@10 on a 300-user subset): 10 → 0.084, **20 → 0.086**, 50 → 0.079,
  100 → 0.057 — more factors start memorising the training ratings instead of learning taste.

## 🖼️ Movie posters (optional)

1. Create a free account at [themoviedb.org](https://www.themoviedb.org/) → *Settings → API* and copy the API key (v3) or the read access token (v4).
2. Provide it as an environment variable, or in `.streamlit/secrets.toml` (git-ignored):

```toml
TMDB_API_KEY = "your-key"
```

Without a key the app still works and shows coloured placeholder cards with IMDb / TMDB links.

## ☁️ Deploy (free)

1. Fork this repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) → *New app* → choose the repo, branch `main`, file `app.py`.
3. *(Optional)* add `TMDB_API_KEY` under *Advanced settings → Secrets*.

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest -m "not integration"   # 130 fast unit tests on a small hand-built dataset
pytest -m integration         # end-to-end checks on the real MovieLens data
```

The unit tests use a tiny dataset with obvious taste groups (sci-fi fans, romance fans, horror fans), so the expected
recommendations are known in advance. They cover the data loader (including a zip path-traversal check), every recommender, the evaluation
metrics, the CLI and the Streamlit app itself (via `streamlit.testing`). CI runs them on Python 3.10, 3.12 and 3.13.

## 📁 Project structure

```
movie-recommendation/
├── app.py                      # Streamlit web app
├── movie_recommender/
│   ├── data.py                 # download, load and clean MovieLens
│   ├── content.py              # content-based recommender
│   ├── collaborative.py        # SVD collaborative filtering + new-user fold-in
│   ├── hybrid.py               # weighted blend of both
│   ├── popularity.py           # Bayesian weighted rating
│   ├── search.py               # fuzzy title search
│   ├── engine.py               # one facade over every model
│   ├── evaluation.py           # offline metrics
│   ├── posters.py              # optional TMDB posters
│   └── cli.py                  # command-line interface
├── tests/                      # pytest suite
└── .github/workflows/tests.yml # CI
```

## 🛠️ Tech stack

Python · pandas · NumPy · SciPy (sparse matrices) · scikit-learn (TF-IDF, TruncatedSVD) · Streamlit · pytest · GitHub Actions

## 🙏 Data & license

Data: *F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4.*
[MovieLens](https://grouplens.org/datasets/movielens/) is provided by GroupLens Research for **non-commercial** use and is downloaded
at runtime, not stored in this repository. Posters come from [TMDB](https://www.themoviedb.org/); this product uses the TMDB API but is not endorsed or certified by TMDB.

Code: [MIT](LICENSE) © khushiYadav-01
