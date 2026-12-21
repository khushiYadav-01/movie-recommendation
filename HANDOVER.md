# Handover

Everything needed to continue this project in a new session. Written 21 December 2026.
For what the project does and how to use it, read [README.md](README.md) first. This file covers current state, decisions and next steps.

## Current state

- The project is complete and working. All code is on `main`; there are no other branches and no unfinished work.
- 136 tests passed on a fresh clone on 21 December 2026 (Windows, Python 3.14). CI was green for the last code commit, `8a3b1dc`, on Python 3.10, 3.12 and 3.13, plus the real-data integration job.
- The app is **not deployed**. It only runs locally.
- No TMDB API key is configured, so movie cards show coloured placeholders. The poster code is tested only with fake responses, never against the live TMDB API.
- The project is listed as a case study in the separate `My_Portfolio` repository.

## Set up on a new machine or session

Windows PowerShell, one command at a time:

```powershell
git clone https://github.com/khushiYadav-01/movie-recommendation.git
cd movie-recommendation
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m streamlit run app.py
```

The app opens at http://localhost:8501. The first run downloads the dataset (about 1 MB) into `data/`, which is git-ignored.

Check that everything works:

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m movie_recommender similar "the matrx"
.venv\Scripts\python -m movie_recommender evaluate
```

The integration tests are skipped until the dataset is in `data/`, so run the app or a CLI command first. Expect 136 passed with the data, or 130 passed and 6 skipped without it.

## Where things are

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI, five tabs |
| `movie_recommender/engine.py` | `MovieRecommender`, the single entry point used by the app and the CLI. Tuned defaults are at the top |
| `movie_recommender/data.py` | Download, load and clean MovieLens |
| `movie_recommender/content.py` | Genres + tags + decade, cosine similarity |
| `movie_recommender/collaborative.py` | SVD on the rating matrix, new-user fold-in |
| `movie_recommender/hybrid.py` | Weighted blend of the two |
| `movie_recommender/popularity.py` | Weighted rating for the top charts |
| `movie_recommender/search.py` | Typo-tolerant title search |
| `movie_recommender/evaluation.py` | Time-based split and metrics |
| `movie_recommender/posters.py` | Optional TMDB posters, IMDb and TMDB links |
| `movie_recommender/cli.py` | Command line |
| `tests/conftest.py` | Small hand-made dataset with obvious taste groups, used by the unit tests |

## Decisions and why

| Decision | Reason |
|---|---|
| 20 SVD factors | Best NDCG@10 of 10, 20, 50 and 100. More factors overfit |
| `DEFAULT_ALPHA = 0.8` for personal picks | Collaborative scores are the stronger signal there. An alpha of 0.85 scored about the same as collaborative alone |
| `SIMILAR_ALPHA = 0.5` for similar movies | Chosen by looking at the results, not by a metric. An even blend stays on topic |
| Under 10 ratings, new users also get 0.5 | With 2 or 3 ratings, 0.8 gave generic popular movies |
| "Rate & discover" shows Match %, not predicted stars | With few ratings every predicted star value came out nearly the same |
| Similarity computed on demand | Avoids storing a 9,742 x 9,742 matrix or any pickle files |
| Dataset downloaded, not committed | Keeps the repository small. MovieLens is for non-commercial use |
| Download uses `requests` | On the original Windows machine, `curl` and `urllib` failed certificate checks for the GroupLens server |

If you change the tuned defaults, rerun `evaluate` and update the README tables.

## Known limitations

- Hybrid does not beat collaborative on accuracy (NDCG@10 0.091 against 0.094). Its advantages are hit rate (41.1 % against 39.4 %), coverage, and handling movies with no ratings.
- The factors and alpha were tuned on the same held-out ratings that the README reports, using 300 users. The reported scores may therefore be slightly optimistic. A separate validation split would fix this.
- Users who have rated thousands of movies, such as user 414, get weak recommendations because mostly obscure titles are left.
- Movie names can be cut off inside the cards when the browser window is narrow (around 800 px).
- The data ends in 2018, so newer movies are missing.

## Next steps, in suggested order

1. Deploy to Streamlit Community Cloud. The steps are in the README. Then add the live link to the README and the portfolio.
2. Add a TMDB key and check that real posters load.
3. Add natural-language search ("something like Inception but lighter") using embeddings of movie descriptions. The descriptions would have to come from TMDB, because MovieLens has none. Evaluate it against the current TF-IDF approach.
4. Add a "why this movie?" explanation written by an LLM, limited to real genres, tags and ratings.
5. Fix the narrow-window card titles, and add a validation split for tuning.

Steps 3 and 4 matter most for AI Engineer roles, since the project is currently classical machine learning only.

## Working rules

- Commit and push only as `khushiYadav-01`. Check with `git config user.name` before committing.
- Do not add co-author or AI attribution lines to commit messages.
- Make one commit per feature, and run the full test suite before pushing.
- Never commit `.env` or `.streamlit/secrets.toml`. Both are git-ignored.

## Prompt to start the new session

> Read HANDOVER.md and README.md in this repository. Set the project up, run all the tests and tell me the result. Then wait for me to choose the next step.
