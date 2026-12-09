"""Smoke tests that run the Streamlit app headlessly against the fixture dataset."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(movielens_dir, monkeypatch):
    monkeypatch.setenv("MOVIELENS_DATA_DIR", str(movielens_dir))
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    import streamlit as st

    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def markdown_text(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_app_loads_with_all_tabs(app):
    assert [t.label for t in app.tabs] == [
        "Similar movies", "Rate & discover", "MovieLens user", "Top charts", "How it works",
    ]
    assert app.title[0].value.endswith("Movie Recommender")


def test_strict_min_ratings_shows_empty_state(app):
    # No fixture movie has 100 ratings, so every list is empty and explains why.
    app.sidebar.slider(key="min_ratings").set_value(100).run()
    assert not app.exception
    assert any("No movies match" in i.value for i in app.info)


def test_similar_movies_render_cards(app):
    app.sidebar.slider(key="min_ratings").set_value(0).run()
    app.selectbox(key="similar_movie").set_value(1).run()
    assert not app.exception
    text = markdown_text(app)
    assert "Because you liked **Star Voyage (1977)**" in "\n".join(c.value for c in app.caption)
    assert "Star Voyage II" in text and "Match" in text


def test_rate_and_discover(app):
    app.sidebar.slider(key="min_ratings").set_value(0).run()
    app.multiselect(key="rate_movies").set_value([5, 6]).run()
    app.slider(key="rating_5").set_value(5.0)
    app.button(key="rate_button").click().run()
    assert not app.exception
    text = "\n".join(m.value for m in app.tabs[1].markdown)  # only the "Rate & discover" tab
    assert "Notebook of Hearts" in text and "Summer Kiss" in text
    assert "Predicted" not in text and "Match" in text


def test_evaluation_button(app):
    app.button(key="eval_button").click().run()
    assert not app.exception
    assert len(app.dataframe) == 1
    assert list(app.dataframe[0].value.index) == ["popularity", "content", "collaborative", "hybrid"]


def test_rate_without_movies_falls_back_to_popular(app):
    app.button(key="rate_button").click().run()
    assert any("Pick at least one movie" in w.value for w in app.warning)


def test_user_tab_and_methods(app):
    app.sidebar.slider(key="min_ratings").set_value(0).run()
    for method in ("hybrid", "content", "collaborative"):
        app.sidebar.radio(key="method").set_value(method).run()
        assert not app.exception, method
    assert "Robot Dawn" in markdown_text(app)


def test_charts_genre_filter(app):
    app.selectbox(key="chart_genre").set_value("Horror").run()
    assert not app.exception
    assert "Haunted Manor" in markdown_text(app)


def test_posters_disabled_message(app):
    assert any("Posters off" in i.value for i in app.sidebar.info)
