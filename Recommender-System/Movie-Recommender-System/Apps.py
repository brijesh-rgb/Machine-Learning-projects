"""Fully self-contained Streamlit Movie Recommender System (`Apps.py`).

Just deploy `Apps.py` + `requirements.txt` — no manual notebook run or `.pkl`
upload required! On first launch, if `movie_list.pkl` is not present, this app
automatically:
  1. Checks for local `tmdb_5000_movies.csv` + `tmdb_5000_credits.csv`.
  2. Otherwise downloads the TMDB 5000 dataset via `kagglehub` (matching the
     original notebook), with an automatic public GitHub raw CSV fallback.
  3. Runs the fixed content-based preprocessing pipeline (lowercasing and
     Porter stemming *before* vectorization, fixing the notebook's order bug).
  4. Saves `movie_list.pkl` locally (best-effort) so future restarts are instant.
  5. Builds a lightweight sparse `CountVectorizer` index in memory (no huge
     185 MB `similarity.pkl` needed — avoids GitHub's 100 MB file limit).

Optional: Add `TMDB_API_KEY` in Streamlit Secrets (or the sidebar) to fetch
live movie posters. Even without an API key, ratings, years, genres, plot
overviews, and styled placeholder cards work out of the box.
"""

from __future__ import annotations

import ast
import html
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #1b2238 0%, #0e1117 55%);
    }
    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #ff4b4b, #ff9a3c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .hero-subtitle {
        color: #b0b8c9;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .movie-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 14px;
        padding: 0.75rem;
        transition: transform 0.2s ease, border-color 0.2s ease;
        margin-bottom: 0.6rem;
    }
    .movie-card:hover {
        transform: translateY(-4px);
        border-color: rgba(255, 75, 75, 0.55);
    }
    .poster-placeholder {
        width: 100%;
        aspect-ratio: 2 / 3;
        border-radius: 10px;
        background: linear-gradient(145deg, #1f263b 0%, #141824 100%);
        border: 1px dashed rgba(255, 255, 255, 0.16);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 1rem;
        text-align: center;
        color: #d6dceb;
        box-sizing: border-box;
    }
    .poster-placeholder .icon {
        font-size: 2.4rem;
        margin-bottom: 0.6rem;
        opacity: 0.85;
    }
    .poster-placeholder .ph-title {
        font-size: 0.95rem;
        font-weight: 600;
        line-height: 1.3;
    }
    .movie-title {
        font-size: 1.0rem;
        font-weight: 700;
        color: #f5f7fc;
        margin-top: 0.65rem;
        margin-bottom: 0.25rem;
        min-height: 2.6rem;
        line-height: 1.3;
    }
    .meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin-top: 0.25rem;
        margin-bottom: 0.35rem;
    }
    .badge {
        display: inline-block;
        padding: 0.15rem 0.5rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
    }
    .badge-match {
        background: rgba(255, 75, 75, 0.18);
        color: #ff8a8a;
        border: 1px solid rgba(255, 75, 75, 0.35);
    }
    .badge-rating {
        background: rgba(250, 204, 21, 0.15);
        color: #fde047;
        border: 1px solid rgba(250, 204, 21, 0.35);
    }
    .badge-year {
        background: rgba(148, 163, 184, 0.15);
        color: #cbd5e1;
        border: 1px solid rgba(148, 163, 184, 0.3);
    }
    .poster-img {
        width: 100%;
        aspect-ratio: 2 / 3;
        object-fit: cover;
        border-radius: 10px;
        display: block;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

APP_DIR = Path(__file__).resolve().parent
MOVIE_LIST_PATH = APP_DIR / "movie_list.pkl"
SIMILARITY_PATH = APP_DIR / "similarity.pkl"
LOCAL_MOVIES_CSV = APP_DIR / "tmdb_5000_movies.csv"
LOCAL_CREDITS_CSV = APP_DIR / "tmdb_5000_credits.csv"

GITHUB_RAW_MOVIES_URL = (
    "https://raw.githubusercontent.com/missvicki/TMDb-movie-data/master/tmdb_5000_movies.csv"
)
GITHUB_RAW_CREDITS_URL = (
    "https://raw.githubusercontent.com/missvicki/TMDb-movie-data/master/tmdb_5000_credits.csv"
)

TMDB_API_BASE = "https://api.themoviedb.org/3/movie"
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w500"


# ---------------------------------------------------------------------------
# Automatic Dataset Download & Preprocessing Pipeline
# ---------------------------------------------------------------------------
def _safe_parse_names(obj: Any, limit: int | None = None) -> list[str]:
    """Safely parse JSON-like list of dicts and extract `name` fields."""
    if not isinstance(obj, str):
        return []
    try:
        items = ast.literal_eval(obj)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(items, list):
        return []
    names = [str(i["name"]) for i in items if isinstance(i, dict) and i.get("name")]
    return names[:limit] if limit is not None else names


def _safe_parse_director(obj: Any) -> list[str]:
    """Extract the first Director name from the TMDB `crew` JSON string."""
    if not isinstance(obj, str):
        return []
    try:
        items = ast.literal_eval(obj)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(items, list):
        return []
    for item in items:
        if isinstance(item, dict) and item.get("job") == "Director" and item.get("name"):
            return [str(item["name"])]
    return []


def _download_raw_csvs() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load raw TMDB 5000 CSVs from local disk, KaggleHub, or public GitHub."""
    errors: list[str] = []

    # 1. Local CSVs right next to Apps.py
    if LOCAL_MOVIES_CSV.exists() and LOCAL_CREDITS_CSV.exists():
        movies_df = pd.read_csv(LOCAL_MOVIES_CSV)
        credits_df = pd.read_csv(LOCAL_CREDITS_CSV)
        return movies_df, credits_df, "local CSV files"

    # 2. KaggleHub (same source as the original Colab notebook)
    try:
        import kagglehub

        dataset_dir = Path(kagglehub.dataset_download("tmdb/tmdb-movie-metadata"))
        m_path = dataset_dir / "tmdb_5000_movies.csv"
        c_path = dataset_dir / "tmdb_5000_credits.csv"
        if m_path.exists() and c_path.exists():
            return pd.read_csv(m_path), pd.read_csv(c_path), "KaggleHub (`tmdb/tmdb-movie-metadata`)"
        errors.append("KaggleHub download succeeded, but CSV files were not found in folder.")
    except Exception as exc:
        errors.append(f"KaggleHub: {exc}")

    # 3. Public GitHub raw CSV fallback (works without Kaggle credentials)
    try:
        movies_df = pd.read_csv(GITHUB_RAW_MOVIES_URL)
        credits_df = pd.read_csv(GITHUB_RAW_CREDITS_URL)
        return movies_df, credits_df, "public GitHub mirror (`missvicki/TMDb-movie-data`)"
    except Exception as exc:
        errors.append(f"GitHub fallback: {exc}")

    raise RuntimeError(
        "Could not automatically obtain the TMDB 5000 dataset.\n\n"
        + "\n".join(f"- {e}" for e in errors)
    )


def _preprocess_tmdb(movies_raw: pd.DataFrame, credits_raw: pd.DataFrame) -> pd.DataFrame:
    """Run the fixed content-based preprocessing pipeline from the notebook."""
    merged = movies_raw.merge(credits_raw, on="title")

    # Preserve extra display metadata if present in tmdb_5000_movies.csv
    keep_cols = ["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]
    extra_cols = [c for c in ("release_date", "vote_average") if c in merged.columns]
    df = merged[keep_cols + extra_cols].copy()

    # Keep human-readable metadata for cards (works even without TMDB API key)
    df["overview_text"] = df["overview"].fillna("").astype(str)
    genres_readable = df["genres"].apply(_safe_parse_names)
    df["genres_list"] = genres_readable

    if "release_date" in df.columns:
        df["year"] = df["release_date"].fillna("").astype(str).str[:4]
    else:
        df["year"] = ""

    if "vote_average" in df.columns:
        df["rating"] = pd.to_numeric(df["vote_average"], errors="coerce")
    else:
        df["rating"] = np.nan

    # Feature extraction for content-based similarity
    keywords = df["keywords"].apply(_safe_parse_names)
    cast = df["cast"].apply(lambda x: _safe_parse_names(x, limit=3))
    crew = df["crew"].apply(_safe_parse_director)
    overview_tokens = df["overview_text"].apply(lambda x: x.split())

    def _compact(lst: list[str]) -> list[str]:
        return [item.replace(" ", "") for item in lst]

    combined_tags = (
        overview_tokens
        + genres_readable.apply(_compact)
        + keywords.apply(_compact)
        + cast.apply(_compact)
        + crew.apply(_compact)
    )

    # Lowercase and stem BEFORE CountVectorizer (fixes notebook cell order bug)
    stemmer = PorterStemmer()
    df["tags"] = combined_tags.apply(
        lambda tokens: " ".join(stemmer.stem(word.lower()) for word in tokens)
    )

    result = df[
        ["movie_id", "title", "tags", "overview_text", "genres_list", "year", "rating"]
    ].copy()
    result["title"] = result["title"].fillna("").astype(str)
    result = result[result["title"].str.strip() != ""]
    result = result.drop_duplicates(subset=["title"], keep="first").reset_index(drop=True)
    return result


# ---------------------------------------------------------------------------
# Data & Model Loading (Cached)
# ---------------------------------------------------------------------------
def get_tmdb_api_key() -> str:
    """Resolve optional TMDB API key from Streamlit secrets or environment."""
    try:
        secret_key = st.secrets.get("TMDB_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.getenv("TMDB_API_KEY", "").strip()


@st.cache_resource(show_spinner="Preparing movie dataset (first run downloads & builds index)...")
def load_or_build_movies() -> tuple[pd.DataFrame, str]:
    """Load `movie_list.pkl` if available; otherwise auto-download and build it."""
    if MOVIE_LIST_PATH.exists():
        with open(MOVIE_LIST_PATH, "rb") as f:
            raw = pickle.load(f)
        if isinstance(raw, pd.DataFrame):
            df = raw.copy()
        elif isinstance(raw, dict):
            df = pd.DataFrame(raw)
        else:
            raise TypeError(f"Unsupported movie_list.pkl type: {type(raw).__name__}")

        if {"movie_id", "title"}.issubset(df.columns):
            df["title"] = df["title"].fillna("").astype(str)
            df = df[df["title"].str.strip() != ""].reset_index(drop=True)
            return df, "local `movie_list.pkl`"

    # Auto-build from raw TMDB CSVs
    movies_raw, credits_raw, source_label = _download_raw_csvs()
    df = _preprocess_tmdb(movies_raw, credits_raw)

    # Best-effort disk cache so future restarts are instant
    try:
        with open(MOVIE_LIST_PATH, "wb") as f:
            pickle.dump(df, f)
    except OSError:
        pass

    return df, f"auto-built from {source_label}"


@st.cache_resource(show_spinner="Loading similarity matrix...")
def load_similarity_matrix(path_str: str) -> np.ndarray:
    """Load precomputed `similarity.pkl` matrix if present."""
    with open(path_str, "rb") as f:
        return np.asarray(pickle.load(f))


@st.cache_resource(show_spinner="Building lightweight recommender index...")
def build_sparse_vectors(tags_tuple: tuple[str, ...]):
    """Build sparse CountVectorizer matrix from movie tags (low RAM)."""
    cv = CountVectorizer(max_features=5000, stop_words="english")
    return cv.fit_transform(tags_tuple)


def load_artifacts() -> tuple[pd.DataFrame, str, Any, str]:
    """Load movies and recommender index, auto-building everything if needed."""
    try:
        movies, source_label = load_or_build_movies()
    except Exception as exc:
        st.error(f"Failed to prepare movie dataset automatically:\n\n{exc}")
        st.stop()

    if SIMILARITY_PATH.exists():
        try:
            sim_matrix = load_similarity_matrix(str(SIMILARITY_PATH))
            if sim_matrix.shape[0] == len(movies):
                return movies, "matrix", sim_matrix, source_label
        except Exception:
            pass

    if "tags" not in movies.columns:
        st.error(
            "`movie_list.pkl` does not contain a `tags` column and no matching "
            "`similarity.pkl` was found. Delete `movie_list.pkl` and restart the app "
            "so `Apps.py` can rebuild it automatically."
        )
        st.stop()

    vectors = build_sparse_vectors(tuple(movies["tags"].fillna("").astype(str).tolist()))
    return movies, "sparse", vectors, source_label


# ---------------------------------------------------------------------------
# Optional TMDB Live Poster Fetching (with graceful fallback)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_tmdb_poster_details(movie_id: int, api_key: str) -> dict[str, Any]:
    """Fetch poster URL and optional fresh metadata from TMDB API."""
    empty: dict[str, Any] = {
        "poster_url": None,
        "rating": None,
        "year": None,
        "overview": "",
        "genres": [],
    }
    if not api_key:
        return empty

    try:
        response = requests.get(
            f"{TMDB_API_BASE}/{movie_id}",
            params={"api_key": api_key, "language": "en-US"},
            timeout=(3, 5),
        )
        if response.status_code != 200:
            return empty
        data = response.json()
    except (requests.RequestException, ValueError):
        return empty

    poster_path = data.get("poster_path")
    release_date = data.get("release_date") or ""
    vote_avg = data.get("vote_average")

    return {
        "poster_url": f"{TMDB_IMG_BASE}{poster_path}" if poster_path else None,
        "rating": round(float(vote_avg), 1) if vote_avg else None,
        "year": release_date[:4] if len(release_date) >= 4 else None,
        "overview": data.get("overview") or "",
        "genres": [g["name"] for g in data.get("genres", []) if g.get("name")],
    }


def get_merged_details(row: pd.Series, api_key: str) -> dict[str, Any]:
    """Merge local dataset metadata with optional live TMDB API details."""
    local_rating_raw = row.get("rating", None)
    local_rating = (
        round(float(local_rating_raw), 1)
        if local_rating_raw is not None and pd.notna(local_rating_raw) and float(local_rating_raw) > 0
        else None
    )
    local_year = str(row.get("year", "") or "").strip() or None
    local_overview = str(row.get("overview_text", "") or "").strip()
    local_genres_raw = row.get("genres_list", None)
    local_genres = list(local_genres_raw) if isinstance(local_genres_raw, (list, tuple)) else []

    tmdb = fetch_tmdb_poster_details(int(row["movie_id"]), api_key) if api_key else {}

    return {
        "poster_url": tmdb.get("poster_url"),
        "rating": tmdb.get("rating") or local_rating,
        "year": tmdb.get("year") or local_year,
        "overview": tmdb.get("overview") or local_overview,
        "genres": tmdb.get("genres") or local_genres,
    }


# ---------------------------------------------------------------------------
# Recommendation Engine
# ---------------------------------------------------------------------------
def get_recommendations(
    selected_title: str,
    movies: pd.DataFrame,
    mode: str,
    model_data: Any,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Return top-N similar movies with similarity score and row metadata."""
    matches = movies.index[movies["title"] == selected_title].tolist()
    if not matches:
        return []

    movie_index = matches[0]
    if mode == "matrix":
        distances = model_data[movie_index]
    else:
        distances = cosine_similarity(model_data[movie_index], model_data).ravel()

    ranked = sorted(enumerate(distances), key=lambda x: float(x[1]), reverse=True)

    results: list[dict[str, Any]] = []
    seen_titles = {selected_title.casefold()}

    for idx, score in ranked:
        if idx == movie_index:
            continue
        row = movies.iloc[idx]
        title = str(row["title"])
        title_key = title.casefold()
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)

        results.append(
            {
                "movie_id": int(row["movie_id"]),
                "title": title,
                "score": float(score),
                "row": row,
            }
        )
        if len(results) >= top_n:
            break

    return results


# ---------------------------------------------------------------------------
# UI Rendering Helpers
# ---------------------------------------------------------------------------
def render_movie_card(movie: dict[str, Any], details: dict[str, Any]) -> None:
    """Render a styled recommendation card with poster or placeholder."""
    safe_title = html.escape(movie["title"])
    match_pct = max(0, min(100, round(movie["score"] * 100)))

    if details["poster_url"]:
        poster_html = (
            f'<img class="poster-img" src="{html.escape(details["poster_url"])}" '
            f'alt="{safe_title} poster" loading="lazy">'
        )
    else:
        poster_html = (
            '<div class="poster-placeholder">'
            '<div class="icon">🎞️</div>'
            f'<div class="ph-title">{safe_title}</div>'
            "</div>"
        )

    badges = [f'<span class="badge badge-match">{match_pct}% match</span>']
    if details["rating"]:
        badges.append(f'<span class="badge badge-rating">⭐ {details["rating"]}</span>')
    if details["year"]:
        badges.append(f'<span class="badge badge-year">{html.escape(details["year"])}</span>')

    card_html = (
        '<div class="movie-card">'
        f"{poster_html}"
        f'<div class="movie-title">{safe_title}</div>'
        f'<div class="meta-row">{"".join(badges)}</div>'
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)

    if details["overview"] or details["genres"]:
        with st.expander("Details"):
            if details["genres"]:
                st.caption(" • ".join(details["genres"]))
            if details["overview"]:
                st.write(details["overview"])


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main() -> None:
    movies, mode, model_data, data_source = load_artifacts()
    env_or_secret_key = get_tmdb_api_key()

    # Sidebar
    with st.sidebar:
        st.header("Settings")
        top_n = st.slider("Number of recommendations", min_value=3, max_value=10, value=5)

        st.divider()
        st.subheader("TMDB Posters (Optional)")
        if env_or_secret_key:
            api_key = env_or_secret_key
            st.success("TMDB API key loaded from secrets/env.")
        else:
            api_key = st.text_input(
                "Enter TMDB API key",
                type="password",
                placeholder="Paste v3 API key for posters",
                help=(
                    "Optional. Ratings, years, genres, and plot summaries already "
                    "load automatically without a key."
                ),
            ).strip()
            if not api_key:
                st.caption("No key set — showing styled placeholder cards.")

        st.divider()
        st.subheader("System Info")
        st.caption(f"Movies loaded: **{len(movies):,}**")
        st.caption(f"Data source: {data_source}")
        engine_label = (
            "Precomputed `similarity.pkl`"
            if mode == "matrix"
            else "Live sparse cosine similarity (`tags`)"
        )
        st.caption(f"Engine: {engine_label}")

        if st.button("Rebuild movie index", use_container_width=True):
            try:
                if MOVIE_LIST_PATH.exists():
                    MOVIE_LIST_PATH.unlink()
            except OSError:
                pass
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()

    # Header
    st.markdown('<div class="hero-title">🎬 Movie Recommender System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-subtitle">'
        "Pick a movie you enjoyed and discover similar films based on plot, genres, "
        "keywords, cast, and director."
        "</div>",
        unsafe_allow_html=True,
    )

    # Search / Select Movie
    movie_titles = sorted(movies["title"].unique().tolist())
    default_index = movie_titles.index("Avatar") if "Avatar" in movie_titles else 0

    col_select, col_btn = st.columns([4, 1], vertical_alignment="bottom")
    with col_select:
        selected_movie = st.selectbox(
            "Select or search a movie",
            options=movie_titles,
            index=default_index,
        )
    with col_btn:
        recommend_clicked = st.button("Recommend", type="primary", use_container_width=True)

    # Auto-show initial recommendations once or update when clicking Recommend
    if recommend_clicked or "last_movie" not in st.session_state:
        st.session_state["show_results"] = True
        st.session_state["last_movie"] = selected_movie

    if st.session_state.get("show_results") and st.session_state.get("last_movie"):
        active_movie = st.session_state["last_movie"]
        with st.spinner(f"Finding movies similar to {active_movie}..."):
            recommendations = get_recommendations(
                active_movie, movies, mode, model_data, top_n=top_n
            )

        if not recommendations:
            st.warning(f"No recommendations found for '{active_movie}'.")
            return

        # Selected movie summary card
        sel_row = movies.loc[movies["title"] == active_movie].iloc[0]
        sel_details = get_merged_details(sel_row, api_key)
        if sel_details["overview"] or sel_details["genres"] or sel_details["poster_url"]:
            with st.container(border=True):
                if sel_details["poster_url"]:
                    c_img, c_info = st.columns([1, 5])
                    with c_img:
                        st.image(sel_details["poster_url"], use_container_width=True)
                else:
                    c_info = st.container()
                with c_info:
                    meta = []
                    if sel_details["year"]:
                        meta.append(sel_details["year"])
                    if sel_details["rating"]:
                        meta.append(f"⭐ {sel_details['rating']}")
                    if sel_details["genres"]:
                        meta.append(" • ".join(sel_details["genres"]))
                    st.markdown(f"### {active_movie}")
                    if meta:
                        st.caption("  |  ".join(meta))
                    if sel_details["overview"]:
                        st.write(sel_details["overview"])

        st.subheader(f"Top {len(recommendations)} movies similar to **{active_movie}**")

        cols_per_row = min(5, len(recommendations))
        for start in range(0, len(recommendations), cols_per_row):
            row_movies = recommendations[start : start + cols_per_row]
            cols = st.columns(cols_per_row)
            for col, rec in zip(cols, row_movies):
                with col:
                    details = get_merged_details(rec["row"], api_key)
                    render_movie_card(rec, details)


if __name__ == "__main__":
    main()
