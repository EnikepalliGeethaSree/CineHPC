"""
Content features for the content-based part of the hybrid recommender.

Each movie is described by
  * its genres (one-hot, weight ``genre_weight``),
  * user-applied tags from tags.csv (TF-IDF over tags used on >= 2 movies),
  * its release decade (one-hot, weight ``decade_weight``).

The three blocks are stacked and every row is L2-normalised, so the dot
product of two rows is their cosine similarity.
"""

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)


def _normalise_tag(tag: str) -> str:
    return "_".join(str(tag).strip().lower().split())


def build_content_features(
    movies: pd.DataFrame,
    tags: pd.DataFrame,
    item_movie_ids: np.ndarray,
    genre_weight: float = 1.0,
    tag_weight: float = 0.6,
    decade_weight: float = 0.3,
    min_tag_movies: int = 2,
) -> Tuple[sp.csr_matrix, List[str]]:
    """Build an (n_items x n_features) sparse, row-normalised feature matrix.

    ``item_movie_ids[i]`` is the MovieLens movieId of item index ``i``.
    """
    movies = movies.set_index("movieId").reindex(item_movie_ids)
    n_items = len(item_movie_ids)

    # Genres
    all_genres = sorted({g for gl in movies["genre_list"] for g in gl})
    genre_pos = {g: j for j, g in enumerate(all_genres)}
    rows, cols = [], []
    for i, gl in enumerate(movies["genre_list"]):
        for g in gl:
            rows.append(i)
            cols.append(genre_pos[g])
    genre_mat = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_items, len(all_genres))
    )
    genre_mat = normalize(genre_mat) * genre_weight

    # Tags (TF-IDF over the bag of tags each movie received)
    tag_names: List[str] = []
    if tags is not None and len(tags):
        t = tags.dropna(subset=["tag"]).copy()
        t["tag_norm"] = t["tag"].map(_normalise_tag)
        docs_series = t.groupby("movieId")["tag_norm"].apply(lambda s: " ".join(s))
        docs = [docs_series.get(mid, "") for mid in item_movie_ids]
        vectorizer = TfidfVectorizer(
            token_pattern=r"[^ ]+", min_df=min_tag_movies, sublinear_tf=True, dtype=np.float32
        )
        try:
            tag_mat = vectorizer.fit_transform(docs)
            tag_names = [f"tag:{n}" for n in vectorizer.get_feature_names_out()]
            tag_mat = normalize(tag_mat) * tag_weight
        except ValueError:  # vocabulary empty
            tag_mat = sp.csr_matrix((n_items, 0), dtype=np.float32)
    else:
        tag_mat = sp.csr_matrix((n_items, 0), dtype=np.float32)

    # Decade
    years = movies["year"].to_numpy(dtype=float)
    decades = sorted({int(y // 10 * 10) for y in years if not np.isnan(y)})
    decade_pos = {d: j for j, d in enumerate(decades)}
    d_rows, d_cols = [], []
    for i, y in enumerate(years):
        if not np.isnan(y):
            d_rows.append(i)
            d_cols.append(decade_pos[int(y // 10 * 10)])
    decade_mat = sp.csr_matrix(
        (np.full(len(d_rows), decade_weight, dtype=np.float32), (d_rows, d_cols)),
        shape=(n_items, len(decades)),
    )

    features = sp.hstack([genre_mat, tag_mat, decade_mat], format="csr", dtype=np.float32)
    features = normalize(features).astype(np.float32)
    names = [f"genre:{g}" for g in all_genres] + tag_names + [f"decade:{d}s" for d in decades]

    logger.info(
        "Content features: %d items x %d features (%d genres, %d tags, %d decades), nnz=%d",
        n_items, features.shape[1], len(all_genres), len(tag_names), len(decades), features.nnz,
    )
    return features, names


def feature_summary(names: List[str]) -> Dict[str, int]:
    return {
        "n_features": len(names),
        "n_genre_features": sum(n.startswith("genre:") for n in names),
        "n_tag_features": sum(n.startswith("tag:") for n in names),
        "n_decade_features": sum(n.startswith("decade:") for n in names),
    }
