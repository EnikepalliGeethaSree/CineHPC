"""
Movie catalogue utilities.

Builds the movie catalogue (title, year, genres, external ids) from the real
MovieLens files ``movies.csv`` and ``links.csv``. Nothing in here is
synthetic: every title and genre comes straight from the dataset.
"""

import os
import re
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")
NO_GENRE = "(no genres listed)"


def parse_title(raw_title: str):
    """Split 'Toy Story (1995)' into ('Toy Story', 1995).

    MovieLens stores articles at the end ('Matrix, The (1999)'); those are
    moved back to the front for display ('The Matrix').
    """
    raw_title = str(raw_title).strip()
    year: Optional[int] = None
    match = _YEAR_RE.search(raw_title)
    if match:
        year = int(match.group(1))
        raw_title = raw_title[: match.start()].strip()

    for article in ("The", "A", "An", "Les", "La", "Le", "Il", "Das", "Der", "Die", "El"):
        suffix = f", {article}"
        if raw_title.endswith(suffix):
            raw_title = f"{article} {raw_title[: -len(suffix)]}"
            break
        # Titles like 'Shawshank Redemption, The (a.k.a. ...)' keep the alias part
        alias = f", {article} ("
        if alias in raw_title:
            head, tail = raw_title.split(alias, 1)
            raw_title = f"{article} {head} ({tail}"
            break
    return raw_title, year


def split_genres(genres: str) -> List[str]:
    if not isinstance(genres, str) or genres == NO_GENRE:
        return []
    return [g for g in genres.split("|") if g]


def load_movie_catalog(raw_data_dir: str) -> pd.DataFrame:
    """Return one row per movie with clean title, year, genres and links."""
    movies = pd.read_csv(os.path.join(raw_data_dir, "movies.csv"))
    links_path = os.path.join(raw_data_dir, "links.csv")
    if os.path.exists(links_path):
        links = pd.read_csv(links_path, dtype={"imdbId": str})
        movies = movies.merge(links, on="movieId", how="left")
    else:
        movies["imdbId"] = None
        movies["tmdbId"] = np.nan

    parsed = movies["title"].map(parse_title)
    movies["clean_title"] = parsed.map(lambda t: t[0])
    movies["year"] = parsed.map(lambda t: t[1])
    movies["genre_list"] = movies["genres"].map(split_genres)
    return movies


def catalog_records(movies: pd.DataFrame) -> List[Dict]:
    """Convert the catalogue to JSON-serialisable records."""
    records = []
    for row in movies.itertuples(index=False):
        tmdb = getattr(row, "tmdbId", np.nan)
        imdb = getattr(row, "imdbId", None)
        records.append({
            "movie_id": int(row.movieId),
            "title": row.clean_title,
            "original_title": row.title,
            "year": int(row.year) if row.year is not None and not pd.isna(row.year) else None,
            "genres": list(row.genre_list),
            "tmdb_id": int(tmdb) if tmdb is not None and not pd.isna(tmdb) else None,
            "imdb_id": str(imdb) if isinstance(imdb, str) and imdb else None,
        })
    return records
