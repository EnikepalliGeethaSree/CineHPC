"""
Data preprocessing for the HPC recommendation system.

Reads the real MovieLens files in ``data/raw`` and writes to ``data/processed``:

  ratings_split.npz     train / validation / test ratings as (user_idx, item_idx, rating)
  content_features.npz  sparse movie content features (genres + tags + decade)
  catalog.json          item index -> movie info, user index -> MovieLens userId, statistics

The split is done per user (every user keeps ratings in train, validation and
test) with a fixed seed, so every training run and every evaluation uses
exactly the same data. Validation is used for tuning; test is only used for the
final reported numbers.

If the raw files are missing this script stops with an error: it never
invents data.

Usage:
    python preprocessing/data_preprocessor.py [--raw-dir data/raw] [--out-dir data/processed]
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Dict

import numpy as np
import pandas as pd
import scipy.sparse as sp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.movie_data import load_movie_catalog, catalog_records  # noqa: E402
from preprocessing.feature_engineering import build_content_features, feature_summary  # noqa: E402

logger = logging.getLogger("preprocess")


class DataPreprocessor:
    def __init__(
        self,
        raw_data_dir: str = os.path.join(PROJECT_ROOT, "data", "raw"),
        processed_data_dir: str = os.path.join(PROJECT_ROOT, "data", "processed"),
        val_fraction: float = 0.1,
        test_fraction: float = 0.2,
        seed: int = 42,
    ):
        self.raw_data_dir = raw_data_dir
        self.processed_data_dir = processed_data_dir
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        self.seed = seed

    # ------------------------------------------------------------------ load
    def load_movielens_data(self):
        movies_file = os.path.join(self.raw_data_dir, "movies.csv")
        ratings_file = os.path.join(self.raw_data_dir, "ratings.csv")
        missing = [f for f in (movies_file, ratings_file) if not os.path.exists(f)]
        if missing:
            raise FileNotFoundError(
                "MovieLens files not found: " + ", ".join(missing)
                + "\nDownload them first:  python scripts/download_data.py"
            )
        movies = load_movie_catalog(self.raw_data_dir)
        ratings = pd.read_csv(ratings_file)
        tags_file = os.path.join(self.raw_data_dir, "tags.csv")
        tags = pd.read_csv(tags_file) if os.path.exists(tags_file) else None
        logger.info(
            "Loaded %d movies, %d ratings, %d tags",
            len(movies), len(ratings), 0 if tags is None else len(tags),
        )
        return movies, ratings, tags

    # ----------------------------------------------------------------- split
    def split_per_user(self, user_idx: np.ndarray):
        """Return an array with 0=train, 1=validation, 2=test for each rating."""
        rng = np.random.default_rng(self.seed)
        assignment = np.zeros(len(user_idx), dtype=np.int8)
        order = np.argsort(user_idx, kind="stable")
        boundaries = np.flatnonzero(np.diff(user_idx[order])) + 1
        for group in np.split(order, boundaries):
            n = len(group)
            perm = rng.permutation(group)
            n_test = int(round(n * self.test_fraction))
            n_val = int(round(n * self.val_fraction))
            # keep at least one training rating per user
            while n_test + n_val >= n and (n_test + n_val) > 0:
                if n_test >= n_val and n_test > 0:
                    n_test -= 1
                else:
                    n_val -= 1
            assignment[perm[:n_test]] = 2
            assignment[perm[n_test:n_test + n_val]] = 1
        return assignment

    # ------------------------------------------------------------------- run
    def preprocess_data(self) -> Dict:
        t0 = time.time()
        os.makedirs(self.processed_data_dir, exist_ok=True)
        movies, ratings, tags = self.load_movielens_data()

        # Item index = position in movies.csv (all movies, rated or not, so the
        # content model can also recommend movies nobody has rated yet).
        unknown = set(ratings["movieId"]) - set(movies["movieId"])
        if unknown:
            logger.warning("Dropping %d ratings for movies not in movies.csv", ratings["movieId"].isin(unknown).sum())
            ratings = ratings[~ratings["movieId"].isin(unknown)]

        item_movie_ids = movies["movieId"].to_numpy()
        item_index = pd.Series(np.arange(len(item_movie_ids)), index=item_movie_ids)
        user_ids = np.sort(ratings["userId"].unique())
        user_index = pd.Series(np.arange(len(user_ids)), index=user_ids)

        u = user_index.loc[ratings["userId"].to_numpy()].to_numpy().astype(np.int32)
        i = item_index.loc[ratings["movieId"].to_numpy()].to_numpy().astype(np.int32)
        r = ratings["rating"].to_numpy().astype(np.float32)

        split = self.split_per_user(u)
        arrays = {}
        for name, code in (("train", 0), ("val", 1), ("test", 2)):
            mask = split == code
            arrays[f"{name}_users"] = u[mask]
            arrays[f"{name}_items"] = i[mask]
            arrays[f"{name}_ratings"] = r[mask]
        np.savez_compressed(os.path.join(self.processed_data_dir, "ratings_split.npz"), **arrays)

        features, feature_names = build_content_features(movies, tags, item_movie_ids)
        sp.save_npz(os.path.join(self.processed_data_dir, "content_features.npz"), features)

        n_users, n_items, n_ratings = len(user_ids), len(item_movie_ids), len(r)
        stats = {
            "n_users": int(n_users),
            "n_items": int(n_items),
            "n_rated_items": int(len(np.unique(i))),
            "n_ratings": int(n_ratings),
            "n_train": int((split == 0).sum()),
            "n_val": int((split == 1).sum()),
            "n_test": int((split == 2).sum()),
            "density_percent": round(100.0 * n_ratings / (n_users * n_items), 4),
            "rating_mean": float(r.mean()),
            "rating_std": float(r.std()),
            "rating_min": float(r.min()),
            "rating_max": float(r.max()),
            "split": {"val_fraction": self.val_fraction, "test_fraction": self.test_fraction,
                      "seed": self.seed, "strategy": "random per-user"},
        }
        stats.update(feature_summary(feature_names))

        catalog = {
            "source": "MovieLens ml-latest-small (GroupLens)",
            "stats": stats,
            "user_ids": [int(x) for x in user_ids],
            "items": catalog_records(movies),
            "feature_names": feature_names,
        }
        with open(os.path.join(self.processed_data_dir, "catalog.json"), "w", encoding="utf-8") as f:
            json.dump(catalog, f, ensure_ascii=False)

        logger.info("Preprocessing finished in %.2fs -> %s", time.time() - t0, self.processed_data_dir)
        return stats


def main():
    parser = argparse.ArgumentParser(description="Preprocess MovieLens data")
    parser.add_argument("--raw-dir", default=os.path.join(PROJECT_ROOT, "data", "raw"))
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "data", "processed"))
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    stats = DataPreprocessor(args.raw_dir, args.out_dir, args.val_fraction, args.test_fraction, args.seed).preprocess_data()

    print("\n" + "=" * 70)
    print("PREPROCESSING SUMMARY")
    print("=" * 70)
    print(f"Users:            {stats['n_users']}")
    print(f"Movies:           {stats['n_items']} ({stats['n_rated_items']} with ratings)")
    print(f"Ratings:          {stats['n_ratings']}  (density {stats['density_percent']}%)")
    print(f"Train/Val/Test:   {stats['n_train']} / {stats['n_val']} / {stats['n_test']}")
    print(f"Content features: {stats['n_features']} "
          f"({stats['n_genre_features']} genres, {stats['n_tag_features']} tags, {stats['n_decade_features']} decades)")
    print("=" * 70)


if __name__ == "__main__":
    main()
