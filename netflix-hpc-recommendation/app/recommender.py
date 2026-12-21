"""
Recommendation service used by the Flask app.

Wraps the trained HybridRecommendationModel and adds everything that is
about real-world identifiers: MovieLens userId / movieId mapping, the movie
catalogue, each user's rating history, and JSON-ready responses.

All data is loaded from the model directory written by hpc_training/train.py.
"""

import json
import logging
import os
from typing import Dict, List, Optional

import numpy as np
import scipy.sparse as sp

from hpc_training.hybrid_model import METHODS, HybridRecommendationModel

logger = logging.getLogger(__name__)


class UnknownMovieError(KeyError):
    pass


class UnknownUserError(KeyError):
    pass


class HybridRecommender:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.model = HybridRecommendationModel.load(model_dir)
        with open(os.path.join(model_dir, "metadata.json"), "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.interactions = sp.load_npz(os.path.join(model_dir, "interactions.npz")).tocsr()
        self.metrics = self._optional_json("metrics.json")
        self.run_info = self._optional_json("run_info.json")

        self.items: List[Dict] = self.metadata["items"]
        self.user_ids: List[int] = self.metadata["user_ids"]
        self.user_index = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.movie_index = {it["movie_id"]: idx for idx, it in enumerate(self.items)}

        # Real per-movie statistics from all known ratings.
        by_item = self.interactions.tocsc()
        self.item_n_ratings = np.diff(by_item.indptr)
        sums = np.asarray(by_item.sum(axis=0)).ravel()
        self.item_avg_rating = np.divide(sums, self.item_n_ratings,
                                         out=np.zeros_like(sums), where=self.item_n_ratings > 0)
        self._titles_lower = [(it["title"] + " " + it["original_title"]).lower() for it in self.items]
        self.genres = sorted({g for it in self.items for g in it["genres"]})
        logger.info("Recommender ready: %d users, %d movies, hybrid weights %s",
                    len(self.user_ids), len(self.items), self.model.hybrid_weights)

    def _optional_json(self, name: str) -> Optional[Dict]:
        path = os.path.join(self.model_dir, name)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ------------------------------------------------------------ lookups
    def movie(self, item_idx: int, **extra) -> Dict:
        it = self.items[item_idx]
        info = {
            "item_id": it["movie_id"],          # MovieLens movieId
            "title": it["title"],
            "year": it["year"],
            "genres": it["genres"],
            "avg_rating": round(float(self.item_avg_rating[item_idx]), 2) if self.item_n_ratings[item_idx] else None,
            "n_ratings": int(self.item_n_ratings[item_idx]),
            "tmdb_url": f"https://www.themoviedb.org/movie/{it['tmdb_id']}" if it.get("tmdb_id") else None,
            "imdb_url": f"https://www.imdb.com/title/tt{it['imdb_id']}/" if it.get("imdb_id") else None,
        }
        info.update(extra)
        return info

    def item_idx(self, movie_id: int) -> int:
        try:
            return self.movie_index[int(movie_id)]
        except (KeyError, ValueError, TypeError):
            raise UnknownMovieError(f"Unknown movie id {movie_id}")

    def user_idx(self, user_id: int) -> int:
        try:
            return self.user_index[int(user_id)]
        except (KeyError, ValueError, TypeError):
            raise UnknownUserError(f"Unknown user id {user_id}")

    def _history(self, uidx: int):
        lo, hi = self.interactions.indptr[uidx], self.interactions.indptr[uidx + 1]
        return self.interactions.indices[lo:hi], self.interactions.data[lo:hi].astype(np.float64)

    # ------------------------------------------------------ recommendations
    def get_recommendations(self, user_id: int, top_n: int = 10, method: str = "hybrid") -> Dict:
        if method not in METHODS:
            raise ValueError(f"method must be one of {', '.join(METHODS)}")
        uidx = self.user_index.get(int(user_id))
        if uidx is None:
            # Cold start: an unknown user gets the most popular movies.
            recs = self.model.recommend(None, np.array([], dtype=np.int64), np.array([]), n=top_n,
                                        method="popular", exclude=[])
            return {"user_id": user_id, "method": "popular", "cold_start": True,
                    "recommendations": [self.movie(i, score=round(s, 4)) for i, s in recs]}
        items, ratings = self._history(uidx)
        recs = self.model.recommend(uidx, items, ratings, n=top_n, method=method)
        out = []
        for i, s in recs:
            extra = {"score": round(s, 4),
                     "predicted_rating": round(float(self.model.predict(uidx, i)[0]), 2)}
            out.append(self.movie(i, **extra))
        return {"user_id": user_id, "method": method, "cold_start": False,
                "n_rated": int(len(items)), "recommendations": out}

    def get_user_history(self, user_id: int, limit: int = 20, sort: str = "rating") -> Dict:
        uidx = self.user_idx(user_id)
        items, ratings = self._history(uidx)
        order = np.lexsort((-self.item_n_ratings[items], -ratings)) if sort == "rating" else np.arange(len(items))
        rows = [self.movie(int(items[j]), user_rating=float(ratings[j])) for j in order[:limit]]
        genre_counts: Dict[str, int] = {}
        for j in np.flatnonzero(ratings >= 4.0):
            for g in self.items[int(items[j])]["genres"]:
                genre_counts[g] = genre_counts.get(g, 0) + 1
        top_genres = sorted(genre_counts.items(), key=lambda kv: -kv[1])[:5]
        return {"user_id": user_id, "n_rated": int(len(items)),
                "avg_rating": round(float(ratings.mean()), 2) if len(ratings) else None,
                "favourite_genres": [g for g, _ in top_genres], "history": rows}

    def get_similar_items(self, movie_id: int, top_n: int = 10, method: str = "collaborative") -> Dict:
        if method not in ("collaborative", "content"):
            raise ValueError("method must be 'collaborative' or 'content'")
        idx = self.item_idx(movie_id)
        sims = self.model.similar_items(idx, n=top_n, method=method)
        return {"item": self.movie(idx), "method": method,
                "similar_items": [self.movie(i, similarity=round(s, 4)) for i, s in sims]}

    def predict_rating(self, user_id: int, movie_id: int) -> Dict:
        uidx = self.user_idx(user_id)
        idx = self.item_idx(movie_id)
        actual = self.interactions[uidx, idx]
        return {"user_id": user_id, "item_id": int(movie_id), "title": self.items[idx]["title"],
                "predicted_rating": round(float(self.model.predict(uidx, idx)[0]), 3),
                "actual_rating": float(actual) if actual else None}

    def search_movies(self, query: str, limit: int = 20) -> List[Dict]:
        q = query.strip().lower()
        if not q:
            return []
        hits = [i for i, t in enumerate(self._titles_lower) if q in t]
        hits.sort(key=lambda i: (-self.item_n_ratings[i], self.items[i]["title"]))
        return [self.movie(i) for i in hits[:limit]]

    def popular(self, top_n: int = 20, genre: Optional[str] = None, min_ratings: int = 20) -> List[Dict]:
        """Highest-rated movies with at least ``min_ratings`` ratings (Bayesian average)."""
        n = self.item_n_ratings.astype(np.float64)
        prior_mean = float(self.interactions.data.mean())
        score = (self.item_avg_rating * n + prior_mean * min_ratings) / (n + min_ratings)
        mask = n >= min_ratings
        if genre:
            mask &= np.array([genre in it["genres"] for it in self.items])
        idx = np.flatnonzero(mask)
        idx = idx[np.argsort(-score[idx], kind="stable")][:top_n]
        return [self.movie(int(i), score=round(float(score[i]), 3)) for i in idx]

    def list_users(self, offset: int = 0, limit: int = 50) -> Dict:
        counts = np.diff(self.interactions.indptr)
        rows = [{"user_id": uid, "n_rated": int(counts[i])}
                for i, uid in enumerate(self.user_ids[offset:offset + limit], start=offset)]
        return {"total": len(self.user_ids), "offset": offset, "users": rows}

    def get_statistics(self) -> Dict:
        stats = dict(self.metadata["stats"])
        stats.update({
            "n_users": len(self.user_ids),
            "n_items": len(self.items),
            "embedding_dim": self.model.embedding_dim,
            "hybrid_weights": self.model.hybrid_weights,
            "hyperparams": self.metadata.get("hyperparams"),
            "trained_at": self.metadata.get("trained_at"),
        })
        if self.run_info:
            stats["training_run"] = {
                "mpi_ranks": self.run_info["mpi"]["size"],
                "threads_per_rank": self.run_info["threads_per_rank"],
                "backend": self.run_info["backend"],
                "training_time_s": round(self.run_info["timings_s"]["training_total"], 3),
            }
        if self.metrics:
            test = self.metrics["test"]
            stats["test_metrics"] = {
                "rating_prediction": test["rating_prediction"],
                "ranking": {m: {k: v for k, v in r.items()} for m, r in test["ranking"].items()},
            }
        return stats
