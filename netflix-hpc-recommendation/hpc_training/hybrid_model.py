"""
Hybrid recommendation model (inference side).

Combines three signals, each computed over the whole catalogue for one user:

  collaborative  implicit-feedback ALS score x_u . y_i (which movies the user is
                 likely to watch); when no implicit model is present, the
                 explicit predicted rating mu + b_u + b_i + p_u . q_i is used
  content        cosine similarity between the movie's content vector
                 (genres + tags + decade) and the user's taste profile, the
                 rating-weighted sum of the content vectors of the movies they rated
  popularity     log(1 + number of training ratings), which favours movies
                 with well-supported estimates

hybrid score = w_cf * z(collaborative) + w_cb * z(content) + w_pop * z(popularity)

``z`` standardises each signal per user (zero mean, unit variance over the
catalogue), so the weights are comparable. The weights are chosen on the
validation split by train.py; they are not hand-picked.

This module imports no MPI, so the web app can use it without mpi4py.
"""

import json
import logging
import os
import pickle
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)

METHODS = ("hybrid", "collaborative", "content", "popular")
RATING_MIN, RATING_MAX = 0.5, 5.0


def _zscore(x: np.ndarray) -> np.ndarray:
    std = x.std()
    if std < 1e-12:
        return np.zeros_like(x)
    return (x - x.mean()) / std


class HybridRecommendationModel:
    def __init__(self, user_factors, item_factors, user_bias, item_bias, global_mean,
                 content_features: sp.csr_matrix, item_train_counts: np.ndarray,
                 hybrid_weights: Optional[Dict[str, float]] = None, hyperparams: Optional[Dict] = None,
                 implicit_user_factors=None, implicit_item_factors=None):
        self.user_factors = np.asarray(user_factors, dtype=np.float32)
        self.item_factors = np.asarray(item_factors, dtype=np.float32)
        self.user_bias = np.asarray(user_bias, dtype=np.float32)
        self.item_bias = np.asarray(item_bias, dtype=np.float32)
        self.global_mean = float(global_mean)
        self.content_features = sp.csr_matrix(content_features, dtype=np.float32)
        self.item_train_counts = np.asarray(item_train_counts, dtype=np.int64)
        self.popularity = np.log1p(self.item_train_counts).astype(np.float32)
        self.hybrid_weights = hybrid_weights or {"collaborative": 1.0, "content": 0.0, "popularity": 0.0}
        self.hyperparams = hyperparams or {}
        self.implicit_user_factors = (None if implicit_user_factors is None
                                      else np.asarray(implicit_user_factors, dtype=np.float32))
        self.implicit_item_factors = (None if implicit_item_factors is None
                                      else np.asarray(implicit_item_factors, dtype=np.float32))
        # pre-computed norms for item-item cosine similarity
        norms = np.linalg.norm(self._similarity_factors, axis=1)
        self._item_factor_norms = np.where(norms > 0, norms, 1.0)

    @property
    def has_implicit(self) -> bool:
        return self.implicit_user_factors is not None and self.implicit_item_factors is not None

    @property
    def _similarity_factors(self) -> np.ndarray:
        return self.implicit_item_factors if self.has_implicit else self.item_factors

    @property
    def n_users(self) -> int:
        return self.user_factors.shape[0]

    @property
    def n_items(self) -> int:
        return self.item_factors.shape[0]

    @property
    def embedding_dim(self) -> int:
        return self.user_factors.shape[1]

    # ----------------------------------------------------------- predictions
    def predict(self, user_idx, item_idx) -> np.ndarray:
        """Predicted rating(s), clipped to the MovieLens scale [0.5, 5]."""
        u = np.atleast_1d(np.asarray(user_idx))
        i = np.atleast_1d(np.asarray(item_idx))
        pred = (self.global_mean + self.user_bias[u] + self.item_bias[i]
                + np.einsum("ij,ij->i", self.user_factors[u], self.item_factors[i]))
        return np.clip(pred, RATING_MIN, RATING_MAX)

    def collaborative_scores(self, user_idx: int) -> np.ndarray:
        if self.has_implicit:
            return self.implicit_item_factors @ self.implicit_user_factors[user_idx]
        return self.rating_scores(user_idx)

    def rating_scores(self, user_idx: int) -> np.ndarray:
        """Unclipped predicted rating for every movie (explicit model)."""
        return (self.global_mean + self.user_bias[user_idx] + self.item_bias
                + self.item_factors @ self.user_factors[user_idx])

    def content_scores(self, history_items: np.ndarray, history_ratings: np.ndarray) -> np.ndarray:
        """Cosine similarity of each movie to the user's content profile."""
        if len(history_items) == 0:
            return np.zeros(self.n_items, dtype=np.float32)
        w = history_ratings - history_ratings.mean()
        if np.allclose(w, 0):
            w = np.ones_like(history_ratings)
        profile = np.asarray(self.content_features[history_items].T @ w).ravel()
        norm = np.linalg.norm(profile)
        if norm == 0:
            return np.zeros(self.n_items, dtype=np.float32)
        return np.asarray(self.content_features @ (profile / norm)).ravel()

    def scores(self, method: str, user_idx: Optional[int], history_items: np.ndarray,
               history_ratings: np.ndarray, weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        if method == "popular" or (user_idx is None and method != "content"):
            return self.popularity.astype(np.float64)
        if method == "collaborative":
            return self.collaborative_scores(user_idx)
        if method == "content":
            return self.content_scores(history_items, history_ratings)
        if method == "hybrid":
            w = weights or self.hybrid_weights
            total = np.zeros(self.n_items)
            if w.get("collaborative", 0):
                total += w["collaborative"] * _zscore(self.collaborative_scores(user_idx))
            if w.get("content", 0):
                total += w["content"] * _zscore(self.content_scores(history_items, history_ratings))
            if w.get("popularity", 0):
                total += w["popularity"] * _zscore(self.popularity)
            return total
        raise ValueError(f"Unknown method '{method}'. Use one of {METHODS}")

    def recommend(self, user_idx: Optional[int], history_items: np.ndarray, history_ratings: np.ndarray,
                  n: int = 10, method: str = "hybrid", exclude: Optional[Iterable[int]] = None,
                  weights: Optional[Dict[str, float]] = None) -> List[Tuple[int, float]]:
        """Top-n (item_idx, score) pairs, excluding already-rated movies."""
        s = self.scores(method, user_idx, history_items, history_ratings, weights).astype(np.float64)
        excluded = np.asarray(list(exclude) if exclude is not None else history_items, dtype=np.int64)
        if excluded.size:
            s[excluded] = -np.inf
        n = int(min(n, np.isfinite(s).sum()))
        if n <= 0:
            return []
        top = np.argpartition(-s, n - 1)[:n]
        top = top[np.argsort(-s[top], kind="stable")]
        return [(int(i), float(s[i])) for i in top]

    def similar_items(self, item_idx: int, n: int = 10, method: str = "collaborative",
                      min_ratings: int = 5) -> List[Tuple[int, float]]:
        """Most similar movies by cosine similarity of ALS factors or of content features.

        For the collaborative method, movies with fewer than ``min_ratings``
        training ratings are skipped: their factors are mostly regularisation
        noise.
        """
        if method == "content":
            sims = np.asarray(self.content_features @ self.content_features[item_idx].T.toarray()).ravel()
        else:
            if self.item_train_counts[item_idx] == 0:
                return []
            factors = self._similarity_factors
            v = factors[item_idx]
            sims = (factors @ v) / (self._item_factor_norms * max(np.linalg.norm(v), 1e-12))
            sims = np.where(self.item_train_counts >= min_ratings, sims, -np.inf)
        sims = sims.astype(np.float64)
        sims[item_idx] = -np.inf
        n = int(min(n, np.isfinite(sims).sum()))
        if n <= 0:
            return []
        top = np.argpartition(-sims, n - 1)[:n]
        top = top[np.argsort(-sims[top], kind="stable")]
        return [(int(i), float(sims[i])) for i in top]

    # --------------------------------------------------------------- storage
    def save(self, model_dir: str):
        emb = os.path.join(model_dir, "embeddings")
        os.makedirs(emb, exist_ok=True)
        np.save(os.path.join(emb, "user_embeddings.npy"), self.user_factors)
        np.save(os.path.join(emb, "item_embeddings.npy"), self.item_factors)
        np.save(os.path.join(emb, "user_bias.npy"), self.user_bias)
        np.save(os.path.join(emb, "item_bias.npy"), self.item_bias)
        if self.has_implicit:
            np.save(os.path.join(emb, "implicit_user_embeddings.npy"), self.implicit_user_factors)
            np.save(os.path.join(emb, "implicit_item_embeddings.npy"), self.implicit_item_factors)
        sp.save_npz(os.path.join(model_dir, "content_features.npz"), self.content_features)
        with open(os.path.join(model_dir, "collaborative_model.pkl"), "wb") as f:
            pickle.dump({
                "type": "ALS matrix factorisation: explicit (with biases) for ratings, implicit for ranking",
                "has_implicit": self.has_implicit,
                "global_mean": self.global_mean,
                "n_users": self.n_users,
                "n_items": self.n_items,
                "embedding_dim": self.embedding_dim,
                "hyperparams": self.hyperparams,
                "files": ["embeddings/user_embeddings.npy", "embeddings/item_embeddings.npy",
                          "embeddings/user_bias.npy", "embeddings/item_bias.npy"]
                         + (["embeddings/implicit_user_embeddings.npy", "embeddings/implicit_item_embeddings.npy"]
                            if self.has_implicit else []),
            }, f)
        with open(os.path.join(model_dir, "content_model.pkl"), "wb") as f:
            pickle.dump({
                "type": "content-based (cosine similarity on genre/tag/decade features)",
                "n_features": int(self.content_features.shape[1]),
                "files": ["content_features.npz"],
            }, f)
        with open(os.path.join(model_dir, "hybrid_model.pkl"), "wb") as f:
            pickle.dump({
                "type": "weighted sum of per-user z-scored signals",
                "weights": self.hybrid_weights,
                "item_train_counts": self.item_train_counts,
            }, f)

    @classmethod
    def load(cls, model_dir: str) -> "HybridRecommendationModel":
        emb = os.path.join(model_dir, "embeddings")
        with open(os.path.join(model_dir, "collaborative_model.pkl"), "rb") as f:
            cf = pickle.load(f)
        with open(os.path.join(model_dir, "hybrid_model.pkl"), "rb") as f:
            hy = pickle.load(f)
        iu_path = os.path.join(emb, "implicit_user_embeddings.npy")
        ii_path = os.path.join(emb, "implicit_item_embeddings.npy")
        has_implicit = cf.get("has_implicit", False) and os.path.exists(iu_path) and os.path.exists(ii_path)
        return cls(
            user_factors=np.load(os.path.join(emb, "user_embeddings.npy")),
            item_factors=np.load(os.path.join(emb, "item_embeddings.npy")),
            user_bias=np.load(os.path.join(emb, "user_bias.npy")),
            item_bias=np.load(os.path.join(emb, "item_bias.npy")),
            global_mean=cf["global_mean"],
            content_features=sp.load_npz(os.path.join(model_dir, "content_features.npz")),
            item_train_counts=hy["item_train_counts"],
            hybrid_weights=hy["weights"],
            hyperparams=cf.get("hyperparams", {}),
            implicit_user_factors=np.load(iu_path) if has_implicit else None,
            implicit_item_factors=np.load(ii_path) if has_implicit else None,
        )


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
