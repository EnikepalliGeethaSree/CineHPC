"""
Offline evaluation.

Rating prediction (explicit feedback)
    RMSE and MAE on held-out ratings, predictions clipped to [0.5, 5].

Top-N recommendation
    For every evaluated user, the whole catalogue is ranked, excluding the
    movies already in the user's known history. A held-out movie counts as
    relevant if the user rated it >= ``relevance_threshold`` (4.0 stars).
    Reported metrics are @K (K=10):
      precision  hits / K
      recall     hits / number of relevant held-out movies
      ndcg       binary-relevance normalised discounted cumulative gain
      hit_rate   fraction of users with at least one hit
      coverage   fraction of the catalogue that appears in any top-K list
    Users with no relevant held-out movie are skipped (standard practice).
"""

import logging
from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)


def rating_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    pred = np.clip(pred, 0.5, 5.0)
    err = truth - pred
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))), "n": int(len(truth))}


def ranking_metrics(model, method: str, history: sp.csr_matrix, heldout: sp.csr_matrix,
                    k: int = 10, relevance_threshold: float = 4.0,
                    weights: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Evaluate top-k ranking.

    history  (users x items) ratings known to the model at prediction time; used for
             the content profile and excluded from the candidates
    heldout  (users x items) ratings to predict
    """
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    precisions, recalls, ndcgs, hits = [], [], [], []
    recommended = set()
    for u in range(heldout.shape[0]):
        lo, hi = heldout.indptr[u], heldout.indptr[u + 1]
        rel_items = heldout.indices[lo:hi][heldout.data[lo:hi] >= relevance_threshold]
        if rel_items.size == 0:
            continue
        hlo, hhi = history.indptr[u], history.indptr[u + 1]
        hist_items = history.indices[hlo:hhi]
        hist_ratings = history.data[hlo:hhi].astype(np.float64)
        top = [i for i, _ in model.recommend(u, hist_items, hist_ratings, n=k, method=method, weights=weights)]
        recommended.update(top)
        rel = set(rel_items.tolist())
        gains = np.array([1.0 if i in rel else 0.0 for i in top] + [0.0] * (k - len(top)))
        n_hit = gains.sum()
        ideal = discounts[: min(len(rel), k)].sum()
        precisions.append(n_hit / k)
        recalls.append(n_hit / len(rel))
        ndcgs.append(float(gains @ discounts) / ideal)
        hits.append(1.0 if n_hit > 0 else 0.0)
    n_users = len(precisions)
    return {
        f"precision@{k}": float(np.mean(precisions)) if n_users else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if n_users else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if n_users else 0.0,
        f"hit_rate@{k}": float(np.mean(hits)) if n_users else 0.0,
        f"coverage@{k}": len(recommended) / model.n_items,
        "users_evaluated": n_users,
    }


def to_csr(users, items, ratings, n_users, n_items) -> sp.csr_matrix:
    m = sp.csr_matrix((ratings.astype(np.float64), (users, items)), shape=(n_users, n_items))
    m.sum_duplicates()
    m.sort_indices()
    return m


class ModelEvaluator:
    """Convenience wrapper that evaluates a model on one held-out split."""

    def __init__(self, k: int = 10, relevance_threshold: float = 4.0):
        self.k = k
        self.relevance_threshold = relevance_threshold

    def evaluate(self, model, history: sp.csr_matrix, heldout_triplets, baselines: Dict[str, np.ndarray],
                 methods=("popular", "collaborative", "content", "hybrid")) -> Dict:
        hu, hi, hr = heldout_triplets
        heldout = to_csr(hu, hi, hr, model.n_users, model.n_items)
        rating = {"als": rating_metrics(model.predict(hu, hi), hr)}
        for name, pred in baselines.items():
            rating[name] = rating_metrics(pred, hr)
        ranking = {m: ranking_metrics(model, m, history, heldout, self.k, self.relevance_threshold)
                   for m in methods}
        return {"rating_prediction": rating, "ranking": ranking,
                "protocol": {"k": self.k, "relevance_threshold": self.relevance_threshold,
                             "candidates": "all movies not in the user's known history"}}
