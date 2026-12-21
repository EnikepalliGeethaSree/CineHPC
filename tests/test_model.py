"""Unit tests for the kernels, the ALS trainer, the model and the evaluator."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from hpc_training import openmp_operations as omp
from hpc_training.data_loader import balanced_partition, build_csr, slice_csr
from hpc_training.evaluator import ranking_metrics, rating_metrics, to_csr
from hpc_training.hybrid_model import HybridRecommendationModel
from preprocessing.collaborative_filter import BiasBaseline
from preprocessing.data_preprocessor import DataPreprocessor
from preprocessing.movie_data import parse_title


def random_csr(rng, n_rows=40, n_cols=60, density=0.15):
    m = sp.random(n_rows, n_cols, density=density, format="csr", random_state=rng,
                  data_rvs=lambda n: rng.integers(1, 11, size=n) / 2.0)
    m.sort_indices()
    return m


# ------------------------------------------------------------------- kernels
# Rows have ~9 ratings: k=3 exercises the direct solve, k=24 the n x n shortcut
# (push-through / Woodbury), k=8 a mix of both.
@pytest.mark.skipif(not omp.NUMBA_AVAILABLE, reason="numba not installed")
@pytest.mark.parametrize("k", [3, 8, 24])
def test_numba_and_numpy_explicit_kernels_agree(k):
    rng = np.random.default_rng(0)
    m = random_csr(rng)
    fixed_f = rng.normal(0, 0.3, (m.shape[1], k))
    fixed_b = rng.normal(0, 0.2, m.shape[1])
    out = {}
    for backend in ("numba", "numpy"):
        f, b = np.empty((m.shape[0], k)), np.empty(m.shape[0])
        omp.solve_rows(m.indptr.astype(np.int64), m.indices.astype(np.int32), m.data.astype(np.float64),
                       fixed_f, fixed_b, 3.5, 0.1, f, b, backend=backend)
        out[backend] = (f, b)
    np.testing.assert_allclose(out["numba"][0], out["numpy"][0], atol=1e-9)
    np.testing.assert_allclose(out["numba"][1], out["numpy"][1], atol=1e-9)


@pytest.mark.skipif(not omp.NUMBA_AVAILABLE, reason="numba not installed")
@pytest.mark.parametrize("k", [3, 8, 24])
def test_numba_and_numpy_implicit_kernels_agree(k):
    rng = np.random.default_rng(1)
    m = random_csr(rng)
    fixed = rng.normal(0, 0.1, (m.shape[1], k))
    gram = fixed.T @ fixed
    out = {}
    for backend in ("numba", "numpy"):
        f = np.empty((m.shape[0], k))
        omp.solve_rows_implicit(m.indptr.astype(np.int64), m.indices.astype(np.int32), m.data.astype(np.float64),
                                fixed, gram, 2.0, 5.0, f, backend=backend)
        out[backend] = f
    np.testing.assert_allclose(out["numba"], out["numpy"], atol=1e-9)


def test_implicit_rejects_non_positive_alpha():
    with pytest.raises(ValueError):
        omp.solve_rows_implicit(np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int32), np.array([4.0]),
                                np.ones((1, 2)), np.eye(2), 0.0, 1.0, np.empty((1, 2)))


def test_explicit_kernel_solves_the_least_squares_problem():
    """Each row must minimise sum (r - mu - b_j - x_j.w)^2 + lam*n*|w|^2 (checked via augmented lstsq)."""
    rng = np.random.default_rng(2)
    m = random_csr(rng, 10, 30, 0.4)
    k, mu, lam = 4, 3.0, 0.2
    fixed_f = rng.normal(0, 0.5, (30, k))
    fixed_b = rng.normal(0, 0.3, 30)
    f, b = np.empty((10, k)), np.empty(10)
    omp.solve_rows(m.indptr.astype(np.int64), m.indices.astype(np.int32), m.data, fixed_f, fixed_b, mu, lam, f, b,
                   backend="numpy")
    for r in range(10):
        cols = m.indices[m.indptr[r]:m.indptr[r + 1]]
        n = len(cols)
        x = np.hstack([fixed_f[cols], np.ones((n, 1))])
        y = m.data[m.indptr[r]:m.indptr[r + 1]] - mu - fixed_b[cols]
        x_aug = np.vstack([x, np.sqrt(lam * n) * np.eye(k + 1)])
        y_aug = np.concatenate([y, np.zeros(k + 1)])
        w = np.linalg.lstsq(x_aug, y_aug, rcond=None)[0]
        np.testing.assert_allclose(np.append(f[r], b[r]), w, atol=1e-8)


def test_empty_rows_get_zero_parameters():
    indptr = np.array([0, 0, 1], dtype=np.int64)
    f, b = np.full((2, 3), 9.0), np.full(2, 9.0)
    omp.solve_rows(indptr, np.array([0], dtype=np.int32), np.array([4.0]), np.ones((1, 3)), np.zeros(1),
                   3.0, 0.1, f, b)
    assert np.all(f[0] == 0) and b[0] == 0
    assert np.all(np.isfinite(f[1]))


# ------------------------------------------------------------------- trainer
def test_distributed_als_learns_a_low_rank_signal():
    """On data generated from a rank-3 model, ALS must beat the bias baseline on held-out ratings."""
    from mpi4py import MPI
    from hpc_training.mpi_trainer import DistributedALS

    rng = np.random.default_rng(3)
    n_users, n_items, k_true = 120, 90, 3
    p, q = rng.normal(0, 0.8, (n_users, k_true)), rng.normal(0, 0.8, (n_items, k_true))
    full = np.clip(3.5 + p @ q.T + rng.normal(0, 0.1, (n_users, n_items)), 0.5, 5.0)
    mask = rng.random((n_users, n_items)) < 0.35
    u, i = np.nonzero(mask)
    r = full[u, i]
    is_test = rng.random(len(r)) < 0.2
    tu, ti, tr = u[~is_test], i[~is_test], r[~is_test]

    by_user = build_csr(tu, ti, tr, n_users, n_items)
    by_item = by_user.T.tocsr()
    by_item.sort_indices()
    als = DistributedALS(MPI.COMM_SELF, n_users, n_items, float(tr.mean()), [0, n_users], [0, n_items],
                         factors=8, regularization=0.02)
    ub, ib = slice_csr(by_user, 0, n_users), slice_csr(by_item, 0, n_items)
    rmse = []
    for _ in range(8):
        als.run_epoch(ub, ib)
        rmse.append(als.train_rmse(ub))
    assert rmse[-1] < rmse[0] and rmse[-1] < 0.3

    su, si, sr = u[is_test], i[is_test], r[is_test]
    als_rmse = rating_metrics(als.predict(su, si), sr)["rmse"]
    bias_rmse = rating_metrics(BiasBaseline().fit(tu, ti, tr, n_users, n_items).predict(su, si), sr)["rmse"]
    assert als_rmse < 0.5 * bias_rmse


def test_balanced_partition_covers_all_rows():
    nnz = np.array([100, 1, 1, 1, 50, 50, 3, 200, 7, 9])
    for parts in (1, 2, 3, 4, 12):
        b = balanced_partition(nnz, parts, k=8)
        assert b[0] == 0 and b[-1] == len(nnz) and len(b) == parts + 1
        assert all(b[j] <= b[j + 1] for j in range(parts))


# ------------------------------------------------------------- model + eval
def _tiny_model():
    rng = np.random.default_rng(4)
    n_users, n_items, k = 5, 12, 3
    content = sp.csr_matrix(np.eye(n_items, 4)[:, :4] + 0.01)
    return HybridRecommendationModel(
        rng.normal(size=(n_users, k)), rng.normal(size=(n_items, k)), np.zeros(n_users), np.zeros(n_items),
        3.5, content, np.arange(n_items),
        implicit_user_factors=rng.normal(size=(n_users, k)), implicit_item_factors=rng.normal(size=(n_items, k)),
        hybrid_weights={"collaborative": 1.0, "content": 0.5, "popularity": 0.1})


def test_recommend_excludes_history_and_is_sorted():
    model = _tiny_model()
    hist = np.array([0, 3, 5])
    for method in ("hybrid", "collaborative", "content", "popular"):
        recs = model.recommend(1, hist, np.array([5.0, 3.0, 4.0]), n=6, method=method)
        ids = [i for i, _ in recs]
        assert len(ids) == 6 and not set(ids) & set(hist.tolist())
        scores = [s for _, s in recs]
        assert scores == sorted(scores, reverse=True)


def test_similar_items_excludes_itself():
    model = _tiny_model()
    for method in ("collaborative", "content"):
        sims = model.similar_items(7, n=4, method=method, min_ratings=0)
        assert 7 not in [i for i, _ in sims]


def test_predictions_are_clipped_to_rating_scale():
    model = _tiny_model()
    model.user_factors *= 100
    pred = model.predict(np.repeat(np.arange(5), 12), np.tile(np.arange(12), 5))
    assert pred.min() >= 0.5 and pred.max() <= 5.0


def test_save_and_load_roundtrip(tmp_path):
    model = _tiny_model()
    model.save(str(tmp_path))
    loaded = HybridRecommendationModel.load(str(tmp_path))
    assert loaded.has_implicit
    assert loaded.hybrid_weights == model.hybrid_weights
    np.testing.assert_allclose(loaded.collaborative_scores(2), model.collaborative_scores(2), rtol=1e-6)
    hist = np.array([1, 2])
    assert loaded.recommend(2, hist, np.array([4.0, 2.0]), 5) == model.recommend(2, hist, np.array([4.0, 2.0]), 5)


class _FixedRanker:
    """Recommends a fixed list, to check the metric arithmetic by hand."""
    n_items = 10

    def __init__(self, ranking):
        self.ranking = ranking

    def recommend(self, u, items, ratings, n, method, weights=None):
        return [(i, 1.0) for i in self.ranking[u][:n]]


def test_ranking_metrics_by_hand():
    # user 0: relevant {1, 2}, recommended [1, 5, 2]: 2 hits at ranks 1 and 3
    # user 1: relevant {7},    recommended [3, 4, 5]: no hit
    heldout = to_csr(np.array([0, 0, 1, 1]), np.array([1, 2, 7, 8]), np.array([5.0, 4.0, 4.5, 2.0]), 2, 10)
    history = to_csr(np.array([0]), np.array([9]), np.array([3.0]), 2, 10)
    m = ranking_metrics(_FixedRanker({0: [1, 5, 2], 1: [3, 4, 5]}), "x", history, heldout, k=3)
    assert m["users_evaluated"] == 2
    assert m["precision@3"] == pytest.approx((2 / 3 + 0) / 2)
    assert m["recall@3"] == pytest.approx((1.0 + 0) / 2)
    dcg = 1 + 1 / np.log2(4)
    idcg = 1 + 1 / np.log2(3)
    assert m["ndcg@3"] == pytest.approx((dcg / idcg) / 2)
    assert m["hit_rate@3"] == pytest.approx(0.5)
    assert m["coverage@3"] == pytest.approx(5 / 10)


def test_rating_metrics():
    m = rating_metrics(np.array([3.0, 6.0]), np.array([4.0, 5.0]))  # 6.0 is clipped to 5.0
    assert m["rmse"] == pytest.approx(np.sqrt(0.5))
    assert m["mae"] == pytest.approx(0.5)


# ------------------------------------------------------------- preprocessing
def test_parse_title():
    assert parse_title("Toy Story (1995)") == ("Toy Story", 1995)
    assert parse_title("Matrix, The (1999)") == ("The Matrix", 1999)
    assert parse_title("City of Lost Children, The (Cité des enfants perdus, La) (1995)") == \
        ("The City of Lost Children (Cité des enfants perdus, La)", 1995)
    assert parse_title("Babylon 5") == ("Babylon 5", None)


def test_per_user_split_is_complete_disjoint_and_deterministic():
    users = np.repeat(np.arange(50), np.random.default_rng(5).integers(1, 40, 50))
    pre = DataPreprocessor(val_fraction=0.1, test_fraction=0.2, seed=7)
    a, b = pre.split_per_user(users), pre.split_per_user(users)
    np.testing.assert_array_equal(a, b)
    df = pd.DataFrame({"u": users, "s": a})
    assert (df[df.s == 0].groupby("u").size().reindex(range(50)).fillna(0) >= 1).all()
    big = df.groupby("u").filter(lambda g: len(g) >= 20)
    frac_test = (big.s == 2).mean()
    assert 0.15 < frac_test < 0.25
