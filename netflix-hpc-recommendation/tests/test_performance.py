"""Performance checks with measured timings (generous thresholds, no fixed numbers)."""

import os
import time

import numpy as np
import pytest
import scipy.sparse as sp

from conftest import MODEL_DIR, PROCESSED_DIR, requires_data, requires_models
from hpc_training import openmp_operations as omp


@requires_models
def test_recommendation_latency():
    from app.app import create_app
    client = create_app(MODEL_DIR).test_client()
    client.get("/api/recommend?user_id=1")  # warm-up
    rng = np.random.default_rng(0)
    times = []
    for uid in rng.integers(1, 611, size=50):
        t0 = time.perf_counter()
        r = client.get(f"/api/recommend?user_id={uid}&top_n=10")
        times.append(time.perf_counter() - t0)
        assert r.status_code == 200
    p95 = float(np.percentile(times, 95))
    print(f"\nrecommend latency: median {1000 * np.median(times):.1f} ms, p95 {1000 * p95:.1f} ms")
    assert p95 < 0.5, "hybrid recommendation for one user should take well under 0.5 s"


@requires_data
@pytest.mark.skipif(not omp.NUMBA_AVAILABLE, reason="numba not installed")
def test_compiled_kernel_is_faster_than_python_reference():
    """One user-side ALS half-step on the real training data: numba (1 thread) vs NumPy loop."""
    data = np.load(os.path.join(PROCESSED_DIR, "ratings_split.npz"))
    u, i, r = data["train_users"], data["train_items"], data["train_ratings"]
    m = sp.csr_matrix((r.astype(np.float64), (u, i)))
    m.sort_indices()
    k = 32
    fixed = np.random.default_rng(0).normal(0, 0.1, (m.shape[1], k))
    bias = np.zeros(m.shape[1])
    args = (m.indptr.astype(np.int64), m.indices.astype(np.int32), m.data, fixed, bias, 3.5, 0.1)

    previous = omp.get_num_threads()
    omp.set_num_threads(1)
    try:
        out_f, out_b = np.empty((m.shape[0], k)), np.empty(m.shape[0])
        omp.solve_rows(*args, out_f, out_b, backend="numba")  # compile
        t0 = time.perf_counter()
        omp.solve_rows(*args, out_f, out_b, backend="numba")
        t_numba = time.perf_counter() - t0
        ref_f, ref_b = np.empty_like(out_f), np.empty_like(out_b)
        t0 = time.perf_counter()
        omp.solve_rows(*args, ref_f, ref_b, backend="numpy")
        t_numpy = time.perf_counter() - t0
    finally:
        omp.set_num_threads(previous)
    print(f"\nuser half-step: numba {t_numba:.3f}s, numpy {t_numpy:.3f}s, ratio {t_numpy / t_numba:.2f}x")
    np.testing.assert_allclose(out_f, ref_f, atol=1e-8)
    assert t_numba < t_numpy
