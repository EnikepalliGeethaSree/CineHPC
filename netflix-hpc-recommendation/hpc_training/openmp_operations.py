"""
Shared-memory (OpenMP-style) compute kernels for ALS training.

The expensive part of Alternating Least Squares is solving one small
regularised least-squares problem per user (or per item):

    minimise  sum_{j in R(row)} (r_j - mu - b_fixed_j - x_j . w)^2  +  lam * n_row * |w|^2

where ``x_j = [factors_j, 1]`` and ``w = [factors_row, bias_row]``. Each row is
independent, so the rows can be solved in parallel with no locking and no
race conditions: thread t writes only the rows it owns.

Two interchangeable back-ends are provided:

* ``numba``: ``@njit(parallel=True)`` with ``prange`` over rows. numba runs
  the loop on a thread pool (its OpenMP / TBB / workqueue threading layer).
  The thread count is set with :func:`set_num_threads` (or OMP_NUM_THREADS /
  NUMBA_NUM_THREADS).
* ``numpy``: a plain serial Python loop using NumPy for each row. It is the
  reference implementation and the fallback when numba is not installed.

Both back-ends produce the same results (checked in tests/test_model.py).
The numba kernels additionally use exact algebraic shortcuts for rows with few
ratings (push-through / Woodbury identities, see the kernel docstrings), and
BLAS matrix products instead of scalar loops.

BLAS threading: parallelism is controlled explicitly by MPI ranks x numba
threads, so train.py pins the BLAS library to one thread
(OPENBLAS_NUM_THREADS=1) unless the user overrides it.
"""

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

try:
    import numba
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without numba
    NUMBA_AVAILABLE = False


def set_num_threads(n_threads: int) -> int:
    """Set the number of shared-memory threads used by the numba kernels."""
    if not NUMBA_AVAILABLE:
        return 1
    n_threads = max(1, min(int(n_threads), numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(n_threads)
    return n_threads


def get_num_threads() -> int:
    return numba.get_num_threads() if NUMBA_AVAILABLE else 1


def threading_layer() -> str:
    if not NUMBA_AVAILABLE:
        return "none (numpy backend)"
    try:
        return numba.threading_layer()
    except ValueError:
        return "not initialised yet"


# --------------------------------------------------------------------------
# NumPy reference implementation (serial)
# --------------------------------------------------------------------------
def solve_rows_numpy(indptr, indices, values, fixed_factors, fixed_bias, mu, lam, out_factors, out_bias):
    k = fixed_factors.shape[1]
    n_rows = len(indptr) - 1
    eye = np.eye(k + 1)
    for r in range(n_rows):
        start, end = indptr[r], indptr[r + 1]
        n = end - start
        if n == 0:
            out_factors[r] = 0.0
            out_bias[r] = 0.0
            continue
        cols = indices[start:end]
        x = np.empty((n, k + 1))
        x[:, :k] = fixed_factors[cols]
        x[:, k] = 1.0
        y = values[start:end] - mu - fixed_bias[cols]
        a = x.T @ x + (lam * n) * eye
        b = x.T @ y
        w = np.linalg.solve(a, b)
        out_factors[r] = w[:k]
        out_bias[r] = w[k]


def sse_rows_numpy(indptr, indices, values, row_factors, row_bias, col_factors, col_bias, mu):
    total = 0.0
    for r in range(len(indptr) - 1):
        start, end = indptr[r], indptr[r + 1]
        if end == start:
            continue
        cols = indices[start:end]
        pred = mu + row_bias[r] + col_bias[cols] + col_factors[cols] @ row_factors[r]
        total += float(np.sum((values[start:end] - pred) ** 2))
    return total


# --------------------------------------------------------------------------
# numba parallel implementation (OpenMP-style threads)
# --------------------------------------------------------------------------
if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _solve_rows_numba(indptr, indices, values, fixed_factors, fixed_bias, mu, lam, out_factors, out_bias):
        """Explicit ALS rows. Rows with few ratings use the exact "dual" (push-through) form

            (X^T X + a I_{k+1})^-1 X^T y  =  X^T (X X^T + a I_n)^-1 y,   a = lam * n

        which costs O(n^2 k + n^3) instead of O(n k^2 + k^3). Most movies have
        only a handful of ratings, so this removes most of the work.
        """
        k = fixed_factors.shape[1]
        k1 = k + 1
        n_rows = indptr.shape[0] - 1
        for r in prange(n_rows):
            start = indptr[r]
            end = indptr[r + 1]
            n = end - start
            if n == 0:
                for d in range(k):
                    out_factors[r, d] = 0.0
                out_bias[r] = 0.0
                continue
            x = np.empty((n, k1))
            y = np.empty(n)
            for j in range(n):
                c = indices[start + j]
                for d in range(k):
                    x[j, d] = fixed_factors[c, d]
                x[j, k] = 1.0
                y[j] = values[start + j] - mu - fixed_bias[c]
            reg = lam * n
            if n <= k1:
                g = np.dot(x, x.T)
                for j in range(n):
                    g[j, j] += reg
                w = np.dot(x.T, np.linalg.solve(g, y))
            else:
                a = np.dot(x.T, x)
                for d in range(k1):
                    a[d, d] += reg
                w = np.linalg.solve(a, np.dot(x.T, y))
            for d in range(k):
                out_factors[r, d] = w[d]
            out_bias[r] = w[k]

    @njit(parallel=True, cache=True)
    def _sse_rows_numba(indptr, indices, values, row_factors, row_bias, col_factors, col_bias, mu):
        n_rows = indptr.shape[0] - 1
        k = row_factors.shape[1]
        total = 0.0
        for r in prange(n_rows):
            local = 0.0
            for j in range(indptr[r], indptr[r + 1]):
                c = indices[j]
                pred = mu + row_bias[r] + col_bias[c]
                for d in range(k):
                    pred += row_factors[r, d] * col_factors[c, d]
                e = values[j] - pred
                local += e * e
            total += local  # prange turns this into a safe reduction
        return total


# --------------------------------------------------------------------------
# Implicit-feedback ALS (Hu, Koren & Volinsky, 2008)
#
#   (Y^T Y + Y^T (C_u - I) Y + lam I) x_u = Y^T C_u p_u
#
# p_uj = 1 for every movie the user rated, confidence c_uj = 1 + alpha * r_uj.
# ``gram`` = Y^T Y is computed once per half-step (see mpi_trainer.py), so the
# cost per row only depends on that row's number of ratings.
# --------------------------------------------------------------------------
def solve_rows_implicit_numpy(indptr, indices, values, fixed_factors, gram, alpha, lam, out_factors):
    k = fixed_factors.shape[1]
    base = gram + lam * np.eye(k)
    for r in range(len(indptr) - 1):
        start, end = indptr[r], indptr[r + 1]
        if end == start:
            out_factors[r] = 0.0
            continue
        y = fixed_factors[indices[start:end]]
        conf = 1.0 + alpha * values[start:end]
        a = base + (y.T * (conf - 1.0)) @ y
        b = y.T @ conf
        out_factors[r] = np.linalg.solve(a, b)


if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _solve_rows_implicit_numba(indptr, indices, values, fixed_factors, gram, base_inv, alpha, lam, out_factors):
        """Implicit ALS rows. With B = Y^T Y + lam I (shared by all rows, inverse
        precomputed once per half-step) and D = diag(c - 1), rows with n < k use
        the exact Woodbury identity

            x = Z^T (c - M^-1 T c),  Z = Y_s B^-1,  T = Z Y_s^T,  M = D^-1 + T

        so only an n x n system is solved; larger rows solve the k x k system directly.
        """
        k = fixed_factors.shape[1]
        n_rows = indptr.shape[0] - 1
        for r in prange(n_rows):
            start = indptr[r]
            end = indptr[r + 1]
            n = end - start
            if n == 0:
                for d in range(k):
                    out_factors[r, d] = 0.0
                continue
            ys = np.empty((n, k))
            conf = np.empty(n)
            for j in range(n):
                c = indices[start + j]
                for d in range(k):
                    ys[j, d] = fixed_factors[c, d]
                conf[j] = 1.0 + alpha * values[start + j]
            if n < k:
                z = np.dot(ys, base_inv)
                t = np.dot(z, ys.T)
                m = t.copy()
                for j in range(n):
                    m[j, j] += 1.0 / (conf[j] - 1.0)
                s = np.linalg.solve(m, np.dot(t, conf))
                x = np.dot(z.T, conf - s)
            else:
                weighted = ys.copy()
                for j in range(n):
                    for d in range(k):
                        weighted[j, d] *= conf[j] - 1.0
                a = gram + np.dot(ys.T, weighted)
                for d in range(k):
                    a[d, d] += lam
                x = np.linalg.solve(a, np.dot(ys.T, conf))
            for d in range(k):
                out_factors[r, d] = x[d]


def solve_rows_implicit(indptr, indices, values, fixed_factors, gram, alpha, lam, out_factors, backend="numba"):
    """Implicit-ALS rows. ``gram`` = Y^T Y of the fixed side (see mpi_trainer.py).

    The implicit model needs alpha > 0 (confidence above 1 for every rated movie).
    """
    if alpha <= 0:
        raise ValueError("alpha must be > 0 for implicit ALS")
    if backend == "numba" and NUMBA_AVAILABLE:
        base_inv = np.linalg.inv(gram + lam * np.eye(gram.shape[0]))
        base_inv = 0.5 * (base_inv + base_inv.T)
        _solve_rows_implicit_numba(indptr, indices, values, fixed_factors, gram, base_inv,
                                   float(alpha), float(lam), out_factors)
    else:
        solve_rows_implicit_numpy(indptr, indices, values, fixed_factors, gram, alpha, lam, out_factors)


def solve_rows(indptr, indices, values, fixed_factors, fixed_bias, mu, lam, out_factors, out_bias, backend="numba"):
    """Solve the regularised least-squares problem for every row of a CSR block.

    ``indptr/indices/values`` describe this block's rows (local row numbers,
    global column numbers). Results are written into ``out_factors`` (n_rows x k)
    and ``out_bias`` (n_rows).
    """
    if backend == "numba" and NUMBA_AVAILABLE:
        _solve_rows_numba(indptr, indices, values, fixed_factors, fixed_bias, float(mu), float(lam), out_factors, out_bias)
    else:
        solve_rows_numpy(indptr, indices, values, fixed_factors, fixed_bias, mu, lam, out_factors, out_bias)


def sse_rows(indptr, indices, values, row_factors, row_bias, col_factors, col_bias, mu, backend="numba"):
    """Sum of squared errors over all ratings stored in a CSR block."""
    if backend == "numba" and NUMBA_AVAILABLE:
        return float(_sse_rows_numba(indptr, indices, values, row_factors, row_bias, col_factors, col_bias, float(mu)))
    return sse_rows_numpy(indptr, indices, values, row_factors, row_bias, col_factors, col_bias, mu)


def resolve_backend(requested: str) -> str:
    if requested == "numba" and not NUMBA_AVAILABLE:
        logger.warning("numba is not installed - falling back to the serial numpy backend")
        return "numpy"
    return requested


# Respect OMP_NUM_THREADS if the user set it (mirrors OpenMP behaviour).
if NUMBA_AVAILABLE and os.environ.get("OMP_NUM_THREADS") and not os.environ.get("NUMBA_NUM_THREADS"):
    try:
        set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    except ValueError:
        pass
