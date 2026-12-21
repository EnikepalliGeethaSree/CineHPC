"""
Distributed ALS (Alternating Least Squares) matrix factorisation with MPI.

Two models are trained with the same distributed engine:

  explicit  r_hat(u, i) = mu + b_u + b_i + p_u . q_i   (rating prediction)
  implicit  s(u, i)     = x_u . y_i                     (top-N ranking; Hu, Koren &
            Volinsky 2008: every rated movie is a positive with confidence
            1 + alpha * rating, every unrated movie a weak negative)

One epoch = a user step followed by an item step:

  user step: every rank solves the rows (users) in its block, with the item
             factors held fixed -> MPI_Allgatherv assembles the full user
             factor matrix on every rank.
  item step: the same for items, with the user factors held fixed.

Inside a rank, the rows of a block are solved in parallel by shared-memory
threads (see openmp_operations.py). This gives a hybrid MPI + OpenMP design:
distributed memory between ranks, shared memory inside a rank.

Every rank ends each step with an identical copy of all parameters (the
Allgatherv result), so the result of training does not depend on the number
of ranks or threads (checked by tests/test_mpi.py). The explicit model is
bit-identical for any rank count; the implicit model's Gram matrix is summed in
a rank-dependent order, giving differences around 1e-15.
"""

import logging
import time
from typing import Dict, List

import numpy as np
from mpi4py import MPI

from hpc_training.data_loader import CSRBlock
from hpc_training.openmp_operations import solve_rows, solve_rows_implicit, sse_rows

logger = logging.getLogger(__name__)


class DistributedALS:
    def __init__(self, comm, n_users: int, n_items: int, global_mean: float,
                 user_bounds: List[int], item_bounds: List[int],
                 factors: int = 64, regularization: float = 0.05,
                 init_std: float = 0.1, seed: int = 42, backend: str = "numba",
                 mode: str = "explicit", alpha: float = 1.0):
        if mode not in ("explicit", "implicit"):
            raise ValueError("mode must be 'explicit' or 'implicit'")
        self.mode = mode
        self.alpha = alpha
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.n_users, self.n_items = n_users, n_items
        self.k = factors
        self.lam = regularization
        self.mu = global_mean
        self.backend = backend
        self.user_bounds, self.item_bounds = user_bounds, item_bounds

        # Identical initialisation on every rank (same seed). Users are solved
        # first, so their initial values are never used.
        rng = np.random.default_rng(seed)
        self.item_factors = rng.normal(0.0, init_std, size=(n_items, factors))
        self.item_bias = np.zeros(n_items)
        self.user_factors = np.zeros((n_users, factors))
        self.user_bias = np.zeros(n_users)

        self.timings = {"compute": 0.0, "communication": 0.0}

    # -------------------------------------------------------------- helpers
    def _allgather_rows(self, local_factors, local_bias, bounds, full_factors, full_bias):
        """Assemble the row blocks of all ranks into the full parameter arrays."""
        k1 = self.k + 1
        send = np.empty((local_factors.shape[0], k1))
        send[:, :self.k] = local_factors
        send[:, self.k] = local_bias
        counts = np.array([(bounds[p + 1] - bounds[p]) * k1 for p in range(self.size)])
        displs = np.array([bounds[p] * k1 for p in range(self.size)])
        recv = np.empty((bounds[-1], k1))
        self.comm.Allgatherv([send, MPI.DOUBLE], [recv, counts, displs, MPI.DOUBLE])
        full_factors[:] = recv[:, :self.k]
        full_bias[:] = recv[:, self.k]

    def _gram(self, fixed_factors, fixed_bounds):
        """Y^T Y: each rank sums its own rows, MPI_Allreduce adds the parts."""
        lo, hi = fixed_bounds[self.rank], fixed_bounds[self.rank + 1]
        part = fixed_factors[lo:hi].T @ fixed_factors[lo:hi]
        gram = np.empty_like(part)
        t0 = time.perf_counter()
        self.comm.Allreduce([part, MPI.DOUBLE], [gram, MPI.DOUBLE], op=MPI.SUM)
        return gram, time.perf_counter() - t0

    def _half_step(self, block: CSRBlock, fixed_factors, fixed_bias, fixed_bounds, bounds, full_factors, full_bias):
        t0 = time.perf_counter()
        comm_time = 0.0
        local_f = np.empty((block.n_rows, self.k))
        local_b = np.zeros(block.n_rows)
        if self.mode == "explicit":
            solve_rows(block.indptr, block.indices, block.values, fixed_factors, fixed_bias,
                       self.mu, self.lam, local_f, local_b, backend=self.backend)
        else:
            gram, comm_time = self._gram(fixed_factors, fixed_bounds)
            solve_rows_implicit(block.indptr, block.indices, block.values, fixed_factors, gram,
                                self.alpha, self.lam, local_f, backend=self.backend)
        t1 = time.perf_counter()
        self._allgather_rows(local_f, local_b, bounds, full_factors, full_bias)
        t2 = time.perf_counter()
        compute = (t1 - t0) - comm_time
        comm = (t2 - t1) + comm_time
        self.timings["compute"] += compute
        self.timings["communication"] += comm
        return compute, comm

    # ---------------------------------------------------------------- epoch
    def run_epoch(self, user_block: CSRBlock, item_block: CSRBlock) -> Dict[str, float]:
        cu, mu_ = self._half_step(user_block, self.item_factors, self.item_bias, self.item_bounds,
                                  self.user_bounds, self.user_factors, self.user_bias)
        ci, mi = self._half_step(item_block, self.user_factors, self.user_bias, self.user_bounds,
                                 self.item_bounds, self.item_factors, self.item_bias)
        return {"compute_s": cu + ci, "communication_s": mu_ + mi}

    def train_rmse(self, user_block: CSRBlock) -> float:
        """Distributed training RMSE: each rank scores its own users' ratings."""
        lo, hi = user_block.row_start, user_block.row_end
        local_sse = sse_rows(user_block.indptr, user_block.indices, user_block.values,
                             self.user_factors[lo:hi], self.user_bias[lo:hi],
                             self.item_factors, self.item_bias, self.mu, backend=self.backend)
        sse = self.comm.allreduce(local_sse, op=MPI.SUM)
        n = self.comm.allreduce(user_block.nnz, op=MPI.SUM)
        return float(np.sqrt(sse / max(n, 1)))

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        if self.mode == "implicit":
            return np.einsum("ij,ij->i", self.user_factors[users], self.item_factors[items])
        return (self.mu + self.user_bias[users] + self.item_bias[items]
                + np.einsum("ij,ij->i", self.user_factors[users], self.item_factors[items]))
