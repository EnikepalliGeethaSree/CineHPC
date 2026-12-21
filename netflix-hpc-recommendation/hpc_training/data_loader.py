"""
MPI data loading and distribution.

Rank 0 reads the preprocessed split (``data/processed/ratings_split.npz``),
builds two CSR views of the training ratings (rows = users and rows = items),
partitions the rows into contiguous, cost-balanced blocks (one per MPI rank)
and scatters each rank only its own blocks. Validation and test ratings stay
on rank 0, which does the evaluation.
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)


@dataclass
class CSRBlock:
    """Rows [row_start, row_end) of a CSR matrix, with local indptr."""
    row_start: int
    row_end: int
    indptr: np.ndarray   # int64, length n_rows + 1, starts at 0
    indices: np.ndarray  # int32 global column ids
    values: np.ndarray   # float64 ratings

    @property
    def n_rows(self) -> int:
        return self.row_end - self.row_start

    @property
    def nnz(self) -> int:
        return int(self.indptr[-1])


def build_csr(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, n_rows: int, n_cols: int) -> sp.csr_matrix:
    m = sp.csr_matrix((vals.astype(np.float64), (rows, cols)), shape=(n_rows, n_cols))
    m.sum_duplicates()
    m.sort_indices()
    return m


def balanced_partition(row_nnz: np.ndarray, n_parts: int, k: int) -> List[int]:
    """Split rows into ``n_parts`` contiguous blocks with similar ALS cost.

    Cost of one row ~ nnz * (k+1)^2 (building the normal equations) +
    (k+1)^3 / 3 (solving them). Returns block boundaries (length n_parts + 1).
    """
    n = len(row_nnz)
    cost = row_nnz.astype(np.float64) * (k + 1) ** 2 + (k + 1) ** 3 / 3.0
    cum = np.concatenate([[0.0], np.cumsum(cost)])
    targets = cum[-1] * np.arange(1, n_parts) / n_parts
    cuts = np.searchsorted(cum, targets).tolist()
    bounds = [0] + [min(max(c, 0), n) for c in cuts] + [n]
    for p in range(1, len(bounds)):  # keep boundaries non-decreasing
        bounds[p] = max(bounds[p], bounds[p - 1])
    return bounds


def slice_csr(m: sp.csr_matrix, start: int, end: int) -> CSRBlock:
    lo, hi = m.indptr[start], m.indptr[end]
    return CSRBlock(
        row_start=start,
        row_end=end,
        indptr=(m.indptr[start:end + 1] - lo).astype(np.int64),
        indices=m.indices[lo:hi].astype(np.int32),
        values=m.data[lo:hi].astype(np.float64),
    )


class MPIDataLoader:
    def __init__(self, data_dir: str, comm):
        self.data_dir = data_dir
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()

    def load(self, k: int) -> Dict:
        """Collective call. Returns a dict with this rank's blocks.

        Keys on every rank: n_users, n_items, global_mean, n_train,
        user_block, item_block, user_bounds, item_bounds.
        Keys only on rank 0: train/val/test arrays, catalog.
        """
        out: Dict = {}
        if self.rank == 0:
            split_path = os.path.join(self.data_dir, "ratings_split.npz")
            catalog_path = os.path.join(self.data_dir, "catalog.json")
            if not os.path.exists(split_path) or not os.path.exists(catalog_path):
                payload = {"error": f"Processed data not found in {self.data_dir}. "
                                    f"Run: python preprocessing/data_preprocessor.py"}
            else:
                payload = None
        else:
            payload = None
        payload = self.comm.bcast(payload, root=0)
        if payload is not None:
            raise FileNotFoundError(payload["error"])

        if self.rank == 0:
            data = np.load(split_path)
            with open(catalog_path, "r", encoding="utf-8") as f:
                catalog = json.load(f)
            n_users = catalog["stats"]["n_users"]
            n_items = catalog["stats"]["n_items"]
            tu, ti, tr = data["train_users"], data["train_items"], data["train_ratings"]
            global_mean = float(np.mean(tr, dtype=np.float64))

            by_user = build_csr(tu, ti, tr, n_users, n_items)
            by_item = by_user.T.tocsr()
            by_item.sort_indices()

            user_bounds = balanced_partition(np.diff(by_user.indptr), self.size, k)
            item_bounds = balanced_partition(np.diff(by_item.indptr), self.size, k)
            user_blocks = [slice_csr(by_user, user_bounds[p], user_bounds[p + 1]) for p in range(self.size)]
            item_blocks = [slice_csr(by_item, item_bounds[p], item_bounds[p + 1]) for p in range(self.size)]
            header = dict(n_users=n_users, n_items=n_items, global_mean=global_mean, n_train=int(len(tr)),
                          user_bounds=user_bounds, item_bounds=item_bounds)

            out.update(
                train=(tu, ti, tr),
                val=(data["val_users"], data["val_items"], data["val_ratings"]),
                test=(data["test_users"], data["test_items"], data["test_ratings"]),
                catalog=catalog,
                train_csr=by_user,
            )
            logger.info("Loaded %d train / %d val / %d test ratings (%d users x %d items)",
                        len(tr), len(data["val_ratings"]), len(data["test_ratings"]), n_users, n_items)
        else:
            header, user_blocks, item_blocks = None, None, None

        header = self.comm.bcast(header, root=0)
        out.update(header)
        out["user_block"] = self.comm.scatter(user_blocks, root=0)
        out["item_block"] = self.comm.scatter(item_blocks, root=0)
        return out
