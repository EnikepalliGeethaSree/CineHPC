"""
Grid search of ALS hyper-parameters on the VALIDATION split.

The defaults in hpc_training/train.py come from this script. The test split
is never touched here.

    python scripts/tune_hyperparams.py                 # single process
    mpiexec -n 4 python scripts/tune_hyperparams.py    # distributed

Writes reports/tuning_results.json.
"""

import argparse
import json
import os
import sys
import time

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import scipy.sparse as sp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from mpi4py import MPI  # noqa: E402

from hpc_training import openmp_operations as omp  # noqa: E402
from hpc_training.data_loader import MPIDataLoader  # noqa: E402
from hpc_training.evaluator import ranking_metrics, rating_metrics, to_csr  # noqa: E402
from hpc_training.hybrid_model import HybridRecommendationModel  # noqa: E402
from hpc_training.mpi_trainer import DistributedALS  # noqa: E402

EXPLICIT_GRID = [(k, lam) for k in (16, 32, 64) for lam in (0.05, 0.1, 0.2)]
IMPLICIT_GRID = [(k, lam, a) for k in (32, 64, 128) for lam in (10.0, 30.0, 50.0, 100.0) for a in (1.0, 2.0, 4.0)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.path.join(PROJECT_ROOT, "data", "processed"))
    p.add_argument("--out", default=os.path.join(PROJECT_ROOT, "reports", "tuning_results.json"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--threads", type=int, default=None)
    args = p.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    omp.set_num_threads(args.threads or max(1, (os.cpu_count() or 1) // size))
    data = MPIDataLoader(args.data_dir, comm).load(128)
    if rank == 0:
        vu, vi, vr = data["val"]
        tu, ti, tr = data["train"]
        n_users, n_items = data["n_users"], data["n_items"]
        hist = to_csr(tu, ti, tr, n_users, n_items)
        val = to_csr(vu, vi, vr, n_users, n_items)
        content = sp.load_npz(os.path.join(args.data_dir, "content_features.npz"))
        counts = np.bincount(ti, minlength=n_items)

    results = {"explicit": [], "implicit": [], "epochs": args.epochs, "split": "validation"}
    for k, lam in EXPLICIT_GRID:
        m = DistributedALS(comm, data["n_users"], data["n_items"], data["global_mean"],
                           data["user_bounds"], data["item_bounds"], factors=k, regularization=lam)
        t0 = time.perf_counter()
        for _ in range(args.epochs):
            m.run_epoch(data["user_block"], data["item_block"])
        if rank == 0:
            r = rating_metrics(m.predict(vu, vi), vr)
            results["explicit"].append({"factors": k, "reg": lam, "val_rmse": r["rmse"], "val_mae": r["mae"],
                                        "train_time_s": time.perf_counter() - t0})
            print(f"explicit k={k:3d} reg={lam:<5} val RMSE {r['rmse']:.4f}", flush=True)

    for k, lam, alpha in IMPLICIT_GRID:
        m = DistributedALS(comm, data["n_users"], data["n_items"], data["global_mean"],
                           data["user_bounds"], data["item_bounds"], factors=k, regularization=lam,
                           mode="implicit", alpha=alpha, init_std=0.01)
        t0 = time.perf_counter()
        for _ in range(args.epochs):
            m.run_epoch(data["user_block"], data["item_block"])
        if rank == 0:
            elapsed = time.perf_counter() - t0
            zeros_u, zeros_i = np.zeros((n_users, k)), np.zeros((n_items, k))
            model = HybridRecommendationModel(zeros_u, zeros_i, np.zeros(n_users), np.zeros(n_items), 0.0,
                                              content, counts, implicit_user_factors=m.user_factors,
                                              implicit_item_factors=m.item_factors)
            r = ranking_metrics(model, "collaborative", hist, val)
            results["implicit"].append({"factors": k, "reg": lam, "alpha": alpha, "train_time_s": elapsed, **r})
            print(f"implicit k={k:3d} reg={lam:<5} alpha={alpha:<4} val NDCG@10 {r['ndcg@10']:.4f}", flush=True)

    if rank == 0:
        best_e = min(results["explicit"], key=lambda r: r["val_rmse"])
        best_i = max(results["implicit"], key=lambda r: r["ndcg@10"])
        results["best_explicit"] = best_e
        results["best_implicit"] = best_i
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nBest explicit: k={best_e['factors']} reg={best_e['reg']} (val RMSE {best_e['val_rmse']:.4f})")
        print(f"Best implicit: k={best_i['factors']} reg={best_i['reg']} alpha={best_i['alpha']} "
              f"(val NDCG@10 {best_i['ndcg@10']:.4f})")
        print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
