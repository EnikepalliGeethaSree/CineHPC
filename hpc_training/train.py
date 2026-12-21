"""
HPC training pipeline (MPI + OpenMP-style threads).

    mpiexec -n 4 python hpc_training/train.py --threads 2        # Windows (MS-MPI)
    mpirun  -np 4 python hpc_training/train.py --threads 2       # Linux (Open MPI)
    python hpc_training/train.py                                  # 1 process also works

Steps
  1. rank 0 loads the preprocessed MovieLens split and scatters row blocks
  2. explicit ALS (ratings, with biases) trained on all ranks
  3. implicit ALS (top-N ranking) trained on all ranks
  4. rank 0: baselines, hybrid weights tuned on the VALIDATION split,
     final metrics on the TEST split, artefacts saved to --output-dir

Every number written to metrics.json / training_history.json / run_info.json
is measured during this run.
"""

import argparse
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime, timezone

# Parallelism is managed explicitly (MPI ranks x numba threads). Keep the BLAS
# library single-threaded so it does not add hidden threads (must happen before
# numpy is imported; an explicit user setting wins).
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mpi4py import MPI  # noqa: E402

from hpc_training import openmp_operations as omp  # noqa: E402
from hpc_training.data_loader import MPIDataLoader  # noqa: E402
from hpc_training.evaluator import ModelEvaluator, ranking_metrics, rating_metrics, to_csr  # noqa: E402
from hpc_training.hybrid_model import HybridRecommendationModel  # noqa: E402
from hpc_training.mpi_trainer import DistributedALS  # noqa: E402
from preprocessing.collaborative_filter import BiasBaseline, GlobalMeanBaseline  # noqa: E402

# Default hyper-parameters. They were selected on the VALIDATION split with
# scripts/tune_hyperparams.py (results in reports/tuning_results.json).
DEFAULTS = dict(factors=64, reg=0.1, epochs=10, implicit_factors=128, implicit_reg=50.0, alpha=2.0, implicit_epochs=10)
HYBRID_GRID = [(1.0, c, p) for c in (0.0, 0.1, 0.25, 0.5) for p in (0.0, 0.1, 0.25, 0.5)]


class RankFilter(logging.Filter):
    def __init__(self, rank):
        super().__init__()
        self.rank = rank

    def filter(self, record):
        record.rank = self.rank
        return True


def setup_logger(rank: int, verbose: bool) -> logging.Logger:
    root = logging.getLogger()
    root.handlers = []
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s - Rank %(rank)d - %(message)s"))
    handler.addFilter(RankFilter(rank))
    root.addHandler(handler)
    root.setLevel(logging.INFO if (rank == 0 or verbose) else logging.WARNING)
    return logging.getLogger("train")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Distributed ALS training for the hybrid recommender")
    p.add_argument("--data-dir", default=os.path.join(PROJECT_ROOT, "data", "processed"))
    p.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "models"))
    p.add_argument("--factors", type=int, default=DEFAULTS["factors"], help="explicit ALS latent dimension")
    p.add_argument("--reg", type=float, default=DEFAULTS["reg"], help="explicit ALS regularisation (weighted-lambda)")
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"], help="explicit ALS epochs")
    p.add_argument("--implicit-factors", type=int, default=DEFAULTS["implicit_factors"])
    p.add_argument("--implicit-reg", type=float, default=DEFAULTS["implicit_reg"])
    p.add_argument("--alpha", type=float, default=DEFAULTS["alpha"], help="implicit confidence: c = 1 + alpha * rating")
    p.add_argument("--implicit-epochs", type=int, default=DEFAULTS["implicit_epochs"])
    p.add_argument("--skip-implicit", action="store_true", help="train only the explicit model")
    p.add_argument("--threads", type=int, default=None,
                   help="shared-memory threads per MPI rank (default: OMP_NUM_THREADS or cores / ranks)")
    p.add_argument("--backend", choices=["numba", "numpy"], default="numba",
                   help="numba = parallel threaded kernels, numpy = serial reference kernels")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-eval", action="store_true", help="skip evaluation (used by benchmarks)")
    p.add_argument("--no-save", action="store_true", help="do not write model files (used by benchmarks)")
    p.add_argument("--run-info", default=None, help="where to write run_info.json (default: <output-dir>/run_info.json)")
    p.add_argument("--verbose", action="store_true", help="log from every rank")
    # Compatibility with the old command line (ignored / mapped).
    p.add_argument("--use-openmp", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--embedding-dim", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--learning-rate", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument("--regularization", type=float, default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.embedding_dim:
        args.factors = args.implicit_factors = args.embedding_dim
    return args


def default_threads(size: int) -> int:
    env = os.environ.get("OMP_NUM_THREADS")
    if env and env.isdigit():
        return int(env)
    return max(1, (os.cpu_count() or 1) // size)


def train_model(comm, loader_data, args, mode, factors, reg, epochs, alpha, log):
    rank = comm.Get_rank()
    d = loader_data
    model = DistributedALS(
        comm, d["n_users"], d["n_items"], d["global_mean"], d["user_bounds"], d["item_bounds"],
        factors=factors, regularization=reg, seed=args.seed, backend=args.backend,
        mode=mode, alpha=alpha, init_std=0.1 if mode == "explicit" else 0.01,
    )
    history = []
    if rank == 0:
        vu, vi, vr = d["val"]
    for epoch in range(1, epochs + 1):
        comm.Barrier()
        t0 = time.perf_counter()
        step = model.run_epoch(d["user_block"], d["item_block"])
        epoch_time = time.perf_counter() - t0
        # wall time of an epoch = slowest rank
        epoch_time = comm.allreduce(epoch_time, op=MPI.MAX)
        entry = {"epoch": epoch, "epoch_time_s": epoch_time,
                 "compute_s_rank0": step["compute_s"], "communication_s_rank0": step["communication_s"]}
        if mode == "explicit":
            entry["train_rmse"] = model.train_rmse(d["user_block"])
            if rank == 0:
                entry["val_rmse"] = rating_metrics(model.predict(vu, vi), vr)["rmse"]
        history.append(entry)
        if rank == 0:
            extra = (f"train RMSE {entry['train_rmse']:.4f}  val RMSE {entry['val_rmse']:.4f}  "
                     if mode == "explicit" else "")
            log.info(f"[{mode}] epoch {epoch:2d}/{epochs}  {extra}time {epoch_time:.3f}s "
                     f"(compute {step['compute_s']:.3f}s, comm {step['communication_s']:.3f}s)")
    per_rank = comm.gather({"rank": rank, "compute_s": model.timings["compute"],
                            "communication_s": model.timings["communication"],
                            "user_rows": d["user_block"].n_rows, "item_rows": d["item_block"].n_rows,
                            "nnz": d["user_block"].nnz}, root=0)
    return model, history, per_rank


def tune_hybrid(model, history_csr, val_csr, log):
    """Pick the hybrid weights that maximise NDCG@10 on the validation split."""
    results = []
    for wc, wb, wp in HYBRID_GRID:
        w = {"collaborative": wc, "content": wb, "popularity": wp}
        m = ranking_metrics(model, "hybrid", history_csr, val_csr, weights=w)
        results.append({"weights": w, **m})
    best = max(results, key=lambda r: r["ndcg@10"])
    log.info(f"Hybrid weights chosen on validation: {best['weights']} (val NDCG@10 {best['ndcg@10']:.4f})")
    return best["weights"], results


def main(argv=None):
    args = parse_args(argv)
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    log = setup_logger(rank, args.verbose)
    t_start = time.perf_counter()

    args.backend = omp.resolve_backend(args.backend)
    threads = omp.set_num_threads(args.threads or default_threads(size)) if args.backend == "numba" else 1

    if rank == 0:
        log.info("=" * 78)
        log.info("HPC RECOMMENDATION TRAINING  |  MPI ranks: %d  |  threads/rank: %d  |  backend: %s",
                 size, threads, args.backend)
        log.info("=" * 78)

    # JIT-compile kernels before timing anything (numba caches to disk, so
    # this is only slow the very first time).
    t0 = time.perf_counter()
    if args.backend == "numba":
        _warmup()
    jit_time = comm.allreduce(time.perf_counter() - t0, op=MPI.MAX)

    t0 = time.perf_counter()
    data = MPIDataLoader(args.data_dir, comm).load(max(args.factors, args.implicit_factors))
    load_time = time.perf_counter() - t0
    log.info("Rank %d owns %d users / %d items (%d ratings)", rank,
             data["user_block"].n_rows, data["item_block"].n_rows, data["user_block"].nnz)

    t0 = time.perf_counter()
    explicit, explicit_hist, explicit_ranks = train_model(
        comm, data, args, "explicit", args.factors, args.reg, args.epochs, 0.0, log)
    explicit_time = time.perf_counter() - t0

    implicit, implicit_hist, implicit_ranks, implicit_time = None, [], None, 0.0
    if not args.skip_implicit:
        t0 = time.perf_counter()
        implicit, implicit_hist, implicit_ranks = train_model(
            comm, data, args, "implicit", args.implicit_factors, args.implicit_reg,
            args.implicit_epochs, args.alpha, log)
        implicit_time = time.perf_counter() - t0
    train_time = explicit_time + implicit_time
    hostnames = comm.gather(MPI.Get_processor_name(), root=0)

    if rank != 0:
        return 0

    log.info("Training finished: explicit %.2fs, implicit %.2fs (JIT warm-up %.2fs excluded)",
             explicit_time, implicit_time, jit_time)

    catalog = data["catalog"]
    n_users, n_items = data["n_users"], data["n_items"]
    tu, ti, tr = data["train"]
    vu, vi, vr = data["val"]
    su, si, sr = data["test"]
    content = sp.load_npz(os.path.join(args.data_dir, "content_features.npz"))
    item_counts = np.bincount(ti, minlength=n_items)

    model = HybridRecommendationModel(
        explicit.user_factors, explicit.item_factors, explicit.user_bias, explicit.item_bias,
        explicit.mu, content, item_counts,
        hyperparams={"explicit": {"factors": args.factors, "reg": args.reg, "epochs": args.epochs},
                     "implicit": None if implicit is None else {
                         "factors": args.implicit_factors, "reg": args.implicit_reg,
                         "alpha": args.alpha, "epochs": args.implicit_epochs}},
        implicit_user_factors=None if implicit is None else implicit.user_factors,
        implicit_item_factors=None if implicit is None else implicit.item_factors,
    )

    metrics, eval_time = None, 0.0
    if not args.no_eval:
        t0 = time.perf_counter()
        train_csr = to_csr(tu, ti, tr, n_users, n_items)
        val_csr = to_csr(vu, vi, vr, n_users, n_items)
        weights, tuning = tune_hybrid(model, train_csr, val_csr, log)
        model.hybrid_weights = weights

        gm = GlobalMeanBaseline().fit(tu, ti, tr, n_users, n_items)
        bb = BiasBaseline().fit(tu, ti, tr, n_users, n_items)
        # Test time: the model knows train + validation ratings.
        known = to_csr(np.concatenate([tu, vu]), np.concatenate([ti, vi]), np.concatenate([tr, vr]), n_users, n_items)
        evaluator = ModelEvaluator(k=10, relevance_threshold=4.0)
        test_results = evaluator.evaluate(
            model, known, (su, si, sr),
            baselines={"global_mean_baseline": gm.predict(su, si), "bias_baseline": bb.predict(su, si)})
        val_rating = {"als": rating_metrics(model.predict(vu, vi), vr),
                      "bias_baseline": rating_metrics(bb.predict(vu, vi), vr)}
        eval_time = time.perf_counter() - t0
        metrics = {
            "split": "test (20% of each user's ratings, never used for training or tuning)",
            "test": test_results,
            "validation": {"rating_prediction": val_rating, "hybrid_weight_search": tuning},
            "hybrid_weights": weights,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _log_metrics(log, test_results)

    run_info = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mpi": {"size": size, "library": MPI.Get_library_version().strip().splitlines()[0],
                "hosts": sorted(set(hostnames)), "rank_hosts": hostnames},
        "threads_per_rank": threads,
        "backend": args.backend,
        "threading_layer": omp.threading_layer(),
        "platform": {"python": platform.python_version(), "numpy": np.__version__, "os": platform.platform(),
                     "cpu_count": os.cpu_count()},
        "hyperparams": model.hyperparams,
        "timings_s": {"jit_warmup": jit_time, "data_load_and_scatter": load_time, "explicit_training": explicit_time,
                      "implicit_training": implicit_time, "training_total": train_time,
                      "evaluation": eval_time, "wall_total": time.perf_counter() - t_start},
        "per_rank": {"explicit": explicit_ranks, "implicit": implicit_ranks},
        "dataset": catalog["stats"],
    }

    if not args.no_save:
        _save(args, model, catalog, data, metrics, explicit_hist, implicit_hist, run_info, log)
    if args.run_info or not args.no_save:
        path = args.run_info or os.path.join(args.output_dir, "run_info.json")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(run_info, f, indent=2)
    log.info("Total wall time %.2fs", time.perf_counter() - t_start)
    return 0


def _warmup():
    """Compile the numba kernels on a tiny problem."""
    indptr = np.array([0, 2], dtype=np.int64)
    idx = np.array([0, 1], dtype=np.int32)
    val = np.array([4.0, 3.0])
    f = np.full((2, 2), 0.1)
    b = np.zeros(2)
    out_f, out_b = np.empty((1, 2)), np.empty(1)
    omp.solve_rows(indptr, idx, val, f, b, 3.5, 0.1, out_f, out_b)
    omp.solve_rows_implicit(indptr, idx, val, f, f.T @ f, 1.0, 0.1, out_f)
    omp.sse_rows(indptr, idx, val, out_f, out_b, f, b, 3.5)


def _log_metrics(log, results):
    rp = results["rating_prediction"]
    log.info("-" * 78)
    log.info("TEST SET RESULTS")
    for name in ("global_mean_baseline", "bias_baseline", "als"):
        log.info(f"  rating  {name:22s} RMSE {rp[name]['rmse']:.4f}  MAE {rp[name]['mae']:.4f}")
    for name, m in results["ranking"].items():
        log.info(f"  top-10  {name:22s} P {m['precision@10']:.4f}  R {m['recall@10']:.4f}  "
                 f"NDCG {m['ndcg@10']:.4f}  HR {m['hit_rate@10']:.4f}  cov {m['coverage@10']:.4f}")
    log.info("-" * 78)


def _save(args, model, catalog, data, metrics, explicit_hist, implicit_hist, run_info, log):
    out = args.output_dir
    os.makedirs(out, exist_ok=True)
    model.save(out)

    # Everything the web app needs, so models/ is a self-contained artefact.
    tu, ti, tr = data["train"]
    vu, vi, vr = data["val"]
    su, si, sr = data["test"]
    all_ratings = to_csr(np.concatenate([tu, vu, su]), np.concatenate([ti, vi, si]),
                         np.concatenate([tr, vr, sr]), data["n_users"], data["n_items"])
    sp.save_npz(os.path.join(out, "interactions.npz"), all_ratings.astype(np.float32))

    metadata = {
        "source": catalog["source"],
        "stats": catalog["stats"],
        "user_ids": catalog["user_ids"],
        "items": catalog["items"],
        "hyperparams": model.hyperparams,
        "hybrid_weights": model.hybrid_weights,
        "trained_at": run_info["timestamp"],
        "mpi_size": run_info["mpi"]["size"],
        "threads_per_rank": run_info["threads_per_rank"],
        "note": "Collaborative models were trained on the train split only (70% of each user's ratings).",
    }
    with open(os.path.join(out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False)
    if metrics is not None:
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
    with open(os.path.join(out, "training_history.json"), "w") as f:
        json.dump({"explicit": explicit_hist, "implicit": implicit_hist}, f, indent=2)
    log.info("Artefacts saved to %s", os.path.abspath(out))


if __name__ == "__main__":
    sys.exit(main())
