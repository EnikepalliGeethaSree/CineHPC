"""
Strong-scaling benchmark of the distributed ALS training.

Runs hpc_training/train.py with different (MPI ranks x threads per rank)
configurations on the same data and the same number of epochs, and records
the training time each run measures itself (run_info.json; JIT compilation
and evaluation are excluded). Each configuration is repeated and the median is
kept.

    python scripts/benchmark.py                       # default grid
    python scripts/benchmark.py --configs 1x1,2x1,4x1 --repeats 3 --epochs 5

Results: reports/benchmarks/benchmark_results.json and .csv
Plots:   python scripts/generate_plots.py   (also called at the end)
"""

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(PROJECT_ROOT, "hpc_training", "train.py")


def find_launcher():
    for name in ("mpiexec", "mpirun"):
        path = shutil.which(name)
        if path:
            return path
    sys.exit("No MPI launcher (mpiexec / mpirun) found on PATH.")


def launcher_args(launcher, n):
    """Open MPI binds each rank to one core by default, which would serialise
    the threads; --bind-to none lets the OS schedule every thread."""
    args = [launcher, "-n", str(n)]
    try:
        version = subprocess.run([launcher, "--version"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        version = ""
    if "Open MPI" in version or "OpenRTE" in version:
        args += ["--oversubscribe", "--bind-to", "none"]
    return args


def default_configs(cores):
    grid = [(1, 1), (1, 2), (1, 4), (2, 1), (4, 1), (2, 2), (4, 2), (2, 4)]
    if cores >= 8:
        grid += [(1, 8), (8, 1)]
    if cores >= 12:
        grid += [(4, 3), (6, 2), (12, 1), (1, 12)]
    return [(p, t) for p, t in grid if p * t <= cores]


def run_one(launcher, ranks, threads, backend, epochs, implicit_epochs, data_dir):
    with tempfile.TemporaryDirectory() as tmp:
        info_path = os.path.join(tmp, "run_info.json")
        cmd = launcher_args(launcher, ranks) + [
            sys.executable, TRAIN, "--threads", str(threads), "--backend", backend,
            "--epochs", str(epochs), "--implicit-epochs", str(implicit_epochs),
            "--data-dir", data_dir, "--no-eval", "--no-save", "--run-info", info_path]
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OMPI_ALLOW_RUN_AS_ROOT="1",
                   OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=PROJECT_ROOT, timeout=3600)
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"run failed ({ranks}x{threads}):\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        with open(info_path) as f:
            info = json.load(f)
    t = info["timings_s"]
    comm = sum(r["communication_s"] for r in info["per_rank"]["explicit"]) / ranks
    comm += sum(r["communication_s"] for r in (info["per_rank"]["implicit"] or [])) / ranks
    return {"training_s": t["training_total"], "explicit_s": t["explicit_training"],
            "implicit_s": t["implicit_training"], "mean_rank_communication_s": comm,
            "process_wall_s": wall, "threading_layer": info["threading_layer"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default=None, help="comma list of RANKSxTHREADS, e.g. 1x1,2x2,4x1")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--implicit-epochs", type=int, default=5)
    p.add_argument("--no-numpy-baseline", action="store_true", help="skip the serial NumPy reference run")
    p.add_argument("--data-dir", default=os.path.join(PROJECT_ROOT, "data", "processed"))
    p.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "reports", "benchmarks"))
    args = p.parse_args()

    launcher = find_launcher()
    cores = os.cpu_count() or 1
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except Exception:
        physical = None
    configs = ([tuple(int(x) for x in c.lower().split("x")) for c in args.configs.split(",")]
               if args.configs else default_configs(cores))
    if (1, 1) not in configs:
        configs.insert(0, (1, 1))

    print(f"Launcher: {launcher}\nLogical cores: {cores}, physical cores: {physical}\n"
          f"Epochs: {args.epochs} explicit + {args.implicit_epochs} implicit, repeats: {args.repeats}\n")

    runs = []
    jobs = [(r, t, "numba") for r, t in configs]
    if not args.no_numpy_baseline:
        jobs.insert(0, (1, 1, "numpy"))
    for ranks, threads, backend in jobs:
        samples = []
        for rep in range(args.repeats):
            res = run_one(launcher, ranks, threads, backend, args.epochs, args.implicit_epochs, args.data_dir)
            samples.append(res)
            print(f"  {backend:5s} {ranks:2d} ranks x {threads:2d} threads  run {rep + 1}: "
                  f"training {res['training_s']:.3f}s", flush=True)
        med = statistics.median(s["training_s"] for s in samples)
        runs.append({"backend": backend, "ranks": ranks, "threads": threads, "cores": ranks * threads,
                     "training_s_median": med,
                     "training_s_all": [s["training_s"] for s in samples],
                     "explicit_s_median": statistics.median(s["explicit_s"] for s in samples),
                     "implicit_s_median": statistics.median(s["implicit_s"] for s in samples),
                     "communication_s_median": statistics.median(s["mean_rank_communication_s"] for s in samples),
                     "threading_layer": samples[0]["threading_layer"]})

    base = next(r for r in runs if r["backend"] == "numba" and r["ranks"] == 1 and r["threads"] == 1)
    for r in runs:
        r["speedup_vs_1x1"] = base["training_s_median"] / r["training_s_median"]
        r["efficiency"] = r["speedup_vs_1x1"] / r["cores"]

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {"logical_cores": cores, "physical_cores": physical, "launcher": launcher,
                    "platform": sys.platform},
        "settings": {"epochs": args.epochs, "implicit_epochs": args.implicit_epochs, "repeats": args.repeats,
                     "metric": "training time measured inside train.py (JIT + evaluation excluded), median of repeats",
                     "blas_threads": 1},
        "baseline": "numba backend, 1 MPI rank x 1 thread",
        "runs": runs,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "benchmark_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.out_dir, "benchmark_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backend", "ranks", "threads", "cores", "training_s_median", "speedup_vs_1x1", "efficiency",
                    "communication_s_median"])
        for r in runs:
            w.writerow([r["backend"], r["ranks"], r["threads"], r["cores"], f"{r['training_s_median']:.4f}",
                        f"{r['speedup_vs_1x1']:.3f}", f"{r['efficiency']:.3f}", f"{r['communication_s_median']:.4f}"])

    print("\n" + "=" * 72)
    print(f"{'backend':8s}{'ranks':>6s}{'thr':>5s}{'cores':>6s}{'time (s)':>11s}{'speedup':>9s}{'effic.':>8s}")
    for r in runs:
        print(f"{r['backend']:8s}{r['ranks']:6d}{r['threads']:5d}{r['cores']:6d}{r['training_s_median']:11.3f}"
              f"{r['speedup_vs_1x1']:9.2f}{r['efficiency']:8.2f}")
    print("=" * 72)
    print(f"Saved to {args.out_dir}")

    subprocess.run([sys.executable, os.path.join(PROJECT_ROOT, "scripts", "generate_plots.py")], cwd=PROJECT_ROOT)


if __name__ == "__main__":
    main()
