"""
Figures for the report, drawn only from files written by real runs:

  models/training_history.json          -> reports/figures/training_curves.png
  models/metrics.json                   -> reports/figures/test_metrics.png
  reports/benchmarks/benchmark_results.json
                                        -> reports/figures/scaling_speedup.png
                                           reports/figures/scaling_time_breakdown.png

A figure is skipped (with a message) when its input file does not exist.

    python scripts/generate_plots.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")

# Validated categorical palette (light surface), fixed order.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "legend.frameon": False,
})


def _load(path):
    if not os.path.exists(path):
        print(f"skip: {os.path.relpath(path, PROJECT_ROOT)} not found")
        return None
    with open(path) as f:
        return json.load(f)


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, PROJECT_ROOT)}")


def training_curves():
    hist = _load(os.path.join(PROJECT_ROOT, "models", "training_history.json"))
    if not hist:
        return
    ex = hist["explicit"]
    epochs = [e["epoch"] for e in ex]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(epochs, [e["train_rmse"] for e in ex], color=BLUE, lw=2, marker="o", ms=5)
    ax.plot(epochs, [e["val_rmse"] for e in ex], color=ORANGE, lw=2, marker="o", ms=5)
    ax.annotate(f"train {ex[-1]['train_rmse']:.3f}", (epochs[-1], ex[-1]["train_rmse"]),
                xytext=(8, 0), textcoords="offset points", va="center", color=INK)
    ax.annotate(f"validation {ex[-1]['val_rmse']:.3f}", (epochs[-1], ex[-1]["val_rmse"]),
                xytext=(8, 0), textcoords="offset points", va="center", color=INK)
    ax.set_xlabel("ALS epoch")
    ax.set_ylabel("RMSE (stars)")
    ax.set_title("Explicit ALS: rating error per epoch")
    ax.set_xticks(epochs)
    ax.set_xlim(0.5, epochs[-1] + 2.5)
    ax.set_ylim(0, max(max(e["train_rmse"], e["val_rmse"]) for e in ex) * 1.1)
    _save(fig, "training_curves.png")


def test_metrics():
    m = _load(os.path.join(PROJECT_ROOT, "models", "metrics.json"))
    if not m:
        return
    rp = m["test"]["rating_prediction"]
    rk = m["test"]["ranking"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})

    names = ["Global mean", "Bias baseline", "ALS"]
    vals = [rp["global_mean_baseline"]["rmse"], rp["bias_baseline"]["rmse"], rp["als"]["rmse"]]
    bars = a1.bar(names, vals, color=[INK_2, INK_2, BLUE], width=0.55, edgecolor=SURFACE, linewidth=2)
    a1.bar_label(bars, labels=[f"{v:.4f}" for v in vals], padding=3, color=INK)
    a1.set_ylabel("RMSE on test split (lower is better)")
    a1.set_title("Rating prediction")
    a1.set_ylim(0, max(vals) * 1.15)
    a1.grid(axis="x", visible=False)

    methods = ["popular", "content", "collaborative", "hybrid"]
    vals = [rk[x]["ndcg@10"] for x in methods]
    bars = a2.bar(methods, vals, color=[INK_2, INK_2, BLUE, ORANGE], width=0.55, edgecolor=SURFACE, linewidth=2)
    a2.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=3, color=INK)
    a2.set_ylabel("NDCG@10 on test split (higher is better)")
    a2.set_title("Top-10 recommendation")
    a2.set_ylim(0, max(vals) * 1.15)
    a2.grid(axis="x", visible=False)
    fig.suptitle("MovieLens ml-latest-small, held-out test split (20% of each user's ratings)",
                 color=INK_2, fontsize=9, y=0.995)
    fig.tight_layout()
    _save(fig, "test_metrics.png")


def _family(run):
    if run["ranks"] == 1 and run["threads"] == 1:
        return "baseline"
    if run["threads"] == 1:
        return "MPI ranks only"
    if run["ranks"] == 1:
        return "threads only"
    return "hybrid MPI x threads"


def scaling():
    b = _load(os.path.join(PROJECT_ROOT, "reports", "benchmarks", "benchmark_results.json"))
    if not b:
        return
    runs = [r for r in b["runs"] if r["backend"] == "numba"]
    base = next(r for r in runs if r["ranks"] == 1 and r["threads"] == 1)
    logical = b["machine"]["logical_cores"]
    physical = b["machine"].get("physical_cores")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    max_cores = max(r["cores"] for r in runs)
    a1.plot([1, max_cores], [1, max_cores], color="#9c9c9c", lw=1.5, ls="--")
    a1.annotate("ideal (linear)", (max_cores, max_cores), xytext=(-4, -14), textcoords="offset points",
                ha="right", color=INK_2, fontsize=9)
    styles = {"MPI ranks only": BLUE, "threads only": ORANGE, "hybrid MPI x threads": AQUA}
    for fam, color in styles.items():
        pts = sorted([base] + [r for r in runs if _family(r) == fam], key=lambda r: r["cores"])
        if len(pts) < 2:
            continue
        a1.plot([r["cores"] for r in pts], [r["speedup_vs_1x1"] for r in pts], color=color, lw=2,
                marker="o", ms=7, mec=SURFACE, mew=1.5, label=fam)
        if fam == "hybrid MPI x threads":
            hybrid = pts[1:]
            for r in hybrid:
                same = sorted([h for h in hybrid if h["cores"] == r["cores"]], key=lambda h: h["speedup_vs_1x1"])
                # several layouts with the same core count: stack their labels vertically
                dy = 8 + 11 * same.index(r) if len(same) > 1 else 8
                a1.annotate(f"{r['ranks']}x{r['threads']}", (r["cores"], max(h["speedup_vs_1x1"] for h in same)),
                            xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8, color=INK_2)
    if physical and physical < max_cores:
        a1.axvline(physical, color="#bbbbbb", lw=1)
        a1.annotate(f"{physical} physical cores", (physical, 0.3), xytext=(4, 0), textcoords="offset points",
                    color=INK_2, fontsize=8)
    a1.set_xlabel("cores used (MPI ranks x threads per rank)")
    a1.set_ylabel(f"speedup vs 1 rank x 1 thread ({base['training_s_median']:.2f}s)")
    a1.set_title("Strong scaling of ALS training")
    a1.set_ylim(0, max_cores + 0.5)
    a1.legend(loc="upper left")

    for fam, color in styles.items():
        pts = sorted([base] + [r for r in runs if _family(r) == fam], key=lambda r: r["cores"])
        if len(pts) < 2:
            continue
        a2.plot([r["cores"] for r in pts], [100 * r["efficiency"] for r in pts], color=color, lw=2,
                marker="o", ms=7, mec=SURFACE, mew=1.5, label=fam)
    a2.axhline(100, color="#9c9c9c", lw=1.5, ls="--")
    a2.set_xlabel("cores used")
    a2.set_ylabel("parallel efficiency (%) = speedup / cores")
    a2.set_title("Parallel efficiency")
    a2.set_ylim(0, 115)
    a2.legend(loc="lower left")
    s = b["settings"]
    fig.suptitle(f"Measured on {logical} logical / {physical} physical cores, "
                 f"{s['epochs']}+{s['implicit_epochs']} epochs, median of {s['repeats']} runs",
                 color=INK_2, fontsize=9, y=0.995)
    fig.tight_layout()
    _save(fig, "scaling_speedup.png")

    # compute vs communication, per configuration
    ordered = sorted(runs, key=lambda r: (r["cores"], r["ranks"]))
    labels = [f"{r['ranks']}x{r['threads']}" for r in ordered]
    comm = [r["communication_s_median"] for r in ordered]
    compute = [max(r["training_s_median"] - c, 0) for r, c in zip(ordered, comm)]
    fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(labels) + 2), 4.4))
    ax.bar(labels, compute, color=BLUE, width=0.6, edgecolor=SURFACE, linewidth=2, label="compute")
    ax.bar(labels, comm, bottom=compute, color=ORANGE, width=0.6, edgecolor=SURFACE, linewidth=2,
           label="MPI communication + waiting")
    for x, (c, m) in enumerate(zip(compute, comm)):
        ax.annotate(f"{c + m:.2f}s", (x, c + m), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=8, color=INK)
    ax.set_xlabel("MPI ranks x threads per rank")
    ax.set_ylabel("training time (s)")
    ax.set_title("Where the training time goes")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    _save(fig, "scaling_time_breakdown.png")


if __name__ == "__main__":
    training_curves()
    test_metrics()
    scaling()
