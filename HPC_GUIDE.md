# HPC guide: how the training is parallelised

## 1. The computation

Both models are matrix factorisations trained with **Alternating Least Squares (ALS)**.

| Model | Predicts | Per-row problem (k = latent dimension) |
|-------|----------|-----------------------------------------|
| Explicit ALS with biases | the star rating, `μ + b_u + b_i + p_u·q_i` | `(XᵀX + λ·n_u·I) w = Xᵀy`, size k+1 |
| Implicit ALS (Hu, Koren & Volinsky 2008) | how likely a user is to watch a movie, `x_u·y_i` | `(YᵀY + Yᵀ(C_u−I)Y + λI) x_u = YᵀC_u p_u`, size k |

One epoch has two half-steps:
1. Fix the item factors and solve every **user** row.
2. Fix the user factors and solve every **item** row.

**Every row is an independent least-squares problem.** That is what makes ALS a good HPC
workload: no locks, no races, and a deterministic result. Cost per row ≈
`n_ratings·(k+1)²` (building the normal equations) + `(k+1)³/3` (solving them).

Why not SGD (the original code)? SGD updates the same rows from many samples, so a parallel
version needs atomics or gradient averaging after every mini-batch. With 100k ratings, that
makes communication dominate. The original code also never converged (`RMSE: NaN` in its
metrics).

## 2. Two levels of parallelism

```
             MPI_COMM_WORLD (distributed memory)
  ┌───────────────┬───────────────┬───────────────┐
  │ rank 0        │ rank 1        │ rank P-1      │   each rank owns a contiguous block
  │ users 0..a    │ users a..b    │ users ..610   │   of users AND a block of items
  │ items 0..c    │ items c..d    │ items ..9742  │
  │ ┌──┬──┬──┐    │ ┌──┬──┬──┐    │ ┌──┬──┬──┐    │   inside a rank: T threads
  │ │t0│t1│t2│ …  │ │t0│t1│t2│ …  │ │t0│t1│t2│ …  │   (numba prange = OpenMP-style
  │ └──┴──┴──┘    │ └──┴──┴──┘    │ └──┴──┴──┘    │    parallel for over rows)
  └───────┬───────┴───────┬───────┴───────┬───────┘
          └──── MPI_Allgatherv (full factor matrix on every rank) ────┘
```

### Distributed memory: MPI (`hpc_training/data_loader.py`, `hpc_training/mpi_trainer.py`)

| Step | MPI call | Data |
|------|----------|------|
| Distribute the work | `bcast` (header), `scatter` (row blocks) | rank 0 reads the split, builds two CSR matrices (users×items and items×users) and sends every rank **only its own rows** |
| Implicit model: Gram matrix `YᵀY` | `Allreduce(SUM)` | each rank sums `yᵢyᵢᵀ` over its own block of the fixed side; one k×k reduction |
| After each half-step | `Allgatherv` | each rank contributes its solved rows (k+1 doubles per row) and every rank receives the full matrix |
| Training RMSE | `allreduce(SUM)` | each rank scores its own users' ratings |
| Epoch time | `allreduce(MAX)` | the wall time of an epoch is set by the slowest rank |
| Diagnostics | `gather` | per-rank compute/communication time, rows, ratings → `run_info.json` |

**Load balancing.** Blocks are contiguous rows with roughly equal *estimated cost*
(`balanced_partition`: `nnz·(k+1)² + (k+1)³/3` per row), not equal row counts. Movie
popularity is extremely skewed: one block may hold 300 movies, another 3,000.

**Determinism.** Every rank finishes each half-step with an identical copy of the
parameters, so the result does not depend on the number of ranks. Measured with 1 vs 3 ranks:
- the explicit model is **bit-identical**;
- the implicit model differs by at most **8.9e-16**. Its Gram matrix is a sum of per-rank
  partial sums, and floating-point addition order changes with the number of ranks.

`tests/test_mpi.py` trains with 1 and with 2 ranks and checks that all six parameter arrays
agree to 1e-6.

### Shared memory: threads (`hpc_training/openmp_operations.py`)

`@njit(parallel=True)` + `prange` over the rows of a block. numba runs this on its thread pool:
the OpenMP layer when available, otherwise TBB or its own workqueue. The kernel is the same
parallel-for pattern as OpenMP C code: `#pragma omp parallel for` over rows, a private
`(k+1)×(k+1)` system per iteration, and a `reduction(+:sse)` for the loss. Set the thread count
with `--threads` (or `OMP_NUM_THREADS`).

The NumPy backend (`--backend numpy`) is the serial reference implementation. Tests
check that the numba kernels give the same numbers (to 1e-9).

### GPU: CUDA (`hpc_training/cuda_kernels.cu`), optional

A standalone CUDA version of the explicit row solver. One thread block per row builds the
normal equations; then one thread per row does an in-place Cholesky solve. It includes a
GPU-vs-CPU self-test. **No NVIDIA GPU was available, so it has not been compiled with nvcc
or run on a GPU.** Its kernel code was compiled with g++ in a CPU emulation, where kernel
launches become loops over block and thread indices. There, its solutions matched the CPU
reference to 5e-16. It is not used by the pipeline.

## 3. Running it

```bash
mpiexec -n 4 python hpc_training/train.py --threads 2              # Windows, Microsoft MPI
mpirun -np 4 --bind-to none python hpc_training/train.py --threads 2   # Linux, Open MPI
python hpc_training/train.py --backend numpy                         # serial reference
sbatch scripts/slurm_train.sbatch                                    # Slurm cluster
```

Use `--bind-to none` with Open MPI. By default it pins each rank to one core, which would put
all of a rank's threads on that single core.

Useful flags: `--factors`, `--reg`, `--epochs`, `--implicit-factors`, `--implicit-reg`,
`--alpha`, `--implicit-epochs`, `--no-eval`, `--no-save`, `--run-info PATH`, `--verbose`.

Every run writes `models/run_info.json`: MPI size, threads, hosts, the timing of each phase,
and per-rank compute/communication time and row counts.

## 4. Measured scaling

Measured with `python scripts/benchmark.py`: 10 explicit + 10 implicit epochs on the full
training split, median of 3 runs. The machine was a Windows PC with **6 physical / 12 logical cores**,
using Microsoft MPI. "Training time" is measured inside `train.py` (data loading, JIT compilation and evaluation
are excluded). BLAS is pinned to 1 thread, so all parallelism comes from MPI ranks × numba threads. The raw data
is in `reports/benchmarks/benchmark_results.json` and the plots are in `reports/figures/scaling_*.png`.

| Backend | MPI ranks | Threads/rank | Cores | Training time (s) | Speedup vs numba 1×1 | Efficiency | MPI comm. share |
|---|---|---|---|---|---|---|---|
| numpy | 1 | 1 | 1 | 44.27 | 0.18× | 18% | 0% |
| numba | 1 | 1 | 1 | 7.76 | 1.00× | 100% | 3% |
| numba | 1 | 2 | 2 | 5.60 | 1.38× | 69% | 4% |
| numba | 2 | 1 | 2 | 5.11 | 1.52× | 76% | 20% |
| numba | 1 | 4 | 4 | 4.16 | 1.87× | 47% | 5% |
| numba | 2 | 2 | 4 | 3.62 | 2.14× | 54% | 22% |
| numba | 4 | 1 | 4 | 3.42 | 2.27× | 57% | 32% |
| numba | 1 | 8 | 8 | 3.32 | 2.34× | 29% | 7% |
| numba | 2 | 4 | 8 | 2.90 | 2.67× | 33% | 23% |
| numba | 4 | 2 | 8 | 2.90 | 2.68× | 33% | 33% |
| numba | 8 | 1 | 8 | 2.83 | 2.74× | 34% | 40% |
| numba | 1 | 12 | 12 | 2.67 | 2.90× | 24% | 6% |
| numba | 4 | 3 | 12 | 2.45 | 3.17× | 26% | 30% |
| numba | 6 | 2 | 12 | 2.80 | 2.77× | 23% | 37% |
| numba | 12 | 1 | 12 | 4.29 | 1.81× | 15% | 54% |

![speedup](reports/figures/scaling_speedup.png)
![time breakdown](reports/figures/scaling_time_breakdown.png)

**What the numbers show**

- **Compiled kernels vs pure NumPy:** 44.3 s → 7.76 s on one core
  (5.7× faster). The gain comes from compiled loops, BLAS products
  and the exact n×n shortcuts for movies with few ratings.
- **Best configuration:** 4 ranks × 3 threads, 2.45 s:
  **3.17× faster** than one core, and 18× faster than the serial NumPy version.
- **MPI alone** scales better than threads alone up to 4–8 processes (2.27× on 4 ranks). After that,
  communication takes over: at 12 ranks × 1 thread, 54% of the time is spent in
  `Allgatherv`/`Allreduce` (including waiting), and the run is slower than with 4 ranks. Every half-step,
  each rank receives the whole factor matrix (up to 9,742 × 129 doubles ≈ 10 MB).
- **Hybrid MPI × threads** gives the best results at high core counts. Fewer ranks means less
  communication, and threads share memory for free.
- **Efficiency falls with core count** for three reasons:
  1. The problem is small: one epoch takes about 0.39 s on one core.
  2. Only 6 cores are physical; the other 6 are hyper-threads sharing the same execution units.
  3. The per-row work is very uneven: a few popular movies have 200–300 ratings, while the median movie has 3.

  On a larger dataset (for example MovieLens 25M), the compute part grows much faster than the communication part,
  and the same code would scale further. That has not been measured here.


## 5. Hyper-parameter search

`scripts/tune_hyperparams.py` (it can run under MPI too) grid-searches both models on the
**validation** split. The results are in `reports/tuning_results.json`, and the defaults in
`train.py` are the best settings found:

- explicit: k ∈ {16, 32, 64} × λ ∈ {0.05, 0.1, 0.2} → **k = 64, λ = 0.1** (val RMSE 0.8500)
- implicit: k ∈ {32, 64, 128} × λ ∈ {10, 30, 50, 100} × α ∈ {1, 2, 4} → **k = 128, λ = 50, α = 2**
  (val NDCG@10 0.1682; k = 64 reached 0.1628 at a quarter of the cost)

The hybrid weights are chosen on the validation split at the end of each training run (16
combinations). The test split is used only for the final numbers.
