# HPC Movie Recommendation System (MPI + OpenMP-style threads, Docker)

A hybrid movie recommender trained on the **real MovieLens dataset** with a
**distributed ALS (Alternating Least Squares)** algorithm:
- **MPI** across processes and nodes;
- **multi-threaded** numba kernels inside each process (OpenMP-style `parallel for`).

It is served by a Flask web app and REST API.
- **Docker deployment:** verified locally with Docker Compose.
- **AWS (EC2, ECS Fargate, ParallelCluster/Slurm) and Kubernetes:** configuration files are
  included but have **not** been deployed. See
  [Deployment status](#deployment-status-verified-vs-not-tested).

Every number in this README was measured on the real data by the code in this repository.
Nothing is synthetic or hand-entered. Re-run the commands to reproduce them.

---

## Results (MovieLens ml-latest-small, held-out test split)

The dataset has 610 users, 9,742 movies and 100,836 ratings. Each user's ratings were split
randomly 70% train / 10% validation / 20% test, with a fixed seed. Hyper-parameters and
hybrid weights were chosen on **validation**. The numbers below are from the **test** split,
which was used for nothing else.

**Rating prediction**

| Model | RMSE | MAE |
|-------|------|-----|
| Predict the global mean | 1.0442 | 0.8266 |
| Bias baseline (μ + b_u + b_i) | 0.8770 | 0.6755 |
| **Explicit ALS** (k=64, λ=0.1) | **0.8613** | **0.6578** |

**Top-10 recommendation** (relevant = rated ≥ 4★ in the test split; ranks all 9,742 movies minus those already rated)

| Method | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 | Coverage |
|--------|------|------|------|------|------|
| Most popular | 0.110 | 0.092 | 0.147 | 0.536 | 0.6% |
| Content-based (genres, tags, decade) | 0.004 | 0.003 | 0.006 | 0.035 | 34.0% |
| Collaborative (implicit ALS, k=128) | 0.205 | 0.203 | 0.277 | 0.760 | 5.2% |
| **Hybrid** (1.0·CF + 0.5·content + 0.1·popularity) | **0.208** | **0.207** | **0.282** | **0.770** | 5.3% |

The hybrid recommender finds almost **twice as many relevant movies as popularity**
(NDCG 0.282 vs 0.147). Content-based scoring is weak on its own, but it adds a little in
the blend and gives the widest catalogue coverage. Figures: `reports/figures/`.

### Training speedup (MPI × threads)

![Strong scaling and parallel efficiency of ALS training](reports/figures/scaling_speedup.png)

Speedup is measured against one compiled (numba) core. Training time is 10 explicit + 10
implicit ALS epochs, median of 3 runs, on a 6-core / 12-thread PC:

| Configuration | Training time | Speedup |
|---|---|---|
| Plain NumPy, 1 core (reference) | 44.27 s | — |
| numba, 1 rank × 1 thread | 7.76 s | 1.00× |
| **Hybrid: 4 MPI ranks × 3 threads** | **2.45 s** | **3.17×** |
| 12 MPI ranks × 1 thread | 4.29 s | 1.81× (54% of the time is communication) |

Past 6 cores (the number of physical cores), extra ranks add communication faster than they
remove compute. That is why the hybrid MPI × threads layout scales best. Full table and
analysis: [HPC_GUIDE.md](HPC_GUIDE.md#4-measured-scaling).

---

## Screenshots

These were taken from the app running in the Docker container (`docker compose up`) and serving
the models trained inside the MPI training container.

**Personalised recommendations** (hybrid model; the 232 movies user 1 already rated are excluded)

![Home page with recommendations for user 1](docs/images/home.png)

**The user's own highest-rated movies**, shown for comparison

![User 1's rating history](docs/images/history.png)

**Model & HPC panel**: the test-set metrics and training configuration come from
`models/metrics.json` and `models/run_info.json`

![Model and HPC metrics panel](docs/images/model-hpc.png)

---

## Quick start

```bash
pip install -r requirements-dev.txt                 # Python 3.11+, plus an MPI implementation
python preprocessing/data_preprocessor.py           # data/raw -> data/processed
mpiexec -n 4 python hpc_training/train.py --threads 2    # Windows: Microsoft MPI
#   Linux: mpirun -np 4 --bind-to none python hpc_training/train.py --threads 2
python app/app.py                                    # http://localhost:5000
python -m pytest tests -q                            # 52 tests (all pass)
```

Or run everything with Docker: `docker compose -f docker/docker-compose.yml up --build`
(the MPI training container runs first, then the web app).
Cloud deployment files are described in [DEPLOYMENT.md](DEPLOYMENT.md). They have not been
run against a live cloud account.

---

## Architecture

```mermaid
flowchart LR
    subgraph T["Training container (netflix-hpc-training)"]
        direction TB
        D[("MovieLens CSVs<br/>data/raw")] --> P["Preprocessing<br/>split + content features"]
        P --> R0["MPI rank 0<br/>loads data, scatters row blocks"]
        R0 <-->|"scatter blocks,<br/>Allgatherv / Allreduce"| R1["Rank 1<br/>numba threads"]
        R0 <--> R2["Rank 2<br/>numba threads"]
        R0 <--> R3["Rank 3<br/>numba threads"]
        R0 --> E["Evaluate on val/test<br/>tune hybrid weights"]
    end

    E -->|"writes"| V[("Shared model volume<br/>./models<br/>embeddings, metrics.json, run_info.json")]
    V -->|"mounted read-only"| A

    subgraph S["App container (netflix-hpc-app)"]
        A["Flask + gunicorn<br/>HybridRecommender"] --> API["REST API<br/>/api/recommend, /api/similar_items, ..."]
        A --> UI["Web UI<br/>port 5000"]
    end

    U(["Browser / API client"]) --> API
    U --> UI
```

`docker compose` runs the training container first (`mpirun -np 4`, 2 threads per rank). The
app container starts only after training exits successfully
(`depends_on: service_completed_successfully`). It reads the trained models from the shared
`./models` volume and needs no MPI or numba at serving time.

### How it works

1. **Preprocessing** (`preprocessing/`)
   - Clean titles and years, real genres, TMDB/IMDb ids from `links.csv`.
   - Content features: genre one-hot + TF-IDF of user tags + release decade, L2-normalised.
   - A deterministic per-user train/val/test split.
2. **Distributed training** (`hpc_training/`), described in [HPC_GUIDE.md](HPC_GUIDE.md)
   - Rank 0 loads the data and scatters cost-balanced row blocks.
   - Each ALS half-step solves the rows of a block in parallel threads, then
     `MPI_Allgatherv` gives every rank the full factor matrix.
   - The implicit model's Gram matrix is combined with `MPI_Allreduce`.
   - The result is the same for any number of ranks, up to floating-point rounding (tested).
3. **Models**
   - *Explicit ALS with biases* predicts star ratings.
   - *Implicit ALS* (Hu, Koren & Volinsky 2008) ranks movies by likely interest.
   - *Content similarity* comes from genres and tags.
   - The *hybrid* is a weighted sum of per-user standardised scores, with weights chosen on
     validation.
4. **Serving** (`app/`)
   - Flask + gunicorn.
   - Recommendations exclude movies the user already rated.
   - Unknown users get popular movies (cold start).

## REST API

| Endpoint | Description |
|----------|-------------|
| `GET /health` | status, whether models are loaded |
| `GET /api/recommend?user_id=1&top_n=10&method=hybrid` | `method`: hybrid, collaborative, content, popular (also accepts POST JSON) |
| `GET /api/users/<id>/history?limit=20` | the user's ratings, highest first, plus favourite genres |
| `GET /api/similar_items?item_id=2571&method=collaborative` | similar movies (`collaborative` = ALS factors, `content` = genres/tags) |
| `POST /api/predict {"user_id":1,"item_id":1}` | predicted rating, plus the actual rating if known |
| `GET /api/movies/search?q=matrix` | title search |
| `GET /api/movies/popular?genre=Comedy` | best-rated movies (Bayesian average) |
| `GET /api/movies/<movieId>`, `GET /api/genres`, `GET /api/users` | catalogue lookups |
| `GET /api/stats` | dataset statistics, training configuration and the test metrics |
| `GET /recommendations/<user_id>` | server-rendered HTML page (works without JavaScript) |

IDs are the original MovieLens `userId` (1–610) and `movieId`.

## Project structure

```
app/                   Flask app (app.py), service layer (recommender.py), templates, static JS/CSS
hpc_training/
  train.py             entry point: MPI training + evaluation + saving
  mpi_trainer.py       distributed ALS (Allgatherv / Allreduce)
  data_loader.py       rank-0 loading, CSR blocks, cost-balanced partition, scatter
  openmp_operations.py threaded numba kernels + serial NumPy reference
  hybrid_model.py      inference model (no MPI needed), save/load
  evaluator.py         RMSE/MAE, Precision/Recall/NDCG/Hit-rate@K, coverage
  cuda_kernels.cu      optional CUDA row solver (not used by the pipeline, see HPC_GUIDE)
preprocessing/         catalogue, content features, split, baselines
scripts/               download, local/cluster/Slurm training, benchmark, tuning, plots, installers
tests/                 pytest: kernels, ALS, MPI (real mpiexec runs), API, performance
docs/images/           screenshots of the running app
docker/                app image, training image (Open MPI), compose, multi-container MPI cluster
cloud/aws/             Terraform (EC2), CloudFormation (VPC, ECS Fargate), ParallelCluster
cloud/kubernetes/      Deployment + HPA, Service, MPIJob (Kubeflow MPI Operator)
notebooks/             EDA, model analysis, performance benchmarks (executed, real outputs)
reports/               tuning results, benchmark results, figures
models/                trained artefacts (regenerate with train.py)
```

## Reproducing everything

```bash
python preprocessing/data_preprocessor.py
mpiexec -n 3 python scripts/tune_hyperparams.py     # ~3 min, writes reports/tuning_results.json
mpiexec -n 4 python hpc_training/train.py --threads 3
python scripts/benchmark.py                          # ~10 min, strong-scaling grid
python scripts/generate_plots.py
python -m pytest tests -q
```

`./complete_setup.sh` runs download → preprocess → train → tests → plots in one go.

## Deployment status: verified vs not tested

### ✅ Verified: local Docker deployment

Run on a Windows 11 PC with Docker Desktop 28.4 (WSL 2), using
`docker compose -f docker/docker-compose.yml up --build`:

| Step | Result |
|---|---|
| Build `netflix-hpc-training` (Open MPI 5.0.7, mpi4py, numba) | Built |
| Build `netflix-hpc-app` (Flask + gunicorn) | Built |
| Training container: `mpirun -np 4`, 2 threads per rank | Exit code 0. Test metrics identical to the native Windows run to 4 decimals (RMSE 0.8613, hybrid NDCG@10 0.2824) |
| Models handed over through the shared `./models` volume | App loaded them (`/health` → `models_loaded: true`) |
| App container | Docker health check: *healthy* |
| End-to-end check from the host (`python test_system.py http://localhost:5000`) | All 23 checks passed |

The screenshots above come from this deployment.

### ⚠️ Not tested: cloud and cluster configurations

These files are included and pass static checks, but **none was deployed or run**. No cloud
resources were created.

| Configuration | Static check | Deployed / run? |
|---|---|---|
| Terraform: EC2 + Docker (`cloud/aws/terraform/`) | `terraform validate` passes | ❌ No |
| CloudFormation: VPC + ECS Fargate + ALB (`cloud/aws/cloudformation/`) | `cfn-lint` passes | ❌ No |
| AWS ParallelCluster / Slurm (`parallelcluster-config.yml`, `slurm_train.sbatch`) | none | ❌ No |
| Kubernetes: Deployment, HPA, Service, MPIJob (`cloud/kubernetes/`) | YAML parses | ❌ No |
| Multi-container MPI over SSH (compose `multinode` profile) | YAML parses | ❌ No |
| CUDA row solver (`hpc_training/cuda_kernels.cu`) | logic checked in a CPU emulation (matched to 5e-16) | ❌ Never run on a GPU |

They should be treated as starting points. Expect to fix small issues on a first real deployment.

## Verification of the code

| Part | How it was checked |
|------|--------------------|
| Preprocessing, training, evaluation | Run on the real data. Metrics above come from `models/metrics.json`. |
| MPI correctness | Microsoft MPI 10.1, 1–12 ranks. 1 vs 3 ranks: explicit model bit-identical, implicit within 9e-16 (floating-point summation order). `tests/test_mpi.py` launches real `mpiexec` runs. |
| Threaded kernels | Agree with the serial NumPy reference to 1e-9 (both the direct and the shortcut code paths). |
| Web app / API | `tests/test_api.py` (Flask test client), plus manual runs of every endpoint. |
| Benchmarks | `scripts/benchmark.py` on a 6-core / 12-thread Windows PC. |
| Unit and integration tests | `python -m pytest tests -q`: 52 passed. |

## Data credit

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.*
ACM TiiS 5(4). Data from https://grouplens.org/datasets/movielens/ (ml-latest-small).
